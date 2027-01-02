"""A local web interface for trellis2mlx.

    uv pip install -e .
    python app.py

Generation runs as a child process, one run at a time. Every run keeps its
image, command, log, checkpoints and GLB in its own folder under --runs-dir,
so anything started here can be repeated or continued from a terminal.
"""
import argparse
import atexit
import math
import random
import shlex
import signal
import sys
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr

from trellmlx import webui

REPO = Path(__file__).resolve().parent
LOG_TAIL_BYTES = 48_000  # what the page shows; the whole log stays in the run folder
FAILURE_LINES = 12  # log lines repeated beside the status of a run that failed
# Keeps the log box on its newest line unless the reader has scrolled up to read.
FOLLOW_LOG = """() => {
  const box = document.querySelector('#run-log textarea');
  if (!box) return;
  if (!box.dataset.follow) {
    box.dataset.follow = 'yes';
    box.addEventListener('scroll', () => {
      const atEnd = box.scrollTop + box.clientHeight >= box.scrollHeight - 30;
      box.dataset.follow = atEnd ? 'yes' : 'no';
    });
  }
  if (box.dataset.follow === 'yes') box.scrollTop = box.scrollHeight;
}"""
# On a short window the button that queues a run sits below the run's status.
SHOW_RUN = """() => {
  const run = document.getElementById('run-picked');
  if (run) run.scrollIntoView({behavior: 'smooth', block: 'nearest'});
}"""

MODES = [("512, single pass", "512"), ("768 cascade", "768"), ("1024 cascade", "1024")]
TEXTURE_SIZES = [512, 1024, 2048, 4096]
HEADINGS = {"queued": "Queued", "running": "Running", "succeeded": "Done", "failed": "Failed",
            "cancelled": "Stopped", "interrupted": "Interrupted"}
MEMORY_NOTE = (
    "This Mac has {memory:.0f} GB of memory. How much a run needs depends on the object: the "
    "textured shoe cascade peaked at 6.75 GB on a 16 GB M2 Pro, and one 768 run of a complex "
    "object peaked at 63.8 GiB. Start with Preview, then refinish or go Detailed.")


def _whole(name, value):
    """Turn a form value into an int, refusing anything that is not a whole number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} needs a whole number.") from None
    # Texture size takes typed text, and float() reads "inf" and "nan".
    if not math.isfinite(number) or number != int(number):
        raise ValueError(f"{name} needs a whole number, not {value}.")
    return int(number)


def _mode(settings):
    return str(settings.resolution) if settings.cascade else "512"


def _size(count):
    return f"{count / 1e6:.1f} MB" if count >= 1e6 else f"{max(1, round(count / 1e3))} KB"


def _download_size(gigabytes):
    if gigabytes >= 10:
        return f"{gigabytes:.0f} GB"
    return f"{gigabytes:.1f} GB" if gigabytes >= 1 else f"{gigabytes * 1000:.0f} MB"


def _faces(delivered, asked):
    """The faces a model has, beside the faces its run asked for. They often differ."""
    if delivered is None:
        return ""
    if asked is None:
        return f"{delivered:,} faces"
    return f"{delivered:,} faces ({f'target {asked:,}' if asked else 'no target'})"


def _duration(manifest, running):
    """How long the run took, or has taken so far. Empty when its end was never recorded."""
    started, finished = manifest.get("started_at"), manifest.get("finished_at")
    if not started or not (finished or running):
        return ""
    end = datetime.fromisoformat(finished) if finished else datetime.now(timezone.utc)
    seconds = max(0, int((end - datetime.fromisoformat(started)).total_seconds()))
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"


def _weights_notice(report, preview_report):
    """What to download. ``preview_report`` is what a 512 run alone is missing."""
    if not report:
        return ""
    blocked = ("**Model weights are missing, so new generations can't start yet.**"
               if preview_report else
               "**The high-resolution shape weights are missing, so only 512 runs (the Preview "
               "preset) can start.**")
    lines = [f"{blocked} Refinishing a saved run still works."]
    total = sum(item.gigabytes for item in report)
    if total:
        lines[0] += f" The downloads come to about {_download_size(total)}."
    gated = [item.repo for item in report if item.gated]
    for repo in gated:
        lines += ["", f"`{repo}` is gated and takes two steps by hand: request access at "
                      f"https://huggingface.co/{repo}, then log in from a terminal with the "
                      "first command below. This page never asks for your login; its downloads "
                      "use the one you give `hf`."]
    commands = [item.command for item in report if item.repo]
    if commands:
        # The login comes first. After the other downloads, a paste of the
        # whole block would stop at it with most of the waiting already done.
        lines += ["", "The button below downloads what is missing. The same from a terminal:",
                  "", "```bash",
                  *(["hf auth login"] if gated else []), *commands, "```"]
    for item in report:
        if not item.repo:
            lines.append("Not found: " + ", ".join(f"`{path}`" for path in item.missing))
    return "\n".join(lines)


def build_ui(queue, *, python, script, hf="hf", check_weights=True):
    """The page, bound to one job queue and the generator and ``hf`` it launches."""
    runs_dir = queue.runs_dir
    weights_report = webui.weights_report if check_weights else (lambda cascade=True: [])

    def run_choices(runs, live):
        return [(f"{run['id']} · {HEADINGS[webui.run_status(run, runs_dir / run['id'], live)[0]]}",
                 run["id"]) for run in runs]

    def source_choices():
        return [(run["id"], str(runs_dir / run["id"] / webui.CHECKPOINTS_NAME))
                for run in webui.refinish_sources(runs_dir)]

    def refresh(selected, seen):
        """Redraw the result panel from the run folders. Runs on a timer."""
        seen = dict(seen or {})
        live = queue.live()
        runs = {run["id"]: run for run in queue.runs()}
        choices = run_choices(runs.values(), live)
        if selected not in runs:
            selected = next(iter(runs), None)
        if selected in seen.get("downloads", ()):
            # One press queues a run per repository. When the one on show has
            # finished, show the one that is running now, or else the one that failed.
            states = {webui.run_status(runs[run_id], runs_dir / run_id, live)[0]: run_id
                      for run_id in (*seen["downloads"], selected) if run_id in runs}
            if states.get("succeeded") == selected:
                selected = next((states[state] for state in ("running", "queued", "failed")
                                 if state in states), selected)
        seen["downloads"] = [run["id"] for run in runs.values()
                             if run["kind"] == "download" and run["id"] in live]
        run_update = gr.skip()
        if (choices, selected) != seen.get("runs"):
            seen["runs"] = (choices, selected)
            run_update = gr.update(choices=choices, value=selected)
        sources = source_choices()
        source_update = gr.skip()
        if sources != seen.get("sources"):
            seen["sources"] = sources
            source_update = gr.update(choices=sources)
        report = weights_report()
        offered = webui.downloads_to_offer(report, runs.values(), live)
        fetch = (any(item.repo for item in report), sum(item.gigabytes for item in offered),
                 bool(offered))
        fetch_update = gr.skip()
        if fetch != seen.get("fetch"):
            seen["fetch"] = fetch
            fetch_update = gr.update(
                visible=fetch[0], interactive=fetch[2],
                value=f"Download missing weights (about {_download_size(fetch[1])})" if offered
                else "Downloading the missing weights")
        notice = _weights_notice(report, weights_report(cascade=False))
        notice_update = gr.skip()
        if notice != seen.get("notice"):
            seen["notice"] = notice
            notice_update = gr.update(value=notice, visible=bool(notice))

        stop_label = "Stop this run"
        if selected is None:
            result = (None, "none")
            panel = ("No runs yet. Add an image and press **Generate**.", "", "", "")
            stoppable = False
        else:
            run_dir = runs_dir / selected
            manifest = runs[selected]
            status, detail = webui.run_status(manifest, run_dir, live)
            glb = run_dir / webui.OUTPUT_NAME
            # A run cut off by the app closing may still have finished its model.
            has_model = status == "succeeded" or (
                status == "interrupted" and webui.glb_problem(glb) is None)
            try:
                model = glb.stat() if has_model else None
            except OSError:  # gone since it was judged
                model = None
            heading = f"### {HEADINGS[status]}"
            took = _duration(manifest, status == "running")
            if took and status != "queued":
                heading += f" · {took}"
            if status == "succeeded" and model:
                faces = _faces(webui.glb_faces(glb), webui.requested_faces(manifest))
                detail = " · ".join(part for part in (_size(model.st_size), faces, f"`{glb}`")
                                    if part)
            elif status == "running":
                detail = ""
                if manifest["kind"] == "download":
                    # It has no stages to show, and the log is further down the page.
                    lines = webui.read_log(run_dir, LOG_TAIL_BYTES).split("\n")
                    newest = next((line.strip() for line in reversed(lines) if line.strip()), "")
                    detail = f"~~~~text\n{newest}\n~~~~" if newest else ""
            elif status in ("failed", "interrupted"):
                # The full log is further down the page; its end is usually the reason.
                lines = webui.read_log(run_dir, LOG_TAIL_BYTES).splitlines()
                # hf redraws its progress bars around the one line that says what went wrong.
                errors = [line for line in lines
                          if manifest["kind"] == "download" and line.startswith("Error:")]
                last = "\n".join(errors or lines[-FAILURE_LINES:])
                detail += f" Folder: `{run_dir}`"
                if last.strip():
                    detail += (f"\n\nThe log {'says' if errors else 'ends with'}:"
                               f"\n\n~~~~text\n{last}\n~~~~")
            progress = webui.stage_progress(manifest, run_dir)
            current = next((i for i, (_, done) in enumerate(progress) if not done), None)
            steps = " → ".join(
                f"✓ {label}" if done else f"**{label}**" if i == current and status == "running"
                else label for i, (label, done) in enumerate(progress))
            # Kept apart from the per-state text above, which replaces the sentence.
            warning = webui.unsaved_warning(manifest)
            if warning:
                detail = f"{detail}\n\n**{warning}**".strip()
            panel = (f"{heading}\n\n{detail}", steps,
                     webui.read_log(run_dir, LOG_TAIL_BYTES),
                     shlex.join(manifest.get("command", [])))
            result = (str(glb), model.st_mtime_ns) if model else (selected, status)
            stoppable = status in ("queued", "running")
            if manifest["kind"] == "download":
                stop_label = "Stop downloading"

        # Sending the GLB again on every tick would make the viewer reload it.
        viewer_update = download_update = gr.skip()
        if result != seen.get("result"):
            seen["result"] = result
            path = result[0] if isinstance(result[1], int) else None
            viewer_update = path
            download_update = gr.update(value=path, visible=path is not None)
        return (run_update, *panel, viewer_update, download_update,
                gr.update(visible=stoppable, value=stop_label), source_update, notice_update,
                seen, fetch_update)

    def apply_preset(name):
        settings = webui.PRESETS[name]
        return (_mode(settings), settings.steps, settings.target_faces, settings.texture_size,
                settings.fill_holes, settings.repair_exterior, settings.simplify_first,
                settings.keep_largest, settings.remove_background, settings.quantize, settings.finish)

    def start_generation(image, more_views, seed, mode, steps, target_faces, texture_size,
                         fill_holes, repair_exterior, simplify_first, keep_largest,
                         remove_background, quantize, surface="rebuild"):
        try:
            if not image:
                raise ValueError("Add an image first.")
            # A 512 run never loads the high-resolution shape model.
            if weights_report(cascade=mode != "512"):
                raise ValueError(
                    "Model weights are missing. The notice at the top of the page lists the "
                    "download commands." if weights_report(cascade=False) else
                    "The high-resolution shape weights are missing, so this cascade can't "
                    "start. A 512 run can; the notice at the top of the page lists the "
                    "download command.")
            settings = webui.GenerateSettings(
                seed=_whole("Seed", seed), cascade=mode != "512", resolution=int(mode),
                steps=_whole("Steps", steps), target_faces=_whole("Target faces", target_faces),
                texture_size=_whole("Texture size", texture_size), fill_holes=bool(fill_holes),
                repair_exterior=bool(repair_exterior), simplify_first=bool(simplify_first),
                keep_largest=bool(keep_largest), remove_background=bool(remove_background),
                quantize=_whole("Quantization", quantize), finish=surface)
            preset = next((name for name, known in webui.PRESETS.items()
                           if webui.replace(known, seed=settings.seed) == settings), None)
            run = webui.create_generate_run(runs_dir, settings, [image, *(more_views or [])],
                                            python=python, script=script, preset=preset)
            queue.submit(run)
        except ValueError as error:
            raise gr.Error(str(error), print_exception=False) from None
        gr.Info(f"Queued {run['id']}.", duration=4)
        return gr.update(choices=run_choices(queue.runs(), queue.live()), value=run["id"])

    def start_download():
        """Queue one run per repository that is missing something."""
        live = queue.live()  # before the report, so a download that ends here is not repeated
        offered = webui.downloads_to_offer(weights_report(), queue.runs(), live)
        if not offered:
            gr.Info("Nothing is left to download that isn't already on its way.", duration=4)
            return gr.skip()
        made = [webui.create_download_run(runs_dir, item, hf=hf) for item in offered]
        for run in made:
            queue.submit(run)
        gr.Info(f"Queued {len(made)} download{'s' if len(made) > 1 else ''}.", duration=4)
        return gr.update(choices=run_choices(queue.runs(), queue.live()), value=made[0]["id"])

    def start_finishing(source, method, target_faces, texture_size, fill_holes, repair_exterior,
                        simplify_first, keep_largest, project_back):
        try:
            if not source:
                raise ValueError("Pick a saved run, or paste the path of a checkpoint folder.")
            faces = _whole("Target faces", target_faces)
            size = _whole("Texture size", texture_size)
            if method == "rebuild":
                run = webui.create_rebuild_run(
                    # rebuild_command refuses anything that is not a number from 0 to 1.
                    runs_dir, webui.RebuildSettings(faces, size, project_back),
                    source, python=python)
            else:
                run = webui.create_refinish_run(
                    runs_dir, webui.FinishSettings(faces, size, bool(fill_holes),
                                                   bool(repair_exterior), bool(simplify_first),
                                                   bool(keep_largest)),
                    source, python=python, script=script)
            queue.submit(run)
        except ValueError as error:
            raise gr.Error(str(error), print_exception=False) from None
        gr.Info(f"Queued {run['id']}.", duration=4)
        return gr.update(choices=run_choices(queue.runs(), queue.live()), value=run["id"])

    def pick_source(source):
        """Start the form from the settings the chosen saved run was made with.

        Comparing two finishes of one run means changing one thing, so the
        face count, map size and cleanup follow the run and not the form's
        defaults. They change only here: editing a field or switching method
        leaves the rest alone.
        """
        if not source:
            return (*[gr.skip()] * 6, "")
        recipe = webui.finish_recipe(source)
        if recipe is None:
            recipe = webui.FinishSettings()
            note = ("No settings are recorded for this folder, so the values below are "
                    "the defaults.")
        else:
            run_dir = Path(source).parent
            target = (f"target {recipe.target_faces:,} faces" if recipe.target_faces
                      else "no face target")
            settings = webui.read_manifest(run_dir).get("settings", {})
            prior = "Rebuild" if settings.get("finish") == "rebuild" else "Direct"
            note = (f"`{run_dir.name}` used {prior} with {target} and "
                    f"{recipe.texture_size} px maps. The method below is your new choice.")
            delivered = webui.glb_faces(run_dir / webui.OUTPUT_NAME)
            if delivered is not None:
                note += f" Its model has {delivered:,} faces."
        return (recipe.target_faces, recipe.texture_size, recipe.simplify_first,
                recipe.fill_holes, recipe.repair_exterior, recipe.keep_largest, note)

    def stop(selected):
        """Stop the selected run. For a download, stop the others with it."""
        live = queue.live()  # a run cut off by a killed app still reads as running
        downloads = [run for run in queue.runs()
                     if run["kind"] == "download" and run["id"] in live]
        if selected in [run["id"] for run in downloads]:
            # The running one goes last, so that no waiting one starts in its place.
            downloads.sort(key=lambda run: run["status"] == "running")
            stopped = [queue.cancel(run["id"]) for run in downloads]
        else:
            stopped = [queue.cancel(selected)] if selected else []
        if any(stopped):
            gr.Info("Stopping the downloads." if sum(stopped) > 1
                    else "Stopping the run.", duration=4)
        else:
            gr.Warning("That run is not running.", duration=4)

    def show_method(method):
        cleanup = gr.update(visible=method == "refinish")
        return cleanup, cleanup, cleanup, cleanup, gr.update(visible=method == "rebuild")

    preview = webui.PRESETS["preview"]
    with gr.Blocks(title="trellis2mlx", analytics_enabled=False) as blocks:
        gr.Markdown("# trellis2mlx\nTurn an image into a textured 3D model on this Mac. "
                    f"Runs are kept in `{runs_dir}`.")
        notice = gr.Markdown(visible=False)
        fetch_button = gr.Button("Download missing weights", variant="primary", visible=False)
        seen = gr.State({})
        with gr.Row():
            with gr.Column(scale=4, min_width=340):
                with gr.Tab("Generate"):
                    image = gr.Image(type="filepath", image_mode=None, label="Image of one object",
                                     sources=["upload", "clipboard"], height=260)
                    gr.Examples([[str(REPO / "assets" / "shoe_input.png")]], inputs=[image],
                                label="Or try this one", cache_examples=False)
                    preset = gr.Radio([("Preview", "preview"), ("Detailed", "detailed")],
                                      value="preview", label="Preset",
                                      info="Preview: 512, 8 steps, 100K faces, 512 maps. "
                                           "Detailed: 768 cascade, 12 steps, 500K faces, 4K maps.")
                    with gr.Row():
                        seed = gr.Number(preview.seed, label="Seed", precision=0, minimum=0,
                                         info="A different seed gives a different object.")
                        new_seed = gr.Button("New seed", scale=0, min_width=110, size="sm")
                    with gr.Accordion("Settings", open=False):
                        mode = gr.Radio(MODES, value=_mode(preview), label="Resolution",
                                        info="Cascades add a high-resolution pass: more detail, "
                                             "more time and memory.")
                        steps = gr.Number(preview.steps, label="Steps", precision=0, minimum=1,
                                          info="Sampling work per stage.")
                        target_faces = gr.Number(
                            preview.target_faces, label="Target faces", precision=0, minimum=0,
                            info="Use a positive count for Rebuild. Direct allows 0 to skip reduction.")
                        texture_size = gr.Dropdown(
                            TEXTURE_SIZES, value=preview.texture_size, label="Texture size",
                            allow_custom_value=True, info="Baked map resolution in pixels.")
                        surface = gr.Radio(
                            [("Rebuild", "rebuild"), ("Direct", "direct")],
                            value=preview.finish, label="Surface",
                            info="Rebuild preserves visible details. Direct applies the older "
                                 "cleanup controls to the decoded mesh.")
                        with gr.Column(visible=False) as direct_options:
                            simplify_first = gr.Checkbox(preview.simplify_first, label="Simplify before cleanup",
                                                         info="Much faster on large meshes.")
                            fill_holes = gr.Checkbox(preview.fill_holes, label="Fill holes",
                                                     info="Patches small openings; can add many faces.")
                            repair_exterior = gr.Checkbox(preview.repair_exterior,
                                                          label="Repair inside-out surfaces")
                            keep_largest = gr.Checkbox(preview.keep_largest, label="Keep only the largest piece",
                                                       info="Drops floors, floaters and extra objects.")
                        remove_background = gr.Checkbox(
                            preview.remove_background, label="Remove the background",
                            info="An image that already has transparency keeps its own cutout.")
                        quantize = gr.Radio([("Full", 0), ("8-bit", 8), ("4-bit", 4)],
                                            value=preview.quantize, label="Flow model weights",
                                            info="Experimental. Smaller weights in memory; not faster.")
                        more_views = gr.File(label="More views of the same object (optional)",
                                             file_count="multiple", file_types=["image"],
                                             type="filepath", height=120)
                    gr.Markdown("Both presets rebuild the surface before simplifying. Allow extra time "
                                "and memory for detailed meshes. Install Apple’s Command Line Tools "
                                "before the first rebuild.")
                    gr.Markdown(MEMORY_NOTE.format(memory=webui.memory_gib()))
                    generate = gr.Button("Generate", variant="primary")
                with gr.Tab("Refinish"):
                    gr.Markdown("Change the face count or texture size of a run that already "
                                "generated, without running the models again.")
                    # Nothing is picked for the reader: Gradio's default, the first
                    # run, would sit beside the form's defaults and not its own settings.
                    source = gr.Dropdown(source_choices(), value=None, label="Saved run",
                                         allow_custom_value=True,
                                         info="Or paste the path of a checkpoint folder made "
                                              "with --save-checkpoints.")
                    finish_note = gr.Markdown()
                    method = gr.Radio(
                        [("Rebuild", "rebuild"), ("Direct", "refinish")],
                        value="rebuild", label="Method",
                        info="Rebuild needs a positive face target and Apple’s Command Line Tools. "
                             "Choose Direct to reuse older cleanup settings.")
                    finishing = webui.FinishSettings()
                    finish_faces = gr.Number(finishing.target_faces, label="Target faces",
                                             precision=0, minimum=0)
                    finish_texture = gr.Dropdown(TEXTURE_SIZES, value=finishing.texture_size,
                                                 label="Texture size", allow_custom_value=True)
                    finish_simplify_first = gr.Checkbox(finishing.simplify_first,
                                                        visible=False, label="Simplify before cleanup")
                    finish_fill_holes = gr.Checkbox(finishing.fill_holes, visible=False, label="Fill holes")
                    finish_repair = gr.Checkbox(finishing.repair_exterior,
                                                visible=False, label="Repair inside-out surfaces")
                    finish_keep_largest = gr.Checkbox(finishing.keep_largest,
                                                      visible=False, label="Keep only the largest piece")
                    project_back = gr.Slider(
                        0, 1, value=0, step=0.05, label="Project back",
                        info="Leave at 0 to keep the rebuilt shell. 1 pulls it onto the original surface.")
                    finish = gr.Button("Refinish", variant="primary")
            with gr.Column(scale=7, min_width=420):
                run = gr.Dropdown([], label="Run", elem_id="run-picked")
                status = gr.Markdown()
                stages = gr.Markdown()
                with gr.Row():
                    stop_button = gr.Button("Stop this run", variant="stop", visible=False,
                                            scale=0, min_width=160)
                    download = gr.DownloadButton("Download GLB", visible=False, scale=0,
                                                 min_width=160)
                viewer = gr.Model3D(label="Result", height=460)
                log = gr.Textbox(label="Log", lines=10, max_lines=10, autoscroll=False,
                                 interactive=False, elem_id="run-log")
                with gr.Accordion("Command", open=False):
                    command = gr.Textbox(show_label=False, lines=3, max_lines=8,
                                         interactive=False, buttons=["copy"])
        timer = gr.Timer(2)

        panel = [run, status, stages, log, command, viewer, download, stop_button, source,
                 notice, seen, fetch_button]
        quiet = dict(show_progress="hidden")

        def redraw(listen):
            return listen(refresh, [run, seen], panel, **quiet).then(
                None, None, None, js=FOLLOW_LOG, **quiet)

        redraw(blocks.load)
        redraw(timer.tick)
        redraw(run.input)
        preset.input(apply_preset, preset,
                     [mode, steps, target_faces, texture_size, fill_holes, repair_exterior,
                      simplify_first, keep_largest, remove_background, quantize, surface],
                     **quiet)
        surface.change(lambda method: gr.update(visible=method == "direct"),
                       surface, direct_options, **quiet)
        new_seed.click(lambda: random.randrange(2**31), None, seed, **quiet)

        def queued(click):
            """Redraw for a run that was just queued, and bring its status into view."""
            redraw(click.success).then(None, None, None, js=SHOW_RUN, **quiet)

        queued(fetch_button.click(start_download, None, run, **quiet))
        queued(generate.click(
            start_generation,
            [image, more_views, seed, mode, steps, target_faces, texture_size, fill_holes,
             repair_exterior, simplify_first, keep_largest, remove_background, quantize, surface],
            run, **quiet))
        source.input(pick_source, source,
                     [finish_faces, finish_texture, finish_simplify_first, finish_fill_holes,
                      finish_repair, finish_keep_largest, finish_note], **quiet)
        method.input(show_method, method,
                     [finish_simplify_first, finish_fill_holes, finish_repair,
                      finish_keep_largest, project_back], **quiet)
        queued(finish.click(
            start_finishing,
            [source, method, finish_faces, finish_texture, finish_fill_holes, finish_repair,
             finish_simplify_first, finish_keep_largest, project_back], run, **quiet))
        redraw(stop_button.click(stop, run, None, **quiet).then)
    return blocks


def launch_options(*, host, port, open_browser, runs_dir):
    """How the page is served: to the given address only, never through a share link."""
    system_fonts = dict(font=["ui-sans-serif", "system-ui", "sans-serif"],
                        font_mono=["ui-monospace", "Menlo", "monospace"])
    # share=False is spelled out because Gradio otherwise turns sharing on from
    # a GRADIO_SHARE variable, which another Gradio project may have left set.
    return dict(server_name=host, server_port=port, inbrowser=open_browser, share=False,
                allowed_paths=[str(runs_dir)], footer_links=[],
                theme=gr.themes.Default(**system_fonts))


def main():
    parser = argparse.ArgumentParser(description="A local web interface for trellis2mlx.")
    parser.add_argument("--runs-dir", type=Path, default=REPO / "runs",
                        help="folder that holds one subfolder per run (default: runs/ beside app.py)")
    parser.add_argument("--host", default="127.0.0.1",
                        help="address to listen on (default: 127.0.0.1, this Mac only). The page "
                             "has no password: anyone who can reach it can start runs, read the "
                             "runs folder and point Refinish at folders on this Mac")
    parser.add_argument("--port", type=int,
                        help="port to listen on (default: the first free port from 7860)")
    parser.add_argument("--open", action="store_true", help="open the page in a browser")
    parser.add_argument("--generate-script", type=Path, default=REPO / "generate.py",
                        help="generator to launch, for development (default: generate.py)")
    args = parser.parse_args()

    try:
        queue = webui.JobQueue(args.runs_dir, cwd=REPO)
    except webui.RunsFolderBusy as error:
        parser.exit(1, f"{error}\n")
    atexit.register(queue.close)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    script = args.generate_script.resolve()
    # Only the real generator needs the TRELLIS weights.
    blocks = build_ui(queue, python=sys.executable, script=script,
                      hf=webui.find_hf(sys.executable),
                      check_weights=script == (REPO / "generate.py").resolve())
    blocks.launch(**launch_options(host=args.host, port=args.port, open_browser=args.open,
                                   runs_dir=queue.runs_dir))


if __name__ == "__main__":
    main()
