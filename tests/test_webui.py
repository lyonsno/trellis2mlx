"""Contracts for the web interface's run folders, commands and job queue.

The interface drives the same command lines a person would type. These tests
hold three things: the commands it builds are accepted by the real parsers, a
run is reported as succeeded only when its own GLB is intact, and at most one
generation process is alive at a time.
"""
import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from trellmlx import webui

REPO = Path(__file__).resolve().parents[1]
GENERATE = REPO / "generate.py"
FAKE = REPO / "tests" / "fixtures" / "fake_generate.py"


class _Parsed(Exception):
    pass


def _parse_with(main, argv, monkeypatch):
    """Return the namespace the real CLI parser produces for ``argv``."""
    real = argparse.ArgumentParser.parse_args

    def capture(self, args=None, namespace=None):
        raise _Parsed(real(self, args, namespace))

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    monkeypatch.setattr(sys, "argv", [str(part) for part in argv])
    with pytest.raises(_Parsed) as caught:
        main()
    return caught.value.args[0]


def _glb(body=b" " * 64, declared=None):
    length = 12 + len(body) if declared is None else declared
    return struct.pack("<4sII", b"glTF", 2, length) + body


def _image(tmp_path, name="input.png"):
    from PIL import Image

    path = tmp_path / name
    Image.new("RGB", (8, 8), (200, 60, 20)).save(path)
    return path


def _save_sphere(directory):
    import trimesh
    from trellmlx.checkpoint import save_checkpoint

    mesh = trimesh.creation.icosphere(subdivisions=3, radius=0.3)
    save_checkpoint(str(directory), "mesh_raw", mesh_grid_size=16,
                    vertices=np.array(mesh.vertices, np.float32),
                    faces=np.array(mesh.faces, np.int32))
    coords = np.indices((16, 16, 16), dtype=np.int32).reshape(3, -1).T
    attrs = np.tile(np.array([.2, .5, .7, .3, .8, 1], np.float32), (len(coords), 1))
    save_checkpoint(str(directory), "texture", tex_coords_spatial=coords, tex_np=attrs,
                    mesh_grid_size=16)


def _status(runs_dir, queue, run_id):
    run_dir = Path(runs_dir) / run_id
    return webui.run_status(webui.read_manifest(run_dir), run_dir, queue.live())


def _wait(runs_dir, queue, run_id, wanted, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = _status(runs_dir, queue, run_id)
        if status[0] in wanted:
            return status
        time.sleep(0.02)
    raise AssertionError(f"{run_id} stayed {_status(runs_dir, queue, run_id)}")


def _fake_run(runs_dir, tmp_path, **changes):
    settings = webui.PRESETS["preview"]
    if changes:
        settings = webui.replace(settings, **changes)
    return webui.create_generate_run(
        runs_dir, settings, [_image(tmp_path)], python=sys.executable, script=FAKE)


# --- Commands against the real parsers -------------------------------------


def test_preview_preset_is_the_readme_preview_recipe(tmp_path, monkeypatch):
    import generate

    command = webui.generate_command(
        webui.PRESETS["preview"], [tmp_path / "a.png"], output=tmp_path / "o.glb",
        checkpoints=tmp_path / "ck", python=sys.executable, script=GENERATE)
    assert command[:2] == [sys.executable, str(GENERATE)]
    args = _parse_with(generate.main, command[1:], monkeypatch)

    assert args.image == [str(tmp_path / "a.png")]
    assert (args.seed, args.steps, args.no_cascade) == (42, 8, True)
    assert (args.target_faces, args.texture_size) == (100_000, 512)
    assert (args.simplify_first, args.no_hole_fill, args.repair_exterior_surface) == (True, True, True)
    assert (args.keep_largest, args.no_rembg, args.quantize) == (False, False, 0)
    assert args.output == str(tmp_path / "o.glb")
    assert args.save_checkpoints == str(tmp_path / "ck")
    assert args.resume is None


def test_detailed_preset_is_the_readme_768_recipe(tmp_path, monkeypatch):
    import generate

    command = webui.generate_command(
        webui.PRESETS["detailed"], [tmp_path / "a.png"], output=tmp_path / "o.glb",
        checkpoints=tmp_path / "ck", python=sys.executable, script=GENERATE)
    args = _parse_with(generate.main, command[1:], monkeypatch)

    assert (args.no_cascade, args.resolution, args.steps) == (False, 768, 12)
    assert (args.target_faces, args.texture_size) == (500_000, 4096)
    assert (args.simplify_first, args.no_hole_fill, args.repair_exterior_surface) == (True, True, True)


def test_every_generation_control_reaches_the_real_parser(tmp_path, monkeypatch):
    import generate

    settings = webui.GenerateSettings(
        seed=7, cascade=True, resolution=1024, steps=20, target_faces=250_000,
        texture_size=2048, fill_holes=True, repair_exterior=False, simplify_first=False,
        keep_largest=True, remove_background=False, quantize=4, max_tokens=30_000)
    command = webui.generate_command(
        settings, [tmp_path / "front.png", tmp_path / "back.png"], output=tmp_path / "o.glb",
        checkpoints=tmp_path / "ck", python=sys.executable, script=GENERATE)
    args = _parse_with(generate.main, command[1:], monkeypatch)

    assert args.image == [str(tmp_path / "front.png"), str(tmp_path / "back.png")]
    assert (args.seed, args.no_cascade, args.resolution, args.steps) == (7, False, 1024, 20)
    assert (args.target_faces, args.texture_size, args.max_tokens) == (250_000, 2048, 30_000)
    assert (args.no_hole_fill, args.repair_exterior_surface, args.simplify_first) == (False, False, False)
    assert (args.keep_largest, args.no_rembg, args.quantize) == (True, True, 4)


def test_refinish_command_resumes_the_saved_run(tmp_path, monkeypatch):
    import generate

    source = tmp_path / "source"
    _save_sphere(source)
    settings = webui.FinishSettings(target_faces=50_000, texture_size=2048, fill_holes=False,
                                    repair_exterior=True, simplify_first=True, keep_largest=False)
    command = webui.refinish_command(
        settings, source, output=tmp_path / "o.glb", checkpoints=tmp_path / "ck",
        python=sys.executable, script=GENERATE)
    args = _parse_with(generate.main, command[1:], monkeypatch)

    assert args.resume == str(source)
    assert args.image is None
    assert (args.target_faces, args.texture_size) == (50_000, 2048)
    assert (args.no_hole_fill, args.repair_exterior_surface, args.simplify_first) == (True, True, True)
    assert args.save_checkpoints == str(tmp_path / "ck") != args.resume


def test_rebuild_command_is_accepted_by_the_finishing_cli(tmp_path, monkeypatch):
    from trellmlx.finishing.__main__ import main

    source = tmp_path / "source"
    _save_sphere(source)
    settings = webui.RebuildSettings(target_faces=80_000, texture_size=1024, project_back=0.25)
    command = webui.rebuild_command(
        settings, source, output=tmp_path / "o.glb", python=sys.executable)
    assert command[:3] == [sys.executable, "-m", "trellmlx.finishing"]
    args = _parse_with(main, ["trellmlx.finishing", *command[3:]], monkeypatch)

    assert (args.checkpoints, args.output) == (source, tmp_path / "o.glb")
    assert (args.target_faces, args.texture_size, args.project_back) == (80_000, 1024, 0.25)


@pytest.mark.parametrize("builder", ["refinish", "rebuild"])
@pytest.mark.parametrize("present", [(), ("mesh_raw",), ("texture",)])
def test_finishing_refuses_a_folder_without_both_mesh_and_texture(tmp_path, builder, present):
    # generate.py --resume falls through to a full random-conditioned run when
    # these are absent, so the interface must refuse before launching anything.
    source = tmp_path / "source"
    source.mkdir()
    for stage in present:
        np.savez(source / f"{stage}.npz", x=np.zeros(1))
    assert not webui.can_refinish(source)
    with pytest.raises(ValueError, match="mesh_raw.npz and texture.npz"):
        if builder == "refinish":
            webui.refinish_command(webui.FinishSettings(), source, output=tmp_path / "o.glb",
                                   checkpoints=tmp_path / "ck", python="python", script=GENERATE)
        else:
            webui.rebuild_command(webui.RebuildSettings(), source, output=tmp_path / "o.glb",
                                  python="python")


@pytest.mark.parametrize("changes", [
    {"steps": 0}, {"target_faces": -1}, {"texture_size": 0}, {"quantize": 3},
    {"resolution": 0}, {"max_tokens": 0}, {"seed": -1}, {"steps": 2.5},
])
def test_generation_rejects_values_the_cli_cannot_use(tmp_path, changes):
    settings = webui.replace(webui.PRESETS["preview"], **changes)
    with pytest.raises(ValueError):
        webui.generate_command(settings, [tmp_path / "a.png"], output=tmp_path / "o.glb",
                               checkpoints=tmp_path / "ck", python="python", script=GENERATE)


def test_generation_requires_an_image(tmp_path):
    with pytest.raises(ValueError, match="image"):
        webui.generate_command(webui.PRESETS["preview"], [], output=tmp_path / "o.glb",
                               checkpoints=tmp_path / "ck", python="python", script=GENERATE)


@pytest.mark.parametrize("project_back", [-0.1, 1.5, float("nan")])
def test_rebuild_rejects_projection_outside_zero_to_one(tmp_path, project_back):
    source = tmp_path / "source"
    _save_sphere(source)
    with pytest.raises(ValueError, match="Project back"):
        webui.rebuild_command(webui.RebuildSettings(project_back=project_back), source,
                              output=tmp_path / "o.glb", python="python")


# --- Run folders ------------------------------------------------------------


def test_a_generation_run_folder_is_self_contained(tmp_path):
    runs = tmp_path / "runs"
    image = _image(tmp_path)
    first = webui.create_generate_run(runs, webui.PRESETS["preview"], [image],
                                      python=sys.executable, script=GENERATE, preset="preview")
    second = webui.create_generate_run(runs, webui.PRESETS["preview"], [image],
                                       python=sys.executable, script=GENERATE, preset="preview")

    assert first["id"] != second["id"]
    run_dir = runs / first["id"]
    assert webui.read_manifest(run_dir) == first
    assert first["schema"] == webui.RUN_SCHEMA
    assert (first["kind"], first["status"], first["preset"]) == ("generate", "queued", "preview")
    assert first["settings"]["steps"] == 8
    copied = Path(first["command"][first["command"].index("--image") + 1])
    assert copied.parent == run_dir / "input" and copied.read_bytes() == image.read_bytes()
    assert first["command"][first["command"].index("--output") + 1] == str(run_dir / "output.glb")
    assert first["command"][first["command"].index("--save-checkpoints") + 1] == str(run_dir / "checkpoints")


def test_runs_list_newest_first_and_skips_folders_without_a_manifest(tmp_path):
    runs = tmp_path / "runs"
    image = _image(tmp_path)
    ids = []
    for _ in range(3):
        ids.append(webui.create_generate_run(runs, webui.PRESETS["preview"], [image],
                                             python="python", script=GENERATE)["id"])
    (runs / "not-a-run").mkdir()
    (runs / "half-written").mkdir()
    (runs / "half-written" / "run.json").write_text("{")

    assert [run["id"] for run in webui.list_runs(runs)] == ids[::-1]
    assert webui.list_runs(tmp_path / "absent") == []


def test_refinish_sources_are_runs_with_saved_mesh_and_texture(tmp_path):
    runs = tmp_path / "runs"
    image = _image(tmp_path)
    complete = webui.create_generate_run(runs, webui.PRESETS["preview"], [image],
                                         python="python", script=GENERATE)
    webui.create_generate_run(runs, webui.PRESETS["preview"], [image],
                              python="python", script=GENERATE)
    _save_sphere(runs / complete["id"] / "checkpoints")

    assert [run["id"] for run in webui.refinish_sources(runs)] == [complete["id"]]


def test_a_refinish_run_records_its_source_and_keeps_its_own_outputs(tmp_path):
    runs = tmp_path / "runs"
    source = tmp_path / "from-the-cli"
    _save_sphere(source)
    run = webui.create_refinish_run(runs, webui.FinishSettings(), source,
                                    python=sys.executable, script=GENERATE)
    rebuilt = webui.create_rebuild_run(runs, webui.RebuildSettings(), source,
                                       python=sys.executable)

    assert (run["kind"], rebuilt["kind"]) == ("refinish", "rebuild")
    assert run["source"] == rebuilt["source"] == str(source)
    assert str(runs / run["id"] / "output.glb") in run["command"]
    assert str(runs / rebuilt["id"] / "output.glb") in rebuilt["command"]
    assert not (runs / rebuilt["id"] / "output.glb").exists()


# --- Status: a run may not look finished unless its own GLB is intact --------


def _finished(tmp_path, exit_code, glb):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    if glb is not None:
        (run_dir / "output.glb").write_bytes(glb)
    manifest = {"id": "run", "kind": "generate", "status": "finished",
                "exit_code": exit_code, "output": "output.glb"}
    return webui.run_status(manifest, run_dir, live=())


def test_exit_zero_with_an_intact_glb_succeeds(tmp_path):
    assert _finished(tmp_path, 0, _glb())[0] == "succeeded"


@pytest.mark.parametrize("glb", [
    None,                              # generate.py exits 0 after "Empty mesh!"
    b"",                               # created but never written
    b"not a glb at all",               # wrong content
    _glb(declared=4096),               # truncated: header promises more bytes
    _glb()[:10],                       # shorter than a GLB header
])
def test_exit_zero_without_an_intact_glb_fails(tmp_path, glb):
    status, detail = _finished(tmp_path, 0, glb)
    assert status == "failed"
    assert "GLB" in detail


def test_a_leftover_glb_does_not_rescue_a_failed_process(tmp_path):
    status, detail = _finished(tmp_path, 3, _glb())
    assert status == "failed" and "3" in detail


def test_a_signal_death_is_named(tmp_path):
    status, detail = _finished(tmp_path, -6, None)
    assert status == "failed" and "SIGABRT" in detail


@pytest.mark.parametrize("recorded", ["queued", "running"])
def test_unfinished_runs_no_live_job_owns_are_interrupted(tmp_path, recorded):
    manifest = {"id": "run", "kind": "generate", "status": recorded, "output": "output.glb"}
    (tmp_path / "output.glb").write_bytes(_glb())

    assert webui.run_status(manifest, tmp_path, live=())[0] == "interrupted"
    assert webui.run_status(manifest, tmp_path, live={"run"})[0] == recorded


def test_cancelled_stays_cancelled(tmp_path):
    manifest = {"id": "run", "kind": "generate", "status": "cancelled", "output": "output.glb"}
    assert webui.run_status(manifest, tmp_path, live=())[0] == "cancelled"


def test_stage_progress_follows_checkpoint_files(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    generate = {"kind": "generate"}
    assert [done for _, done in webui.stage_progress(generate, tmp_path)] == [False] * 9

    (checkpoints / "conditioning.npz").write_bytes(b"x")
    (checkpoints / "sparse_coords.json").write_text("{}")
    (checkpoints / "unrelated_trace.npz").write_bytes(b"x")
    progress = webui.stage_progress(generate, tmp_path)
    assert [done for _, done in progress] == [True, True] + [False] * 7
    assert all(isinstance(label, str) and label for label, _ in progress)

    assert len(webui.stage_progress({"kind": "refinish"}, tmp_path)) == 3
    assert webui.stage_progress({"kind": "rebuild"}, tmp_path) == []


# --- Job queue ---------------------------------------------------------------


def test_a_job_runs_to_a_succeeded_run_with_its_log(tmp_path):
    runs = tmp_path / "runs"
    queue = webui.JobQueue(runs, cwd=REPO)
    try:
        run = _fake_run(runs, tmp_path, seed=11)
        queue.submit(run["id"])
        assert _wait(runs, queue, run["id"], {"succeeded", "failed"})[0] == "succeeded"
    finally:
        queue.close()

    manifest = webui.read_manifest(runs / run["id"])
    assert (manifest["status"], manifest["exit_code"]) == ("finished", 0)
    assert manifest["started_at"] <= manifest["finished_at"]
    assert "fake generator, seed 11" in webui.read_log(runs / run["id"])
    assert all(done for _, done in webui.stage_progress(manifest, runs / run["id"]))
    assert queue.live() == frozenset()


def test_jobs_never_overlap(tmp_path):
    runs = tmp_path / "runs"
    trace = tmp_path / "trace.txt"
    queue = webui.JobQueue(runs, cwd=REPO, env={"FAKE_GENERATE_DELAY": "0.02",
                                                "FAKE_GENERATE_TRACE": str(trace)})
    try:
        ids = [_fake_run(runs, tmp_path, seed=seed)["id"] for seed in (1, 2, 3)]
        for run_id in ids:
            queue.submit(run_id)
        assert _status(runs, queue, ids[2])[0] == "queued"
        for run_id in ids:
            assert _wait(runs, queue, run_id, {"succeeded", "failed"})[0] == "succeeded"
    finally:
        queue.close()

    events = [line.split() for line in trace.read_text().splitlines()]
    assert [event for event, _ in events] == ["start", "end"] * 3
    assert [events[i][1] for i in (0, 2, 4)] == [events[i][1] for i in (1, 3, 5)]


def test_a_failing_process_is_a_failed_run_with_its_exit_code(tmp_path):
    runs = tmp_path / "runs"
    queue = webui.JobQueue(runs, cwd=REPO, env={"FAKE_GENERATE_EXIT": "3"})
    try:
        run = _fake_run(runs, tmp_path)
        queue.submit(run["id"])
        status, detail = _wait(runs, queue, run["id"], {"succeeded", "failed"})
    finally:
        queue.close()

    assert status == "failed" and "3" in detail
    assert "fake failure" in webui.read_log(runs / run["id"])


def test_exit_zero_without_output_is_a_failed_run(tmp_path):
    runs = tmp_path / "runs"
    queue = webui.JobQueue(runs, cwd=REPO, env={"FAKE_GENERATE_SKIP_GLB": "1"})
    try:
        run = _fake_run(runs, tmp_path)
        queue.submit(run["id"])
        status, _ = _wait(runs, queue, run["id"], {"succeeded", "failed"})
    finally:
        queue.close()

    assert status == "failed"
    assert webui.read_manifest(runs / run["id"])["exit_code"] == 0


def test_a_command_that_cannot_start_fails_its_run_and_the_queue_carries_on(tmp_path):
    runs = tmp_path / "runs"
    queue = webui.JobQueue(runs, cwd=REPO)
    try:
        broken = webui.create_generate_run(
            runs, webui.PRESETS["preview"], [_image(tmp_path)],
            python=tmp_path / "no-such-python", script=FAKE)
        after = _fake_run(runs, tmp_path)
        queue.submit(broken["id"])
        queue.submit(after["id"])
        status, detail = _wait(runs, queue, broken["id"], {"succeeded", "failed"})
        assert _wait(runs, queue, after["id"], {"succeeded", "failed"})[0] == "succeeded"
    finally:
        queue.close()

    assert status == "failed" and "no-such-python" in detail


def test_cancelling_a_running_job_stops_its_process(tmp_path):
    runs = tmp_path / "runs"
    queue = webui.JobQueue(runs, cwd=REPO, env={"FAKE_GENERATE_DELAY": "30"})
    try:
        run = _fake_run(runs, tmp_path)
        queue.submit(run["id"])
        _wait(runs, queue, run["id"], {"running"})
        pid = webui.read_manifest(runs / run["id"])["pid"]
        os.kill(pid, 0)

        assert queue.cancel(run["id"]) is True
        assert _wait(runs, queue, run["id"], {"cancelled", "succeeded", "failed"})[0] == "cancelled"
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert queue.cancel(run["id"]) is False
    finally:
        queue.close()


def test_cancelling_a_queued_job_means_it_never_starts(tmp_path):
    runs = tmp_path / "runs"
    trace = tmp_path / "trace.txt"
    queue = webui.JobQueue(runs, cwd=REPO, env={"FAKE_GENERATE_DELAY": "30",
                                                "FAKE_GENERATE_TRACE": str(trace)})
    try:
        first = _fake_run(runs, tmp_path, seed=1)
        second = _fake_run(runs, tmp_path, seed=2)
        queue.submit(first["id"])
        queue.submit(second["id"])
        _wait(runs, queue, first["id"], {"running"})
        deadline = time.monotonic() + 30
        while not trace.exists() and time.monotonic() < deadline:
            time.sleep(0.02)

        assert queue.cancel(second["id"]) is True
        assert _status(runs, queue, second["id"])[0] == "cancelled"
        assert queue.cancel(first["id"]) is True
        _wait(runs, queue, first["id"], {"cancelled"})
    finally:
        queue.close()

    assert not (runs / second["id"] / "log.txt").exists()
    assert trace.read_text().count("start") == 1


def test_closing_the_queue_stops_the_running_process(tmp_path):
    runs = tmp_path / "runs"
    queue = webui.JobQueue(runs, cwd=REPO, env={"FAKE_GENERATE_DELAY": "30"})
    run = _fake_run(runs, tmp_path)
    queue.submit(run["id"])
    _wait(runs, queue, run["id"], {"running"})
    pid = webui.read_manifest(runs / run["id"])["pid"]

    queue.close()

    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert webui.run_status(webui.read_manifest(runs / run["id"]), runs / run["id"],
                            live=())[0] in {"cancelled", "interrupted"}


def test_one_runs_folder_has_one_queue(tmp_path):
    runs = tmp_path / "runs"
    queue = webui.JobQueue(runs, cwd=REPO)
    try:
        with pytest.raises(webui.RunsFolderBusy):
            webui.JobQueue(runs, cwd=REPO)
    finally:
        queue.close()
    webui.JobQueue(runs, cwd=REPO).close()


@pytest.mark.skipif(sys.platform != "darwin", reason="texture baking needs Apple Metal")
def test_refinish_drives_the_real_generator_from_saved_checkpoints(tmp_path):
    import trimesh

    runs = tmp_path / "runs"
    source = tmp_path / "source"
    _save_sphere(source)
    settings = webui.FinishSettings(target_faces=500, texture_size=64, fill_holes=False,
                                    repair_exterior=True, simplify_first=True, keep_largest=False)
    queue = webui.JobQueue(runs, cwd=REPO)
    try:
        run = webui.create_refinish_run(runs, settings, source,
                                        python=sys.executable, script=GENERATE)
        queue.submit(run["id"])
        status, detail = _wait(runs, queue, run["id"], {"succeeded", "failed"}, timeout=300)
    finally:
        queue.close()

    assert status == "succeeded", detail + "\n" + webui.read_log(runs / run["id"])
    mesh = trimesh.load(runs / run["id"] / "output.glb", force="mesh", process=False)
    assert 0 < len(mesh.faces) <= 1280
    manifest = webui.read_manifest(runs / run["id"])
    assert all(done for _, done in webui.stage_progress(manifest, runs / run["id"]))


# --- Preflight ----------------------------------------------------------------


def test_missing_weights_are_reported_per_repository_with_a_download_command(tmp_path):
    from trellmlx.production_model_loader import build_trellis_production_default_checkpoint_paths

    paths = build_trellis_production_default_checkpoint_paths(hf_cache_root=tmp_path)
    report = webui.weights_report(paths)

    assert {item.repo for item in report} == {
        "microsoft/TRELLIS.2-4B", "microsoft/TRELLIS-image-large",
        "facebook/dinov3-vitl16-pretrain-lvd1689m"}
    assert sorted(path for item in report for path in item.missing) == sorted(paths.values())
    for item in report:
        assert item.command == f"hf download {item.repo}"
        # Each file is filed under the repository whose cache folder holds it.
        folder = "models--" + item.repo.replace("/", "--")
        assert all(folder in path for path in item.missing)
    assert [item.gated for item in report if "dinov3" in item.repo] == [True]


def test_no_weights_are_reported_missing_once_every_file_resolves(tmp_path):
    from trellmlx.production_model_loader import build_trellis_production_default_checkpoint_paths

    for role, path in build_trellis_production_default_checkpoint_paths(hf_cache_root=tmp_path).items():
        target = Path(path)
        if role == "dinov3_image_encoder":
            target = target / "abc" / "model.safetensors"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"weights")

    paths = build_trellis_production_default_checkpoint_paths(hf_cache_root=tmp_path)
    assert webui.weights_report(paths) == []


def test_memory_is_reported_in_gib():
    assert 1 < webui.memory_gib() < 4096


# --- Interface ----------------------------------------------------------------


def test_the_interface_builds_without_launching(tmp_path):
    pytest.importorskip("gradio")
    import app

    queue = webui.JobQueue(tmp_path / "runs", cwd=REPO)
    try:
        blocks = app.build_ui(queue, python=sys.executable, script=FAKE)
        assert blocks.title == "trellis2mlx"
    finally:
        queue.close()


def test_run_manifests_are_json_a_person_can_read(tmp_path):
    run = _fake_run(tmp_path / "runs", tmp_path)
    text = (tmp_path / "runs" / run["id"] / "run.json").read_text()
    assert json.loads(text) == run
    assert "\n" in text
