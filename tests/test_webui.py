"""Contracts for the web interface's run folders, commands and job queue.

The interface drives the same command lines a person would type. These tests
hold three things: the commands it builds are accepted by the real parsers, a
run is reported as succeeded only when its own GLB is intact, and at most one
generation process is alive at a time.
"""
import argparse
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from trellmlx import webui

REPO = Path(__file__).resolve().parents[1]
GENERATE = REPO / "generate.py"
FAKE = REPO / "tests" / "fixtures" / "fake_generate.py"
FAKE_HF = REPO / "tests" / "fixtures" / "fake_hf.py"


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


def _glb():
    """A small model, exported by the library the generator exports with."""
    import trimesh

    return trimesh.creation.box().export(file_type="glb")


def _framed(body=b" " * 64, declared=None):
    """A GLB header around arbitrary bytes."""
    length = 12 + len(body) if declared is None else declared
    return struct.pack("<4sII", b"glTF", 2, length) + body


def _scene(document):
    """A GLB whose scene description is ``document``."""
    return _framed(struct.pack("<I4s", len(document), b"JSON") + document)


def _versioned(glb, version):
    """``glb`` with another container version in its header."""
    return glb[:4] + struct.pack("<I", version) + glb[8:]


def _rescened(change, keep_data=True):
    """The small model with its scene description edited by ``change``."""
    glb = _glb()
    length = struct.unpack("<I", glb[12:16])[0]
    scene = json.loads(glb[20:20 + length])
    change(scene)
    document = json.dumps(scene).encode()
    document += b" " * (-len(document) % 4)
    return _framed(struct.pack("<I4s", len(document), b"JSON") + document
                   + (glb[20 + length:] if keep_data else b""))


def _positions(scene):
    return scene["accessors"][scene["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]


def _triangles(scene):
    return scene["accessors"][scene["meshes"][0]["primitives"][0]["indices"]]


def _callback(blocks, name):
    """A function the page registered, by name."""
    return next(fn.fn for fn in blocks.fns.values() if fn.name == name)


def _seen(queue, run_id):
    """The run as the queue reports it, unsaved state included."""
    return {run["id"]: run for run in queue.runs()}[run_id]


def _unmeshed(scene):
    """Leave the mesh in the file and take it out of the scene that is drawn."""
    for node in scene["nodes"]:
        node.pop("mesh", None)


def _until(probe, timeout=30):
    """The first truthy value ``probe`` returns."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        found = probe()
        if found:
            return found
        time.sleep(0.02)
    raise AssertionError("timed out waiting")


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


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


def _no_weights(tmp_path):
    """Environment for tests that launch the real generator to see it refuse.

    A generator that wrongly carried on into a fresh run finds no models here,
    so a regression fails the test instead of starting inference on this Mac.
    """
    cache = tmp_path / "no-weights"
    return {"HF_HOME": str(cache), "HF_HUB_CACHE": str(cache / "hub"), "HF_HUB_OFFLINE": "1"}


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
    assert args.finish == "rebuild"
    assert not (args.simplify_first or args.no_hole_fill or args.repair_exterior_surface)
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
    assert args.finish == "rebuild"
    assert not (args.simplify_first or args.no_hole_fill or args.repair_exterior_surface)


def test_every_generation_control_reaches_the_real_parser(tmp_path, monkeypatch):
    import generate

    settings = webui.GenerateSettings(
        finish="direct", seed=7, cascade=True, resolution=1024, steps=20, target_faces=250_000,
        texture_size=2048, fill_holes=True, repair_exterior=False, simplify_first=False,
        keep_largest=True, remove_background=False, quantize=4)
    command = webui.generate_command(
        settings, [tmp_path / "front.png", tmp_path / "back.png"], output=tmp_path / "o.glb",
        checkpoints=tmp_path / "ck", python=sys.executable, script=GENERATE)
    args = _parse_with(generate.main, command[1:], monkeypatch)

    assert args.image == [str(tmp_path / "front.png"), str(tmp_path / "back.png")]
    assert (args.seed, args.no_cascade, args.resolution, args.steps) == (7, False, 1024, 20)
    assert (args.target_faces, args.texture_size) == (250_000, 2048)
    # The token budget stays at the generator's own default: a small one sends
    # its 768 cascade below any usable resolution, and its 1024 cascade ignores it.
    assert "--max-tokens" not in command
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

    # --resume alone: the generator itself refuses a folder it cannot finish from.
    assert command[:6] == [sys.executable, str(GENERATE), "--resume", str(source),
                           "--output", str(tmp_path / "o.glb")]
    assert args.resume == str(source)
    assert args.image is None
    assert args.finish == "direct"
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
    # The generator refuses such a folder too. The interface says so first,
    # before a run is made or anything is launched.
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
    {"resolution": 0}, {"seed": -1}, {"steps": 2.5},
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


@pytest.mark.parametrize("damage", [
    lambda run: {"schema": run["schema"]},
    lambda run: {**run, "id": "some-other-folder"},
    lambda run: {**run, "kind": "mystery"},
    lambda run: {**run, "status": "exploded"},
    lambda run: {**run, "command": "python generate.py"},
    lambda run: {**run, "command": []},
    lambda run: {**run, "command": ["python", 3]},
    lambda run: {**run, "created_ns": "yesterday"},
    lambda run: {**run, "started_at": "half past nine"},
    lambda run: {**run, "started_at": "2026-12-31T17:27:07"},  # no UTC offset: cannot be subtracted
    lambda run: {**run, "exit_code": "zero"},
    lambda run: {**run, "pid": -1},
], ids=["schema-only", "id", "kind", "status", "command-text", "command-empty", "command-part",
        "created", "started", "started-no-offset", "exit-code", "pid"])
def test_a_damaged_run_folder_is_left_out_and_the_others_still_list(tmp_path, damage):
    runs = tmp_path / "runs"
    good = _fake_run(runs, tmp_path, seed=1)
    bad = _fake_run(runs, tmp_path, seed=2)
    (runs / bad["id"] / "run.json").write_text(json.dumps(damage(bad)))

    assert webui.read_manifest(runs / bad["id"]) is None
    assert [run["id"] for run in webui.list_runs(runs)] == [good["id"]]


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


def test_the_finishing_settings_of_a_saved_run_are_read_from_its_record(tmp_path):
    runs = tmp_path / "runs"
    detailed = webui.create_generate_run(
        runs, webui.replace(webui.PRESETS["detailed"], finish="direct", keep_largest=True), [_image(tmp_path)],
        python="python", script=GENERATE)
    checkpoints = runs / detailed["id"] / "checkpoints"

    assert webui.finish_recipe(checkpoints) == webui.FinishSettings(
        target_faces=500_000, texture_size=4096, fill_holes=False, repair_exterior=True,
        simplify_first=True, keep_largest=True)
    # A folder made in a terminal has no record, and a record may hold nothing usable.
    assert webui.finish_recipe(tmp_path / "from-the-cli") is None
    for unusable in ({"target_faces": "many"}, {"texture_size": 0}, {"keep_largest": "yes"}):
        (runs / detailed["id"] / "run.json").write_text(json.dumps(
            {**detailed, "settings": {**detailed["settings"], **unusable}}))
        assert webui.finish_recipe(checkpoints) is None


def test_a_single_pass_is_recorded_at_the_512_it_runs_at(tmp_path):
    preview = webui.PRESETS["preview"]
    assert (preview.cascade, preview.resolution) == (False, 512)
    with pytest.raises(ValueError, match="512"):
        webui.generate_command(webui.replace(preview, resolution=768), [tmp_path / "a.png"],
                               output=tmp_path / "o.glb", checkpoints=tmp_path / "ck",
                               python="python", script=GENERATE)


# --- Status: a run may not look finished unless its own GLB is intact --------


def _finished(tmp_path, exit_code, glb):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    if glb is not None:
        (run_dir / "output.glb").write_bytes(glb)
    manifest = {"id": "run", "kind": "generate", "status": "finished",
                "exit_code": exit_code, "output": "output.glb"}
    return webui.run_status(manifest, run_dir, live=())


@pytest.mark.parametrize("glb", [_glb(), _rescened(lambda scene: None)],
                         ids=["exported", "rewritten-unchanged"])
def test_exit_zero_with_an_intact_glb_succeeds(tmp_path, glb):
    assert _finished(tmp_path, 0, glb)[0] == "succeeded"


@pytest.mark.parametrize("glb", [
    None,                              # generate.py exits 0 after "Empty mesh!"
    b"",                               # created but never written
    b"not a glb at all",               # wrong content
    _framed(declared=4096),            # truncated: header promises more bytes
    _glb()[:-20],                      # a real model cut short
    _framed()[:10],                    # shorter than a GLB header
    _framed(),                         # the right length, and nothing a viewer can read
    _framed(b""),                      # a header and nothing else
    _scene(b"{not json"),              # the scene description does not parse
    _scene(b'{"asset": {"version": "2.0"}}'),  # a scene with no mesh in it
    _scene(b'{"meshes": true}'),       # the rest are scenes a model loader rejects
    _scene(b'{"meshes": [{}]}'),
    _scene(b'{"meshes": [{"primitives": []}]}'),
    _scene(b'{"meshes": [{"primitives": [{"attributes": {}}]}]}'),
    _scene(b'{"meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}]}'),
    _scene(b'{"meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],'
           b' "accessors": [{"count": 0}]}'),  # a mesh with no vertices
    _versioned(_glb(), 3),             # a container version no viewer here reads
    # A real model with one thing wrong that the loader the generator exports with refuses.
    _rescened(lambda scene: _positions(scene).pop("type")),
    _rescened(lambda scene: _positions(scene).update(bufferView=99)),
    _rescened(lambda scene: _triangles(scene).update(count=0)),  # vertices, and no triangle
    _rescened(lambda scene: None, keep_data=False),              # the vertex data is gone
    # Triangles are there, and nothing a viewer could draw them from.
    _rescened(lambda scene: _positions(scene).update(count=4)),  # faces point past the vertices
    _rescened(lambda scene: _positions(scene).update(count=1)),
    _rescened(_unmeshed),                                        # a mesh no node of the scene uses
])
def test_exit_zero_without_an_intact_glb_fails(tmp_path, glb):
    status, detail = _finished(tmp_path, 0, glb)
    assert status == "failed"
    assert "GLB" in detail


def test_a_models_faces_are_counted_from_its_glb(tmp_path):
    model = tmp_path / "model.glb"
    model.write_bytes(_glb())
    assert webui.glb_faces(model) == 12  # a box

    model.write_bytes(_glb()[:-20])
    assert webui.glb_faces(model) is None
    assert webui.glb_faces(tmp_path / "absent.glb") is None


def test_a_run_is_judged_by_the_glb_in_its_own_folder(tmp_path):
    elsewhere = tmp_path / "another-run.glb"
    elsewhere.write_bytes(_glb())
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest = {"id": "run", "kind": "generate", "status": "finished", "exit_code": 0,
                "output": str(elsewhere)}

    assert webui.run_status(manifest, run_dir, live=())[0] == "failed"


def test_a_run_that_never_started_says_why(tmp_path):
    manifest = {"id": "run", "kind": "refinish", "status": "finished",
                "error": "the saved run is gone"}
    status, detail = webui.run_status(manifest, tmp_path, live=())

    assert status == "failed"
    assert "did not start" in detail and "the saved run is gone" in detail


def test_a_run_whose_ending_was_not_recorded_says_whether_it_left_a_model(tmp_path):
    # A generator outlives an app that is killed, and may finish by itself.
    manifest = {"id": "run", "kind": "generate", "status": "running"}
    status, detail = webui.run_status(manifest, tmp_path, live=())
    assert status == "interrupted" and "model" not in detail

    (tmp_path / "output.glb").write_bytes(_glb())
    status, detail = webui.run_status(manifest, tmp_path, live=())
    assert status == "interrupted" and "complete model" in detail


def test_a_run_recorded_as_queued_that_left_a_log_is_not_called_never_started(tmp_path):
    # When no save succeeded, the folder still says "queued" after the run ran.
    manifest = {"id": "run", "kind": "generate", "status": "queued"}
    assert "before this run started" in webui.run_status(manifest, tmp_path, live=())[1]

    (tmp_path / "log.txt").write_text("fake generator\n")
    status, detail = webui.run_status(manifest, tmp_path, live=())
    assert status == "interrupted" and "not recorded" in detail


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
        queue.submit(run)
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
        made = [_fake_run(runs, tmp_path, seed=seed) for seed in (1, 2, 3)]
        ids = [run["id"] for run in made]
        for run in made:
            queue.submit(run)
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
        queue.submit(run)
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
        queue.submit(run)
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
        queue.submit(broken)
        queue.submit(after)
        status, detail = _wait(runs, queue, broken["id"], {"succeeded", "failed"})
        assert _wait(runs, queue, after["id"], {"succeeded", "failed"})[0] == "succeeded"
    finally:
        queue.close()

    assert status == "failed" and "did not start" in detail and "no-such-python" in detail
    assert webui.read_manifest(runs / broken["id"]).get("exit_code") is None


@pytest.mark.parametrize("kind", ["refinish", "rebuild"])
def test_finishing_whose_saved_run_went_missing_while_queued_never_starts(tmp_path, kind):
    # The folder is checked again at the moment the run would start, so a run
    # whose source has gone says why without a process being launched for it.
    runs = tmp_path / "runs"
    trace = tmp_path / "trace.txt"
    source = tmp_path / "source"
    _save_sphere(source)
    queue = webui.JobQueue(runs, cwd=REPO, env={"FAKE_GENERATE_DELAY": "0.05",
                                                "FAKE_GENERATE_TRACE": str(trace)})
    try:
        ahead = _fake_run(runs, tmp_path)
        if kind == "refinish":
            run = webui.create_refinish_run(runs, webui.FinishSettings(), source,
                                            python=sys.executable, script=FAKE)
        else:
            run = webui.create_rebuild_run(runs, webui.RebuildSettings(), source,
                                           python=sys.executable)
        queue.submit(ahead)
        queue.submit(run)
        source.rename(tmp_path / "moved")
        status, detail = _wait(runs, queue, run["id"], {"succeeded", "failed"})
    finally:
        queue.close()

    assert status == "failed" and "did not start" in detail and "mesh_raw.npz" in detail
    assert not (runs / run["id"] / "log.txt").exists()
    assert trace.read_text().count("start") == 1


def test_the_queue_takes_a_queued_run_of_its_own_folder_once(tmp_path):
    runs = tmp_path / "runs"
    queue = webui.JobQueue(runs, cwd=REPO, env={"FAKE_GENERATE_DELAY": "30"})
    try:
        run = _fake_run(runs, tmp_path)
        elsewhere = _fake_run(tmp_path / "other-runs", tmp_path, seed=2)
        unfit = [{key: value for key, value in run.items() if key != "command"},
                 {**run, "status": "finished"}, {**run, "id": ".."}, elsewhere, run["id"]]
        for offered in unfit:
            with pytest.raises(ValueError, match="not a queued run"):
                queue.submit(offered)
        queue.submit(run)
        with pytest.raises(ValueError, match="already queued"):
            queue.submit(run)
    finally:
        queue.close()


MEDDLES = {
    "not-json": lambda record, run, marker: record.write_text("{"),
    "another-command": lambda record, run, marker: record.write_text(json.dumps(
        {**run, "command": [sys.executable, "-c", f"open({str(marker)!r}, 'w')"]})),
    "removed": lambda record, run, marker: record.unlink(),
    "unreadable": lambda record, run, marker: record.chmod(0),
}


@pytest.mark.parametrize("meddle", MEDDLES.values(), ids=MEDDLES)
def test_the_queue_launches_what_it_queued_whatever_happens_to_the_record(tmp_path, meddle):
    # run.json is the queue's record of a run. It is not the run's instructions.
    runs = tmp_path / "runs"
    marker = tmp_path / "another-command-ran"
    queue = webui.JobQueue(runs, cwd=REPO, env={"FAKE_GENERATE_DELAY": "0.05"})
    try:
        ahead = _fake_run(runs, tmp_path, seed=1)
        waiting = _fake_run(runs, tmp_path, seed=2)
        after = _fake_run(runs, tmp_path, seed=3)
        for run in (ahead, waiting, after):
            queue.submit(run)
        meddle(runs / waiting["id"] / "run.json", waiting, marker)
        shown = {run["id"]: run["status"] for run in queue.runs()}

        assert _wait(runs, queue, after["id"], {"succeeded", "failed"}, timeout=10)[0] == "succeeded"
        assert queue.live() == frozenset()
    finally:
        queue.close()

    assert shown.get(waiting["id"]) == "queued"
    assert "fake generator, seed 2" in webui.read_log(runs / waiting["id"])
    assert not marker.exists()
    saved = webui.read_manifest(runs / waiting["id"])
    assert saved["command"] == waiting["command"]
    assert (saved["status"], saved["exit_code"]) == ("finished", 0)


def test_a_waiting_rebuild_whose_record_is_rewritten_does_not_stop_the_queue(tmp_path):
    runs = tmp_path / "runs"
    source = tmp_path / "source"
    _save_sphere(source)
    stand_in = tmp_path / "python"  # in place of the interpreter that would run the real rebuild
    stand_in.write_text("#!/bin/sh\necho rebuild stand-in\n")
    stand_in.chmod(0o755)
    queue = webui.JobQueue(runs, cwd=REPO, env={"FAKE_GENERATE_DELAY": "0.05"})
    try:
        ahead = _fake_run(runs, tmp_path, seed=1)
        rebuild = webui.create_rebuild_run(runs, webui.RebuildSettings(), source, python=stand_in)
        after = _fake_run(runs, tmp_path, seed=3)
        for run in (ahead, rebuild, after):
            queue.submit(run)
        (runs / rebuild["id"] / "run.json").write_text(json.dumps(
            {**rebuild, "settings": {**rebuild["settings"], "project_back": 10**400}}))

        assert _wait(runs, queue, after["id"], {"succeeded", "failed"}, timeout=10)[0] == "succeeded"
    finally:
        queue.close()

    assert "rebuild stand-in" in webui.read_log(runs / rebuild["id"])
    assert webui.read_manifest(runs / rebuild["id"])["settings"] == rebuild["settings"]


def test_a_running_run_whose_record_is_damaged_is_still_shown_and_can_be_stopped(tmp_path):
    import app

    runs = tmp_path / "runs"
    queue = webui.JobQueue(runs, cwd=REPO, env={"FAKE_GENERATE_DELAY": "30"})
    try:
        refresh = _callback(app.build_ui(queue, python=sys.executable, script=FAKE,
                                         check_weights=False), "refresh")
        run = _fake_run(runs, tmp_path)
        queue.submit(run)
        _until(lambda: _seen(queue, run["id"])["status"] == "running")
        (runs / run["id"] / "run.json").write_text("{")
        drawn = refresh(run["id"], {})
        stopped = queue.cancel(run["id"])
        _until(lambda: queue.live() == frozenset())
        saved = webui.read_manifest(runs / run["id"])
    finally:
        queue.close()

    # refresh returns: run list, status, stages, log, command, model, download, stop button, ...
    assert [run_id for _, run_id in drawn[0]["choices"]] == [run["id"]]
    assert "Running" in drawn[1] and drawn[7]["visible"] is True
    assert stopped is True
    assert saved is not None and saved["status"] == "cancelled"
    assert saved["command"] == run["command"]


def test_a_run_that_has_ended_is_read_from_its_folder_again(tmp_path):
    # The queue answers for a run only until its ending is saved.
    runs = tmp_path / "runs"
    queue = webui.JobQueue(runs, cwd=REPO)
    try:
        run = _fake_run(runs, tmp_path)
        queue.submit(run)
        assert _wait(runs, queue, run["id"], {"succeeded", "failed"})[0] == "succeeded"
        _until(lambda: queue.live() == frozenset())
        listed = [seen["id"] for seen in queue.runs()]
        shutil.rmtree(runs / run["id"])
        after_removal = queue.runs()
    finally:
        queue.close()

    assert listed == [run["id"]] and after_removal == []


@pytest.mark.parametrize("unsaved", [{"running"}, {"finished"}, {"running", "finished"}],
                         ids=["at-start", "at-end", "both"])
def test_a_run_whose_state_cannot_be_saved_is_still_seen_through(tmp_path, monkeypatch, unsaved):
    # A full disk is likely in a job that writes checkpoints and 4K textures.
    runs = tmp_path / "runs"
    trace = tmp_path / "trace.txt"
    queue = webui.JobQueue(runs, cwd=REPO, env={"FAKE_GENERATE_DELAY": "0.02",
                                                "FAKE_GENERATE_TRACE": str(trace)})
    try:
        first = _fake_run(runs, tmp_path, seed=1)
        second = _fake_run(runs, tmp_path, seed=2)
        save = webui.write_manifest

        def full_disk(run_dir, manifest):
            if manifest["id"] == first["id"] and manifest["status"] in unsaved:
                raise OSError(28, "No space left on device")
            save(run_dir, manifest)

        monkeypatch.setattr(webui, "write_manifest", full_disk)
        queue.submit(first)
        queue.submit(second)

        assert _wait(runs, queue, second["id"], {"succeeded", "failed"}, timeout=10)[0] == "succeeded"
        assert queue.live() == frozenset()
        seen = _seen(queue, first["id"])
        status, _ = webui.run_status(seen, runs / first["id"], queue.live())
    finally:
        queue.close()

    # Both generators ran to their end, one after the other.
    assert [line.split()[0] for line in trace.read_text().splitlines()] == ["start", "end"] * 2
    assert status == "succeeded"
    assert ("No space left" in webui.unsaved_warning(seen)) == ("finished" in unsaved)


def test_the_page_says_when_a_runs_state_could_not_be_saved_until_it_is(tmp_path, monkeypatch):
    import app

    runs = tmp_path / "runs"
    queue = webui.JobQueue(runs, cwd=REPO, env={"FAKE_GENERATE_DELAY": "0.2"})
    try:
        refresh = _callback(app.build_ui(queue, python=sys.executable, script=FAKE,
                                         check_weights=False), "refresh")
        first = _fake_run(runs, tmp_path, seed=1)
        save, disk_is_full = webui.write_manifest, [True]

        def full_disk(run_dir, manifest):
            if disk_is_full[0] and manifest["id"] == first["id"]:
                raise OSError(28, "No space left on device")
            save(run_dir, manifest)

        monkeypatch.setattr(webui, "write_manifest", full_disk)
        queue.submit(first)
        _until(lambda: _seen(queue, first["id"])["status"] == "running")
        during = refresh(first["id"], {})[1]
        _until(lambda: _seen(queue, first["id"])["status"] == "finished")
        after = refresh(first["id"], {})[1]

        disk_is_full[0] = False  # the next redraw saves what it could not before
        recovered = refresh(first["id"], {})[1]
    finally:
        queue.close()

    assert "Running" in during and "No space left" in during
    assert "Done" in after and "No space left" in after
    assert "Done" in recovered and "No space left" not in recovered
    assert webui.read_manifest(runs / first["id"])["status"] == "finished"


SECOND_DECISION = """
import shutil, sys
import trellmlx.checkpoint as checkpoint

source, real, asked = sys.argv[1], checkpoint.has_checkpoint, []

def has_checkpoint(folder, stage):
    if len(asked) == 2:
        raise SystemExit("the generator decided twice whether it can resume")
    asked.append(stage)
    found = real(folder, stage)
    if len(asked) == 2:
        shutil.rmtree(source)  # gone once the generator has decided it can resume
    return found

checkpoint.has_checkpoint = has_checkpoint
import generate
sys.argv = ["generate.py", "--resume", source, "--output", sys.argv[2]]
generate.main()
"""


@pytest.mark.skipif(sys.platform != "darwin", reason="the generator imports MLX")
def test_the_generator_decides_once_whether_it_can_resume(tmp_path):
    # One decision governs both the refusal and the resume, so checkpoints
    # that vanish after it cannot send the generator on into a fresh run.
    source = tmp_path / "source"
    _save_sphere(source)
    done = subprocess.run(
        [sys.executable, "-c", SECOND_DECISION, str(source), str(tmp_path / "out.glb")],
        cwd=REPO, env={**os.environ, **_no_weights(tmp_path), "PYTHONPATH": str(REPO)},
        capture_output=True, text=True, timeout=300)

    said = done.stdout + done.stderr
    assert done.returncode != 0
    assert "decided twice" not in said and "full pipeline" not in said
    assert "resume source is missing required files" in said
    assert not (tmp_path / "out.glb").exists()


def test_a_run_whose_record_cannot_be_read_still_has_its_ending_saved(tmp_path):
    # The queue writes the record from its own copy. It never reads it back first.
    runs = tmp_path / "runs"
    queue = webui.JobQueue(runs, cwd=REPO, env={"FAKE_GENERATE_DELAY": "0.2"})
    try:
        run = _fake_run(runs, tmp_path)
        record = runs / run["id"] / "run.json"
        queue.submit(run)
        _until(lambda: webui.read_manifest(runs / run["id"])["status"] == "running")
        record.chmod(0)
        try:
            _until(lambda: queue.live() == frozenset())
        finally:
            record.chmod(0o644)
        seen = _seen(queue, run["id"])  # the redraw after the folder is readable again
        saved = webui.read_manifest(runs / run["id"])
    finally:
        queue.close()

    assert seen["status"] == "finished" and seen["exit_code"] == 0
    assert webui.unsaved_warning(seen) == ""
    assert saved["status"] == "finished" and saved["exit_code"] == 0


@pytest.mark.skipif(sys.platform != "darwin", reason="the generator imports MLX")
@pytest.mark.parametrize("present", [(), ("mesh_raw",), ("texture",)])
def test_resume_refuses_a_folder_it_cannot_finish_from(tmp_path, present):
    # --resume finishes a saved run again. It never turns into a fresh
    # generation, which with no image would be one from random conditioning.
    folder = tmp_path / "saved"
    folder.mkdir()
    for stage in present:
        np.savez(folder / f"{stage}.npz", x=np.zeros(1))
    done = subprocess.run(
        [sys.executable, str(GENERATE), "--resume", str(folder),
         "--output", str(tmp_path / "out.glb")],
        cwd=REPO, env={**os.environ, **_no_weights(tmp_path)},
        capture_output=True, text=True, timeout=300)

    said = done.stdout + done.stderr
    # Its own refusal, naming the folder and what it found there: not a usage
    # error, and not a fresh run.
    assert done.returncode == 1, said
    assert str(folder) in done.stderr and "mesh_raw and texture" in done.stderr
    assert f"found: {', '.join(present) or 'none'}" in done.stderr
    assert "usage:" not in said and "Traceback" not in said
    assert "full pipeline" not in said and "random conditioning" not in said
    assert "texture stages" not in said
    assert not (tmp_path / "out.glb").exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="the generator imports MLX")
@pytest.mark.parametrize("name", ["", "  "])
def test_resume_refuses_an_empty_folder_name(tmp_path, name):
    # What --resume "$FOLDER" passes when the variable is unset. An empty name
    # is not "no --resume": it must not become a generation either.
    done = subprocess.run(
        [sys.executable, str(GENERATE), "--resume", name, "--output", str(tmp_path / "out.glb")],
        cwd=REPO, env={**os.environ, **_no_weights(tmp_path)},
        capture_output=True, text=True, timeout=300)

    said = done.stdout + done.stderr
    assert done.returncode == 2, said
    assert "--resume" in done.stderr and "empty" in done.stderr
    assert "Traceback" not in said and "random conditioning" not in said
    assert not (tmp_path / "out.glb").exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="the generator imports MLX")
def test_the_generator_has_no_second_resume_option(tmp_path):
    # Refusing is what --resume does, not something to ask for separately.
    done = subprocess.run(
        [sys.executable, str(GENERATE), "--help"],
        cwd=REPO, capture_output=True, text=True, timeout=300)

    assert done.returncode == 0, done.stderr
    assert "--resume DIR" in done.stdout
    assert "--resume-only" not in done.stdout


@pytest.mark.skipif(sys.platform != "darwin", reason="the generator imports MLX")
def test_a_refinish_whose_saved_run_vanishes_at_launch_generates_nothing(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    source = tmp_path / "source"
    _save_sphere(source)
    launch = subprocess.Popen

    def vanish_then_launch(command, **options):
        # After the queue has checked the saved run, before the generator reads it.
        shutil.rmtree(source)
        return launch(command, **options)

    queue = webui.JobQueue(runs, cwd=REPO, env=_no_weights(tmp_path))
    try:
        run = webui.create_refinish_run(runs, webui.FinishSettings(), source,
                                        python=sys.executable, script=GENERATE)
        monkeypatch.setattr(webui.subprocess, "Popen", vanish_then_launch)
        queue.submit(run)
        status, _ = _wait(runs, queue, run["id"], {"succeeded", "failed"}, timeout=300)
    finally:
        queue.close()

    log = webui.read_log(runs / run["id"])
    assert status == "failed", log
    assert "mesh_raw and texture" in log and "usage:" not in log
    assert "full pipeline" not in log and "random conditioning" not in log
    assert not (runs / run["id"] / "output.glb").exists()


def test_a_busy_folder_message_points_at_no_process_to_stop(tmp_path):
    # A process id left in an old run.json may since belong to anything.
    runs = tmp_path / "runs"
    stale = _fake_run(runs, tmp_path)
    webui.write_manifest(runs / stale["id"], {**stale, "status": "running", "pid": os.getpid()})
    queue = webui.JobQueue(runs, cwd=REPO)
    try:
        with pytest.raises(webui.RunsFolderBusy) as caught:
            webui.JobQueue(runs, cwd=REPO)
    finally:
        queue.close()

    message = str(caught.value)
    assert str(runs) in message
    # Nor at a second runs folder, which would let two generations run at once.
    assert "--runs-dir" not in message
    assert "kill" not in message
    assert not re.search(rf"\b{os.getpid()}\b", message.replace(str(runs), ""))


OWNER = """
import json, sys, time
from trellmlx import webui
queue = webui.JobQueue(sys.argv[1], cwd=sys.argv[2])
queue.submit(json.loads(sys.argv[3]))
time.sleep(600)
"""


def test_a_generator_that_outlives_a_killed_app_keeps_the_runs_folder(tmp_path):
    # Killing the app does not stop its generator. Until that generator ends,
    # nothing else may start one in the same folder.
    runs = tmp_path / "runs"
    trace = tmp_path / "trace.txt"
    run = _fake_run(runs, tmp_path)
    env = {**os.environ, "PYTHONPATH": str(REPO), "FAKE_GENERATE_DELAY": "0.3",
           "FAKE_GENERATE_TRACE": str(trace)}
    owner = generator = None
    try:
        owner = subprocess.Popen(
            [sys.executable, "-c", OWNER, str(runs), str(REPO), json.dumps(run)], env=env)
        _until(lambda: trace.exists() and "start" in trace.read_text())
        generator = int(trace.read_text().split()[1])
        _until(lambda: webui.read_manifest(runs / run["id"])["status"] == "running")
        owner.kill()
        owner.wait()
        assert _alive(generator)

        with pytest.raises(webui.RunsFolderBusy, match="in use"):
            webui.JobQueue(runs, cwd=REPO)

        _until(lambda: "end" in trace.read_text())

        def replacement():
            try:
                return webui.JobQueue(runs, cwd=REPO)
            except webui.RunsFolderBusy:
                return None

        queue = _until(replacement)
        try:
            status, detail = _status(runs, queue, run["id"])
        finally:
            queue.close()
    finally:
        if owner is not None:
            owner.kill()
            owner.wait()
        if generator is None and trace.exists():
            generator = int(trace.read_text().split()[1])
        if generator is not None and _alive(generator):
            os.kill(generator, signal.SIGKILL)

    assert status == "interrupted" and "complete model" in detail


def test_cancelling_a_running_job_stops_its_process(tmp_path):
    runs = tmp_path / "runs"
    queue = webui.JobQueue(runs, cwd=REPO, env={"FAKE_GENERATE_DELAY": "30"})
    try:
        run = _fake_run(runs, tmp_path)
        queue.submit(run)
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
        queue.submit(first)
        queue.submit(second)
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
    try:
        run = _fake_run(runs, tmp_path)
        queue.submit(run)
        _wait(runs, queue, run["id"], {"running"})
        pid = webui.read_manifest(runs / run["id"])["pid"]
    finally:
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
        queue.submit(run)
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
    from trellmlx import production_model_loader as loader
    from trellmlx.production_model_loader import build_trellis_production_default_checkpoint_paths

    paths = build_trellis_production_default_checkpoint_paths(hf_cache_root=tmp_path)
    report = webui.weights_report(paths)

    assert {item.repo for item in report} == {
        "microsoft/TRELLIS.2-4B", "microsoft/TRELLIS-image-large",
        "facebook/dinov3-vitl16-pretrain-lvd1689m"}
    assert sorted(path for item in report for path in item.missing) == sorted(paths.values())
    for item in report:
        # Each file is filed under the repository whose cache folder holds it.
        folder = "models--" + item.repo.replace("/", "--")
        assert all(folder in path for path in item.missing)
    assert [item.gated for item in report if "dinov3" in item.repo] == [True]

    # The commands fetch the files the generator loads and no more: the two
    # TRELLIS repositories hold about 7 GB of other files.
    commands = {item.repo: item.command.replace("\\\n", " ").split() for item in report}
    assert commands["microsoft/TRELLIS.2-4B"][:3] == ["hf", "download", "microsoft/TRELLIS.2-4B"]
    assert sorted(commands["microsoft/TRELLIS.2-4B"][3:]) == sorted(
        f"ckpts/{name}" for name in loader._TRELLIS_4B_CHECKPOINT_FILES.values())
    assert commands["microsoft/TRELLIS-image-large"] == [
        "hf", "download", "microsoft/TRELLIS-image-large", "ckpts/ss_dec_conv3d_16l8_fp16.safetensors"]
    # DINOv3 is looked for as a whole repository.
    assert commands["facebook/dinov3-vitl16-pretrain-lvd1689m"] == [
        "hf", "download", "facebook/dinov3-vitl16-pretrain-lvd1689m"]

    # Every model the generator loads has a size, so the total is never short.
    assert set(webui._WEIGHT_GIGABYTES) == set(paths)
    assert sum(item.gigabytes for item in report) == pytest.approx(13.58)


def test_the_download_command_names_only_what_is_still_missing(tmp_path):
    [item] = webui.weights_report(_cached_weights(tmp_path, absent=("shape_flow_hr",)))

    assert item.command == ("hf download microsoft/TRELLIS.2-4B "
                            "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors")


def test_the_notice_logs_in_before_it_downloads(tmp_path):
    import app
    from trellmlx.production_model_loader import build_trellis_production_default_checkpoint_paths

    report = webui.weights_report(build_trellis_production_default_checkpoint_paths(
        hf_cache_root=tmp_path))
    notice = app._weights_notice(report, report)

    # The gated repository is the last download. Someone who pastes the block
    # should meet the login, and the access request, before 12 GB of the others.
    block = notice.index("```bash")
    assert notice.index("request access at") < block < notice.index("hf auth login")
    assert notice.index("hf auth login") < notice.index("hf download")
    assert notice.count("hf auth login") == 1 and notice.count("hf download") == 3
    assert "about 14 GB" in notice


def test_the_notice_asks_for_no_login_when_only_open_weights_are_missing(tmp_path):
    import app

    report = webui.weights_report(_cached_weights(tmp_path, absent=("shape_flow_hr",)))
    notice = app._weights_notice(report, [])

    assert "hf auth login" not in notice and "gated" not in notice
    assert "only 512 runs" in notice and notice.count("hf download") == 1
    assert "about 2.6 GB" in notice


def _cached_weights(cache, absent=()):
    """Weight paths in a Hub cache that holds every file but the ``absent`` roles'."""
    from trellmlx.production_model_loader import build_trellis_production_default_checkpoint_paths

    for role, path in build_trellis_production_default_checkpoint_paths(hf_cache_root=cache).items():
        if role in absent:
            continue
        target = Path(path)
        if role == "dinov3_image_encoder":
            target = target / "abc" / "model.safetensors"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"weights")
    return build_trellis_production_default_checkpoint_paths(hf_cache_root=cache)


def test_no_weights_are_reported_missing_once_every_file_resolves(tmp_path):
    assert webui.weights_report(_cached_weights(tmp_path)) == []


def test_a_512_run_does_not_wait_for_the_high_resolution_shape_weights(tmp_path):
    # generate.py loads that model only in its cascade pass.
    paths = _cached_weights(tmp_path, absent=("shape_flow_hr",))

    assert webui.weights_report(paths, cascade=False) == []
    [missing] = webui.weights_report(paths)
    assert missing.repo == "microsoft/TRELLIS.2-4B"
    assert missing.missing == (paths["shape_flow_hr"],)


@pytest.mark.parametrize("role", ["shape_flow_lr", "texture_flow", "sparse_structure_decoder",
                                  "dinov3_image_encoder"])
def test_a_512_run_still_waits_for_every_weight_it_loads(tmp_path, role):
    paths = _cached_weights(tmp_path, absent=(role,))
    assert [item.missing for item in webui.weights_report(paths, cascade=False)] == [(paths[role],)]


# --- Downloading weights from the page ----------------------------------------


class _DownloadPage:
    """The page on an empty Hub cache, with a stand-in ``hf`` to download with."""

    def __init__(self, tmp_path, monkeypatch, **env):
        import app
        from trellmlx import production_model_loader as loader

        self.runs, self.cache = tmp_path / "runs", tmp_path / "hub"
        self.trace, self.image = tmp_path / "hf-calls.txt", str(_image(tmp_path))
        # The loader and hf take the cache from the same setting. The loader
        # read it when it was imported, before this test had a cache.
        monkeypatch.setattr(loader, "HF_CACHE_ROOT", self.cache)
        hf = tmp_path / "bin" / "hf"
        hf.parent.mkdir()
        hf.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_HF}" "$@"\n')
        hf.chmod(0o755)
        self.queue = webui.JobQueue(self.runs, cwd=REPO, env={
            "HF_HUB_CACHE": str(self.cache), "FAKE_HF_TRACE": str(self.trace), **env})
        blocks = app.build_ui(self.queue, python=sys.executable, script=FAKE, hf=hf)
        self.refresh = _callback(blocks, "refresh")
        self.press = _callback(blocks, "start_download")
        self.stop = _callback(blocks, "stop")
        self.generate = _callback(blocks, "start_generation")

    def drawn(self, selected=None):
        # refresh returns: run list, status, stages, log, command, model, GLB button,
        # stop button, saved runs, notice, seen, download button
        found = self.refresh(selected, {})
        return {"status": found[1], "log": found[3], "stop": found[7], "notice": found[9],
                "button": found[11]}

    def tick(self, selected, seen):
        """One redraw as the browser makes it: what is selected now, its status, and seen."""
        found = self.refresh(selected, seen)
        return found[0].get("value", selected), found[1], found[10]

    def downloads(self):
        """Download runs, in the order they were queued."""
        return [run for run in reversed(self.queue.runs()) if run["kind"] == "download"]

    def settle(self):
        _until(lambda: self.queue.live() == frozenset())
        return {run["source"]: _status(self.runs, self.queue, run["id"])[0]
                for run in self.downloads()}

    def calls(self):
        return [json.loads(line) for line in self.trace.read_text().splitlines()]


@pytest.fixture
def download_page(tmp_path, monkeypatch):
    pages = []

    def open_page(**env):
        pages.append(_DownloadPage(tmp_path, monkeypatch, **env))
        return pages[-1]

    yield open_page
    for page in pages:
        page.queue.close()


OPEN_WEIGHTS = ["microsoft/TRELLIS.2-4B", "microsoft/TRELLIS-image-large"]
DINOV3 = "facebook/dinov3-vitl16-pretrain-lvd1689m"


def test_one_press_downloads_what_is_missing_and_a_preview_can_start(download_page):
    page = download_page(FAKE_HF_LOGIN="1")
    commands = [item.command.replace("\\\n", " ").split() for item in webui.weights_report()]
    before = page.drawn()
    page.press()
    settled = page.settle()
    after = page.drawn()
    preview = webui.PRESETS["preview"]
    page.generate(page.image, None, preview.seed, "512", preview.steps, preview.target_faces,
                  preview.texture_size, preview.fill_holes, preview.repair_exterior,
                  preview.simplify_first, preview.keep_largest, preview.remove_background,
                  preview.quantize)
    newest = page.queue.runs()[0]

    assert before["button"]["visible"] and before["button"]["interactive"]
    assert "about 14 GB" in before["button"]["value"]
    assert settled == dict.fromkeys([*OPEN_WEIGHTS, DINOV3], "succeeded")
    # What ran is what the notice tells a person to type.
    assert [["hf", *call] for call in page.calls()] == commands
    assert after["notice"]["visible"] is False and after["button"]["visible"] is False
    assert newest["kind"] == "generate"
    assert _wait(page.runs, page.queue, newest["id"], {"succeeded", "failed"})[0] == "succeeded"


def test_without_a_login_the_open_weights_arrive_and_the_page_explains_the_rest(download_page):
    page = download_page()
    page.press()
    settled = page.settle()
    refused = page.downloads()[-1]
    drawn = page.drawn(refused["id"])
    page.press()
    again = page.settle()

    assert settled == {**dict.fromkeys(OPEN_WEIGHTS, "succeeded"), DINOV3: "failed"}
    assert "Access denied" in drawn["status"] and "requires approval" in drawn["status"]
    assert "Downloading bytes" not in drawn["status"]  # hf's bars would bury the reason
    assert "Downloading bytes" in drawn["log"]
    notice = drawn["notice"]["value"]
    assert f"https://huggingface.co/{DINOV3}" in notice and "hf auth login" in notice
    assert not any(repo in notice for repo in OPEN_WEIGHTS)
    assert drawn["button"]["interactive"] and "1.2 GB" in drawn["button"]["value"]
    # Pressing again after logging in asks for what is still missing and no more.
    assert [call[1] for call in page.calls()] == [*OPEN_WEIGHTS, DINOV3, DINOV3]
    assert again[DINOV3] == "failed"


def test_a_second_press_does_not_queue_the_same_download_twice(download_page):
    page = download_page(FAKE_HF_DELAY="30")
    page.press()
    _until(lambda: page.downloads()[0]["status"] == "running")
    page.press()

    assert [run["source"] for run in page.downloads()] == [*OPEN_WEIGHTS, DINOV3]
    button = page.drawn()["button"]
    assert button["visible"] and not button["interactive"] and "Downloading" in button["value"]


def test_a_download_shows_its_progress_and_can_be_stopped_and_started_again(download_page):
    page = download_page(FAKE_HF_DELAY="30")
    page.press()
    first = page.downloads()[0]
    _until(lambda: "10.5MB" in page.drawn(first["id"])["log"])
    drawn = page.drawn(first["id"])
    pid = page.downloads()[0]["pid"]
    page.stop(first["id"])
    settled = page.settle()

    # The log is further down the page, so its newest line is beside the status.
    assert drawn["stop"]["visible"] and "Running" in drawn["status"]
    assert "Downloading bytes: 10.5MB" in drawn["status"]
    # One press started all three, so one Stop ends them and none starts after it.
    assert set(settled.values()) == {"cancelled"} and not _alive(pid)
    assert [call[1] for call in page.calls()] == OPEN_WEIGHTS[:1]
    assert page.drawn()["button"]["interactive"]


def test_stopping_a_download_leaves_a_queued_generation_alone(download_page):
    page = download_page(FAKE_HF_DELAY="30")
    page.press()
    waiting = webui.create_generate_run(page.runs, webui.PRESETS["preview"], [page.image],
                                        python=sys.executable, script=FAKE)
    page.queue.submit(waiting)
    page.stop(page.downloads()[0]["id"])

    assert set(page.settle().values()) == {"cancelled"}
    assert _status(page.runs, page.queue, waiting["id"])[0] == "succeeded"


def test_stopping_a_download_cut_off_earlier_leaves_the_live_ones_alone(download_page):
    page = download_page(FAKE_HF_DELAY="30")
    # Left behind by an app that was killed: its record says running for good.
    dead = webui.create_download_run(page.runs, webui.weights_report()[0], hf="hf")
    webui.write_manifest(page.runs / dead["id"],
                         {**dead, "status": "running", "started_at": dead["created_at"]})
    page.press()
    live = page.queue.live()
    page.stop(dead["id"])
    untouched = page.queue.live()
    page.stop(next(run["id"] for run in page.downloads() if run["id"] in live))

    assert len(live) == 3 and untouched == live
    _until(lambda: page.queue.live() == frozenset())


def test_the_page_follows_the_downloads_one_press_started(download_page):
    page = download_page(FAKE_HF_DELAY="1")
    selected, seen, shown = page.press()["value"], {}, []
    while True:
        over = page.queue.live() == frozenset()
        selected, status, seen = page.tick(selected, seen)
        if selected not in shown:
            shown.append(selected)
        if over:
            break
        time.sleep(0.05)
    by_hand = page.tick(shown[0], seen)[0]

    assert shown == [run["id"] for run in page.downloads()]
    assert "Access denied" in status
    # A finished download picked from the list stays picked.
    assert by_hand == shown[0]


def test_a_refusal_between_two_redraws_is_still_shown(download_page):
    # DINOv3 is refused within the two seconds between redraws.
    page = download_page(FAKE_HF_DELAY="0.5")
    selected, _, seen = page.tick(page.press()["value"], {})
    page.settle()
    now, status, _ = page.tick(selected, seen)

    assert selected == page.downloads()[0]["id"] and now == page.downloads()[-1]["id"]
    assert "Access denied" in status


def test_a_download_shows_progress_when_an_ai_agent_started_the_page(download_page):
    # hf hides its bars from agents, but it is a person who watches the page.
    page = download_page(FAKE_HF_DELAY="30", AI_AGENT="an-agent")
    page.press()
    first = page.downloads()[0]["id"]
    _until(lambda: page.trace.is_file())
    time.sleep(0.5)

    assert "10.5MB" in page.drawn(first)["status"]


def test_a_download_leaves_no_token_in_the_runs_folder(download_page):
    page = download_page(FAKE_HF_LOGIN="1", HF_TOKEN="hf_not_a_real_token")
    page.press()
    page.settle()

    written = [path.read_bytes() for path in page.runs.rglob("*") if path.is_file()]
    assert any(b"Downloaded" in data for data in written)
    assert not any(b"hf_not_a_real_token" in data for data in written)


def test_weights_outside_a_known_repository_are_not_offered_as_a_download(tmp_path):
    stray = webui.MissingWeights("", ("/models/custom.safetensors",))

    assert webui.downloads_to_offer([stray], [], frozenset()) == []
    with pytest.raises(ValueError, match="repository"):
        webui.create_download_run(tmp_path / "runs", stray, hf="hf")
    assert not (tmp_path / "runs").exists()


def test_a_download_uses_the_hf_installed_beside_the_page(tmp_path, monkeypatch):
    # "python app.py" works without the environment being activated, and a
    # different hf, or none, may be first on PATH.
    for place in ("elsewhere", "venv"):
        (tmp_path / place).mkdir()
        (tmp_path / place / "hf").write_text("#!/bin/sh\n")
        (tmp_path / place / "hf").chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path / "elsewhere"))

    assert webui.find_hf(tmp_path / "venv" / "python") == str(tmp_path / "venv" / "hf")
    assert webui.find_hf(tmp_path / "empty" / "python") == str(tmp_path / "elsewhere" / "hf")
    monkeypatch.setenv("PATH", "")
    assert webui.find_hf(tmp_path / "empty" / "python") == "hf"


def test_the_log_is_shown_without_terminal_codes(tmp_path):
    # Written by hf 1.x to a log file with its progress bars on.
    (tmp_path / "log.txt").write_bytes(
        b"\n\rDownloading bytes: 10.5MB            \x1b[A"
        b"\n\rDownloading bytes: 30.5MB            \x1b[A"
        b"\x1b[32m\xe2\x9c\x93 Downloaded\x1b[0m\n  path: /cache\n")

    lines = [line.rstrip() for line in webui.read_log(tmp_path).splitlines()]
    assert lines == ["", "Downloading bytes: 10.5MB", "Downloading bytes: 30.5MB            ✓ Downloaded",
                     "  path: /cache"]


def test_memory_is_reported_in_gib():
    assert 1 < webui.memory_gib() < 4096


# --- Interface ----------------------------------------------------------------


def test_the_interface_builds_without_launching(tmp_path):
    import app

    queue = webui.JobQueue(tmp_path / "runs", cwd=REPO)
    try:
        blocks = app.build_ui(queue, python=sys.executable, script=FAKE)
        assert blocks.title == "trellis2mlx"
    finally:
        queue.close()


@pytest.mark.parametrize("damage", [
    lambda run: {"schema": webui.RUN_SCHEMA},
    lambda run: {**run, "started_at": run["started_at"][:19]},  # the start lost its UTC offset
], ids=["no-fields", "start-without-offset"])
def test_the_page_redraws_from_run_folders_even_when_the_newest_is_damaged(tmp_path, damage):
    import app

    runs = tmp_path / "runs"
    queue = webui.JobQueue(runs, cwd=REPO)
    try:
        refresh = _callback(app.build_ui(queue, python=sys.executable, script=FAKE,
                                         check_weights=False), "refresh")
        empty = refresh(None, {})

        done = _fake_run(runs, tmp_path, seed=1)
        newest = _fake_run(runs, tmp_path, seed=2)
        for run in (done, newest):
            queue.submit(run)
            _wait(runs, queue, run["id"], {"succeeded", "failed"})
        saved = webui.read_manifest(runs / newest["id"])
        (runs / newest["id"] / "run.json").write_text(json.dumps(damage(saved)))
        drawn = refresh(None, {})  # a page that just opened shows the newest run it can
    finally:
        queue.close()

    # refresh returns: run list, status, stages, log, command, model, ...
    assert "No runs yet" in empty[1] and empty[5] is None
    assert [run_id for _, run_id in drawn[0]["choices"]] == [done["id"]]
    assert "Done" in drawn[1]
    assert "fake generator, seed 1" in drawn[3]
    assert drawn[5] == str(runs / done["id"] / "output.glb")


def test_the_page_redraws_when_an_older_runs_model_cannot_be_read(tmp_path):
    import app

    runs = tmp_path / "runs"
    queue = webui.JobQueue(runs, cwd=REPO)
    try:
        refresh = _callback(app.build_ui(queue, python=sys.executable, script=FAKE,
                                         check_weights=False), "refresh")
        older = _fake_run(runs, tmp_path, seed=1)
        newest = _fake_run(runs, tmp_path, seed=2)
        for run in (older, newest):
            queue.submit(run)
            assert _wait(runs, queue, run["id"], {"succeeded", "failed"})[0] == "succeeded"
        unreadable = runs / older["id"] / "output.glb"
        unreadable.chmod(0)
        try:
            healthy = refresh(newest["id"], {})
            blocked = refresh(older["id"], {})
        finally:
            unreadable.chmod(0o644)
    finally:
        queue.close()

    # refresh returns: run list, status, stages, log, command, model, ...
    assert {label.split(" · ")[1] for label, _ in healthy[0]["choices"]} == {"Done", "Failed"}
    assert "Done" in healthy[1] and healthy[5] == str(runs / newest["id"] / "output.glb")
    assert "Failed" in blocked[1] and "cannot be read" in blocked[1]
    assert blocked[5] is None


@pytest.mark.parametrize("typed", ["inf", "-inf", "1e400", "nan", "512.5", "big", None])
def test_a_form_value_that_is_not_a_whole_number_is_refused_in_words(typed):
    import app

    with pytest.raises(ValueError, match="needs a whole number"):
        app._whole("Texture size", typed)


def test_the_page_answers_unusable_numbers_with_a_message(tmp_path):
    # Texture size takes typed text. Whatever is typed, the answer is a
    # message on the page, never an exception out of the handler.
    import gradio as gr

    import app

    runs = tmp_path / "runs"
    source = tmp_path / "source"
    _save_sphere(source)
    preview = webui.PRESETS["preview"]
    queue = webui.JobQueue(runs, cwd=REPO)
    try:
        blocks = app.build_ui(queue, python=sys.executable, script=FAKE, check_weights=False)
        generate = _callback(blocks, "start_generation")
        finish = _callback(blocks, "start_finishing")
        for typed in ("inf", "1e400", "nan"):
            with pytest.raises(gr.Error, match="Texture size needs a whole number"):
                generate(str(_image(tmp_path)), None, preview.seed, "512", preview.steps,
                         preview.target_faces, typed, preview.fill_holes,
                         preview.repair_exterior, preview.simplify_first, preview.keep_largest,
                         preview.remove_background, preview.quantize)
            with pytest.raises(gr.Error, match="Texture size needs a whole number"):
                finish(str(source), "refinish", 1000, typed, False, True, True, False, 0)
        for slid in (None, "far", float("inf")):
            with pytest.raises(gr.Error, match="Project back"):
                finish(str(source), "rebuild", 1000, 512, False, True, True, False, slid)
    finally:
        queue.close()

    assert webui.list_runs(runs) == []


def test_only_cascade_runs_wait_for_the_high_resolution_shape_weights(tmp_path, monkeypatch):
    import gradio as gr

    import app

    absent = webui.MissingWeights("microsoft/TRELLIS.2-4B", ("slat_flow_1024.safetensors",))
    monkeypatch.setattr(webui, "weights_report",
                        lambda paths=None, *, cascade=True: [absent] if cascade else [])

    def form(settings):
        return (str(_image(tmp_path)), None, settings.seed, app._mode(settings), settings.steps,
                settings.target_faces, settings.texture_size, settings.fill_holes,
                settings.repair_exterior, settings.simplify_first, settings.keep_largest,
                settings.remove_background, settings.quantize)

    runs = tmp_path / "runs"
    queue = webui.JobQueue(runs, cwd=REPO)
    try:
        blocks = app.build_ui(queue, python=sys.executable, script=FAKE)
        start = _callback(blocks, "start_generation")
        with pytest.raises(gr.Error, match="high-resolution"):
            start(*form(webui.PRESETS["detailed"]))
        start(*form(webui.PRESETS["preview"]))
        [run] = webui.list_runs(runs)
        status, detail = _wait(runs, queue, run["id"], {"succeeded", "failed"})
        notice = _callback(blocks, "refresh")(None, {})[9]["value"]
    finally:
        queue.close()

    assert status == "succeeded", detail
    assert "512" in notice and "can't start yet" not in notice
    assert "hf download microsoft/TRELLIS.2-4B" in notice
    # The record says what ran: the Preview preset, a single pass at 512.
    assert (run["preset"], run["settings"]["cascade"], run["settings"]["resolution"]) == (
        "preview", False, 512)


def test_the_page_shows_the_faces_a_model_has_beside_the_faces_asked_for(tmp_path):
    import app

    runs = tmp_path / "runs"
    queue = webui.JobQueue(runs, cwd=REPO)
    try:
        refresh = _callback(app.build_ui(queue, python=sys.executable, script=FAKE,
                                         check_weights=False), "refresh")
        run = _fake_run(runs, tmp_path)
        queue.submit(run)
        assert _wait(runs, queue, run["id"], {"succeeded", "failed"})[0] == "succeeded"
        status = refresh(run["id"], {})[1]
    finally:
        queue.close()

    # The stand-in generator's model has 320 faces whatever is asked for.
    assert "320 faces" in status and "target 100,000" in status


def test_refinish_opens_with_no_saved_run_picked(tmp_path):
    # A run picked for the reader would sit beside the form's defaults, not its own settings.
    import app

    runs = tmp_path / "runs"
    saved = _fake_run(runs, tmp_path)
    _save_sphere(runs / saved["id"] / "checkpoints")
    queue = webui.JobQueue(runs, cwd=REPO)
    try:
        blocks = app.build_ui(queue, python=sys.executable, script=FAKE, check_weights=False)
    finally:
        queue.close()

    [source] = [block for block in blocks.blocks.values()
                if getattr(block, "label", None) == "Saved run"]
    assert [value for _, value in source.choices] == [str(runs / saved["id"] / "checkpoints")]
    assert source.value is None


def test_refinish_starts_from_the_settings_of_the_saved_run_it_is_pointed_at(tmp_path):
    import app

    runs = tmp_path / "runs"
    queue = webui.JobQueue(runs, cwd=REPO)
    try:
        blocks = app.build_ui(queue, python=sys.executable, script=FAKE, check_weights=False)
        pick, show_method = _callback(blocks, "pick_source"), _callback(blocks, "show_method")
        detailed = webui.create_generate_run(
            runs, webui.replace(webui.PRESETS["detailed"], finish="direct", keep_largest=True),
            [_image(tmp_path)], python=sys.executable, script=FAKE)
        queue.submit(detailed)
        assert _wait(runs, queue, detailed["id"], {"succeeded", "failed"})[0] == "succeeded"
        picked = pick(str(runs / detailed["id"] / "checkpoints"))
        pasted = pick(str(tmp_path / "from-the-cli"))
        cleared = pick(None)
        switched = show_method("rebuild")
    finally:
        queue.close()

    # pick_source returns: target faces, texture size, simplify first, fill holes,
    # repair, keep largest, and a sentence saying where the values came from.
    assert tuple(picked[:6]) == (500_000, 4096, True, False, True, True)
    assert detailed["id"] in picked[6] and "500,000" in picked[6] and "4096" in picked[6]
    assert "320 faces" in picked[6]  # what the stand-in generator's model really holds
    defaults = webui.FinishSettings()
    assert tuple(pasted[:6]) == (
        defaults.target_faces, defaults.texture_size, defaults.simplify_first,
        defaults.fill_holes, defaults.repair_exterior, defaults.keep_largest)
    assert "defaults" in pasted[6]
    # Clearing the field, or switching method, changes none of the values in the form.
    assert cleared[6] == "" and all("value" not in update for update in cleared[:6])
    assert len(switched) == 5 and all("value" not in update for update in switched)


def test_the_page_is_never_given_a_public_share_link(tmp_path, monkeypatch):
    import app

    # Gradio turns sharing on from this variable when launch() is not told
    # otherwise, and another Gradio project may have left it set.
    monkeypatch.setenv("GRADIO_SHARE", "true")
    options = app.launch_options(host="127.0.0.1", port=None, open_browser=False,
                                 runs_dir=tmp_path)

    assert options["share"] is False
    assert options["server_name"] == "127.0.0.1"
    assert options["allowed_paths"] == [str(tmp_path)]


def test_run_manifests_are_json_a_person_can_read(tmp_path):
    run = _fake_run(tmp_path / "runs", tmp_path)
    text = (tmp_path / "runs" / run["id"] / "run.json").read_text()
    assert json.loads(text) == run
    assert "\n" in text


def test_default_generation_and_refinishing_offer_rebuilt_geometry(tmp_path):
    import app
    queue = webui.JobQueue(tmp_path / 'runs', cwd=REPO)
    try:
        page = app.build_ui(queue, python=sys.executable, script=FAKE, check_weights=False)
        options = {c["props"].get("label"): c["props"] for c in page.config["components"]
                   if c["type"] == "radio"}
        for key in ("Surface", "Method"):
            assert options[key]["value"] == "rebuild"
        assert _callback(page, "apply_preset")("preview")[-1] == "rebuild"
        assert _callback(page, "apply_preset")("detailed")[-1] == "rebuild"
    finally:
        queue.close()


def test_recorded_finisher_and_settings_come_from_one_read(monkeypatch, tmp_path):
    run = webui.create_generate_run(tmp_path / "runs", webui.PRESETS["preview"],
                                    [_image(tmp_path)], python="python", script=GENERATE)
    checkpoints = tmp_path / "runs" / run["id"] / "checkpoints"
    snapshots = iter([run, None])
    monkeypatch.setattr(webui, "read_manifest", lambda _: next(snapshots))
    recipe, method = webui.recorded_finish(checkpoints)
    assert recipe.target_faces == run["settings"]["target_faces"]
    assert method == "rebuild"
    assert webui.recorded_finish(checkpoints) == (None, None)
