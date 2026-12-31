"""Run folders, command lines and a one-at-a-time job queue for the web interface.

The interface is a view over the command line. Each run is a folder holding
its input image, the exact command, a log, checkpoints and the GLB, so a run
started in the browser can be repeated or continued from a terminal. Nothing
here imports MLX or Gradio: generation happens in a child process, which
returns its memory when it exits and cannot take the interface down with it.
"""
from __future__ import annotations

import collections
import fcntl
import functools
import itertools
import json
import math
import os
import shutil
import signal
import struct
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Collection, Mapping, Sequence

__all__ = [
    "FinishSettings", "GenerateSettings", "JobQueue", "MissingWeights", "PRESETS",
    "RUN_SCHEMA", "RebuildSettings", "RunsFolderBusy", "can_refinish",
    "create_generate_run", "create_rebuild_run", "create_refinish_run",
    "generate_command", "glb_problem", "list_runs", "memory_gib", "read_log",
    "read_manifest", "rebuild_command", "refinish_command", "refinish_sources",
    "replace", "run_status", "stage_progress", "weights_report",
]

RUN_SCHEMA = "trellis2mlx.ui_run.v1"
OUTPUT_NAME = "output.glb"
CHECKPOINTS_NAME = "checkpoints"
LOG_NAME = "log.txt"
KINDS = ("generate", "refinish", "rebuild")
RECORDED_STATES = ("queued", "running", "finished", "cancelled", "interrupted")


@dataclass(frozen=True)
class GenerateSettings:
    """A fresh generation. The defaults are the README's eight-step preview."""
    seed: int = 42
    cascade: bool = False
    resolution: int = 768
    steps: int = 8
    target_faces: int = 100_000
    texture_size: int = 512
    fill_holes: bool = False
    repair_exterior: bool = True
    simplify_first: bool = True
    keep_largest: bool = False
    remove_background: bool = True
    quantize: int = 0


@dataclass(frozen=True)
class FinishSettings:
    """Simplify, unwrap and bake a saved raw mesh again."""
    target_faces: int = 100_000
    texture_size: int = 512
    fill_holes: bool = False
    repair_exterior: bool = True
    simplify_first: bool = True
    keep_largest: bool = False


@dataclass(frozen=True)
class RebuildSettings:
    """Rebuild the surface of a saved raw mesh before reducing it."""
    target_faces: int = 100_000
    texture_size: int = 512
    project_back: float = 0.0


PRESETS: dict[str, GenerateSettings] = {
    "preview": GenerateSettings(),
    "detailed": GenerateSettings(cascade=True, resolution=768, steps=12,
                                 target_faces=500_000, texture_size=4096),
}

GENERATE_STAGES = (
    ("conditioning", "Read the image"),
    ("sparse_coords", "Rough structure"),
    ("shape_slat", "Shape"),
    ("decoder_output", "Decode shape"),
    ("mesh_raw", "Extract mesh"),
    ("mesh_clean", "Clean and simplify"),
    ("texture", "Materials"),
    ("mesh_uv", "Unwrap"),
    ("final_glb", "Bake textures and export"),
)
REFINISH_STAGES = tuple(stage for stage in GENERATE_STAGES
                        if stage[0] in ("mesh_clean", "mesh_uv", "final_glb"))


# --- Command lines -----------------------------------------------------------


def _whole(name: str, value, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be a whole number of at least {minimum}, not {value!r}")
    return value


def _finish_flags(settings) -> list[str]:
    _whole("Target faces", settings.target_faces, 0)
    _whole("Texture size", settings.texture_size, 1)
    flags = ["--target-faces", str(settings.target_faces),
             "--texture-size", str(settings.texture_size)]
    if settings.simplify_first:
        flags.append("--simplify-first")
    if not settings.fill_holes:
        flags.append("--no-hole-fill")
    if settings.repair_exterior:
        flags.append("--repair-exterior-surface")
    if settings.keep_largest:
        flags.append("--keep-largest")
    return flags


def generate_command(settings: GenerateSettings, images: Sequence, *, output, checkpoints,
                     python, script) -> list[str]:
    """The ``generate.py`` invocation for a fresh run."""
    images = [str(image) for image in images]
    if not images:
        raise ValueError("Add an image first.")
    _whole("Seed", settings.seed, 0)
    _whole("Steps", settings.steps, 1)
    _whole("Resolution", settings.resolution, 1)
    if settings.quantize not in (0, 4, 8):
        raise ValueError(f"Quantization must be 0, 4 or 8, not {settings.quantize!r}")
    # --max-tokens is left at generate.py's default. Its 768 cascade keeps
    # lowering the resolution until the object fits, with no floor, and its
    # 1024 cascade ignores the budget, so a form field for it would mislead.
    command = [str(python), str(script), "--image", *images,
               "--output", str(output), "--save-checkpoints", str(checkpoints),
               "--seed", str(settings.seed), "--steps", str(settings.steps)]
    command += ["--resolution", str(settings.resolution)] if settings.cascade else ["--no-cascade"]
    command += _finish_flags(settings)
    if not settings.remove_background:
        command.append("--no-rembg")
    if settings.quantize:
        command += ["--quantize", str(settings.quantize)]
    return command


def can_refinish(checkpoints) -> bool:
    """True when a folder holds the raw mesh and decoded appearance to finish from."""
    root = Path(checkpoints)
    return (root / "mesh_raw.npz").is_file() and (root / "texture.npz").is_file()


def _finishable(source) -> Path:
    # Without both files a plain generate.py --resume carries on into a full
    # run with random conditioning. Refused here, and again by the generator
    # itself: the refinish command passes --resume-only.
    if not can_refinish(source):
        raise ValueError(f"{source} needs both mesh_raw.npz and texture.npz to finish from; "
                         "pick a run that completed generation.")
    return Path(source)


def refinish_command(settings: FinishSettings, source, *, output, checkpoints,
                     python, script) -> list[str]:
    """The ``generate.py --resume`` invocation that finishes a saved run again."""
    source = _finishable(source)
    if Path(checkpoints).resolve() == source.resolve():
        raise ValueError("A refinished run keeps its own checkpoints, apart from its source.")
    return [str(python), str(script), "--resume", str(source), "--resume-only",
            "--output", str(output), "--save-checkpoints", str(checkpoints),
            *_finish_flags(settings)]


def rebuild_command(settings: RebuildSettings, source, *, output, python) -> list[str]:
    """The ``python -m trellmlx.finishing`` invocation that rebuilds a saved surface."""
    source = _finishable(source)
    _whole("Target faces", settings.target_faces, 1)
    _whole("Texture size", settings.texture_size, 1)
    project_back = settings.project_back
    if (isinstance(project_back, bool) or not isinstance(project_back, (int, float))
            or not math.isfinite(project_back) or not 0 <= project_back <= 1):
        raise ValueError(f"Project back must be between 0 and 1, not {project_back!r}")
    return [str(python), "-m", "trellmlx.finishing", str(source), str(output),
            "--target-faces", str(settings.target_faces),
            "--texture-size", str(settings.texture_size),
            "--project-back", repr(float(project_back))]


# --- Run folders -------------------------------------------------------------


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _new_run_dir(runs_dir, label: str) -> Path:
    runs_dir = Path(os.path.abspath(runs_dir))
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for attempt in itertools.count(1):
        run_dir = runs_dir / (f"{stamp}-{label}" if attempt == 1 else f"{stamp}-{label}-{attempt}")
        try:
            run_dir.mkdir()
            return run_dir
        except FileExistsError:
            continue


def write_manifest(run_dir, manifest: Mapping) -> None:
    path = Path(run_dir) / "run.json"
    scratch = path.with_suffix(".json.tmp")
    scratch.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(scratch, path)


def read_manifest(run_dir) -> dict | None:
    """The run's manifest, or None when the folder does not hold a usable one."""
    try:
        manifest = json.loads((Path(run_dir) / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict) or manifest.get("schema") != RUN_SCHEMA:
        return None
    return manifest if _well_formed(manifest, Path(run_dir).name) else None


def _moment(value) -> bool:
    """True for nothing recorded, or a time with its UTC offset, as _now() writes it."""
    if value is None:
        return True
    try:
        return datetime.fromisoformat(value).utcoffset() is not None
    except (TypeError, ValueError):
        return False


def _whole_number(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _well_formed(manifest: Mapping, folder: str) -> bool:
    # Every field this module and the page read, in the type they read it as,
    # so one damaged run.json is left out instead of stopping the page or the queue.
    command, code, pid = manifest.get("command"), manifest.get("exit_code"), manifest.get("pid")
    return (
        manifest.get("id") == folder
        and manifest.get("kind") in KINDS
        and manifest.get("status") in RECORDED_STATES
        and isinstance(command, list) and bool(command)
        and all(isinstance(part, str) for part in command)
        and _whole_number(manifest.get("created_ns", 0))
        and (manifest["kind"] == "generate" or isinstance(manifest.get("source"), str))
        and _moment(manifest.get("started_at")) and _moment(manifest.get("finished_at"))
        and (code is None or _whole_number(code))
        and (pid is None or (_whole_number(pid) and pid > 0))
        and isinstance(manifest.get("error", ""), str)
    )


def _reads(manifest: Mapping) -> str | None:
    """The checkpoint folder a finishing run's command will read."""
    command = manifest["command"]
    before = "--resume" if manifest["kind"] == "refinish" else "trellmlx.finishing"
    try:
        return command[command.index(before) + 1]
    except (ValueError, IndexError):
        return None


def _create_run(run_dir: Path, kind: str, settings, command: list[str], **extra) -> dict:
    manifest = {
        "schema": RUN_SCHEMA, "id": run_dir.name, "kind": kind,
        "created_at": _now(), "created_ns": time.time_ns(), **extra,
        "settings": asdict(settings), "command": command,
        "output": OUTPUT_NAME, "status": "queued",
    }
    write_manifest(run_dir, manifest)
    return manifest


def create_generate_run(runs_dir, settings: GenerateSettings, images: Sequence, *,
                        python, script, preset: str | None = None) -> dict:
    """Make a run folder for a fresh generation and return its manifest."""
    images = [Path(image) for image in images]
    absent = [str(image) for image in images if not image.is_file()]
    if absent:
        raise ValueError(f"Image not found: {', '.join(absent)}")
    # Reject bad settings before a folder exists for them.
    generate_command(settings, images, output="", checkpoints="", python="", script="")
    run_dir = _new_run_dir(runs_dir, f"{preset or 'custom'}-s{settings.seed}")
    (run_dir / "input").mkdir()
    copies = []
    for index, image in enumerate(images):
        copy = run_dir / "input" / f"{index:02d}-{image.name}"
        shutil.copyfile(image, copy)
        copies.append(copy)
    command = generate_command(settings, copies, output=run_dir / OUTPUT_NAME,
                               checkpoints=run_dir / CHECKPOINTS_NAME,
                               python=python, script=script)
    return _create_run(run_dir, "generate", settings, command, preset=preset, source=None)


def create_refinish_run(runs_dir, settings: FinishSettings, source, *, python, script) -> dict:
    """Make a run folder that finishes ``source`` checkpoints with new settings."""
    source = Path(os.path.abspath(_finishable(source)))
    _finish_flags(settings)
    run_dir = _new_run_dir(runs_dir, "refinish")
    command = refinish_command(settings, source, output=run_dir / OUTPUT_NAME,
                               checkpoints=run_dir / CHECKPOINTS_NAME,
                               python=python, script=script)
    return _create_run(run_dir, "refinish", settings, command, preset=None, source=str(source))


def create_rebuild_run(runs_dir, settings: RebuildSettings, source, *, python) -> dict:
    """Make a run folder that rebuilds the surface saved in ``source``."""
    source = Path(os.path.abspath(_finishable(source)))
    rebuild_command(settings, source, output="", python="")
    run_dir = _new_run_dir(runs_dir, "rebuild")
    command = rebuild_command(settings, source, output=run_dir / OUTPUT_NAME, python=python)
    return _create_run(run_dir, "rebuild", settings, command, preset=None, source=str(source))


def list_runs(runs_dir) -> list[dict]:
    """Every run in the folder, newest first."""
    root = Path(runs_dir)
    if not root.is_dir():
        return []
    runs = [manifest for path in root.iterdir() if path.is_dir()
            and (manifest := read_manifest(path)) is not None]
    return sorted(runs, key=lambda run: (run.get("created_ns", 0), run["id"]), reverse=True)


def refinish_sources(runs_dir) -> list[dict]:
    """Runs whose checkpoints hold a raw mesh and appearance, newest first."""
    root = Path(runs_dir)
    return [run for run in list_runs(root)
            if can_refinish(root / run["id"] / CHECKPOINTS_NAME)]


def read_log(run_dir, tail_bytes: int | None = None) -> str:
    """The run's combined output. ``tail_bytes`` reads only the end, for display."""
    path = Path(run_dir) / LOG_NAME
    try:
        with path.open("rb") as log:
            if tail_bytes is not None:
                log.seek(max(0, path.stat().st_size - tail_bytes))
            data = log.read()
    except OSError:
        return ""
    return data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")


# --- Status ------------------------------------------------------------------


def glb_problem(path) -> str | None:
    """Why ``path`` is not a GLB a viewer can open, or None when it is one."""
    path = Path(path)
    if not path.is_file():
        return "it wrote no GLB"
    stat = path.stat()
    return _glb_problem(str(path), stat.st_size, stat.st_mtime_ns)


@functools.lru_cache(maxsize=64)  # the page asks again every two seconds
def _glb_problem(path: str, size: int, modified: int) -> str | None:
    if size == 0:
        return "the GLB is empty"
    with open(path, "rb") as glb:
        header = glb.read(20)
        if len(header) < 12 or header[:4] != b"glTF":
            return "the output is not a GLB"
        version, declared = struct.unpack("<II", header[4:12])
        if version != 2:
            return f"the GLB is container version {version}, which viewers do not read"
        if declared != size:
            return f"the GLB is incomplete ({size:,} of {declared:,} bytes)"
        # A GLB opens with its scene description as JSON; the mesh data follows.
        if len(header) < 20 or header[16:20] != b"JSON":
            return "the GLB has no scene description"
        try:
            scene = json.loads(glb.read(struct.unpack("<I", header[12:16])[0]))
        except ValueError:
            return "the GLB's scene description cannot be read"
    if not isinstance(scene, dict):
        return "the GLB's scene description cannot be read"
    return _mesh_problem(scene)


def _mesh_problem(scene: Mapping) -> str | None:
    # The least a viewer needs from the scene description: every mesh has a
    # part, and every part names vertex positions that hold a vertex. The
    # vertex data itself, after the description, is not read.
    meshes, accessors = scene.get("meshes"), scene.get("accessors")
    if not isinstance(meshes, list) or not meshes:
        return "the GLB holds no mesh"
    for mesh in meshes:
        parts = mesh.get("primitives") if isinstance(mesh, dict) else None
        if not isinstance(parts, list) or not parts:
            return "a mesh in the GLB has no geometry"
        for part in parts:
            attributes = part.get("attributes") if isinstance(part, dict) else None
            position = attributes.get("POSITION") if isinstance(attributes, dict) else None
            if (not _whole_number(position) or not isinstance(accessors, list)
                    or not 0 <= position < len(accessors)):
                return "a mesh in the GLB has no vertex positions"
            vertices = accessors[position]
            count = vertices.get("count") if isinstance(vertices, dict) else None
            if not _whole_number(count) or count < 1:
                return "a mesh in the GLB has no vertices"
    return None


def _exit_detail(code) -> str:
    if isinstance(code, int) and code < 0:
        try:
            return f"The process was killed by {signal.Signals(-code).name}."
        except ValueError:
            return f"The process was killed by signal {-code}."
    return f"The process exited with code {code}."


def run_status(manifest: Mapping, run_dir, live: Collection[str]) -> tuple[str, str]:
    """A run's state and a sentence about it.

    ``live`` holds the ids the current job queue owns. A run recorded as queued
    or running that no queue owns was cut off, and says so. A finished run
    succeeded only if its process exited 0 and the GLB in its own folder can
    be opened: generate.py exits 0 after an empty mesh.
    """
    run_dir = Path(run_dir)
    glb = run_dir / OUTPUT_NAME
    recorded = manifest.get("status")
    if recorded in ("queued", "running") and manifest.get("id") in live:
        return recorded, "Waiting for the run ahead of it." if recorded == "queued" else "Running."
    # A run gets its log when it is launched, so a log under a run still
    # recorded as queued means it started and nothing could be saved after.
    if recorded == "queued" and not (run_dir / LOG_NAME).exists():
        return "interrupted", "The app closed before this run started."
    if recorded in ("queued", "running", "interrupted"):
        detail = {"interrupted": "The app closed while this run was going.",
                  "running": "The app closed while this run was going, "
                             "so how it ended was not recorded.",
                  "queued": "This run started, but how it ended was not recorded."}[recorded]
        # A generator outlives an app that is killed, and may finish by itself.
        if glb_problem(glb) is None:
            detail += " It left a complete model."
        return "interrupted", detail
    if recorded == "cancelled":
        return "cancelled", "Stopped before it finished."
    if recorded == "finished":
        code = manifest.get("exit_code")
        if code is None:
            return "failed", f"The run did not start: {manifest.get('error') or 'no reason was recorded.'}"
        if code != 0:
            return "failed", _exit_detail(code)
        problem = glb_problem(glb)
        if problem:
            return "failed", f"The process exited normally but {problem}."
        return "succeeded", "Finished."
    return "failed", f"Unrecognized run state {recorded!r}."


def unsaved_warning(manifest: Mapping) -> str:
    """What to say when a run's latest state is not in its folder; empty when it is."""
    problem = manifest.get("unsaved")
    if not problem:
        return ""
    return (f"This run's state could not be saved in its folder ({problem}). Until it is, "
            "the run will read as cut off if the app restarts.")


def stage_progress(manifest: Mapping, run_dir) -> list[tuple[str, bool]]:
    """Stage labels and whether each has written its checkpoint."""
    stages = {"generate": GENERATE_STAGES, "refinish": REFINISH_STAGES}.get(manifest.get("kind"), ())
    checkpoints = Path(run_dir) / CHECKPOINTS_NAME
    return [(label, any((checkpoints / f"{stage}{suffix}").is_file() for suffix in (".npz", ".json")))
            for stage, label in stages]


# --- Job queue ---------------------------------------------------------------


class RunsFolderBusy(RuntimeError):
    """An app or a generator it started still holds this runs folder."""


def _busy(runs_dir: Path) -> str:
    # The lock says the folder is held, not by which process. A process id
    # left in an old run.json may since belong to anything, so none is named.
    return (f"{runs_dir} is in use. If a trellis2mlx app is open on this folder, use that one. "
            "If none is, an earlier app closed without stopping its run and that run is still "
            "going: start again once it ends. A different --runs-dir also works.")


class JobQueue:
    """Runs queued run folders one at a time, each as its own process.

    One process at a time is deliberate: three generations run in parallel
    deadlocked the Metal scheduler, and one alone can need most of a Mac's
    memory. The queue holds a lock on its runs folder and every generator it
    starts shares that lock, so the folder stays taken until both the app and
    its generator are gone, even when the app is killed mid-run.
    """

    def __init__(self, runs_dir, *, cwd, env: Mapping[str, str] | None = None,
                 kill_after: float = 10.0):
        self.runs_dir = Path(os.path.abspath(runs_dir))
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._lock_file = open(self.runs_dir / ".queue.lock", "w")
        try:
            fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock_file.close()
            raise RunsFolderBusy(_busy(self.runs_dir)) from None
        self._cwd = str(cwd)
        self._env = {**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})}
        self._kill_after = kill_after
        self._changed = threading.Condition()
        self._pending: collections.deque[str] = collections.deque()
        self._current: str | None = None
        self._process: subprocess.Popen | None = None
        self._cancelling: set[str] = set()
        self._unsaved: dict[str, dict] = {}
        self._closed = False
        self._worker = threading.Thread(target=self._work, name="trellis2mlx-jobs", daemon=True)
        self._worker.start()

    def live(self) -> frozenset[str]:
        """Ids of the runs this queue is holding or running."""
        with self._changed:
            current = () if self._current is None else (self._current,)
            return frozenset((*self._pending, *current))

    def runs(self) -> list[dict]:
        """Every run in the folder, newest first, with any state not yet saved to it."""
        with self._changed:
            self._save()  # the page asks every two seconds, so this is the retry
            unsaved = dict(self._unsaved)
        return [{**run, **unsaved.get(run["id"], {})} for run in list_runs(self.runs_dir)]

    def submit(self, run_id: str) -> None:
        manifest = read_manifest(self.runs_dir / run_id)
        if manifest is None or manifest.get("status") != "queued":
            raise ValueError(f"{run_id} is not a queued run in {self.runs_dir}")
        with self._changed:
            if self._closed:
                raise RuntimeError("The job queue is closed.")
            if run_id in self._pending or run_id == self._current:
                raise ValueError(f"{run_id} is already queued")
            self._pending.append(run_id)
            self._changed.notify_all()

    def cancel(self, run_id: str) -> bool:
        """Stop a queued or running run. False when there was nothing to stop."""
        with self._changed:
            if run_id in self._pending:
                self._pending.remove(run_id)
                self._record(run_id, status="cancelled", finished_at=_now())
                return True
            if run_id == self._current and run_id not in self._cancelling:
                self._cancelling.add(run_id)
                self._stop(self._process)
                return True
            return False

    def close(self) -> None:
        """Stop the running process and release the runs folder."""
        with self._changed:
            if self._closed:
                return
            self._closed = True
            self._pending.clear()
            if self._process is not None:
                self._stop(self._process)
            self._changed.notify_all()
        self._worker.join(self._kill_after + 5)
        # Closed, not unlocked: a generator that is somehow still alive shares
        # this lock, and unlocking here would release the folder under it.
        self._lock_file.close()

    def _stop(self, process: subprocess.Popen) -> None:
        process.terminate()
        killer = threading.Timer(self._kill_after,
                                 lambda: process.poll() is None and process.kill())
        killer.daemon = True
        killer.start()

    def _record(self, run_id: str, **changes) -> None:
        self._unsaved[run_id] = {**self._unsaved.get(run_id, {}), **changes}
        self._save()

    def _save(self) -> None:
        # A save that fails (a full disk, say) must not stop the worker: the
        # state is kept in memory, shown by runs(), and tried again with every
        # later save and every runs() until it is in the folder.
        for run_id, pending in list(self._unsaved.items()):
            run_dir = self.runs_dir / run_id
            state = {key: value for key, value in pending.items() if key != "unsaved"}
            try:
                manifest = read_manifest(run_dir)
                if manifest is not None:
                    write_manifest(run_dir, {**manifest, **state})
                del self._unsaved[run_id]
            except OSError as error:
                self._unsaved[run_id] = {**state, "unsaved": str(error)}

    def _start(self, run_id: str):
        """Launch a queued run. None when it did not start; the run records why."""
        run_dir = self.runs_dir / run_id
        manifest = read_manifest(run_dir)
        if manifest is None:  # removed or damaged while it waited
            return None
        log = None
        try:
            if manifest["kind"] != "generate":
                # Checked when the run was made, and again now: the saved run
                # may have been moved or emptied while this one waited. The
                # folder checked has to be the one the command reads.
                if _reads(manifest) != manifest["source"]:
                    raise ValueError(f"its command reads {_reads(manifest)}, not the saved "
                                     f"run it names, {manifest['source']}.")
                _finishable(manifest["source"])
            log = open(run_dir / LOG_NAME, "ab")
            process = subprocess.Popen(
                manifest["command"], cwd=self._cwd, env=self._env, stdout=log,
                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                pass_fds=(self._lock_file.fileno(),))  # the generator shares the folder lock
        except (OSError, ValueError) as error:
            if log is not None:
                log.close()
            self._record(run_id, status="finished", error=str(error), finished_at=_now())
            return None
        return process, log

    def _work(self) -> None:
        while True:
            # Starting the process inside the lock means a run is never
            # "current" without a process that cancel() can stop.
            with self._changed:
                while not self._pending and not self._closed:
                    self._changed.wait()
                if self._closed:
                    return
                run_id = self._pending.popleft()
                started = self._start(run_id)
                if started is None:
                    continue
                process, log = started
                self._current, self._process = run_id, process
                self._record(run_id, status="running", started_at=_now(), pid=process.pid)
            try:
                exit_code = process.wait()
            finally:
                log.close()
            with self._changed:
                if run_id in self._cancelling:
                    status = "cancelled"
                elif self._closed:
                    status = "interrupted"
                else:
                    status = "finished"
                self._record(run_id, status=status, exit_code=exit_code, finished_at=_now())
                self._cancelling.discard(run_id)
                self._current = self._process = None


# --- Preflight ---------------------------------------------------------------


@dataclass(frozen=True)
class MissingWeights:
    """Weight files one Hugging Face repository should have provided."""
    repo: str
    missing: tuple[str, ...]
    gated: bool = False

    @property
    def command(self) -> str:
        return f"hf download {self.repo}"


_WEIGHT_REPOS = (
    ("microsoft/TRELLIS.2-4B", False),
    ("microsoft/TRELLIS-image-large", False),
    ("facebook/dinov3-vitl16-pretrain-lvd1689m", True),
)


def _has_weights(path: Path) -> bool:
    if path.is_dir():
        return any(item.is_file() for item in path.glob("*.safetensors"))
    return path.is_file()


# generate.py loads this model only in the high-resolution pass of a cascade.
CASCADE_ONLY_WEIGHTS = ("shape_flow_hr",)


def weights_report(paths: Mapping[str, str] | None = None, *,
                   cascade: bool = True) -> list[MissingWeights]:
    """Weight files generate.py will look for and not find, grouped by repository.

    The paths come from the resolver generate.py itself uses, so this cannot
    disagree with it about where the Hub cache is. ``cascade=False`` asks what
    a 512 run needs, which is everything but the high-resolution shape model.
    """
    if paths is None:
        from .production_model_loader import build_trellis_production_default_checkpoint_paths

        paths = build_trellis_production_default_checkpoint_paths()
    absent = sorted(path for role, path in paths.items()
                    if (cascade or role not in CASCADE_ONLY_WEIGHTS)
                    and not _has_weights(Path(path)))
    report = []
    for repo, gated in _WEIGHT_REPOS:
        folder = "models--" + repo.replace("/", "--")
        mine = tuple(path for path in absent if folder in Path(path).parts)
        absent = [path for path in absent if path not in mine]
        if mine:
            report.append(MissingWeights(repo, mine, gated))
    if absent:
        report.append(MissingWeights("", tuple(absent)))
    return report


def memory_gib() -> float:
    """Installed memory."""
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
