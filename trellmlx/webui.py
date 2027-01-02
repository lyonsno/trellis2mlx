"""Run folders, command lines and a one-at-a-time job queue for the web interface.

The interface is a view over the command line. Each run is a folder holding
its input image, the exact command, a log, checkpoints and the GLB, so a run
started in the browser can be repeated or continued from a terminal. A
download of missing model weights is a run too, with a command and a log.
Nothing here imports MLX or Gradio: generation happens in a child process, which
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
import re
import shutil
import signal
import struct
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Collection, Iterable, Mapping, Sequence

__all__ = [
    "FinishSettings", "GenerateSettings", "JobQueue", "MissingWeights", "PRESETS",
    "RUN_SCHEMA", "RebuildSettings", "RunsFolderBusy", "can_refinish",
    "create_download_run", "create_generate_run", "create_rebuild_run", "create_refinish_run",
    "downloads_to_offer", "find_hf", "finish_recipe", "recorded_finish",
    "generate_command", "glb_faces", "glb_problem", "list_runs", "memory_gib", "read_log",
    "read_manifest", "rebuild_command", "refinish_command", "refinish_sources",
    "replace", "requested_faces", "run_status", "stage_progress", "unsaved_warning",
    "weights_report",
]

RUN_SCHEMA = "trellis2mlx.ui_run.v1"
OUTPUT_NAME = "output.glb"
CHECKPOINTS_NAME = "checkpoints"
LOG_NAME = "log.txt"
KINDS = ("generate", "refinish", "rebuild", "download")
RECORDED_STATES = ("queued", "running", "finished", "cancelled", "interrupted")
SINGLE_PASS = 512  # the resolution generate.py --no-cascade runs at


@dataclass(frozen=True)
class GenerateSettings:
    """A fresh generation. The defaults are the README's eight-step preview.

    ``resolution`` is 512 for a single pass and the cascade's target otherwise,
    so a run's record says what ran.
    """
    seed: int = 42
    cascade: bool = False
    resolution: int = SINGLE_PASS
    steps: int = 8
    target_faces: int = 100_000
    texture_size: int = 512
    fill_holes: bool = False
    repair_exterior: bool = True
    simplify_first: bool = True
    keep_largest: bool = False
    remove_background: bool = True
    quantize: int = 0
    finish: str = "rebuild"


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
    method = settings.finish if isinstance(settings, GenerateSettings) else "direct"
    if method not in ("rebuild", "direct"):
        raise ValueError("Choose a surface method.")
    flags += ["--finish", method]
    if method == "rebuild":
        if not settings.target_faces:
            raise ValueError("Rebuilding needs a positive face target. Choose Direct for 0.")
        return flags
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
    if not settings.cascade and settings.resolution != SINGLE_PASS:
        raise ValueError(f"A single pass runs at {SINGLE_PASS}, not {settings.resolution}; "
                         "a higher resolution needs a cascade.")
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
    # generate.py --resume refuses a folder without both files. Refused here
    # first, so the page says why before a run is made or a process launched.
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
    return [str(python), str(script), "--resume", str(source),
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


def requested_faces(manifest: Mapping) -> int | None:
    """The face count a run was asked for, when its record holds one."""
    settings = manifest.get("settings")
    faces = settings.get("target_faces") if isinstance(settings, dict) else None
    return faces if _whole_number(faces) and faces >= 0 else None


def finish_recipe(checkpoints) -> FinishSettings | None:
    """The finishing settings recorded for the run these checkpoints belong to.

    None for a folder that is not a run's own checkpoints (one made in a
    terminal with ``--save-checkpoints``, say), and for a run whose record
    holds nothing usable.
    """
    return recorded_finish(checkpoints)[0]


def recorded_finish(checkpoints) -> tuple[FinishSettings | None, str | None]:
    """Read both settings and the previous method from a single snapshot."""
    folder = Path(checkpoints)
    manifest = read_manifest(folder.parent) if folder.name == CHECKPOINTS_NAME else None
    settings = manifest.get("settings") if manifest else None
    try:
        recipe = FinishSettings(**{field.name: settings[field.name]
                                   for field in fields(FinishSettings)})
        _finish_flags(recipe)
    except (KeyError, TypeError, ValueError):
        return None, None
    switches = (recipe.fill_holes, recipe.repair_exterior, recipe.simplify_first,
                recipe.keep_largest)
    method = settings.get("finish", "direct")
    if method not in ("direct", "rebuild") or not all(isinstance(s, bool) for s in switches):
        return None, None
    return recipe, method


def _create_run(run_dir: Path, kind: str, settings, command: list[str], **extra) -> dict:
    manifest = {
        "schema": RUN_SCHEMA, "id": run_dir.name, "kind": kind,
        "created_at": _now(), "created_ns": time.time_ns(), **extra,
        "settings": asdict(settings), "command": command,
        "output": None if kind == "download" else OUTPUT_NAME, "status": "queued",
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


def create_download_run(runs_dir, weights: MissingWeights, *, hf) -> dict:
    """Make a run folder that downloads what one repository is missing.

    The command carries no token and the page never asks for one: ``hf`` uses
    the login it already has, and says so in the log when it needs one.
    """
    if not weights.repo:
        raise ValueError("These weights belong to no known repository to download from.")
    run_dir = _new_run_dir(runs_dir, f"download-{weights.repo.rsplit('/', 1)[-1]}")
    return _create_run(run_dir, "download", weights, [str(hf), *weights.arguments],
                       preset=None, source=weights.repo)


def _newest_first(runs: Iterable[dict]) -> list[dict]:
    return sorted(runs, key=lambda run: (run.get("created_ns", 0), run["id"]), reverse=True)


def list_runs(runs_dir) -> list[dict]:
    """Every run in the folder, newest first."""
    root = Path(runs_dir)
    if not root.is_dir():
        return []
    return _newest_first(manifest for path in root.iterdir() if path.is_dir()
                         and (manifest := read_manifest(path)) is not None)


def refinish_sources(runs_dir) -> list[dict]:
    """Runs whose checkpoints hold a raw mesh and appearance, newest first."""
    root = Path(runs_dir)
    return [run for run in list_runs(root)
            if can_refinish(root / run["id"] / CHECKPOINTS_NAME)]


# What hf writes around its progress bars: colours and cursor movements.
_TERMINAL_CODES = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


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
    text = _TERMINAL_CODES.sub("", data.decode("utf-8", errors="replace"))
    return re.sub(r"\r\n|\n\r|\r", "\n", text)


# --- Status ------------------------------------------------------------------


def glb_problem(path) -> str | None:
    """Why ``path`` is not a model the page can show, or None when it is one."""
    return _glb(path)[0]


def glb_faces(path) -> int | None:
    """How many triangles the model at ``path`` has; None when it is not a model."""
    problem, faces = _glb(path)
    return None if problem else faces


def _glb(path) -> tuple[str | None, int]:
    path = Path(path)
    try:
        if not path.is_file():
            return "it wrote no GLB", 0
        stat = path.stat()
        # The change time is in the key so a file whose permissions change is judged again.
        return _read_glb(str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    except OSError as error:
        return f"the GLB cannot be read ({error.strerror or error})", 0


@functools.lru_cache(maxsize=4096)  # the page asks about every run every two seconds
def _read_glb(path: str, size: int, modified: int, changed: int) -> tuple[str | None, int]:
    """What is wrong with the GLB, if anything, and the triangles its scene draws."""
    if size == 0:
        return "the GLB is empty", 0
    with open(path, "rb") as glb:
        header = glb.read(12)
    if len(header) < 12 or header[:4] != b"glTF":
        return "the output is not a GLB", 0
    declared = struct.unpack("<I", header[8:12])[0]
    if declared != size:
        return f"the GLB is incomplete ({size:,} of {declared:,} bytes)", 0
    # The judge is the library generate.py exports with. There is a model to
    # show when it reads the geometry back and the scene draws at least one
    # triangle whose corners are all vertices the file holds. Textures are
    # not decoded: a 58 MB GLB with 4K maps took about 10 ms.
    import trimesh

    try:
        loaded = trimesh.load(path, process=False, skip_materials=True)
        if isinstance(loaded, trimesh.Scene):
            # Only what a node of the scene uses is drawn.
            parts = [loaded.geometry[name] for name, nodes in loaded.graph.geometry_nodes.items()
                     if nodes and name in loaded.geometry]
        else:
            parts = [loaded]
        triangles = 0
        for part in parts:
            faces = getattr(part, "faces", ())
            if len(faces) and not 0 <= faces.min() <= faces.max() < len(part.vertices):
                return "the GLB has triangles that point past its vertices", 0
            triangles += len(faces)
    except OSError:
        raise
    except Exception as error:  # whatever the loader raises on a scene it cannot read
        return f"the GLB cannot be loaded ({type(error).__name__}: {error})", 0
    return (None, triangles) if triangles else ("the GLB holds no triangles", 0)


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
    be opened: generate.py exits 0 after an empty mesh. A download makes no
    GLB; whether the weights are all there is weights_report()'s to say.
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
        if manifest.get("kind") == "download":
            return "succeeded", "The download finished."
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
    # Nor is another runs folder offered: that would run two generations at once.
    return (f"{runs_dir} is in use. If a trellis2mlx app is open on this folder, use that one. "
            "If none is, an earlier app closed without stopping its run and that run is still "
            "going: start again once it ends.")


class JobQueue:
    """Runs queued run folders one at a time, each as its own process.

    One process at a time is deliberate: three generations run in parallel
    deadlocked the Metal scheduler, and one alone can need most of a Mac's
    memory. The queue holds a lock on its runs folder and every generator it
    starts shares that lock, so the folder stays taken until both the app and
    its generator are gone, even when the app is killed mid-run.

    The queue keeps the manifest of every run it is given. It launches the
    command in that copy, shows the run from that copy, and writes the run's
    ``run.json`` from it without reading the file back, until the run has
    ended and its ending is saved. ``run.json`` is the record of a run, never
    its instructions: nothing done to the file while the queue holds the run
    changes what is launched.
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
        self._jobs: dict[str, dict] = {}    # runs the queue answers for, as run.json should read
        self._unsaved: dict[str, str] = {}  # those whose run.json is behind, and why
        self._pending: collections.deque[str] = collections.deque()
        self._current: str | None = None
        self._process: subprocess.Popen | None = None
        self._cancelling: set[str] = set()
        self._closed = False
        self._worker = threading.Thread(target=self._work, name="trellis2mlx-jobs", daemon=True)
        self._worker.start()

    def live(self) -> frozenset[str]:
        """Ids of the runs this queue is holding or running."""
        with self._changed:
            current = () if self._current is None else (self._current,)
            return frozenset((*self._pending, *current))

    def runs(self) -> list[dict]:
        """Every run, newest first: the queue's own from its copies, the rest from the folder."""
        with self._changed:
            self._save()  # the page asks every two seconds, so this is the retry
            mine = {run_id: {**job, "unsaved": self._unsaved[run_id]}
                    if self._unsaved.get(run_id) else dict(job)
                    for run_id, job in self._jobs.items()}
        return _newest_first({**{run["id"]: run for run in list_runs(self.runs_dir)},
                              **mine}.values())

    def submit(self, run: Mapping) -> None:
        """Queue the run whose manifest a ``create_*_run`` call just returned."""
        try:
            job = json.loads(json.dumps(run))  # the queue's own copy, as it will be written
        except (TypeError, ValueError):
            job = None
        run_id = job.get("id") if isinstance(job, dict) else None
        if not (isinstance(run_id, str) and run_id not in ("", "..")
                and Path(run_id).name == run_id and job.get("schema") == RUN_SCHEMA
                and _well_formed(job, run_id) and job["status"] == "queued"
                and (self.runs_dir / run_id).is_dir()):
            raise ValueError(f"{run_id or 'That'} is not a queued run in {self.runs_dir}")
        with self._changed:
            if self._closed:
                raise RuntimeError("The job queue is closed.")
            if run_id in self._jobs:
                raise ValueError(f"{run_id} is already queued")
            self._jobs[run_id] = job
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
        self._jobs[run_id] = {**self._jobs[run_id], **changes}
        self._unsaved.setdefault(run_id, "")
        self._save()

    def _save(self) -> None:
        # A save that fails (a full disk, say) must not stop the worker: the
        # run stays with the queue, shown by runs() with the reason, and is
        # written again with every later save and every runs(). The whole
        # record is written from the queue's copy; the file is not read first.
        for run_id in list(self._unsaved):
            run_dir = self.runs_dir / run_id
            try:
                if run_dir.is_dir():
                    write_manifest(run_dir, self._jobs[run_id])
                del self._unsaved[run_id]  # saved, or the run's folder was removed
            except OSError as error:
                self._unsaved[run_id] = str(error)
        # A run that has ended and is saved is read from its folder from now on.
        for run_id in [run_id for run_id in self._jobs if run_id not in self._unsaved
                       and run_id not in self._pending and run_id != self._current]:
            del self._jobs[run_id]

    def _start(self, run_id: str):
        """Launch a queued run from the queue's copy of it.

        None when it did not start; the run records why.
        """
        job, run_dir = self._jobs[run_id], self.runs_dir / run_id
        log = None
        try:
            if job["kind"] in ("refinish", "rebuild"):
                # The saved run may have been moved or emptied while this one
                # waited. The generator refuses such a folder too.
                _finishable(job["source"])
            env = self._env
            if job["kind"] == "download":
                # Writing to a file, hf otherwise counts finished files and not
                # bytes, and a 2.6 GB file looks stuck until it is done. It also
                # hides its progress when an AI agent started the page.
                env = {"HF_HUB_DISABLE_PROGRESS_BARS": "0", **env, "TQDM_POSITION": "-1"}
            log = open(run_dir / LOG_NAME, "ab")
            process = subprocess.Popen(
                job["command"], cwd=self._cwd, env=env, stdout=log,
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
                self._cancelling.discard(run_id)
                self._current = self._process = None  # before the save, which lets ended runs go
                self._record(run_id, status=status, exit_code=exit_code, finished_at=_now())


# --- Preflight ---------------------------------------------------------------


@dataclass(frozen=True)
class MissingWeights:
    """Weight files one Hugging Face repository should have provided."""
    repo: str
    missing: tuple[str, ...]
    gated: bool = False
    gigabytes: float = 0.0

    @property
    def arguments(self) -> tuple[str, ...]:
        """What to give ``hf`` to fetch what is missing and no more.

        The two TRELLIS repositories hold about 7 GB of files generate.py never
        opens. A path that names no file inside the repository, as the DINOv3
        folder does, asks for the whole repository.
        """
        folder = "models--" + self.repo.replace("/", "--")
        files = []
        for path in self.missing:
            parts = Path(path).parts
            # <cache>/<folder>/snapshots/<revision>/<the file's name in the repository>
            inside = parts[parts.index(folder) + 3:] if folder in parts else ()
            if not inside:
                return "download", self.repo
            files.append("/".join(inside))
        return ("download", self.repo, *files)

    @property
    def command(self) -> str:
        """The same download as a person would type it."""
        _, repo, *files = self.arguments
        return (" \\\n  " if len(files) > 1 else " ").join([f"hf download {repo}", *files])


_WEIGHT_REPOS = (
    ("microsoft/TRELLIS.2-4B", False),
    ("microsoft/TRELLIS-image-large", False),
    ("facebook/dinov3-vitl16-pretrain-lvd1689m", True),
)

# What each model's download weighs, in GB, so the page can say how much is left.
_WEIGHT_GIGABYTES = {
    "dinov3_image_encoder": 1.21,
    "sparse_structure_flow": 2.58,
    "sparse_structure_decoder": 0.15,
    "shape_flow_lr": 2.58,
    "shape_flow_hr": 2.58,
    "shape_decoder": 0.95,
    "texture_flow": 2.58,
    "texture_decoder": 0.95,
}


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
    weighs = {path: _WEIGHT_GIGABYTES.get(role, 0.0) for role, path in paths.items()}
    absent = sorted(path for role, path in paths.items()
                    if (cascade or role not in CASCADE_ONLY_WEIGHTS)
                    and not _has_weights(Path(path)))
    report = []
    for repo, gated in _WEIGHT_REPOS:
        folder = "models--" + repo.replace("/", "--")
        mine = tuple(path for path in absent if folder in Path(path).parts)
        absent = [path for path in absent if path not in mine]
        if mine:
            report.append(MissingWeights(repo, mine, gated, sum(weighs[path] for path in mine)))
    if absent:
        report.append(MissingWeights("", tuple(absent)))
    return report


def downloads_to_offer(report: Iterable[MissingWeights], runs: Iterable[Mapping],
                       live: Collection[str]) -> list[MissingWeights]:
    """The part of ``report`` that no queued or running download is fetching already."""
    fetching = {run["source"] for run in runs if run["kind"] == "download" and run["id"] in live}
    return [item for item in report if item.repo and item.repo not in fetching]


def find_hf(python) -> str:
    """The ``hf`` installed beside ``python``, else the one on PATH."""
    beside = str(Path(python).parent)
    return shutil.which("hf", path=beside) or shutil.which("hf") or "hf"


def memory_gib() -> float:
    """Installed memory."""
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
