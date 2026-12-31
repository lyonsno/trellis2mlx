"""Stand-in for generate.py: writes the same stage files without loading models.

It accepts the flags the web interface emits, so the interface can be driven
end to end on a machine without weights. Environment variables select the
outcome a test or a manual check needs:

    FAKE_GENERATE_DELAY     seconds to wait before each stage (default 0)
    FAKE_GENERATE_EXIT      exit with this code after the first stage
    FAKE_GENERATE_SKIP_GLB  finish with exit 0 but write no GLB
    FAKE_GENERATE_TRACE     append "start"/"end" lines here, one per process
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

FRESH = ("conditioning", "sparse_coords", "shape_slat", "decoder_output",
         "mesh_raw", "mesh_clean", "texture", "mesh_uv", "final_glb")
RESUME = ("mesh_clean", "mesh_uv", "final_glb")


def _trace(event):
    path = os.environ.get("FAKE_GENERATE_TRACE")
    if path:
        with open(path, "a") as f:
            f.write(f"{event} {os.getpid()}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", nargs="+")
    parser.add_argument("--output", required=True)
    parser.add_argument("--save-checkpoints", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--seed", type=int, default=42)
    args, _ = parser.parse_known_args()

    delay = float(os.environ.get("FAKE_GENERATE_DELAY", "0"))
    checkpoints = Path(args.save_checkpoints)
    checkpoints.mkdir(parents=True, exist_ok=True)
    _trace("start")
    print(f"fake generator, seed {args.seed}", flush=True)
    for index, stage in enumerate(RESUME if args.resume else FRESH):
        time.sleep(delay)
        if stage != "final_glb":
            (checkpoints / f"{stage}.json").write_text(json.dumps({"fake": True}))
            print(f"  Checkpoint saved: {stage}", flush=True)
        if index == 0 and "FAKE_GENERATE_EXIT" in os.environ:
            print("fake failure", file=sys.stderr, flush=True)
            _trace("end")
            sys.exit(int(os.environ["FAKE_GENERATE_EXIT"]))
    if os.environ.get("FAKE_GENERATE_SKIP_GLB"):
        print("  WARNING: Empty mesh!", flush=True)
    else:
        import trimesh

        trimesh.creation.icosphere(subdivisions=2).export(args.output)
        (checkpoints / "final_glb.json").write_text(json.dumps({"fake": True}))
        print(f"  Saved: {args.output}", flush=True)
    _trace("end")


if __name__ == "__main__":
    main()
