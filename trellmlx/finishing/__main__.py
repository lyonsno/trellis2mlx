"""Finish saved TRELLIS.2 geometry and appearance, without loading the models."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, help="directory with mesh_raw.npz and texture.npz")
    parser.add_argument("output", type=Path, help="new .glb file")
    parser.add_argument("--grid-size", type=int, help="required when older inputs omit the grid")
    parser.add_argument("--target-faces", type=int, default=1_000_000)
    parser.add_argument("--texture-size", type=int, default=4096)
    parser.add_argument("--project-back", type=float, default=0., help="projection fraction, 0 to 1")
    parser.add_argument("--band", type=float, default=1., help="surface distance in voxel units")
    args = vars(parser.parse_args())
    output = args.pop("output")
    if output.suffix.lower() != ".glb" or output.exists():
        parser.error("choose a new .glb output path")
    from .pipeline import finish_checkpoints
    mesh = finish_checkpoints(**args, phase=lambda name: print(f"MLX + Metal  {name}", flush=True))
    data = mesh.export(file_type="glb")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        f.write(data)
    print(f"{output}  {len(mesh.faces):,} faces")


if __name__ == "__main__":
    main()
