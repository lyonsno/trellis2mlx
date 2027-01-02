"""Rebuild MLX geometry and sample the appearance on the filled original."""
from __future__ import annotations

import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np

from ._common import deep_bvh_fixture, textured_mesh
from .bake import bake
from .bvh import BVH
from .mesh import prefill, simplify, unwrap
from .remesh import remesh_narrow_band_dc


def preflight_native():
    """Compile or load both libraries before starting expensive generation."""
    from .mesh import _backend
    from .bvh import _builder
    if not mx.metal.is_available():
        raise RuntimeError("MLX remeshing requires Apple Metal")
    _backend()
    _builder()


def _verify_surface(bvh, vertices, faces):
    referenced = mx.zeros(len(vertices), mx.int32).at[faces].maximum(1)
    points = vertices[mx.array(np.flatnonzero(np.asarray(referenced)), mx.int32)]
    distances, _, _ = bvh.unsigned_distance(points)
    if distances.shape != (len(points),) or not mx.all(mx.abs(distances) <= 1e-6).item():
        raise RuntimeError("source-surface BVH self-distance failed")


def verify_deep_bvh():
    """The known 24-slot traversal misses vertices on this 498,002-face mesh."""
    v, f, sample = deep_bvh_fixture(500)
    distances, ids, _ = BVH(mx.array(v), mx.array(f)).unsigned_distance(mx.array(v[sample]))
    if (distances.shape != (len(sample),) or ids.shape != distances.shape
            or not mx.all((ids >= 0) & (ids < len(f)) & (mx.abs(distances) <= 1e-4)).item()):
        raise RuntimeError("deep source-surface BVH preflight failed")
    return mx.max(mx.abs(distances)).item()


def to_glb(vertices, faces, attrs, coords, *, grid_size, target_faces=1_000_000,
           texture_size=4096, band=1., project_back=0., capture=None, phase=None):
    """Return a textured trimesh. Inputs use the decoded [-.5, .5] cube.

    The reconstruction grid is shared with the appearance field. A zero
    projection retains the rebuilt shell. Appearance always transfers from
    the nearest point on the original surface, including at zero projection.
    """
    validate_appearance(attrs, coords, grid_size, texture_size)
    v, f, source = rebuild_geometry(vertices, faces, grid_size=grid_size,
                                    target_faces=target_faces, band=band,
                                    project_back=project_back, capture=capture, phase=phase)
    if phase:
        phase("uv")
    out_v, out_f, uv, vm, normals = unwrap(v, f)
    if capture:
        capture("uv", dict(vertices=out_v, faces=out_f, uvs=uv, vmaps=vm))
        capture("normals", dict(normals=normals))
    return bake_surface(source, out_v, out_f, uv, normals[vm], attrs, coords,
                        grid_size=grid_size, texture_size=texture_size, phase=phase)


def validate_appearance(attrs, coords, grid_size, texture_size):
    if isinstance(texture_size, bool) or not isinstance(texture_size, (int, np.integer)) or texture_size <= 0:
        raise ValueError("invalid texture size")
    attrs, coords = np.asarray(attrs), np.asarray(coords)
    if (coords.dtype.kind not in 'iu' or not len(coords) or coords.shape != (len(attrs), 3)
            or coords.min() < 0 or coords.max() >= grid_size):
        raise ValueError("invalid sparse appearance coordinates")
    if attrs.shape != (len(coords), 6) or not np.isfinite(attrs).all():
        raise ValueError("expected six finite appearance channels")


def rebuild_geometry(vertices, faces, *, grid_size, target_faces, band=1.,
                     project_back=0., capture=None, phase=None, stats=None):
    """Return the reduced shell and the filled source needed to texture it."""
    if not mx.metal.is_available():
        raise RuntimeError("MLX remeshing requires Apple Metal")
    if (not all(isinstance(x, (int, np.integer)) and x > 0
                for x in (grid_size, target_faces))
            or not math.isfinite(band) or band <= 0 or not 0 <= project_back <= 1):
        raise ValueError("invalid grid, face target, band or projection")
    notify = phase or (lambda name: None)
    def record(name, **arrays):
        if capture:
            capture(name, arrays)

    vertices, faces = np.asarray(vertices), np.asarray(faces)
    if (faces.dtype.kind not in 'iu' or not faces.size or faces.max() >= len(vertices)
            or faces.min() < 0 or faces.max() > np.iinfo(np.int32).max):
        raise ValueError("invalid mesh indices")
    v, f = mx.array(vertices, mx.float32), mx.array(faces, mx.int32)
    notify("deep_bvh_preflight")
    verify_deep_bvh()
    record("raw", vertices=v, faces=f)
    notify("prefill")
    original_v, original_f = prefill(v, f)
    del v, f
    record("filled_original", vertices=original_v, faces=original_f)
    notify("bvh")
    bvh = BVH(original_v, original_f)
    notify("bvh_self_distance")
    _verify_surface(bvh, original_v, original_f)
    notify("remesh")
    v, f = remesh_narrow_band_dc(
        original_v, original_f, center=mx.zeros(3), scale=(grid_size + 3 * band) / grid_size,
        resolution=grid_size, band=band, project_back=project_back, bvh=bvh)
    mx.eval(v, f)
    record("rebuilt", vertices=v, faces=f)
    # The mesh backend allocates its own Metal buffers outside the MLX cache.
    mx.clear_cache()
    notify("simplify")
    v, f = simplify(v, f, target_faces, stats=stats)
    record("reduced", vertices=v, faces=f)
    return v, f, (original_v, original_f, bvh)


def bake_surface(source, out_v, out_f, uv, vertex_normals, attrs, coords, *,
                 grid_size, texture_size, phase=None):
    """Bake against the original, using normals indexed onto UV seams."""
    original_v, original_f, bvh = source
    notify = phase or (lambda name: None)
    if bvh is None:
        # Fresh generation releases the tree during texture inference.
        notify("bake_bvh")
        bvh = BVH(original_v, original_f)
        _verify_surface(bvh, original_v, original_f)
    texels, mask = bake(out_v, out_f, uv, original_v, original_f, bvh,
                        mx.array(attrs, mx.float32), mx.array(coords, mx.int32),
                        grid_size=grid_size, texture_size=texture_size, phase=notify)
    notify("material")
    return textured_mesh(out_v, out_f, uv, vertex_normals, np.asarray(texels), np.asarray(mask))


def finish_checkpoints(checkpoints, *, grid_size=None, **settings):
    """Read current checkpoints, or explicitly identify an older pair's grid."""
    grid_size = checkpoint_grid(checkpoints, grid_size)
    root = Path(checkpoints)
    with np.load(root / 'mesh_raw.npz', allow_pickle=False) as mesh, \
            np.load(root / 'texture.npz', allow_pickle=False) as texture:
        return to_glb(mesh["vertices"], mesh["faces"], texture["tex_np"],
                      texture["tex_coords_spatial"], grid_size=grid_size, **settings)


def checkpoint_grid(checkpoints, grid_size=None):
    """Resolve the shared grid from both checkpoint carriers and sidecars."""
    root = Path(checkpoints)
    with np.load(root / 'mesh_raw.npz', allow_pickle=False) as mesh, \
            np.load(root / 'texture.npz', allow_pickle=False) as texture:
        # save_checkpoint writes Python scalars to sidecars, while NumPy
        # scalars stay inside the NPZ. Check both before accepting a value.
        grids = [] if grid_size is None else [grid_size]
        for stage, data in (("mesh_raw", mesh), ("texture", texture)):
            sidecar = root / f"{stage}.json"
            if sidecar.exists():
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
                if not isinstance(meta, dict):
                    raise ValueError(f"invalid checkpoint metadata in {sidecar}")
                if "mesh_grid_size" in meta:
                    grids.append(meta["mesh_grid_size"])
            if "mesh_grid_size" in data:
                grids.append(data["mesh_grid_size"].item())
        return resolve_grid(grids)


def resolve_grid(grids):
    """Validate every available grid declaration, including a caller override."""
    grid_size = None
    for grid in grids:
        if isinstance(grid, bool) or not isinstance(grid, (int, np.integer)) or grid <= 0:
            raise ValueError("mesh_grid_size must be a positive integer")
        if grid_size is not None and grid != grid_size:
            raise ValueError("conflicting mesh_grid_size values")
        grid_size = int(grid)
    if grid_size is None:
        raise ValueError("legacy checkpoints need an explicit --grid-size with python -m trellmlx.finishing")
    return grid_size
