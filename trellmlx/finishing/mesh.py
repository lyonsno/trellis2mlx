"""MLX boundary of the extracted Metal mesh operations (see mesh_native/LICENSE)."""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache

import mlx.core as mx
import numpy as np

from ._build import native_library


class _Result(ct.Structure):
    _fields_ = ([(key, ct.c_int) for key in ("nv", "nf", "charts", "mapped", "span_vertices")]
                + [(key, ct.c_void_p) for key in
                   ("vertices", "faces", "normals", "vmap", "chart_faces", "voff", "foff")])


@lru_cache
def _backend():
    lib = native_library("mesh_native", ("bridge.mm", "mtlmesh.mm", "metal_context.mm", "metal_primitives.mm"))
    lib.mesh_apply.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_int, ct.c_int,
                               ct.POINTER(_Result), ct.c_char_p, ct.c_size_t]
    lib.mesh_apply.restype = ct.c_void_p
    lib.mesh_release.argtypes = [ct.c_void_p]
    lib.mesh_release.restype = None
    return lib


def _copy(pointer, shape, dtype=ct.c_int):
    values = np.ctypeslib.as_array(ct.cast(pointer, ct.POINTER(dtype)), shape=shape)
    return values.copy()


def _apply(vertices, faces, operation, target=0, stats=None):
    if (vertices.dtype != mx.float32 or vertices.ndim != 2 or vertices.shape[1] != 3
            or not len(vertices) or faces.dtype != mx.int32 or faces.ndim != 2
            or faces.shape[1] != 3 or not len(faces)):
        raise ValueError("expected nonempty float32 vertices and int32 faces with three columns")
    v, f = map(np.ascontiguousarray, (vertices, faces))
    if not np.isfinite(v).all() or f.min() < 0 or f.max() >= len(v):
        raise ValueError("invalid positions or triangle indices")
    if operation in (0, 1) and (np.any(f[:, 0] == f[:, 1]) or np.any(f[:, 0] == f[:, 2])
                                or np.any(f[:, 1] == f[:, 2])):
        raise ValueError("triangle contains repeated vertex indices")
    # Packed XYZ / triangle indices, plus up to two incidences per edge.
    if max(3 * len(v), 6 * len(f)) >= np.iinfo(np.int32).max:
        raise ValueError("mesh connectivity exceeds signed 32-bit indices")
    lib = _backend()
    result = _Result()
    error = ct.create_string_buffer(4096)
    handle = lib.mesh_apply(v.ctypes.data, len(v), f.ctypes.data, len(f), operation, target,
                            ct.byref(result), error, len(error))
    if not handle:
        raise RuntimeError(error.value.decode(errors='replace'))
    try:
        v = _copy(result.vertices, (result.nv, 3), ct.c_float)
        f = _copy(result.faces, (result.nf, 3))
        if not np.isfinite(v).all() or f.min() < 0 or f.max() >= len(v):
            raise RuntimeError("invalid geometry returned by Metal mesh operation")
        if operation == 1 and stats is not None:
            marked = result.span_vertices
            method = "visibility" if len(faces) > target else "none"
            stats.update(reduction="visibility_and_spans" if marked > 0 else method,
                         span_vertices=marked if marked >= 0 else None)
        if operation != 2:
            return mx.array(v), mx.array(f)
        return (v, _copy(result.normals, v.shape, ct.c_float),
                _copy(result.vmap, (result.mapped,)), _copy(result.chart_faces, f.shape),
                _copy(result.voff, (result.charts + 1,)), _copy(result.foff, (result.charts + 1,)))
    finally:
        lib.mesh_release(handle)


def prefill(vertices, faces):
    return _apply(vertices, faces, 0)


def simplify(vertices, faces, target_faces, *, stats=None):
    """Reduce a TRELLIS shell in its original unit box, before scene scaling.

    The span and error thresholds are in model units. Optional stats report
    the number of vertices marked at classification, or None if skipped.
    """
    if target_faces <= 0:
        raise ValueError("target_faces must be positive")
    return _apply(vertices, faces, 1, min(target_faces, len(faces)), stats=stats)


def unwrap(vertices, faces):
    """Pack charts. Seam IDs refer to input rows, with zero normals for unused rows."""
    import xatlas

    v, normals, mapping, triangles, voff, foff = _apply(vertices, faces, 2)
    if (voff[0] or foff[0] or voff[-1] != len(mapping) or foff[-1] != len(triangles)
            or (np.diff(voff) <= 0).any() or (np.diff(foff) <= 0).any()
            or mapping.min() < 0 or mapping.max() >= len(v)):
        raise RuntimeError("inconsistent chart offsets or vertex mapping")
    atlas = xatlas.Atlas()
    chart_vertices = v[mapping]
    for i, start in enumerate(voff[:-1]):
        positions = chart_vertices[start:voff[i + 1]]
        indices = triangles[foff[i]:foff[i + 1]] - start
        if indices.min() < 0 or indices.max() >= len(positions):
            raise RuntimeError("chart includes a vertex outside its local range")
        atlas.add_mesh(positions, indices)
    atlas.generate()
    vmaps, grouped, uvs = [], [], []
    offset = 0
    for i, start in enumerate(voff[:-1]):
        indices, chart_faces, chart_uv = atlas[i]
        vmaps.append(mapping[start:voff[i + 1]][indices])
        grouped.append(chart_faces.astype(np.int32) + offset)
        uvs.append(chart_uv)
        offset += len(indices)
    vm = np.concatenate(vmaps)
    out_f, uv = np.concatenate(grouped), np.concatenate(uvs)
    if len(out_f) != len(triangles) or not np.isfinite(uv).all() or not np.isfinite(normals).all():
        raise RuntimeError("UV atlas lost triangles or produced nonfinite results")
    return tuple(map(mx.array, (v[vm], out_f, uv, vm, normals)))
