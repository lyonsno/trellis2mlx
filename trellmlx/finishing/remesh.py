"""Sparse narrow-band dual contouring on MLX and Metal.

Adapted from pedronaugusto/mtlmesh's cumesh/metal_remeshing.py and
src/metal/remesh.metal (MIT, copyright 2025 Jianfeng XIANG).
Sorted sparse keys handle spatial lookups. NumPy converts variable-length
selection masks to gather indices on the host.
"""
from functools import cache
import math

import mlx.core as mx
import numpy as np


def _indices(mask):
    return mx.array(np.flatnonzero(np.asarray(mask)).astype(np.int32))


def _distances(bvh, points):
    distances, _, _ = bvh.unsigned_distance(points)
    if (distances.shape != (len(points),) or distances.dtype != mx.float32
            or not mx.all(mx.isfinite(distances) & (distances >= 0)).item()):
        raise RuntimeError("incomplete or invalid remeshing distances")
    return distances


def _cells(bvh, center, scale, resolution, eps, verbose):
    level = resolution
    while level > 32:
        if level % 2:
            raise ValueError("remesh resolution must halve exactly to a grid of at most 32")
        level //= 2

    axis = mx.arange(level)
    coords = mx.stack(mx.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    offsets = mx.array([[x, y, z] for z in range(2) for y in range(2) for x in range(2)])
    while True:
        points = ((coords.astype(mx.float32) + .5) / level - .5) * scale + center
        distances = _distances(bvh, points)
        active = _indices(mx.abs(distances - eps) < .87 * (scale / level))
        if verbose:
            print(f"Remeshing grid {level}: {len(active)} of {len(coords)} cells active")
        if not len(active):
            raise RuntimeError("remeshing found no cells in the narrow band")
        coords = coords[active]
        if level == resolution:
            return coords
        # The children of distinct parents are disjoint. Sort once, at the
        # final level, to recover the reference's lexicographic cell order.
        coords = (2 * coords[:, None, :] + offsets).reshape(-1, 3)
        level *= 2


def _sparse_keys(coords, width):
    # One extra row per axis allows boundary corners without wrapping onto
    # the next row of cells. Repeated corner queries share the same sample.
    dtype = mx.int32 if width**3 <= 2**31 else mx.int64
    x, y, z = mx.unstack(coords.astype(dtype), axis=1)
    cells = mx.sort((x * width + y) * width + z)
    offsets = mx.array([(i * width + j) * width + k
                        for i in range(2) for j in range(2) for k in range(2)], dtype=dtype)
    corners = mx.sort((cells[:, None] + offsets).reshape(-1))
    first = mx.concatenate([mx.array([True]), corners[1:] != corners[:-1]])
    return cells, corners[_indices(first)]


def _unpack(keys, width):
    return mx.stack([keys // (width * width), (keys // width) % width, keys % width],
                    axis=1).astype(mx.float32)


_LOOKUP = """
template<typename Key>
inline int lookup(const device Key *keys, int count, Key key) {
    int start = 0, end = count;
    while (start < end) {
        int mid = start + (end - start) / 2;
        if (keys[mid] < key) start = mid + 1;
        else end = mid;
    }
    return start < count && keys[start] == key ? start : -1;
}
"""


@cache
def _contour_kernel():
    return mx.fast.metal_kernel(
        name="trellmlx_dc_intersections",
        input_names=["cells", "coords", "corners", "sdf"],
        output_names=["dual", "directions"],
        header=_LOOKUP,
        source="""
        uint i = thread_position_in_grid.x;
        float3 base = float3(coords[3*i], coords[3*i+1], coords[3*i+2]);
        float values[8];
        for (uint j = 0; j < 8; ++j) {
            K key = cells[i] + ((K(j >> 2) * W + ((j >> 1) & 1)) * W + (j & 1));
            int idx = lookup(corners, corners_shape[0], key);
            if (idx < 0) {
                for (uint k = 0; k < 3; ++k) {
                    directions[3*i+k] = -2;
                    dual[3*i+k] = 0;
                }
                return;
            }
            values[j] = sdf[idx];
        }
        // Each row lists the lower endpoints of the four parallel edges,
        // in mtlmesh's accumulation order. Only the last edge owns a quad.
        const uint low[3][4] = {{0,1,2,3}, {0,1,4,5}, {0,2,4,6}};
        float3 total = float3(0);
        uint count = 0;
        for (uint axis = 0; axis < 3; ++axis) {
            for (uint edge = 0; edge < 4; ++edge) {
                uint j = low[axis][edge];
                float a = values[j], b = values[j + (4 >> axis)];
                int direction = int(a < 0) - int(b < 0);
                if (direction != 0) {
                    float3 p = base + float3(j >> 2, (j >> 1) & 1, j & 1);
                    p[axis] += -a / (b - a);
                    total += p;
                    ++count;
                }
                if (edge == 3) directions[3*i + axis] = direction;
            }
        }
        float3 p = count ? total / float(count) : base + 0.5f;
        for (uint k = 0; k < 3; ++k) dual[3*i + k] = p[k];
        """)


@cache
def _triangle_kernel():
    return mx.fast.metal_kernel(
        name="trellmlx_dc_triangles",
        input_names=["cells", "crossings", "directions", "vertices"],
        output_names=["faces"],
        header=_LOOKUP + """
        inline float3 read_pos(const device float *v, int index) {
            return float3(v[3*index], v[3*index+1], v[3*index+2]);
        }
        inline float alignment(float3 a, float3 b, float3 c, float3 d) {
            return abs(dot(cross(b - a, c - a), cross(c - b, d - b)));
        }
        """,
        source="""
        uint i = thread_position_in_grid.x;
        int edge = crossings[i], axis = edge % 3;
        int a = edge / 3;
        const K stride[3] = {K(W)*W, W, 1};
        K u = stride[(axis + 2) % 3], v = stride[(axis + 1) % 3];
        int b = lookup(cells, cells_shape[0], cells[a] + u);
        int c = lookup(cells, cells_shape[0], cells[a] + u + v);
        int d = lookup(cells, cells_shape[0], cells[a] + v);
        if (b < 0 || c < 0 || d < 0) {
            for (int k = 0; k < 6; ++k) faces[6*i+k] = -1;
            return;
        }
        bool pos = directions[edge] == 1;
        int first[6] = {a, pos ? c : b, pos ? b : c, a, pos ? d : c, pos ? c : d};
        int second[6] = {a, pos ? d : b, pos ? b : d, d, pos ? c : b, pos ? b : c};
        // The original alignment test uses the first four entries of each
        // flattened triangle pair, including repeats, and a strict tie rule.
        float s0 = alignment(read_pos(vertices, first[0]), read_pos(vertices, first[1]),
                             read_pos(vertices, first[2]), read_pos(vertices, first[3]));
        float s1 = alignment(read_pos(vertices, second[0]), read_pos(vertices, second[1]),
                             read_pos(vertices, second[2]), read_pos(vertices, second[3]));
        for (int k = 0; k < 6; ++k) faces[6*i+k] = s0 > s1 ? first[k] : second[k];
        """)


def _surface(cells, corners, distances, width, center, scale):
    template = [("K", cells.dtype), ("W", width)]
    dual, directions = _contour_kernel()(
        inputs=[cells, _unpack(cells, width), corners, distances],
        grid=(len(cells), 1, 1), threadgroup=(128, 1, 1), template=template,
        output_shapes=[(len(cells), 3)] * 2, output_dtypes=[mx.float32, mx.int32],
        stream=mx.gpu)
    if mx.min(directions).item() < -1:
        raise RuntimeError("missing corner sample in sparse remeshing grid")
    crossings = _indices(directions != 0)
    if not len(crossings):
        raise RuntimeError("remeshing found no edge crossings")
    vertices = (dual / (width - 1) - .5) * scale + center
    pairs, = _triangle_kernel()(
        inputs=[cells, crossings, directions, vertices],
        grid=(len(crossings), 1, 1), threadgroup=(128, 1, 1), template=template,
        output_shapes=[(len(crossings), 6)], output_dtypes=[mx.int32], stream=mx.gpu)
    valid = _indices(pairs[:, 0] >= 0)
    if not len(valid):
        raise RuntimeError("remeshing found no complete quads")
    faces = pairs[valid].reshape(-1, 3)
    used = mx.zeros(len(cells), dtype=mx.int32).at[faces].maximum(1)
    remap = mx.cumsum(used) - 1
    return vertices[_indices(used)], remap[faces]


def remesh_narrow_band_dc(vertices, faces, *, center, scale, resolution, band=1.,
                          project_back=0., verbose=False, bvh):
    """Rebuild a band around the supplied BVH, then optionally project it back."""
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.dtype != mx.float32
            or faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype != mx.int32
            or center.shape != (3,)):
        raise ValueError("expected float32 vertices, int32 faces and a 3D center")
    if (resolution <= 0 or not math.isfinite(scale) or scale <= 0
            or not math.isfinite(band) or band <= 0 or not 0 <= project_back <= 1):
        raise ValueError("invalid remeshing domain, band or projection fraction")
    eps = band * scale / resolution
    width = resolution + 1
    cells, corners = _sparse_keys(_cells(bvh, center, scale, resolution, eps, verbose), width)
    points = (_unpack(corners, width) / resolution - .5) * scale + center
    distances = _distances(bvh, points) - eps
    del points
    result, triangles = _surface(cells, corners, distances, width, center, scale)
    del cells, corners, distances
    if project_back:
        _, ids, uvw = bvh.unsigned_distance(result, return_uvw=True)
        if (ids.shape != (len(result),) or ids.dtype != mx.int32
                or uvw is None or uvw.shape != result.shape
                or not mx.all((ids >= 0) & (ids < len(faces))).item()
                or not mx.all(mx.isfinite(uvw)).item()):
            raise RuntimeError("invalid projection hits on the original surface")
        projected = mx.sum(vertices[faces[ids]] * uvw[:, :, None], axis=1)
        result = result - project_back * (result - projected)
    return result, triangles
