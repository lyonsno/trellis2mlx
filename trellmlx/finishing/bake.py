"""UV-space appearance transfer for the MLX remesh finisher.

The reference Metal bake uses a hardware rasterizer and sparse voxel-centre
interpolation. The preview texture baker has different edge and missing-voxel
rules. Keep this route independent so those preview semantics stay intact.
"""
import mlx.core as mx
import numpy as np


# The reference rasterizer snaps vertices to 1/256 pixel for both coverage
# and interpolation. Full-atlas edge products need more than 32 bits.
_TRIANGLE = """
template <typename P> inline int2 screen(P uv, int vid, int size) {
    float2 p(uv[2 * vid], uv[2 * vid + 1]);
    return int2(floor(p * float(size * 256) + 0.5f));
}

inline long edge(int2 a, int2 b, int2 p) {
    int2 d = b - a, q = p - a;
    return long(d.x) * q.y - long(d.y) * q.x;
}

inline bool inside(int2 a, int2 b, int2 p) {
    long e = edge(a, b, p);
    bool topLeft = b.y < a.y || (b.y == a.y && b.x > a.x);
    return e > 0 || (e == 0 && topLeft);
}
"""

# At equal depth the observed Metal build keeps the last face. Atomic max
# also implements the original exporter's later-batch overwrite in one pass.
_COVERAGE = mx.fast.metal_kernel(
    name="trellis_uv_coverage", input_names=["uv", "faces", "size"],
    output_names=["owners"], atomic_outputs=True, header=_TRIANGLE,
    source="""
    uint t = thread_position_in_grid.x;
    uint f = t / 32;
    int n = size;
    int2 a = screen(uv, faces[3*f], n);
    int2 b = screen(uv, faces[3*f+1], n);
    int2 c = screen(uv, faces[3*f+2], n);
    long area = edge(a, b, c);
    if (!area) return;
    if (area < 0) { int2 tmp = b; b = c; c = tmp; }
    int2 lo = max(min(a, min(b, c)) >> 8, int2(0));
    int2 hi = min(max(a, max(b, c)) >> 8, int2(n - 1));
    if (any(hi < lo)) return;
    uint width = hi.x - lo.x + 1;
    uint count = width * (hi.y - lo.y + 1);
    for (uint i = t % 32; i < count; i += 32) {
        int2 xy = lo + int2(i % width, i / width);
        int2 p = xy * 256 + 128;
        if (inside(a, b, p) && inside(b, c, p) && inside(c, a, p))
            atomic_fetch_max_explicit(&owners[xy.y * n + xy.x], f + 1, memory_order_relaxed);
    }
    """)

_INTERPOLATE = mx.fast.metal_kernel(
    name="trellis_uv_interpolate", input_names=["uv", "faces", "verts", "owners", "pixels"],
    output_names=["positions"], header=_TRIANGLE, source="""
    uint i = thread_position_in_grid.x;
    uint pix = pixels[i], f = owners[pix] - 1;
    int n = owners_shape[1];
    int2 p = int2(pix % n, pix / n) * 256 + 128;
    int x = faces[3*f], y = faces[3*f+1], z = faces[3*f+2];
    int2 a = screen(uv, x, n), b = screen(uv, y, n), c = screen(uv, z, n);
    float inv = 1.0f / float(edge(a, b, c));
    float u = float(edge(b, c, p)) * inv;
    float v = float(edge(c, a, p)) * inv;
    for (uint k = 0; k < 3; ++k)
        positions[3*i+k] = u * verts[3*x+k] + v * verts[3*y+k] + (1-u-v) * verts[3*z+k];
    """)


def _rasterize(uv, faces, size):
    """Return 1-based face ids, or zero for an uncovered texel."""
    if not len(faces):
        raise RuntimeError("Metal UV rasterizer produced no covered texels")
    if (not mx.all(mx.isfinite(uv)).item() or
            not mx.all((faces >= 0) & (faces < len(uv))).item()):
        raise ValueError("invalid UV coordinates or triangle indices")
    return _COVERAGE(
        inputs=[uv, faces, mx.array(size)], output_shapes=[(size, size)],
        output_dtypes=[mx.uint32], init_value=0, grid=(32 * len(faces), 1, 1),
        threadgroup=(128, 1, 1))[0]


_HASH = """
template <typename P> inline int3 voxel(P coords, uint i) {
    return int3(coords[3*i], coords[3*i+1], coords[3*i+2]);
}

inline uint slot(int3 p, uint mask) {
    uint3 q = uint3(p) * uint3(73856093u, 19349663u, 83492791u);
    return (q.x ^ q.y ^ q.z) & mask;
}
"""

_INDEX = mx.fast.metal_kernel(
    name="trellis_bake_index", input_names=["coords", "mask"],
    output_names=["slots"], atomic_outputs=True, header=_HASH, source="""
    uint row = thread_position_in_grid.x;
    uint s = slot(voxel(coords, row), mask);
    while (true) {
        uint old = 0;
        if (atomic_compare_exchange_weak_explicit(&slots[s], &old, row + 1,
                memory_order_relaxed, memory_order_relaxed)) return;
        if (old) s = (s + 1) & mask;
    }
    """)

_TRILINEAR = mx.fast.metal_kernel(
    name="trellis_bake_sample", input_names=["points", "coords", "attrs", "slots", "size"],
    output_names=["sampled"], header=_HASH, source="""
    uint i = thread_position_in_grid.x;
    float3 xyz(points[3*i], points[3*i+1], points[3*i+2]);
    float3 q = (xyz + 0.5f) * float(size);
    int3 base = int3(floor(q - 0.5f));
    uint mask = slots_shape[0] - 1;
    uint rows[8];
    float weights[8], total = 0;
    uint hits = 0;
    for (uint j = 0; j < 8; ++j) {
        int3 p = base + int3(j & 1, (j >> 1) & 1, j >> 2);
        if (any(p < 0) || any(p >= size)) continue;
        uint s = slot(p, mask);
        while (slots[s]) {
            uint row = slots[s] - 1;
            if (all(voxel(coords, row) == p)) {
                float3 w = 1.0f - abs(q - float3(p) - 0.5f);
                rows[hits] = row;
                weights[hits] = w.x * w.y * w.z;
                total += weights[hits++];
                break;
            }
            s = (s + 1) & mask;
        }
    }
    float norm = total < 1e-12f ? 0.0f : 1.0f / total;
    for (uint k = 0; k < 6; ++k) {
        float value = 0;
        for (uint j = 0; j < hits; ++j)
            value += attrs[6 * rows[j] + k] * (weights[j] * norm);
        sampled[6*i+k] = value;
    }
    """)


def _sample(positions, coords, attrs, grid_size):
    """Use a half-full sparse table. No occupied support gives all zeros."""
    if attrs.shape != (len(coords), 6) or coords.shape != (len(coords), 3):
        raise ValueError("expected matching [N, 3] coordinates and [N, 6] attributes")
    if not len(coords):
        return mx.zeros((len(positions), 6))
    capacity = 1 << (2 * len(coords) - 1).bit_length()
    slots = _INDEX(inputs=[coords, mx.array(capacity - 1, mx.uint32)],
                   output_shapes=[(capacity,)], output_dtypes=[mx.uint32],
                   init_value=0, grid=(len(coords), 1, 1), threadgroup=(128, 1, 1))[0]
    return _TRILINEAR(
        inputs=[positions, coords, attrs, slots, mx.array(grid_size)],
        output_shapes=[(len(positions), 6)], output_dtypes=[mx.float32],
        grid=(len(positions), 1, 1), threadgroup=(128, 1, 1))[0]


def bake(out_v, out_f, uv, original_v, original_f, bvh, attrs, coords, *,
         grid_size, texture_size, phase=None):
    """Return float32 PBR texels and a UV coverage mask before inpainting."""
    if grid_size <= 0 or texture_size <= 0:
        raise ValueError("grid and texture sizes must be positive")
    if uv.shape != (len(out_v), 2) or out_v.shape[1:] != (3,) or out_f.shape[1:] != (3,):
        raise ValueError("invalid UV mesh shape")
    notify = phase or (lambda name: None)
    notify("raster")
    owners = _rasterize(uv, out_f, texture_size)
    mask = owners > 0
    # MLX lacks boolean indexing. Compact the mask once in scanline order.
    pixels = mx.array(np.flatnonzero(np.asarray(mask)), dtype=mx.uint32)
    count = len(pixels)
    if not count:
        raise RuntimeError("Metal UV rasterizer produced no covered texels")

    notify("original_surface_transfer")
    positions = _INTERPOLATE(
        inputs=[uv, out_f, out_v, owners, pixels], output_shapes=[(count, 3)],
        output_dtypes=[mx.float32], grid=(count, 1, 1), threadgroup=(128, 1, 1))[0]
    distances, ids, bary = bvh.unsigned_distance(positions, return_uvw=True)
    if (distances.shape != (count,) or ids.shape != (count,) or bary.shape != (count, 3)
            or not mx.all((ids >= 0) & (ids < len(original_f)) & mx.isfinite(distances)
                          & mx.all(mx.isfinite(bary), axis=-1)).item()):
        raise RuntimeError("incomplete or invalid original-surface BVH hits")
    surface = mx.sum(original_v[original_f[ids]] * bary[..., None], axis=1)
    mx.eval(surface)

    notify("attribute_sample")
    samples = _sample(surface, coords, attrs, grid_size)
    if not mx.all(mx.isfinite(samples)).item():
        raise RuntimeError("nonfinite baked texture")
    texels = mx.zeros((texture_size * texture_size, 6), dtype=mx.float32)
    texels[pixels] = samples
    return texels.reshape(texture_size, texture_size, 6), mask
