"""Closest points on the original surface for reconstruction and texture transfer.

BVH4 and Metal queries adapted from pedronaugusto/mtlbvh 011896c
(src/bvh_build.cpp and src/metal/bvh.metal, MIT, see bvh_native/LICENSE.txt).
A native CPU partition builds the tree once. MLX dispatches all queries on Metal.
"""
from __future__ import annotations

import ctypes
from functools import cache

import mlx.core as mx
import numpy as np

from ._build import native_library


# A four-way split needs at most 1 + 3 * depth stack entries. Use the upstream
# 64-slot correction and explicitly reject any overflow instead of losing nodes.
_STACK_SIZE = 64

_HEADER = r"""
struct BvhTriangle {
    packed_float3 a, b, c;
    int face;
};
struct BvhNode {
    packed_float3 lo, hi;
    int first, end;
};
static_assert(sizeof(BvhTriangle) == 40 && sizeof(BvhNode) == 32, "packed BVH ABI");

inline float box_distance_sq(device const BvhNode& box, float3 p) {
    float3 d = max(float3(box.lo) - p, max(p - float3(box.hi), float3(0)));
    return dot(d, d);
}

inline float3 edge_delta(float3 edge, float3 offset) {
    float length_sq = dot(edge, edge);
    float t = length_sq > 0 ? clamp(dot(edge, offset) / length_sq, 0.f, 1.f) : 0.f;
    return t * edge - offset;
}

// Delta vectors from the query to the three clamped segment projections.
inline float3 closest_edge_delta(float3 a, float3 b, float3 c, float3 p) {
    float3 e1 = edge_delta(b - a, p - a);
    float3 e2 = edge_delta(c - b, p - b);
    float3 e3 = edge_delta(a - c, p - c);
    float d1 = dot(e1, e1), d2 = dot(e2, e2), d3 = dot(e3, e3);
    return d1 <= min(d2, d3) ? e1 : (d2 <= d3 ? e2 : e3);
}

inline float triangle_distance_sq(float3 a, float3 b, float3 c, float3 p) {
    float3 n = cross(b - a, a - c);
    float area_sq = dot(n, n);
    if (area_sq > 0.f && dot(cross(b - a, n), p - a) >= 0.f &&
            dot(cross(c - b, n), p - b) >= 0.f &&
            dot(cross(a - c, n), p - c) >= 0.f) {
        float d = dot(n, p - a);
        return d * d / area_sq;
    }
    float3 delta = closest_edge_delta(a, b, c, p);
    return dot(delta, delta);
}

// Keep the source's small-area transfer convention separate from its UDF.
inline float3 source_weights(float3 a, float3 b, float3 c, float3 p) {
    float3 ab = b - a, ac = c - a;
    float d00 = dot(ab, ab), d01 = dot(ab, ac), d11 = dot(ac, ac);
    float denom = d00 * d11 - d01 * d01;
    // Also test the cross product directly: cancellation in the Gram
    // determinant alone can miss a nearly collinear face.
    float3 n = cross(ab, ac);
    if (denom < 1e-12f || dot(n, n) < 1e-12f) return float3(1.f / 3.f);

    float3 normal = normalize(n);
    float3 cp = p - dot(normal, p - a) * normal;
    float3 u = cross(b - cp, c - cp);
    float3 v = cross(c - cp, a - cp);
    float3 w = cross(a - cp, b - cp);
    // On an extension of BC, u can vanish with v and w opposed.
    if (dot(u, v) < 0.f || dot(u, w) < 0.f || dot(v, w) < 0.f)
        cp += closest_edge_delta(a, b, c, cp);
    float d20 = dot(cp - a, ab), d21 = dot(cp - a, ac);
    float y = (d11 * d20 - d01 * d21) / denom;
    float z = (d00 * d21 - d01 * d20) / denom;
    return float3(1.f - y - z, y, z);
}

struct BvhChild { float distance_sq; int index; };

inline void order_children(thread BvhChild& a, thread BvhChild& b) {
    if (a.distance_sq < b.distance_sq) {
        BvhChild tmp = a; a = b; b = tmp;
    }
}
"""

_QUERY = r"""
    uint q = thread_position_in_grid.x;
    auto nodes = reinterpret_cast<device const BvhNode*>(node_words);
    auto tris = reinterpret_cast<device const BvhTriangle*>(triangle_words);
    float3 p = float3(positions[3ul*q], positions[3ul*q+1], positions[3ul*q+2]);
    if (!all(isfinite(p))) { face_ids[q] = -2; return; }

    int stack[STACK_SIZE];
    stack[0] = 0;
    int size = 1;
    float best = FLT_MAX;
    int hit = -1;
    while (size) {
        device const BvhNode& node = nodes[stack[--size]];
        if (box_distance_sq(node, p) > best) continue;
        if (node.first < 0) {
            for (int i = -node.first - 1; i < node.end; ++i) {
                device const BvhTriangle& t = tris[i];
                float d = triangle_distance_sq(t.a, t.b, t.c, p);
                if (d <= best) { best = d; hit = i; }
            }
        } else {
            // Put nearer nodes on top so their hits prune farther subtrees.
            BvhChild children[4];
            for (int i = 0; i < 4; ++i) {
                int idx = node.first + i;
                children[i] = {box_distance_sq(nodes[idx], p), idx};
            }
            order_children(children[0], children[2]);
            order_children(children[1], children[3]);
            order_children(children[0], children[1]);
            order_children(children[2], children[3]);
            order_children(children[1], children[2]);
            for (int i = 0; i < 4; ++i) {
                if (children[i].distance_sq <= best) {
                    if (size == STACK_SIZE) { face_ids[q] = -3; return; }
                    stack[size++] = children[i].index;
                }
            }
        }
    }
    if (hit < 0 || !isfinite(best)) { face_ids[q] = -1; return; }
    distances[q] = sqrt(best);
    device const BvhTriangle& t = tris[hit];
    face_ids[q] = t.face;
"""

_WEIGHTS = r"""
    float3 weights = source_weights(t.a, t.b, t.c, p);
    if (!all(isfinite(weights))) { face_ids[q] = -1; return; }
    uvw[3ul*q] = weights.x;
    uvw[3ul*q+1] = weights.y;
    uvw[3ul*q+2] = weights.z;
"""


@cache
def _kernel(return_uvw):
    return mx.fast.metal_kernel(
        name="trellis_bvh_project" if return_uvw else "trellis_bvh_distance",
        input_names=["positions", "node_words", "triangle_words"],
        output_names=["distances", "face_ids"] + (["uvw"] if return_uvw else []),
        header=_HEADER, source=_QUERY + (_WEIGHTS if return_uvw else ""),
    )


def _check_array(array, name, dtype):
    if not isinstance(array, mx.array) or array.dtype != dtype:
        raise ValueError(f"{name} must be an MLX {dtype} array")
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3)")


def _builder():
    return native_library("bvh_native", ("bvh_build.cpp",)).trellis_build_bvh


class BVH:
    """Four-way hierarchy with original int32 face IDs and float32 coordinates."""

    def __init__(self, vertices: mx.array, faces: mx.array):
        _check_array(vertices, "vertices", mx.float32)
        _check_array(faces, "faces", mx.int32)
        count = len(faces)
        if not count or not len(vertices):
            raise ValueError("empty BVH mesh")
        if count > np.iinfo(np.int32).max:
            raise ValueError("BVH triangle count exceeds int32 indexing")
        mx.eval(vertices, faces)
        v, f = np.ascontiguousarray(vertices), np.ascontiguousarray(faces)
        if not np.isfinite(v).all():
            raise ValueError("BVH vertices must be finite")
        if f.min() < 0 or f.max() >= len(v):
            raise ValueError("BVH face indices outside vertex array")

        build = _builder()
        words = np.ctypeslib.ndpointer(np.uint32, ndim=2, flags="C_CONTIGUOUS")
        build.argtypes = [np.ctypeslib.ndpointer(np.float32, ndim=2, flags="C_CONTIGUOUS"),
                          np.ctypeslib.ndpointer(np.int32, ndim=2, flags="C_CONTIGUOUS"),
                          ctypes.c_int, words, words]
        build.restype = ctypes.c_int
        triangles = np.empty((count, 10), dtype=np.uint32)
        nodes = np.empty((count, 8), dtype=np.uint32)
        used = build(v, f, count, triangles, nodes)
        self._nodes = mx.array(nodes[:used])
        self._triangles = mx.array(triangles)

    def unsigned_distance(self, positions: mx.array, return_uvw: bool = False):
        """Return distances, original face IDs, and optionally source weights."""
        _check_array(positions, "positions", mx.float32)
        n = len(positions)
        if not n:
            return mx.zeros((0,)), mx.zeros((0,), mx.int32), positions if return_uvw else None
        result = _kernel(return_uvw)(
            inputs=[positions, self._nodes, self._triangles],
            output_shapes=[(n,), (n,)] + ([(n, 3)] if return_uvw else []),
            output_dtypes=[mx.float32, mx.int32] + ([mx.float32] if return_uvw else []),
            template=[("STACK_SIZE", _STACK_SIZE)],
            grid=(n, 1, 1), threadgroup=(128, 1, 1), stream=mx.gpu,
        )
        # Only the error reduction crosses to the host. Never expose a failed
        # hit as a negative index that the transfer could silently wrap.
        status = mx.min(result[1]).item()
        if status == -3:
            raise RuntimeError("BVH traversal stack overflow")
        if status == -2:
            raise ValueError("BVH query positions must be finite")
        if status < 0:
            raise RuntimeError("BVH query found no finite surface hit")
        return result[0], result[1], result[2] if return_uvw else None
