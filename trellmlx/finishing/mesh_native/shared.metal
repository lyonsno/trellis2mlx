// Adapted from pedronaugusto/mtlmesh 4a46faa, MIT. See LICENSE.
// Utility compute kernels
#include <metal_stdlib>
using namespace metal;
#include "dtypes.metal"

// Cast kernel: int -> float

// Cast kernel: float -> int

// Compare kernel: less-than, output flag 1 if value < threshold

// Compare kernel: greater-than-or-equal, output flag 1 if value >= threshold

// In-place division: a[i] = a[i] / float(b[i])
// Operates on packed_float3 (Vec3f) divided by int count — used in fill_holes centroid

// In-place division: a[i] = a[i] / float(b[i]) for float arrays

// Get diff kernel: mark transitions in sorted array (used by compress_ids)
// ids_diff[tid] = 1 if this is the last element or ids_sorted[tid] != ids_sorted[tid+1]

// Copy Vec3f (16-byte aligned with padding) to packed_float3 (12-byte packed)
// Used in fill_holes to copy computed center vertices into vertex buffer

// Fill float kernel

// Fill uint kernel (used for propagated_cost_vals initialization)

// Union-Find: Hook edges
kernel void hook_edges_kernel(
    device const int2* adj [[buffer(0)]],
    constant int& M [[buffer(1)]],
    device atomic_int* conn_comp_ids [[buffer(2)]],
    device atomic_int* end_flag [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= (uint)M) return;

    int f0 = adj[tid].x;
    int f1 = adj[tid].y;

    // Find roots
    int root0 = atomic_load_explicit(&conn_comp_ids[f0], memory_order_relaxed);
    while (root0 != atomic_load_explicit(&conn_comp_ids[root0], memory_order_relaxed)) {
        root0 = atomic_load_explicit(&conn_comp_ids[root0], memory_order_relaxed);
    }
    int root1 = atomic_load_explicit(&conn_comp_ids[f1], memory_order_relaxed);
    while (root1 != atomic_load_explicit(&conn_comp_ids[root1], memory_order_relaxed)) {
        root1 = atomic_load_explicit(&conn_comp_ids[root1], memory_order_relaxed);
    }

    if (root0 == root1) return;

    int high = max(root0, root1);
    int low = min(root0, root1);
    atomic_fetch_min_explicit(&conn_comp_ids[high], low, memory_order_relaxed);
    atomic_store_explicit(end_flag, 0, memory_order_relaxed);
}

// Union-Find: Compress components (path compression)
kernel void compress_components_kernel(
    device atomic_int* conn_comp_ids [[buffer(0)]],
    constant int& F [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= (uint)F) return;

    int p = atomic_load_explicit(&conn_comp_ids[tid], memory_order_relaxed);
    while (p != atomic_load_explicit(&conn_comp_ids[p], memory_order_relaxed)) {
        p = atomic_load_explicit(&conn_comp_ids[p], memory_order_relaxed);
    }
    atomic_store_explicit(&conn_comp_ids[tid], p, memory_order_relaxed);
}

// Remap faces after vertex compaction

// Set vertex as referenced

// Compress vertices using prefix sum map

// Compress faces using prefix sum map
