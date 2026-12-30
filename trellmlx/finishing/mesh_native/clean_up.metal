// Adapted from pedronaugusto/mtlmesh 4a46faa, MIT. See LICENSE.
// Clean-up kernels: degenerate faces, duplicate detection, hole filling, orientation
#include <metal_stdlib>
using namespace metal;
#include "dtypes.metal"

// Sort vertices within each face for duplicate detection

// Mark first face in each group of sorted duplicates

// Mark degenerate faces (duplicate verts or too thin)
kernel void mark_degenerate_faces_kernel(
    device const packed_float3* vertices [[buffer(0)]],
    device const packed_int3* faces [[buffer(1)]],
    constant float& abs_thresh [[buffer(2)]],
    constant float& rel_thresh [[buffer(3)]],
    constant int& F [[buffer(4)]],
    device uint8_t* face_mask [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= (uint)F) return;
    int3 face = to_int3(faces[tid]);

    if (face.x == face.y || face.y == face.z || face.z == face.x) {
        face_mask[tid] = 0; return;
    }

    Vec3f v0 = Vec3f(float3(vertices[face.x]));
    Vec3f v1 = Vec3f(float3(vertices[face.y]));
    Vec3f v2 = Vec3f(float3(vertices[face.z]));
    Vec3f e0 = v1 - v0, e1 = v2 - v1, e2 = v0 - v2;
    float max_edge = max(max(e0.norm(), e1.norm()), e2.norm());
    float area = e0.cross(e1).norm() * 0.5f;
    float thresh = min(rel_thresh * max_edge * max_edge, abs_thresh);
    face_mask[tid] = (area < thresh) ? 0 : 1;
}

// Mark non-manifold faces for removal

// Compute boundary edge lengths
kernel void compute_loop_boundary_lengths_kernel(
    device const packed_float3* vertices [[buffer(0)]],
    device const ulong* edges [[buffer(1)]],
    device const int* loop_boundaries [[buffer(2)]],
    constant int& E [[buffer(3)]],
    device float* lengths [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= (uint)E) return;
    ulong edge = edges[loop_boundaries[tid]];
    int e0 = int(edge & 0xFFFFFFFF);
    int e1 = int(edge >> 32);
    Vec3f v0 = Vec3f(float3(vertices[e0]));
    Vec3f v1 = Vec3f(float3(vertices[e1]));
    lengths[tid] = (v1 - v0).norm();
}

// Compute midpoints for hole filling
kernel void compute_loop_boundary_midpoints_kernel(
    device const packed_float3* vertices [[buffer(0)]],
    device const ulong* edges [[buffer(1)]],
    device const int* loop_boundaries [[buffer(2)]],
    constant int& E [[buffer(3)]],
    device packed_float3* midpoints [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= (uint)E) return;
    ulong edge = edges[loop_boundaries[tid]];
    int e0 = int(edge & 0xFFFFFFFF);
    int e1 = int(edge >> 32);
    Vec3f v0 = Vec3f(float3(vertices[e0]));
    Vec3f v1 = Vec3f(float3(vertices[e1]));
    Vec3f mid = (v0 + v1) * 0.5f;
    midpoints[tid] = packed_float3(mid.to_float3());
}

// Connect loop edges to new center vertex for hole filling

// Get flip flags for face orientation unification

// Hook edges with orientation tracking for unify_face_orientations

// Compress with orientation

// Flip faces based on orientation flags

// Construct vertex adjacency pairs for non-manifold repair

// Index vertices by face index for non-manifold repair

// Copy int array to packed_int3 array
