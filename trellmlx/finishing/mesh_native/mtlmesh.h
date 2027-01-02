// Adapted from pedronaugusto/mtlmesh 4a46faa, MIT. See LICENSE.
// MtlMesh: Pure Metal mesh processing class
// All GPU data lives in id<MTLBuffer> with StorageModeShared.

#pragma once

#import <Metal/Metal.h>
#include <tuple>
#include <vector>
#include <string>
#include <cstring>
#import "metal_context.h"
#import "metal_primitives.h"

namespace mtlmesh {

class MtlMesh {
public:
    id<MTLBuffer> vertex_exposure = nil;
    int span_vertices = -1;  // -1 until tested, then the number marked before collapse
    // Core geometry
    id<MTLBuffer> vertices;        // V * 12 bytes (packed_float3, 12-byte stride)
    id<MTLBuffer> faces;           // F * 12 bytes (packed_int3, 12-byte stride)
    int num_verts = 0;
    int num_fcs = 0;

    // Geometric properties
    id<MTLBuffer> face_areas;      // F * 4 (float)
    id<MTLBuffer> face_normals;    // F * 12 (packed_float3)
    id<MTLBuffer> vertex_normals;  // V * 12 (packed_float3)

    // Connectivity — edges
    id<MTLBuffer> edges;           // E * 8 (uint64_t: min<<32|max)
    id<MTLBuffer> edge2face_cnt;   // E * 4 (int)
    id<MTLBuffer> edge2face_offset;// (E+1) * 4 (int)
    id<MTLBuffer> edge2face;       // variable * 4 (int)
    id<MTLBuffer> face2edge;       // F * 16 (Metal int3, 16-byte stride)
    int num_edges_ = 0;

    // Connectivity — boundaries
    id<MTLBuffer> boundaries;      // B * 4 (int, edge indices)
    id<MTLBuffer> vert_is_boundary;// V * 1 (uint8_t)
    id<MTLBuffer> vert_is_manifold;// V * 1 (uint8_t)
    int num_boundaries_ = 0;

    // Connectivity — vertex-face adjacency
    id<MTLBuffer> vert2face;       // variable * 4 (int)
    id<MTLBuffer> vert2face_cnt;   // (V+1) * 4 (int)
    id<MTLBuffer> vert2face_offset;// (V+1) * 4 (int)

    // Connectivity — vertex-edge adjacency
    id<MTLBuffer> vert2edge;       // variable * 4 (int)
    id<MTLBuffer> vert2edge_cnt;   // (V+1) * 4 (int)
    id<MTLBuffer> vert2edge_offset;// (V+1) * 4 (int)

    // Connectivity — vertex-boundary adjacency
    id<MTLBuffer> vert2bound;      // variable * 4 (int)
    id<MTLBuffer> vert2bound_cnt;  // (V+1) * 4 (int)
    id<MTLBuffer> vert2bound_offset;// (V+1) * 4 (int)

    // Connectivity — manifold adjacency
    id<MTLBuffer> manifold_face_adj;   // M * 8 (int2)
    id<MTLBuffer> manifold_bound_adj;  // MBV * 8 (int2)
    int num_manifold_edges_ = 0;
    int num_manifold_bound_verts_ = 0;

    // Connected components
    id<MTLBuffer> conn_comp_ids;       // F * 4 (int)
    id<MTLBuffer> bound_conn_comp_ids; // B * 4 (int)
    id<MTLBuffer> loop_boundaries;     // L * 4 (int)
    id<MTLBuffer> loop_boundaries_offset; // (nloops+1) * 4 (int)
    int num_conn_comps = 0;
    int num_bound_conn_comps = 0;
    int num_bound_loops = 0;
    int num_loop_boundaries_ = 0;

    // Atlasing
    int atlas_num_charts = 0;
    id<MTLBuffer> atlas_chart_ids;
    id<MTLBuffer> atlas_chart_vertex_map;
    id<MTLBuffer> atlas_chart_faces;       // packed_int3 (12 bytes)
    id<MTLBuffer> atlas_chart_faces_offset;
    id<MTLBuffer> atlas_chart_vertex_offset;

    MtlMesh();
    ~MtlMesh();

    void clear_cache();

    // Geometry
    void compute_face_areas();
    void compute_face_normals();
    void compute_vertex_normals();

    // Connectivity
    void get_vertex_face_adjacency();
    void get_edges();
    void get_edge_face_adjacency();
    void get_vertex_edge_adjacency();
    void get_boundary_info();
    void get_vertex_boundary_adjacency();
    void get_vertex_is_manifold();
    void get_manifold_face_adjacency();
    void get_manifold_boundary_adjacency();
    void get_boundary_connected_components();
    void get_boundary_loops();

    // Cleanup
    void remove_degenerate_faces(float abs_thresh, float rel_thresh);
    void fill_holes(float max_hole_perimeter);

    // Simplification
    std::tuple<int, int> simplify_step(float lambda_edge_length, float lambda_skinny, float threshold, bool timing = false);

    // Atlasing
    void compute_charts(float threshold_cone_half_angle_rad, int refine_iterations,
                        int global_iterations, float smooth_strength,
                        float area_penalty_weight, float perimeter_area_ratio_weight);

private:
    id<MTLDevice> dev_;

    // Buffer helpers
    id<MTLBuffer> alloc(size_t bytes);
    id<MTLBuffer> alloc_zero(size_t bytes);

    // Helpers: compress IDs and union-find
    int compress_ids(id<MTLBuffer> ids, int N);
    void hook_and_compress(id<MTLBuffer> adj, int M, id<MTLBuffer> comp_ids, int N);
};

} // namespace mtlmesh
