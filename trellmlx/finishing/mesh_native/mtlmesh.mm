// Adapted from pedronaugusto/mtlmesh 4a46faa, MIT. See LICENSE.
// MtlMesh implementation — pure Metal compute shaders + MetalPrimitives
#import "mtlmesh.h"
#include <unistd.h>
#include <cstdlib>
#include <string>

namespace mtlmesh {

// ========== Shorthand ==========
#define CTX   MetalContext::instance()
#define PRIMS MetalPrimitives::instance()

template<typename T> static inline T* PTR(id<MTLBuffer> buf) { return (T*)[buf contents]; }

// Apple7/8 (M1/M2) lack the 64-bit atomic_min used by propagate_cost_kernel and
// the native float atomics used by get_chart_edge_cnt_kernel_native, so those
// GPUs take emulated fallbacks. The fallbacks are therefore dead code on
// Apple9+, i.e. exactly the machines most likely to run the test suite.
// MTLMESH_FORCE_LEGACY_ATOMICS=1 forces the fallback path on any GPU so the
// M1/M2 code is reachable in CI and in local parity tests. It only ever selects
// a *more* conservative kernel, so it is safe to set anywhere.
static bool force_legacy_atomics() {
    static const bool forced = [] {
        const char* e = std::getenv("MTLMESH_FORCE_LEGACY_ATOMICS");
        return e && *e && std::string(e) != "0";
    }();
    return forced;
}

static const char* chart_edge_count_kernel_name(id<MTLDevice> device) {
    if (!force_legacy_atomics()) {
        if (@available(macOS 14.0, *)) {
            if ([device supportsFamily:MTLGPUFamilyApple9]) {
                return "get_chart_edge_cnt_kernel_native";
            }
        }
    }
    return "get_chart_edge_cnt_kernel";
}

static const char* simplify_propagate_kernel_name(id<MTLDevice> device) {
    if (!force_legacy_atomics()) {
        if (@available(macOS 14.0, *)) {
            if ([device supportsFamily:MTLGPUFamilyApple9]) {
                return "propagate_cost_kernel";
            }
        }
    }
    return "propagate_cost_per_face_kernel";
}

// ========== Buffer helpers ==========

id<MTLBuffer> MtlMesh::alloc(size_t bytes) {
    return checked_buffer(dev_, bytes);
}

id<MTLBuffer> MtlMesh::alloc_zero(size_t bytes) {
    auto buf = alloc(bytes);
    memset([buf contents], 0, bytes);
    return buf;
}
// ========== Constructor / Destructor ==========

MtlMesh::MtlMesh() : dev_(CTX.device()) {}
MtlMesh::~MtlMesh() {}

void MtlMesh::clear_cache() {
    face_areas = face_normals = vertex_normals = nil;
    edges = edge2face_cnt = edge2face_offset = edge2face = face2edge = nil;
    boundaries = vert_is_boundary = vert_is_manifold = nil;
    vert2face = vert2face_cnt = vert2face_offset = nil;
    vert2edge = vert2edge_cnt = vert2edge_offset = nil;
    vert2bound = vert2bound_cnt = vert2bound_offset = nil;
    manifold_face_adj = manifold_bound_adj = nil;
    conn_comp_ids = bound_conn_comp_ids = nil;
    loop_boundaries = loop_boundaries_offset = nil;
    atlas_chart_ids = atlas_chart_vertex_map = atlas_chart_faces = nil;
    atlas_chart_faces_offset = atlas_chart_vertex_offset = nil;
    num_edges_ = num_boundaries_ = 0;
    num_manifold_edges_ = num_manifold_bound_verts_ = 0;
    num_conn_comps = num_bound_conn_comps = num_bound_loops = 0;
    num_loop_boundaries_ = 0;
    atlas_num_charts = 0;
}

// ========== Geometry ==========

void MtlMesh::compute_face_areas() {
    int F = num_fcs;
    face_areas = alloc(F * 4UL);
    CTX.dispatch("compute_face_areas_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:vertices offset:0 atIndex:0];
        [enc setBuffer:faces offset:0 atIndex:1];
        [enc setBytes:&F length:sizeof(int) atIndex:2];
        [enc setBuffer:face_areas offset:0 atIndex:3];
    }, F);
}

void MtlMesh::compute_face_normals() {
    int F = num_fcs;
    face_normals = alloc(F * 12UL);
    CTX.dispatch("compute_face_normals_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:vertices offset:0 atIndex:0];
        [enc setBuffer:faces offset:0 atIndex:1];
        [enc setBytes:&F length:sizeof(int) atIndex:2];
        [enc setBuffer:face_normals offset:0 atIndex:3];
    }, F);
}

void MtlMesh::compute_vertex_normals() {
    if (!vert2face) get_vertex_face_adjacency();
    int V = num_verts;
    vertex_normals = alloc(V * 12UL);
    CTX.dispatch("compute_vertex_normals_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:vertices offset:0 atIndex:0];
        [enc setBuffer:faces offset:0 atIndex:1];
        [enc setBuffer:vert2face offset:0 atIndex:2];
        [enc setBuffer:vert2face_offset offset:0 atIndex:3];
        [enc setBytes:&V length:sizeof(int) atIndex:4];
        [enc setBuffer:vertex_normals offset:0 atIndex:5];
    }, V);
}

// ========== Connectivity ==========

void MtlMesh::get_vertex_face_adjacency() {
    int V = num_verts, F = num_fcs;

    // Step 1: Count neighbor faces per vertex (atomics)
    vert2face_cnt = alloc_zero((V + 1) * 4UL);
    CTX.dispatch("get_neighbor_face_cnt_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:faces offset:0 atIndex:0];
        [enc setBytes:&F length:sizeof(int) atIndex:1];
        [enc setBuffer:vert2face_cnt offset:0 atIndex:2];
    }, F);

    // Step 2: Exclusive prefix sum → offsets
    vert2face_offset = alloc((V + 1) * 4UL);
    memcpy([vert2face_offset contents], [vert2face_cnt contents], (V + 1) * 4UL);
    PRIMS.exclusive_sum(vert2face_offset, V + 1);

    // Step 3: Read total
    int total = PTR<int>(vert2face_offset)[V];

    // Step 4: Fill adjacency (zero cnt for reuse as atomic counter)
    vert2face = alloc(total * 4UL);
    memset([vert2face_cnt contents], 0, (V + 1) * 4UL);
    CTX.dispatch("fill_neighbor_face_ids_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:faces offset:0 atIndex:0];
        [enc setBytes:&F length:sizeof(int) atIndex:1];
        [enc setBuffer:vert2face offset:0 atIndex:2];
        [enc setBuffer:vert2face_offset offset:0 atIndex:3];
        [enc setBuffer:vert2face_cnt offset:0 atIndex:4];
    }, F);
}

void MtlMesh::get_edges() {
    int F = num_fcs;

    // Step 1: Expand 3 edges per face
    auto all_edges = alloc(3 * F * 8UL);
    CTX.dispatch("expand_edges_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:faces offset:0 atIndex:0];
        [enc setBytes:&F length:sizeof(int) atIndex:1];
        [enc setBuffer:all_edges offset:0 atIndex:2];
    }, F);

    // Step 2: Sort edges (need key-value sort; values are dummy)
    auto dummy_vals = alloc(3 * F * 4UL);
    PRIMS.sort_pairs_uint64(all_edges, dummy_vals, 3 * F);

    // Step 3: Run-length encode for uint64 keys (CPU — RLE only supports int keys)
    auto unique_buf = alloc(3 * F * 8UL);
    auto counts_buf = alloc(3 * F * 4UL);
    auto* sk = PTR<uint64_t>(all_edges);
    auto* uk = PTR<uint64_t>(unique_buf);
    auto* cnt = PTR<int>(counts_buf);
    int E = 0;
    for (int i = 0; i < 3 * F; ) {
        uint64_t key = sk[i];
        int run = 1;
        while (i + run < 3 * F && sk[i + run] == key) run++;
        uk[E] = key;
        cnt[E] = run;
        E++;
        i += run;
    }

    edges = unique_buf;
    edge2face_cnt = counts_buf;
    num_edges_ = E;
}

void MtlMesh::get_edge_face_adjacency() {
    if (!edges) get_edges();
    if (!vert2face) get_vertex_face_adjacency();

    int E = num_edges_, F = num_fcs;

    // Build offset from counts via exclusive prefix sum
    edge2face_offset = alloc((E + 1) * 4UL);
    memcpy([edge2face_offset contents], [edge2face_cnt contents], E * 4UL);
    PTR<int>(edge2face_offset)[E] = 0;
    PRIMS.exclusive_sum(edge2face_offset, E + 1);

    int total = PTR<int>(edge2face_offset)[E];
    edge2face = alloc_zero(total * 4UL);
    face2edge = alloc_zero(F * 12UL);  // packed_int3 stride

    CTX.dispatch("get_edge_face_adjacency_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:faces offset:0 atIndex:0];
        [enc setBuffer:edges offset:0 atIndex:1];
        [enc setBuffer:edge2face_cnt offset:0 atIndex:2];
        [enc setBuffer:vert2face offset:0 atIndex:3];
        [enc setBuffer:vert2face_offset offset:0 atIndex:4];
        [enc setBuffer:edge2face_offset offset:0 atIndex:5];
        [enc setBytes:&E length:sizeof(int) atIndex:6];
        [enc setBuffer:edge2face offset:0 atIndex:7];
        [enc setBuffer:face2edge offset:0 atIndex:8];
    }, E);
}

void MtlMesh::get_vertex_edge_adjacency() {
    if (!edges) get_edges();
    int V = num_verts, E = num_edges_;

    // Step 1: Count edges per vertex
    vert2edge_cnt = alloc_zero((V + 1) * 4UL);
    CTX.dispatch("get_vertex_edge_cnt_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:edges offset:0 atIndex:0];
        [enc setBytes:&E length:sizeof(int) atIndex:1];
        [enc setBuffer:vert2edge_cnt offset:0 atIndex:2];
    }, E);

    // Step 2: Exclusive prefix sum
    vert2edge_offset = alloc((V + 1) * 4UL);
    memcpy([vert2edge_offset contents], [vert2edge_cnt contents], (V + 1) * 4UL);
    PRIMS.exclusive_sum(vert2edge_offset, V + 1);
    int total = PTR<int>(vert2edge_offset)[V];

    // Step 3: Fill (zero cnt for reuse)
    vert2edge = alloc(total * 4UL);
    memset([vert2edge_cnt contents], 0, (V + 1) * 4UL);
    CTX.dispatch("get_vertex_edge_adjacency_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:edges offset:0 atIndex:0];
        [enc setBytes:&E length:sizeof(int) atIndex:1];
        [enc setBuffer:vert2edge offset:0 atIndex:2];
        [enc setBuffer:vert2edge_offset offset:0 atIndex:3];
        [enc setBuffer:vert2edge_cnt offset:0 atIndex:4];
    }, E);
}

void MtlMesh::get_boundary_info() {
    if (!edges) get_edges();
    int V = num_verts, E = num_edges_;

    // Select edges where edge2face_cnt == 1 (CPU, zero-copy on Apple Silicon)
    auto* cnt = PTR<int>(edge2face_cnt);
    int B = 0;
    for (int i = 0; i < E; i++) if (cnt[i] == 1) B++;

    boundaries = alloc(B * 4UL);
    auto* bptr = PTR<int>(boundaries);
    int idx = 0;
    for (int i = 0; i < E; i++) if (cnt[i] == 1) bptr[idx++] = i;
    num_boundaries_ = B;

    // Set boundary vertices
    vert_is_boundary = alloc_zero(V);
    if (B > 0) {
        CTX.dispatch("set_boundary_vertex_kernel", [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:edges offset:0 atIndex:0];
            [enc setBuffer:boundaries offset:0 atIndex:1];
            [enc setBuffer:edge2face_cnt offset:0 atIndex:2];
            [enc setBytes:&B length:sizeof(int) atIndex:3];
            [enc setBuffer:vert_is_boundary offset:0 atIndex:4];
        }, B);
    }
}

void MtlMesh::get_vertex_boundary_adjacency() {
    if (!edges) get_edges();
    if (!boundaries) get_boundary_info();
    int V = num_verts, B = num_boundaries_;

    if (B == 0) {
        vert2bound_cnt = alloc_zero((V + 1) * 4UL);
        vert2bound_offset = alloc_zero((V + 1) * 4UL);
        return;
    }

    // Count
    vert2bound_cnt = alloc_zero((V + 1) * 4UL);
    CTX.dispatch("get_vertex_boundary_cnt_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:edges offset:0 atIndex:0];
        [enc setBuffer:boundaries offset:0 atIndex:1];
        [enc setBytes:&B length:sizeof(int) atIndex:2];
        [enc setBuffer:vert2bound_cnt offset:0 atIndex:3];
    }, B);

    // Exclusive prefix sum
    vert2bound_offset = alloc((V + 1) * 4UL);
    memcpy([vert2bound_offset contents], [vert2bound_cnt contents], (V + 1) * 4UL);
    PRIMS.exclusive_sum(vert2bound_offset, V + 1);
    int total = PTR<int>(vert2bound_offset)[V];

    // Fill
    vert2bound = alloc(total * 4UL);
    memset([vert2bound_cnt contents], 0, (V + 1) * 4UL);
    CTX.dispatch("get_vertex_boundary_adjacency_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:edges offset:0 atIndex:0];
        [enc setBuffer:boundaries offset:0 atIndex:1];
        [enc setBytes:&B length:sizeof(int) atIndex:2];
        [enc setBuffer:vert2bound offset:0 atIndex:3];
        [enc setBuffer:vert2bound_offset offset:0 atIndex:4];
        [enc setBuffer:vert2bound_cnt offset:0 atIndex:5];
    }, B);
}

void MtlMesh::get_vertex_is_manifold() {
    if (!vert2edge) get_vertex_edge_adjacency();
    if (!edge2face_cnt) get_edges();
    int V = num_verts;

    vert_is_manifold = alloc(V);
    memset([vert_is_manifold contents], 1, V);

    CTX.dispatch("get_vertex_is_manifold_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:vert2edge offset:0 atIndex:0];
        [enc setBuffer:vert2edge_offset offset:0 atIndex:1];
        [enc setBuffer:edge2face_cnt offset:0 atIndex:2];
        [enc setBytes:&V length:sizeof(int) atIndex:3];
        [enc setBuffer:vert_is_manifold offset:0 atIndex:4];
    }, V);
}

void MtlMesh::get_manifold_face_adjacency() {
    if (!edge2face) get_edge_face_adjacency();
    int E = num_edges_;

    // Select manifold edge indices (edge2face_cnt == 2) on CPU
    auto* cnt = PTR<int>(edge2face_cnt);
    int M = 0;
    for (int i = 0; i < E; i++) if (cnt[i] == 2) M++;

    auto manifold_edge_idx = alloc(M * 4UL);
    auto* mptr = PTR<int>(manifold_edge_idx);
    int idx = 0;
    for (int i = 0; i < E; i++) if (cnt[i] == 2) mptr[idx++] = i;
    num_manifold_edges_ = M;

    manifold_face_adj = alloc(M * 8UL);
    if (M > 0) {
        CTX.dispatch("set_manifold_face_adj_kernel", [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:manifold_edge_idx offset:0 atIndex:0];
            [enc setBuffer:edge2face offset:0 atIndex:1];
            [enc setBuffer:edge2face_offset offset:0 atIndex:2];
            [enc setBytes:&M length:sizeof(int) atIndex:3];
            [enc setBuffer:manifold_face_adj offset:0 atIndex:4];
        }, M);
    }
}

void MtlMesh::get_manifold_boundary_adjacency() {
    if (!vert2bound) get_vertex_boundary_adjacency();
    if (!vert_is_manifold) get_vertex_is_manifold();
    if (!vert_is_boundary) get_boundary_info();
    int V = num_verts;

    // Select manifold boundary vertices on CPU
    auto* mani = PTR<uint8_t>(vert_is_manifold);
    auto* bnd  = PTR<uint8_t>(vert_is_boundary);
    int MBV = 0;
    for (int i = 0; i < V; i++) if (mani[i] && bnd[i]) MBV++;

    auto mb_verts = alloc(MBV * 4UL);
    auto* mbptr = PTR<int>(mb_verts);
    int idx = 0;
    for (int i = 0; i < V; i++) if (mani[i] && bnd[i]) mbptr[idx++] = i;
    num_manifold_bound_verts_ = MBV;

    manifold_bound_adj = alloc(MBV * 8UL);
    if (MBV > 0) {
        CTX.dispatch("set_manifold_bound_adj_kernel", [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:mb_verts offset:0 atIndex:0];
            [enc setBuffer:vert2bound offset:0 atIndex:1];
            [enc setBuffer:vert2bound_offset offset:0 atIndex:2];
            [enc setBytes:&MBV length:sizeof(int) atIndex:3];
            [enc setBuffer:manifold_bound_adj offset:0 atIndex:4];
        }, MBV);
    }
}

// ========== Union-Find ==========

void MtlMesh::hook_and_compress(id<MTLBuffer> adj, int M, id<MTLBuffer> comp_ids, int N) {
    auto end_flag = alloc(4);

    while (true) {
        PTR<int>(end_flag)[0] = 1;

        CTX.dispatch("hook_edges_kernel", [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:adj offset:0 atIndex:0];
            [enc setBytes:&M length:sizeof(int) atIndex:1];
            [enc setBuffer:comp_ids offset:0 atIndex:2];
            [enc setBuffer:end_flag offset:0 atIndex:3];
        }, M);

        CTX.dispatch("compress_components_kernel", [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:comp_ids offset:0 atIndex:0];
            [enc setBytes:&N length:sizeof(int) atIndex:1];
        }, N);

        if (PTR<int>(end_flag)[0] == 1) break;
    }
}

int MtlMesh::compress_ids(id<MTLBuffer> ids, int N) {
    if (N == 0) return 0;

    // Sort with index tracking
    auto idx_buf = alloc(N * 4UL);
    auto* idx = PTR<int>(idx_buf);
    for (int i = 0; i < N; i++) idx[i] = i;

    auto ids_copy = alloc(N * 4UL);
    memcpy([ids_copy contents], [ids contents], N * 4UL);
    PRIMS.sort_pairs_int(ids_copy, idx_buf, N);

    // Mark transitions (CPU, zero-copy)
    auto* sorted = PTR<int>(ids_copy);
    auto trans_buf = alloc(N * 4UL);
    auto* trans = PTR<int>(trans_buf);
    trans[0] = 0;
    for (int i = 1; i < N; i++)
        trans[i] = (sorted[i] != sorted[i-1]) ? 1 : 0;

    // Inclusive prefix sum → compressed IDs in sorted order
    PRIMS.inclusive_sum(trans_buf, N);

    // Scatter back to original order (CPU)
    auto* result = PTR<int>(ids);
    for (int i = 0; i < N; i++)
        result[idx[i]] = trans[i];

    return trans[N-1] + 1;
}

// ========== Connected Components ==========

void MtlMesh::get_boundary_connected_components() {
    if (!manifold_bound_adj) get_manifold_boundary_adjacency();
    int B = num_boundaries_, MBV = num_manifold_bound_verts_;

    if (B == 0) { num_bound_conn_comps = 0; return; }

    bound_conn_comp_ids = alloc(B * 4UL);
    auto* cids = PTR<int>(bound_conn_comp_ids);
    for (int i = 0; i < B; i++) cids[i] = i;

    hook_and_compress(manifold_bound_adj, MBV, bound_conn_comp_ids, B);
    num_bound_conn_comps = compress_ids(bound_conn_comp_ids, B);
}

void MtlMesh::get_boundary_loops() {
    if (!bound_conn_comp_ids) get_boundary_connected_components();
    int B = num_boundaries_;

    if (B == 0 || num_bound_conn_comps == 0) { num_bound_loops = 0; return; }

    // Check which boundary components are loops
    auto is_loop = alloc(num_bound_conn_comps * 4UL);
    auto* lp = PTR<int>(is_loop);
    for (int i = 0; i < num_bound_conn_comps; i++) lp[i] = 1;

    CTX.dispatch("is_bound_conn_comp_loop_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:edges offset:0 atIndex:0];
        [enc setBuffer:boundaries offset:0 atIndex:1];
        [enc setBuffer:bound_conn_comp_ids offset:0 atIndex:2];
        [enc setBuffer:vert2bound offset:0 atIndex:3];
        [enc setBuffer:vert2bound_offset offset:0 atIndex:4];
        [enc setBytes:&B length:sizeof(int) atIndex:5];
        [enc setBuffer:is_loop offset:0 atIndex:6];
    }, B);

    // Count loops and gather loop boundaries (CPU)
    num_bound_loops = 0;
    for (int i = 0; i < num_bound_conn_comps; i++) if (lp[i]) num_bound_loops++;
    if (num_bound_loops == 0) return;

    // Sort boundaries by component ID, then filter loops
    auto sort_keys = alloc(B * 4UL);
    auto sort_vals = alloc(B * 4UL);
    memcpy([sort_keys contents], [bound_conn_comp_ids contents], B * 4UL);
    auto* sv = PTR<int>(sort_vals);
    auto* bp = PTR<int>(boundaries);
    for (int i = 0; i < B; i++) sv[i] = bp[i];
    PRIMS.sort_pairs_int(sort_keys, sort_vals, B);

    // Filter: keep only boundaries whose component is a loop
    auto* sk = PTR<int>(sort_keys);
    int total_loop_bounds = 0;
    for (int i = 0; i < B; i++) if (lp[sk[i]]) total_loop_bounds++;

    loop_boundaries = alloc(total_loop_bounds * 4UL);
    auto loop_comp_ids = alloc(total_loop_bounds * 4UL);
    auto* lb = PTR<int>(loop_boundaries);
    auto* lc = PTR<int>(loop_comp_ids);
    int idx = 0;
    for (int i = 0; i < B; i++) {
        if (lp[sk[i]]) {
            lb[idx] = PTR<int>(sort_vals)[i];
            lc[idx] = sk[i];
            idx++;
        }
    }
    num_loop_boundaries_ = total_loop_bounds;

    // RLE to get offsets per loop
    auto unique_buf = alloc(total_loop_bounds * 4UL);
    auto counts_buf = alloc(total_loop_bounds * 4UL);
    int nloops = PRIMS.run_length_encode(loop_comp_ids, unique_buf, counts_buf, total_loop_bounds);

    // Build offset array
    loop_boundaries_offset = alloc((nloops + 1) * 4UL);
    memcpy([loop_boundaries_offset contents], [counts_buf contents], nloops * 4UL);
    PTR<int>(loop_boundaries_offset)[nloops] = 0;
    PRIMS.exclusive_sum(loop_boundaries_offset, nloops + 1);

    num_bound_loops = nloops;
}

// ========== Cleanup ==========

void MtlMesh::remove_unreferenced_vertices() {
    int V = num_verts, F = num_fcs;

    // Mark referenced vertices (CPU)
    std::vector<uint8_t> ref(V, 0);
    auto* fp = PTR<int>(faces);
    for (int i = 0; i < F; i++) {
        int a = fp[i*3+0], b = fp[i*3+1], c = fp[i*3+2];
        MESH_CHECK(a >= 0 && a < V && b >= 0 && b < V && c >= 0 && c < V,
                    "remove_unreferenced_vertices: face ", i,
                    " has vertex index out of range (", a, ", ", b, ", ", c,
                    ") for V=", V);
        ref[a] = 1;
        ref[b] = 1;
        ref[c] = 1;
    }

    // Build remap
    std::vector<int> remap(V, -1);
    int new_V = 0;
    for (int i = 0; i < V; i++) {
        if (ref[i]) { remap[i] = new_V++; }
    }

    // Compact vertices
    auto new_verts = alloc(new_V * 12UL);
    auto* vsrc = PTR<float>(vertices);
    auto* vdst = PTR<float>(new_verts);
    for (int i = 0; i < V; i++) {
        if (ref[i]) {
            int j = remap[i];
            vdst[j*3+0] = vsrc[i*3+0];
            vdst[j*3+1] = vsrc[i*3+1];
            vdst[j*3+2] = vsrc[i*3+2];
        }
    }

    // Remap face indices
    for (int i = 0; i < F; i++) {
        fp[i*3+0] = remap[fp[i*3+0]];
        fp[i*3+1] = remap[fp[i*3+1]];
        fp[i*3+2] = remap[fp[i*3+2]];
    }

    vertices = new_verts;
    num_verts = new_V;
    clear_cache();
}

void MtlMesh::remove_degenerate_faces(float abs_thresh, float rel_thresh) {
    int F = num_fcs;

    // Use Metal kernel to mark faces
    auto mask = alloc(F);
    memset([mask contents], 1, F);

    CTX.dispatch("mark_degenerate_faces_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:vertices offset:0 atIndex:0];
        [enc setBuffer:faces offset:0 atIndex:1];
        [enc setBytes:&abs_thresh length:sizeof(float) atIndex:2];
        [enc setBytes:&rel_thresh length:sizeof(float) atIndex:3];
        [enc setBytes:&F length:sizeof(int) atIndex:4];
        [enc setBuffer:mask offset:0 atIndex:5];
    }, F);

    // Compact on CPU
    auto* mp = PTR<uint8_t>(mask);
    auto* fp = PTR<int>(faces);
    int new_F = 0;
    for (int i = 0; i < F; i++) if (mp[i]) new_F++;

    MESH_CHECK(new_F > 0, "charting removed every triangle");
    auto new_faces = alloc(new_F * 12UL);
    auto* dst = PTR<int>(new_faces);
    int idx = 0;
    for (int i = 0; i < F; i++) {
        if (mp[i]) {
            dst[idx*3+0] = fp[i*3+0];
            dst[idx*3+1] = fp[i*3+1];
            dst[idx*3+2] = fp[i*3+2];
            idx++;
        }
    }
    faces = new_faces;
    num_fcs = new_F;
    remove_unreferenced_vertices();
}

void MtlMesh::fill_holes(float max_hole_perimeter) {
    if (!loop_boundaries) get_boundary_loops();
    if (num_bound_loops == 0) return;

    int num_loops = num_bound_loops;
    int L = num_loop_boundaries_;

    // Compute boundary edge lengths
    auto lengths = alloc(L * 4UL);
    CTX.dispatch("compute_loop_boundary_lengths_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:vertices offset:0 atIndex:0];
        [enc setBuffer:edges offset:0 atIndex:1];
        [enc setBuffer:loop_boundaries offset:0 atIndex:2];
        [enc setBytes:&L length:sizeof(int) atIndex:3];
        [enc setBuffer:lengths offset:0 atIndex:4];
    }, L);

    // Segmented sum → perimeter per loop
    auto perimeters = alloc(num_loops * 4UL);
    PRIMS.segmented_sum_float(lengths, perimeters, loop_boundaries_offset, num_loops);

    // Select loops with perimeter <= threshold
    auto* perim = PTR<float>(perimeters);
    auto* offsets = PTR<int>(loop_boundaries_offset);
    std::vector<int> fill_loops;
    for (int i = 0; i < num_loops; i++) {
        if (perim[i] <= max_hole_perimeter) fill_loops.push_back(i);
    }
    if (fill_loops.empty()) return;

    // Bounds-check every offset we're about to index. Upstream get_boundary_loops
    // is expected to produce monotonically non-decreasing offsets in [0, L],
    // but a corrupt loop_boundaries_offset was the proximate cause of a
    // segfault in the decoder output post-process.
    for (int loop_id : fill_loops) {
        MESH_CHECK(loop_id >= 0 && loop_id < num_loops,
                    "fill_holes: loop_id ", loop_id, " out of range [0, ", num_loops, ")");
        int s = offsets[loop_id], e = offsets[loop_id + 1];
        MESH_CHECK(s >= 0 && e >= s && e <= L,
                    "fill_holes: offsets[", loop_id, "..", loop_id + 1, "] = (",
                    s, ", ", e, ") out of range [0, ", L, "]");
    }

    // Compute midpoints for center vertices
    auto midpoints = alloc(L * 12UL);
    CTX.dispatch("compute_loop_boundary_midpoints_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:vertices offset:0 atIndex:0];
        [enc setBuffer:edges offset:0 atIndex:1];
        [enc setBuffer:loop_boundaries offset:0 atIndex:2];
        [enc setBytes:&L length:sizeof(int) atIndex:3];
        [enc setBuffer:midpoints offset:0 atIndex:4];
    }, L);

    // For each loop to fill: add a center vertex, create fan triangles.
    // Saturating int64 accumulation — a corrupt offsets array can otherwise
    // overflow int32 and flip the sign, producing a negative-sized alloc.
    int64_t total_new_faces_64 = 0;
    for (int loop_id : fill_loops)
        total_new_faces_64 += (int64_t)(offsets[loop_id + 1] - offsets[loop_id]);
    MESH_CHECK(total_new_faces_64 >= 0 && total_new_faces_64 <= (int64_t)(INT_MAX / 12),
                "fill_holes: total_new_faces ", total_new_faces_64,
                " overflows safe alloc range");
    int total_new_faces = (int)total_new_faces_64;

    // Compute center vertices by averaging midpoints per loop (CPU)
    MESH_CHECK(fill_loops.size() <= (INT_MAX / 3) - num_verts &&
               total_new_faces <= (INT_MAX / 3) - num_fcs,
               "fill_holes: output exceeds signed triangle indexing");
    int num_new_verts = (int)fill_loops.size();
    auto new_verts = alloc(num_new_verts * 12UL);
    auto* mid_ptr = PTR<float>(midpoints);
    auto* nv_ptr = PTR<float>(new_verts);

    for (int ci = 0; ci < num_new_verts; ci++) {
        int li = fill_loops[ci];
        int start = offsets[li], end = offsets[li + 1];
        float cx = 0, cy = 0, cz = 0;
        int cnt = end - start;
        for (int j = start; j < end; j++) {
            cx += mid_ptr[j*3+0];
            cy += mid_ptr[j*3+1];
            cz += mid_ptr[j*3+2];
        }
        nv_ptr[ci*3+0] = cx / cnt;
        nv_ptr[ci*3+1] = cy / cnt;
        nv_ptr[ci*3+2] = cz / cnt;
    }

    // Build new faces: for each edge in each loop, create triangle (e0, e1, center)
    auto new_faces_buf = alloc((size_t)total_new_faces * 12UL);
    auto* nf_ptr = PTR<int>(new_faces_buf);
    auto* lb = PTR<int>(loop_boundaries);
    auto* ep = PTR<uint64_t>(edges);
    int fi = 0;
    int E = num_edges_;
    int V = num_verts;
    for (int ci = 0; ci < num_new_verts; ci++) {
        int li = fill_loops[ci];
        int center_vid = num_verts + ci;
        for (int j = offsets[li]; j < offsets[li + 1]; j++) {
            int eidx = lb[j];
            MESH_CHECK(eidx >= 0 && eidx < E,
                        "fill_holes: loop_boundaries[", j, "] = ", eidx,
                        " out of range [0, ", E, ")");
            uint64_t e = ep[eidx];
            int e0 = (int)(e & 0xFFFFFFFF);
            int e1 = (int)(e >> 32);
            MESH_CHECK(e0 >= 0 && e0 < V && e1 >= 0 && e1 < V,
                        "fill_holes: edge ", eidx, " has vertex index out of range (",
                        e0, ", ", e1, ") for V=", V);
            nf_ptr[fi*3+0] = e0;
            nf_ptr[fi*3+1] = e1;
            nf_ptr[fi*3+2] = center_vid;
            fi++;
        }
    }

    // Merge vertices and faces
    int old_V = num_verts, old_F = num_fcs;
    int new_total_V = old_V + num_new_verts;
    int new_total_F = old_F + total_new_faces;

    auto merged_verts = alloc(new_total_V * 12UL);
    memcpy([merged_verts contents], [vertices contents], old_V * 12UL);
    memcpy(PTR<float>(merged_verts) + old_V * 3, [new_verts contents], num_new_verts * 12UL);

    auto merged_faces = alloc(new_total_F * 12UL);
    memcpy([merged_faces contents], [faces contents], old_F * 12UL);
    memcpy(PTR<int>(merged_faces) + old_F * 3, [new_faces_buf contents], total_new_faces * 12UL);

    vertices = merged_verts;
    faces = merged_faces;
    num_verts = new_total_V;
    num_fcs = new_total_F;
    clear_cache();
}

// ========== Simplification ==========

std::tuple<int, int> MtlMesh::simplify_step(float lambda_edge_length, float lambda_skinny, float threshold, bool timing) {
    get_vertex_face_adjacency();
    get_edges();
    get_edge_face_adjacency();
    get_vertex_edge_adjacency();
    get_boundary_info();

    int V = num_verts, F = num_fcs, E = num_edges_;

    // Step 1: Compute QEM per vertex
    auto qems = alloc(V * 40UL);  // QEM = 10 floats = 40 bytes
    CTX.dispatch("get_qem_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:vertices offset:0 atIndex:0];
        [enc setBuffer:faces offset:0 atIndex:1];
        [enc setBuffer:vert2face offset:0 atIndex:2];
        [enc setBuffer:vert2face_offset offset:0 atIndex:3];
        [enc setBytes:&V length:sizeof(int) atIndex:4];
        [enc setBuffer:qems offset:0 atIndex:5];
    }, V);

    // Step 2: Compute edge collapse costs
    auto costs = alloc(E * 4UL);
    CTX.dispatch("get_edge_collapse_cost_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:vertices offset:0 atIndex:0];
        [enc setBuffer:faces offset:0 atIndex:1];
        [enc setBuffer:vert2face offset:0 atIndex:2];
        [enc setBuffer:vert2face_offset offset:0 atIndex:3];
        [enc setBuffer:edges offset:0 atIndex:4];
        [enc setBuffer:vert_is_boundary offset:0 atIndex:5];
        [enc setBuffer:qems offset:0 atIndex:6];
        [enc setBytes:&E length:sizeof(int) atIndex:7];
        [enc setBytes:&lambda_edge_length length:sizeof(float) atIndex:8];
        [enc setBytes:&lambda_skinny length:sizeof(float) atIndex:9];
        [enc setBuffer:costs offset:0 atIndex:10];
    }, E);

    // Step 3: Propagate minimum cost to faces — single-pass 64-bit atomicMin
    auto prop_costs = alloc(F * 8UL);
    memset([prop_costs contents], 0xFF, F * 8UL);  // UINT64_MAX

    const char* prop_kernel = simplify_propagate_kernel_name(dev_);
    if (strcmp(prop_kernel, "propagate_cost_kernel") == 0) {
        CTX.dispatch(prop_kernel, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:edges offset:0 atIndex:0];
            [enc setBuffer:vert2face offset:0 atIndex:1];
            [enc setBuffer:vert2face_offset offset:0 atIndex:2];
            [enc setBuffer:costs offset:0 atIndex:3];
            [enc setBytes:&E length:sizeof(int) atIndex:4];
            [enc setBuffer:prop_costs offset:0 atIndex:5];
        }, E);
    } else {
        CTX.dispatch(prop_kernel, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:faces offset:0 atIndex:0];
            [enc setBuffer:vert2edge offset:0 atIndex:1];
            [enc setBuffer:vert2edge_offset offset:0 atIndex:2];
            [enc setBuffer:costs offset:0 atIndex:3];
            [enc setBytes:&F length:sizeof(int) atIndex:4];
            [enc setBuffer:prop_costs offset:0 atIndex:5];
        }, F);
    }

    // Step 4: Collapse edges
    auto vert_kept = alloc(V * 4UL);
    auto face_kept = alloc(F * 4UL);
    auto* vk = PTR<int>(vert_kept);
    auto* fk = PTR<int>(face_kept);
    for (int i = 0; i < V; i++) vk[i] = 1;
    for (int i = 0; i < F; i++) fk[i] = 1;

    CTX.dispatch("collapse_edges_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:vertices offset:0 atIndex:0];
        [enc setBuffer:faces offset:0 atIndex:1];
        [enc setBuffer:edges offset:0 atIndex:2];
        [enc setBuffer:vert2face offset:0 atIndex:3];
        [enc setBuffer:vert2face_offset offset:0 atIndex:4];
        [enc setBuffer:costs offset:0 atIndex:5];
        [enc setBuffer:prop_costs offset:0 atIndex:6];
        [enc setBuffer:vert_is_boundary offset:0 atIndex:7];
        [enc setBytes:&E length:sizeof(int) atIndex:8];
        [enc setBytes:&threshold length:sizeof(float) atIndex:9];
        [enc setBuffer:vert_kept offset:0 atIndex:10];
        [enc setBuffer:face_kept offset:0 atIndex:11];
    }, E);

    // Step 5: Compact vertices and faces using prefix-sum maps.
    // ExclusiveSum on kept flags → vertices_map/faces_map.
    // vertices_map[v] = new index for vertex v (even if removed — prefix sum
    // maps removed vertices to same index as next kept vertex, which is what
    // the compress step relies on for parallel collapse races).

    // (V+1)*4 and (F+1)*4 — guard against sign-flip on meshes near INT_MAX.
    MESH_CHECK((int64_t)(V + 1) * 4 <= (int64_t)INT_MAX,
                "simplify_step: (V+1)*4 overflows (V=", V, ")");
    MESH_CHECK((int64_t)(F + 1) * 4 <= (int64_t)INT_MAX,
                "simplify_step: (F+1)*4 overflows (F=", F, ")");

    auto vert_map_buf = alloc((size_t)(V + 1) * 4UL);
    memcpy([vert_map_buf contents], [vert_kept contents], (size_t)V * 4UL);
    PTR<int>(vert_map_buf)[V] = 0;
    PRIMS.exclusive_sum(vert_map_buf, V + 1);
    auto* vert_map = PTR<int>(vert_map_buf);
    int new_V = vert_map[V];

    auto face_map_buf = alloc((size_t)(F + 1) * 4UL);
    memcpy([face_map_buf contents], [face_kept contents], (size_t)F * 4UL);
    PTR<int>(face_map_buf)[F] = 0;
    PRIMS.exclusive_sum(face_map_buf, F + 1);
    auto* face_map = PTR<int>(face_map_buf);
    int new_F = face_map[F];
    MESH_CHECK(new_V > 0 && new_V <= V && new_F > 0 && new_F <= F, "invalid collapse counts");

    // Compress vertices
    auto new_verts = alloc(new_V * 12UL);
    auto* vsrc = PTR<float>(vertices);
    auto* vdst = PTR<float>(new_verts);
    for (int i = 0; i < V; i++) {
        if (vk[i]) {
            int j = vert_map[i];
            vdst[j*3+0] = vsrc[i*3+0];
            vdst[j*3+1] = vsrc[i*3+1];
            vdst[j*3+2] = vsrc[i*3+2];
        }
    }

    // Compress faces:
    // new_faces[face_map[i]] = { vert_map[old_faces[i].x/y/z] }
    auto new_faces = alloc((size_t)new_F * 12UL);
    auto* fsrc = PTR<int>(faces);
    auto* fdst = PTR<int>(new_faces);
    for (int i = 0; i < F; i++) {
        int new_id = face_map[i];
        int is_kept = face_map[i + 1] == new_id + 1;
        if (is_kept) {
            int a = fsrc[i*3+0], b = fsrc[i*3+1], c = fsrc[i*3+2];
            MESH_CHECK(a >= 0 && a < V && b >= 0 && b < V && c >= 0 && c < V,
                        "simplify_step: face ", i, " has vertex index out of range (",
                        a, ", ", b, ", ", c, ") for V=", V);
            MESH_CHECK(vert_map[a] < new_V && vert_map[b] < new_V && vert_map[c] < new_V, "invalid collapse remap");
            fdst[new_id*3+0] = vert_map[a];
            fdst[new_id*3+1] = vert_map[b];
            fdst[new_id*3+2] = vert_map[c];
        }
    }

    vertices = new_verts;
    faces = new_faces;
    num_verts = new_V;
    num_fcs = new_F;
    clear_cache();
    return {new_V, new_F};
}

// ========== Atlasing ==========

// CPU uint64 RLE (MetalPrimitives::run_length_encode only handles int keys)
static int rle_uint64(id<MTLBuffer> sorted, id<MTLBuffer> unique, id<MTLBuffer> counts, int N) {
    auto* sk = PTR<uint64_t>(sorted);
    auto* uk = PTR<uint64_t>(unique);
    auto* cnt = PTR<int>(counts);
    int num_runs = 0;
    for (int i = 0; i < N; ) {
        uint64_t key = sk[i];
        int run = 1;
        while (i + run < N && sk[i + run] == key) run++;
        uk[num_runs] = key;
        cnt[num_runs] = run;
        num_runs++;
        i += run;
    }
    return num_runs;
}

struct ChartData {
    id<MTLBuffer> cones;  // num_charts * 16 (float4)
    id<MTLBuffer> areas;  // num_charts * 4 (float)
};

// Rebuild chart cones and areas from face data after chart ID compression
static ChartData rebuild_chart_data(id<MTLBuffer> face_norms, id<MTLBuffer> face_ar,
                                     id<MTLBuffer> chart_ids_buf, int F, int nc,
                                     id<MTLDevice> dev) {
    auto mk = [&](size_t bytes) {
        return checked_buffer(dev, bytes);
    };

    auto* fn = PTR<float>(face_norms);
    auto* cids = PTR<int>(chart_ids_buf);

    // Aggregate face normals per chart
    std::vector<float> agg(nc * 3, 0.0f);
    for (int i = 0; i < F; i++) {
        int c = cids[i];
        agg[c*3+0] += fn[i*3+0];
        agg[c*3+1] += fn[i*3+1];
        agg[c*3+2] += fn[i*3+2];
    }

    // Normalize + compute max half angles
    std::vector<float> max_ang(nc, 0.0f);
    for (int i = 0; i < F; i++) {
        int c = cids[i];
        float nx = agg[c*3], ny = agg[c*3+1], nz = agg[c*3+2];
        float len = sqrtf(nx*nx + ny*ny + nz*nz);
        if (len > 1e-12f) { nx /= len; ny /= len; nz /= len; }
        float d = nx*fn[i*3] + ny*fn[i*3+1] + nz*fn[i*3+2];
        d = fmaxf(-1.0f, fminf(1.0f, d));
        float a = acosf(d);
        if (a > max_ang[c]) max_ang[c] = a;
    }

    auto cones_buf = mk(nc * 16);
    auto* cones = PTR<float>(cones_buf);
    for (int c = 0; c < nc; c++) {
        float nx = agg[c*3], ny = agg[c*3+1], nz = agg[c*3+2];
        float len = sqrtf(nx*nx + ny*ny + nz*nz);
        if (len > 1e-12f) { nx /= len; ny /= len; nz /= len; }
        cones[c*4] = nx; cones[c*4+1] = ny; cones[c*4+2] = nz; cones[c*4+3] = max_ang[c];
    }

    auto areas_buf = mk(nc * 4UL);
    memset([areas_buf contents], 0, nc * 4UL);
    auto* ca = PTR<float>(areas_buf);
    auto* fa = PTR<float>(face_ar);
    for (int i = 0; i < F; i++) ca[cids[i]] += fa[i];

    return {cones_buf, areas_buf};
}

void MtlMesh::compute_charts(float threshold, int refine_iters, int global_iters,
                              float smooth, float area_w, float perim_w) {
    if (!manifold_face_adj) get_manifold_face_adjacency();
    if (!face_normals) compute_face_normals();
    if (!face_areas) compute_face_areas();
    if (!edge2face) get_edge_face_adjacency();

    int F = num_fcs, M = num_manifold_edges_;

    // Initialize chart_ids: one chart per face
    atlas_chart_ids = alloc(F * 4UL);
    auto* chart_ids = PTR<int>(atlas_chart_ids);
    for (int i = 0; i < F; i++) chart_ids[i] = i;

    int num_charts = F;

    // Initialize chart data from faces
    id<MTLBuffer> chart_normal_cones = nil;
    id<MTLBuffer> chart_areas = nil;
    { auto cd = rebuild_chart_data(face_normals, face_areas, atlas_chart_ids, F, num_charts, dev_);
      chart_normal_cones = cd.cones; chart_areas = cd.areas; }

    for (int global = 0; global < global_iters; global++) {
        // === Chart collapse phase ===

        // Build chart adjacency from face adjacency
        auto chart_adj = alloc(M * 8UL);
        auto chart_adj_length = alloc(M * 4UL);
        CTX.dispatch("init_chart_adj_kernel", [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:vertices offset:0 atIndex:0];
            [enc setBuffer:faces offset:0 atIndex:1];
            [enc setBuffer:manifold_face_adj offset:0 atIndex:2];
            [enc setBuffer:atlas_chart_ids offset:0 atIndex:3];
            [enc setBytes:&M length:sizeof(int) atIndex:4];
            [enc setBuffer:chart_adj offset:0 atIndex:5];
            [enc setBuffer:chart_adj_length offset:0 atIndex:6];
        }, M);

        // Sort chart_adj + values for length aggregation
        auto sort_vals = alloc(M * 4UL);
        auto* svp = PTR<int>(sort_vals);
        for (int i = 0; i < M; i++) svp[i] = i;
        PRIMS.sort_pairs_uint64(chart_adj, sort_vals, M);

        // Remove ULONG_MAX entries (same-chart edges sort to end)
        auto* ca = PTR<uint64_t>(chart_adj);
        int valid_E = M;
        while (valid_E > 0 && ca[valid_E - 1] == UINT64_MAX) valid_E--;
        if (valid_E == 0) break;

        // RLE → unique chart edges (uint64 keys)
        auto unique_adj = alloc(valid_E * 8UL);
        auto adj_counts = alloc(valid_E * 4UL);
        int chart_E = rle_uint64(chart_adj, unique_adj, adj_counts, valid_E);

        // Aggregate lengths per unique chart edge (CPU)
        auto agg_lengths = alloc_zero(chart_E * 4UL);
        {
            auto* al = PTR<float>(agg_lengths);
            auto* cal = PTR<float>(chart_adj_length);
            auto* sv = PTR<int>(sort_vals);
            auto* ua = PTR<uint64_t>(unique_adj);
            int eidx = 0;
            for (int i = 0; i < valid_E; ) {
                uint64_t key = ua[eidx];
                float sum = 0;
                while (i < valid_E && ca[i] == key) { sum += cal[sv[i]]; i++; }
                al[eidx++] = sum;
            }
        }

        // Build chart-edge CSR adjacency
        auto chart2edge_cnt = alloc_zero(num_charts * 4UL);
        auto chart_perims = alloc_zero(num_charts * 4UL);
        CTX.dispatch(chart_edge_count_kernel_name(dev_), [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:unique_adj offset:0 atIndex:0];
            [enc setBuffer:agg_lengths offset:0 atIndex:1];
            [enc setBytes:&chart_E length:sizeof(int) atIndex:2];
            [enc setBuffer:chart2edge_cnt offset:0 atIndex:3];
            [enc setBuffer:chart_perims offset:0 atIndex:4];
        }, chart_E);

        auto chart2edge_offset = alloc((num_charts + 1) * 4UL);
        memcpy([chart2edge_offset contents], [chart2edge_cnt contents], num_charts * 4UL);
        PTR<int>(chart2edge_offset)[num_charts] = 0;
        PRIMS.exclusive_sum(chart2edge_offset, num_charts + 1);
        int total_c2e = PTR<int>(chart2edge_offset)[num_charts];
        if (total_c2e == 0) break;

        auto chart2edge = alloc(total_c2e * 4UL);
        memset([chart2edge_cnt contents], 0, num_charts * 4UL);
        CTX.dispatch("get_chart_edge_adjacency_kernel", [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:unique_adj offset:0 atIndex:0];
            [enc setBytes:&chart_E length:sizeof(int) atIndex:1];
            [enc setBuffer:chart2edge offset:0 atIndex:2];
            [enc setBuffer:chart2edge_offset offset:0 atIndex:3];
            [enc setBuffer:chart2edge_cnt offset:0 atIndex:4];
        }, chart_E);

        // Compute chart adjacency costs
        auto chart_adj_costs = alloc(chart_E * 4UL);
        CTX.dispatch("compute_chart_adjacency_cost_kernel", [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:unique_adj offset:0 atIndex:0];
            [enc setBuffer:chart_normal_cones offset:0 atIndex:1];
            [enc setBuffer:agg_lengths offset:0 atIndex:2];
            [enc setBuffer:chart_perims offset:0 atIndex:3];
            [enc setBuffer:chart_areas offset:0 atIndex:4];
            [enc setBytes:&area_w length:sizeof(float) atIndex:5];
            [enc setBytes:&perim_w length:sizeof(float) atIndex:6];
            [enc setBytes:&chart_E length:sizeof(int) atIndex:7];
            [enc setBuffer:chart_adj_costs offset:0 atIndex:8];
        }, chart_E);

        // Multi-pass collapse: iterate until no more merges occur
        while (true) {
            auto prop_costs = alloc(num_charts * 8UL);
            auto* pc = PTR<uint64_t>(prop_costs);
            for (int i = 0; i < num_charts; i++) pc[i] = UINT64_MAX;

            CTX.dispatch("chart_propagate_cost_kernel", [&](id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:chart2edge offset:0 atIndex:0];
                [enc setBuffer:chart2edge_offset offset:0 atIndex:1];
                [enc setBuffer:chart_adj_costs offset:0 atIndex:2];
                [enc setBytes:&num_charts length:sizeof(int) atIndex:3];
                [enc setBuffer:prop_costs offset:0 atIndex:4];
            }, num_charts);

            auto chart_map = alloc(num_charts * 4UL);
            auto* cm = PTR<int>(chart_map);
            for (int i = 0; i < num_charts; i++) cm[i] = i;

            auto end_flag = alloc(4);
            PTR<int>(end_flag)[0] = 1;
            CTX.dispatch("chart_collapse_edges_kernel", [&](id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:unique_adj offset:0 atIndex:0];
                [enc setBuffer:chart_adj_costs offset:0 atIndex:1];
                [enc setBuffer:prop_costs offset:0 atIndex:2];
                [enc setBytes:&threshold length:sizeof(float) atIndex:3];
                [enc setBytes:&chart_E length:sizeof(int) atIndex:4];
                [enc setBuffer:chart_map offset:0 atIndex:5];
                [enc setBuffer:chart_normal_cones offset:0 atIndex:6];
                [enc setBuffer:end_flag offset:0 atIndex:7];
            }, chart_E);

            // No collapses occurred — converged
            if (PTR<int>(end_flag)[0] == 1) break;

            // Path compress and update chart_ids
            for (int i = 0; i < num_charts; i++)
                while (cm[cm[i]] != cm[i]) cm[i] = cm[cm[i]];
            for (int i = 0; i < F; i++) chart_ids[i] = cm[chart_ids[i]];

            // Compress chart IDs and rebuild for next collapse pass
            num_charts = compress_ids(atlas_chart_ids, F);
            { auto cd = rebuild_chart_data(face_normals, face_areas, atlas_chart_ids, F, num_charts, dev_);
              chart_normal_cones = cd.cones; chart_areas = cd.areas; }

            // Rebuild adjacency for next collapse pass
            chart_adj = alloc(M * 8UL);
            chart_adj_length = alloc(M * 4UL);
            CTX.dispatch("init_chart_adj_kernel", [&](id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:vertices offset:0 atIndex:0];
                [enc setBuffer:faces offset:0 atIndex:1];
                [enc setBuffer:manifold_face_adj offset:0 atIndex:2];
                [enc setBuffer:atlas_chart_ids offset:0 atIndex:3];
                [enc setBytes:&M length:sizeof(int) atIndex:4];
                [enc setBuffer:chart_adj offset:0 atIndex:5];
                [enc setBuffer:chart_adj_length offset:0 atIndex:6];
            }, M);

            sort_vals = alloc(M * 4UL);
            svp = PTR<int>(sort_vals);
            for (int i = 0; i < M; i++) svp[i] = i;
            PRIMS.sort_pairs_uint64(chart_adj, sort_vals, M);

            ca = PTR<uint64_t>(chart_adj);
            valid_E = M;
            while (valid_E > 0 && ca[valid_E - 1] == UINT64_MAX) valid_E--;
            if (valid_E == 0) break;

            unique_adj = alloc(valid_E * 8UL);
            adj_counts = alloc(valid_E * 4UL);
            chart_E = rle_uint64(chart_adj, unique_adj, adj_counts, valid_E);

            agg_lengths = alloc_zero(chart_E * 4UL);
            {
                auto* al = PTR<float>(agg_lengths);
                auto* cal = PTR<float>(chart_adj_length);
                auto* sv = PTR<int>(sort_vals);
                auto* ua = PTR<uint64_t>(unique_adj);
                int eidx = 0;
                for (int i = 0; i < valid_E; ) {
                    uint64_t key = ua[eidx];
                    float sum = 0;
                    while (i < valid_E && ca[i] == key) { sum += cal[sv[i]]; i++; }
                    al[eidx++] = sum;
                }
            }

            chart2edge_cnt = alloc_zero(num_charts * 4UL);
            chart_perims = alloc_zero(num_charts * 4UL);
            CTX.dispatch(chart_edge_count_kernel_name(dev_), [&](id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:unique_adj offset:0 atIndex:0];
                [enc setBuffer:agg_lengths offset:0 atIndex:1];
                [enc setBytes:&chart_E length:sizeof(int) atIndex:2];
                [enc setBuffer:chart2edge_cnt offset:0 atIndex:3];
                [enc setBuffer:chart_perims offset:0 atIndex:4];
            }, chart_E);

            chart2edge_offset = alloc((num_charts + 1) * 4UL);
            memcpy([chart2edge_offset contents], [chart2edge_cnt contents], num_charts * 4UL);
            PTR<int>(chart2edge_offset)[num_charts] = 0;
            PRIMS.exclusive_sum(chart2edge_offset, num_charts + 1);
            total_c2e = PTR<int>(chart2edge_offset)[num_charts];
            if (total_c2e == 0) break;

            chart2edge = alloc(total_c2e * 4UL);
            memset([chart2edge_cnt contents], 0, num_charts * 4UL);
            CTX.dispatch("get_chart_edge_adjacency_kernel", [&](id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:unique_adj offset:0 atIndex:0];
                [enc setBytes:&chart_E length:sizeof(int) atIndex:1];
                [enc setBuffer:chart2edge offset:0 atIndex:2];
                [enc setBuffer:chart2edge_offset offset:0 atIndex:3];
                [enc setBuffer:chart2edge_cnt offset:0 atIndex:4];
            }, chart_E);

            chart_adj_costs = alloc(chart_E * 4UL);
            CTX.dispatch("compute_chart_adjacency_cost_kernel", [&](id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:unique_adj offset:0 atIndex:0];
                [enc setBuffer:chart_normal_cones offset:0 atIndex:1];
                [enc setBuffer:agg_lengths offset:0 atIndex:2];
                [enc setBuffer:chart_perims offset:0 atIndex:3];
                [enc setBuffer:chart_areas offset:0 atIndex:4];
                [enc setBytes:&area_w length:sizeof(float) atIndex:5];
                [enc setBytes:&perim_w length:sizeof(float) atIndex:6];
                [enc setBytes:&chart_E length:sizeof(int) atIndex:7];
                [enc setBuffer:chart_adj_costs offset:0 atIndex:8];
            }, chart_E);
        }

        // Final compress after collapse convergence
        num_charts = compress_ids(atlas_chart_ids, F);
        { auto cd = rebuild_chart_data(face_normals, face_areas, atlas_chart_ids, F, num_charts, dev_);
          chart_normal_cones = cd.cones; chart_areas = cd.areas; }

        // === Refine phase ===
        for (int ri = 0; ri < refine_iters; ri++) {
            // Refine chart assignment
            auto pong_chart_ids = alloc(F * 4UL);
            CTX.dispatch("refine_charts_kernel", [&](id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:chart_normal_cones offset:0 atIndex:0];
                [enc setBuffer:face_normals offset:0 atIndex:1];
                [enc setBuffer:vertices offset:0 atIndex:2];
                [enc setBuffer:edges offset:0 atIndex:3];
                [enc setBuffer:face2edge offset:0 atIndex:4];
                [enc setBuffer:edge2face offset:0 atIndex:5];
                [enc setBuffer:edge2face_offset offset:0 atIndex:6];
                [enc setBytes:&F length:sizeof(int) atIndex:7];
                [enc setBytes:&smooth length:sizeof(float) atIndex:8];
                [enc setBuffer:atlas_chart_ids offset:0 atIndex:9];
                [enc setBuffer:pong_chart_ids offset:0 atIndex:10];
            }, F);

            memcpy([atlas_chart_ids contents], [pong_chart_ids contents], F * 4UL);
            chart_ids = PTR<int>(atlas_chart_ids);

            // Rebuild cones after each refinement iteration
            { auto cd = rebuild_chart_data(face_normals, face_areas, atlas_chart_ids, F, num_charts, dev_);
              chart_normal_cones = cd.cones; chart_areas = cd.areas; }
        }

        // Reconnect: ensure each chart is a single connected component
        auto cc_ids = alloc(F * 4UL);
        auto* cci = PTR<int>(cc_ids);
        for (int i = 0; i < F; i++) cci[i] = i;

        auto end_flag2 = alloc(4);
        while (true) {
            PTR<int>(end_flag2)[0] = 1;
            CTX.dispatch("hook_edges_if_same_chart_kernel", [&](id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:manifold_face_adj offset:0 atIndex:0];
                [enc setBuffer:atlas_chart_ids offset:0 atIndex:1];
                [enc setBytes:&M length:sizeof(int) atIndex:2];
                [enc setBuffer:cc_ids offset:0 atIndex:3];
                [enc setBuffer:end_flag2 offset:0 atIndex:4];
            }, M);

            CTX.dispatch("compress_components_kernel", [&](id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:cc_ids offset:0 atIndex:0];
                [enc setBytes:&F length:sizeof(int) atIndex:1];
            }, F);

            if (PTR<int>(end_flag2)[0] == 1) break;
        }

        memcpy([atlas_chart_ids contents], [cc_ids contents], F * 4UL);
        chart_ids = PTR<int>(atlas_chart_ids);
        num_charts = compress_ids(atlas_chart_ids, F);

        // Rebuild chart data for next global iteration
        { auto cd = rebuild_chart_data(face_normals, face_areas, atlas_chart_ids, F, num_charts, dev_);
          chart_normal_cones = cd.cones; chart_areas = cd.areas; }
    }

    atlas_num_charts = num_charts;

    // === Build output ===
    // Sort faces by chart_id
    auto sort_keys = alloc(F * 4UL);
    memcpy([sort_keys contents], [atlas_chart_ids contents], F * 4UL);
    auto sort_face_idx = alloc(F * 4UL);
    auto* sfi = PTR<int>(sort_face_idx);
    for (int i = 0; i < F; i++) sfi[i] = i;
    PRIMS.sort_pairs_int(sort_keys, sort_face_idx, F);

    // Expand to per-face-vertex pairs: (chart_id << 32 | vertex_id)
    auto pack = alloc(3 * F * 8UL);
    CTX.dispatch("expand_chart_ids_and_vertex_ids_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:sort_keys offset:0 atIndex:0];
        [enc setBuffer:sort_face_idx offset:0 atIndex:1];
        [enc setBuffer:faces offset:0 atIndex:2];
        [enc setBytes:&F length:sizeof(int) atIndex:3];
        [enc setBuffer:pack offset:0 atIndex:4];
    }, F);

    // Sort + unique packed values → vertex map
    auto dummy = alloc(3 * F * 4UL);
    PRIMS.sort_pairs_uint64(pack, dummy, 3 * F);

    auto unique_pack = alloc(3 * F * 8UL);
    auto pack_counts = alloc(3 * F * 4UL);
    int num_chart_verts = rle_uint64(pack, unique_pack, pack_counts, 3 * F);

    // Unpack vertex IDs and chart vertex offsets
    atlas_chart_vertex_map = alloc(num_chart_verts * 4UL);
    atlas_chart_vertex_offset = alloc((num_charts + 1) * 4UL);
    memset([atlas_chart_vertex_offset contents], 0, (num_charts + 1) * 4UL);

    int nv = num_chart_verts;
    CTX.dispatch("unpack_vertex_ids_kernel", [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:unique_pack offset:0 atIndex:0];
        [enc setBytes:&nv length:sizeof(int) atIndex:1];
        [enc setBuffer:atlas_chart_vertex_map offset:0 atIndex:2];
        [enc setBuffer:atlas_chart_vertex_offset offset:0 atIndex:3];
    }, nv);

    // Build chart face offsets
    auto chart_face_counts = alloc(num_charts * 4UL);
    auto unique_chart_buf = alloc(num_charts * 4UL);
    PRIMS.run_length_encode(sort_keys, unique_chart_buf, chart_face_counts, F);

    atlas_chart_faces_offset = alloc((num_charts + 1) * 4UL);
    memcpy([atlas_chart_faces_offset contents], [chart_face_counts contents], num_charts * 4UL);
    PTR<int>(atlas_chart_faces_offset)[num_charts] = 0;
    PRIMS.exclusive_sum(atlas_chart_faces_offset, num_charts + 1);

    // Build remapped faces (chart-local vertex indices via binary search)
    auto* voff = PTR<int>(atlas_chart_vertex_offset);
    auto* pk = PTR<uint64_t>(unique_pack);

    atlas_chart_faces = alloc(F * 12UL);
    auto* acf = PTR<int>(atlas_chart_faces);
    auto* sk2 = PTR<int>(sort_keys);

    for (int i = 0; i < F; i++) {
        int chart = sk2[i];
        int orig_fi = PTR<int>(sort_face_idx)[i];
        auto* fp = PTR<int>(faces) + orig_fi * 3;

        for (int j = 0; j < 3; j++) {
            uint64_t key = ((uint64_t)chart << 32) | (uint64_t)fp[j];
            int lo = voff[chart];
            int hi = (chart + 1 < num_charts) ? voff[chart + 1] : num_chart_verts;
            while (lo < hi) {
                int mid = (lo + hi) / 2;
                if (pk[mid] < key) lo = mid + 1;
                else hi = mid;
            }
            acf[i*3+j] = lo;
        }
    }
}


} // namespace mtlmesh
