// MLX arrays may be views, and may outlive the mutable Metal mesh. Own the
// input buffers and lend result views only until the MLX copies have returned.
#import "mtlmesh.h"
#include <memory>
#include <limits>

using namespace mtlmesh;

struct MeshResult {
    int nv, nf, charts, mapped, span_vertices;
    const void *vertices, *faces, *normals, *vmap, *chart_faces, *voff, *foff;
};

extern "C" void mesh_release(MtlMesh* mesh) { delete mesh; }

// One pool per operation and one per reduction step, including failure paths.
// Catch native errors here. Exceptions must never cross the ctypes boundary.
extern "C" MtlMesh* mesh_apply(const float* vertices, int nv, const int* faces, int nf,
                               int operation, int target, MeshResult* result,
                               char* error, size_t error_size) {
    @autoreleasepool {
        try {
            auto mesh = std::make_unique<MtlMesh>();
            auto device = MetalContext::instance().device();
            mesh->num_verts = nv;
            mesh->num_fcs = nf;
            mesh->vertices = [device newBufferWithBytes:vertices length:size_t(nv)*12
                                               options:MTLResourceStorageModeShared];
            mesh->faces = [device newBufferWithBytes:faces length:size_t(nf)*12
                                             options:MTLResourceStorageModeShared];
            MESH_CHECK(mesh->vertices && mesh->faces, "Metal mesh allocation failed");
            switch (operation) {
                case 0:
                    mesh->fill_holes(0.03f);
                    break;
                case 1: {
                    double threshold = 1e-8;
                    while (mesh->num_fcs > target) {
                        @autoreleasepool {
                            MESH_CHECK(threshold <= std::numeric_limits<float>::max(),
                                       "No further finite collapses at ", mesh->num_fcs, " faces");
                            const int before = mesh->num_fcs;
                            mesh->simplify_step(1e-2f, 1e-3f, static_cast<float>(threshold));
                            if (mesh->num_fcs <= target) break;
                            const double removed = double(before - mesh->num_fcs) / before;
                            if (removed < 1e-2) threshold *= 10;
                        }
                    }
                    break;
                }
                case 2: {
                    mesh->remove_degenerate_faces(1e-24f, 1e-12f);
                    mesh->compute_charts(float(M_PI_2), 0, 1, 1.f, .1f, .0001f);
                    mesh->compute_vertex_normals();
                    result->charts = mesh->atlas_num_charts;
                    result->voff = [mesh->atlas_chart_vertex_offset contents];
                    result->foff = [mesh->atlas_chart_faces_offset contents];
                    result->mapped = static_cast<const int*>(result->voff)[result->charts];
                    MESH_CHECK(result->mapped > 0 &&
                               size_t(result->mapped)*4 <= mesh->atlas_chart_vertex_map.length,
                               "Invalid chart vertex offsets");
                    result->vmap = [mesh->atlas_chart_vertex_map contents];
                    result->chart_faces = [mesh->atlas_chart_faces contents];
                    result->normals = [mesh->vertex_normals contents];
                    break;
                }
                default:
                    throw std::invalid_argument("Unknown mesh operation");
            }
            result->nv = mesh->num_verts;
            result->nf = mesh->num_fcs;
            result->span_vertices = mesh->span_vertices;
            result->vertices = [mesh->vertices contents];
            result->faces = [mesh->faces contents];
            return mesh.release();
        } catch (const std::exception& e) {
            snprintf(error, error_size, "%s", e.what());
        } catch (...) {
            snprintf(error, error_size, "Unknown native mesh failure");
        }
    }
    return nullptr;
}
