// Median-split BVH4 adapted from pedronaugusto/mtlbvh 011896c, src/bvh_build.cpp.
// MIT license in LICENSE.txt. Only the unsigned query uses this packed layout.
#include <algorithm>
#include <cstdint>
#include <simd/simd.h>

namespace {
struct Point {
    float x, y, z;
    simd_float3 vec() const { return {x, y, z}; }
};

struct Triangle {
    Point a, b, c;
    int32_t face;

    simd_float3 centroid() const {
        return (a.vec() + b.vec() + c.vec()) / 3.f;
    }
};

struct Node {
    Point lo, hi;
    int32_t first, end; // internal: first child; leaf: -(first triangle + 1), end exclusive
};
static_assert(sizeof(Point) == 12 && sizeof(Triangle) == 40 && sizeof(Node) == 32);

int split(Triangle* triangles, int start, int end) {
    simd_float3 mean = {0, 0, 0};
    for (int i = start; i < end; ++i)
        mean += triangles[i].centroid();
    mean *= 1.f / (end - start);
    simd_float3 variance = {0, 0, 0};
    for (int i = start; i < end; ++i) {
        auto diff = triangles[i].centroid() - mean;
        variance += diff * diff;
    }
    int axis = variance.y > variance.x ? 1 : 0;
    if (variance.z > variance[axis]) axis = 2;
    int mid = start + (end - start) / 2;
    std::nth_element(triangles + start, triangles + mid, triangles + end,
                     [axis](const Triangle& a, const Triangle& b) {
                         return a.centroid()[axis] < b.centroid()[axis];
                     });
    return mid;
}

void build(Triangle* triangles, Node* nodes, int& count, int index, int start, int end) {
    auto lo = triangles[start].a.vec();
    auto hi = lo;
    for (int i = start; i < end; ++i) {
        auto& t = triangles[i];
        lo = simd_min(lo, simd_min(t.a.vec(), simd_min(t.b.vec(), t.c.vec())));
        hi = simd_max(hi, simd_max(t.a.vec(), simd_max(t.b.vec(), t.c.vec())));
    }
    Node& node = nodes[index];
    node.lo = {lo.x, lo.y, lo.z};
    node.hi = {hi.x, hi.y, hi.z};
    if (end - start <= 8) {
        node.first = -start - 1;
        node.end = end;
        return;
    }

    int mid = split(triangles, start, end);
    int bounds[] = {start, split(triangles, start, mid), mid,
                    split(triangles, mid, end), end};
    node.first = count;
    count += 4;
    node.end = count;
    for (int c = 0; c < 4; ++c)
        build(triangles, nodes, count, node.first + c, bounds[c], bounds[c + 1]);
}
} // namespace

// Caller validates the indices and provides one output slot per triangle in
// both arrays. Splitting only at >8 leaves >=2 triangles in each child, so
// a full four-way tree with L leaves has (4L - 1) / 3 <= n nodes.
extern "C" int trellis_build_bvh(const Point* vertices, const int32_t* faces,
                                 int n, Triangle* triangles, Node* nodes) {
    for (int i = 0; i < n; ++i, faces += 3)
        triangles[i] = {vertices[faces[0]], vertices[faces[1]], vertices[faces[2]], i};
    int count = 1;
    build(triangles, nodes, count, 0, 0, n);
    return count;
}
