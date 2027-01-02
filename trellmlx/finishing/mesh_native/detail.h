#pragma once

#include <algorithm>
#include <cmath>
#include <simd/simd.h>
#include <vector>

namespace mtlmesh {

// Orthographic front-face winners in 26 cube directions. Input is in the
// original TRELLIS unit box. Both signs of one axis share a projection.
static void exposed(const float* xyz, int nv, const int* faces, int nf, float* votes) {
    constexpr int w = 2048;
    // Keep the same pixel grid for every TRELLIS asset. Rescale larger
    // caller-supplied geometry before converting bounds to pixel indices.
    float extent = .55f;
    for (int i = 0; i < 3 * nv; ++i)
        extent = std::max(extent, std::abs(xyz[i]));
    const float scale = extent > .55f ? 563.2f / extent : 1024.f;
    struct P {
        float x, y, z;
        P cross(P b) const { return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x}; }
        float dot(P b) const { return x * b.x + y * b.y + z * b.z; }
        P unit() const {
            float l = std::sqrt(dot(*this));
            return {x / l, y / l, z / l};
        }
    };
    struct Pixel {
        float z;
        int f;
    };
    std::vector<P> proj(nv);
    std::vector<Pixel> layer(2 * w * w);
    std::vector<int> seen(nv, -1);
    std::fill(votes, votes + nv, 0.0f);
    int view = 0;
    for (int a = -1; a <= 1; a++)
        for (int b = -1; b <= 1; b++)
            for (int c = -1; c <= 1; c++) {
                if (9 * a + 3 * b + c <= 0) continue;
                P z = P{float(a), float(b), float(c)}.unit();
                P x = (a || c ? P{0, 1, 0} : P{0, 0, 1}).cross(z).unit(), y = z.cross(x);
                for (int i = 0; i < nv; i++) {
                    P p{xyz[i * 3], xyz[i * 3 + 1], xyz[i * 3 + 2]};
                    p = {p.x * scale, p.y * scale, p.z * scale};
                    proj[i] = {w * .5f + p.dot(x) - .5f, w * .5f + p.dot(y) - .5f, p.dot(z)};
                }
                std::fill(layer.begin(), layer.end(), Pixel{-1e8f, -1});
                for (int t = 0; t < nf; t++) {
                    auto A = proj[faces[t * 3]], B = proj[faces[t * 3 + 1]],
                         C = proj[faces[t * 3 + 2]];
                    const float u = B.x - A.x, v = B.y - A.y, p = C.x - A.x, q = C.y - A.y,
                                det = u * q - p * v;
                    if (std::abs(det) < 1e-12f) continue;
                    int x0 = std::max(0, (int)std::ceil(std::min({A.x, B.x, C.x})));
                    int x1 = std::min(w - 1, (int)std::floor(std::max({A.x, B.x, C.x})));
                    int y0 = std::max(0, (int)std::ceil(std::min({A.y, B.y, C.y})));
                    int y1 = std::min(w - 1, (int)std::floor(std::max({A.y, B.y, C.y})));
                    Pixel* depth = layer.data() + (det < 0 ? w * w : 0);
                    for (int j = y0; j <= y1; j++)
                        for (int i = x0; i <= x1; i++) {
                            float r = i - A.x, s = j - A.y, m = (r * q - s * p) / det,
                                  n = (s * u - r * v) / det;
                            if (m < -2e-5f || n < -2e-5f || m + n > 1.00002f) continue;
                            float d =
                                (A.z + (B.z - A.z) * m + (C.z - A.z) * n) * (det < 0 ? -1.f : 1.f);
                            auto& hit = depth[j * w + i];
                            if (d > hit.z) hit = {d, t};
                        }
                }
                for (int sign = 0; sign < 2; sign++, view++) {
                    for (int i = sign * w * w; i < (sign + 1) * w * w; i++) {
                        int t = layer[i].f;
                        if (t < 0) continue;
                        for (int j = 0; j < 3; j++) {
                            int v = faces[t * 3 + j];
                            if (seen[v] != view) {
                                votes[v] += 1;
                                seen[v] = view;
                            }
                        }
                    }
                }
            }
}

// Find the principal axis of a neighborhood in the unit cube. The
// classification below requires a strong spectral gap (96% of variance).
struct Axis {
    simd_double3 center, direction;
    double variance, total;

    Axis(const float* xyz, const std::vector<int>& ids) {
        auto point = [xyz](int i) -> simd_double3 {
            return {xyz[i * 3], xyz[i * 3 + 1], xyz[i * 3 + 2]};
        };
        center = 0;
        for (int i : ids)
            center += point(i);
        center /= double(ids.size());
        simd_double3 rows[3] = {};
        for (int i : ids) {
            auto d = point(i) - center;
            for (int j = 0; j < 3; ++j)
                rows[j] += d * d[j];
        }
        total = rows[0].x + rows[1].y + rows[2].z;
        int k = rows[1].y > rows[0].x ? 1 : 0;
        if (rows[2].z > rows[k][k]) k = 2;
        direction = rows[k];
        variance = 0;
        if (total == 0) return;
        for (int n = 0; n < 8; ++n) {
            auto v = simd_normalize(direction);
            direction = rows[0] * v.x + rows[1] * v.y + rows[2] * v.z;
            variance = simd_dot(v, direction);
        }
    }
};

static void protect_spans(const float* xyz, int nv, const int* faces, int nf, float* votes) {
    std::vector<std::vector<int>> neighbors(nv);
    for (int t = 0; t < nf; ++t) {
        for (int j = 0; j < 3; ++j) {
            int a = faces[3 * t + j], b = faces[3 * t + (j + 1) % 3];
            neighbors[a].push_back(b);
            neighbors[b].push_back(a);
        }
    }
    for (auto& row : neighbors) {
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
    }

    std::vector<int> seen(nv, -1), ring;
    std::vector<bool> candidate(nv);
    for (int i = 0; i < nv; ++i) {
        if (votes[i] < 4) continue;
        ring.clear();
        ring.push_back(i);
        seen[i] = i;
        for (int j : neighbors[i]) {
            ring.push_back(j);
            seen[j] = i;
        }
        for (int j : neighbors[i]) {
            for (int k : neighbors[j]) {
                if (seen[k] == i) continue;
                ring.push_back(k);
                seen[k] = i;
            }
        }
        Axis axis(xyz, ring);
        // Spread of at least 3 cells at 512, predominantly along one axis.
        candidate[i] =
            axis.variance > (9.0 / (512 * 512)) * ring.size() && axis.variance >= .96 * axis.total;
    }

    auto component = [&](int seed, std::vector<bool>& mask) {
        std::vector<int> group{seed};
        mask[seed] = false;
        for (size_t j = 0; j < group.size(); ++j) {
            for (int k : neighbors[group[j]]) {
                if (!mask[k]) continue;
                mask[k] = false;
                group.push_back(k);
            }
        }
        return group;
    };
    std::vector<bool> inside(nv), rim(nv);
    for (int i = 0; i < nv; ++i) {
        if (!candidate[i]) continue;
        auto group = component(i, candidate);
        if (group.size() < 8) continue;
        // A bridge must have exactly two separate ends on opposite sides
        // of its midpoint. This excludes ridges attached along their length.
        for (int j : group)
            inside[j] = true;
        for (int j : group)
            for (int k : neighbors[j])
                rim[k] = !inside[k];
        Axis axis(xyz, group);
        int ends = 0, sides = 0;
        for (int j : group) {
            inside[j] = false;
            for (int k : neighbors[j]) {
                if (!rim[k]) continue;
                auto end = component(k, rim);
                ++ends;
                if (end.size() < 3) continue;
                bool pos = true, neg = true;
                for (int v : end) {
                    simd_double3 p = {xyz[3 * v], xyz[3 * v + 1], xyz[3 * v + 2]};
                    double d = simd_dot(p - axis.center, axis.direction);
                    pos &= d > 0;
                    neg &= d < 0;
                }
                sides |= pos ? 1 : neg ? 2 : 0;
            }
        }
        if (ends != 2 || sides != 3) continue;
        for (int j : group) {
            votes[j] = 27;
            for (int k : neighbors[j]) {
                votes[k] = 27;
                for (int v : neighbors[k])
                    votes[v] = 27;
            }
        }
    }
}

} // namespace mtlmesh
