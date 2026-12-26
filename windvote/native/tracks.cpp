// windvote / tracks.cpp
//
// Follows thin bright threads (papyrus fibres, or the trace of a predicted sheet surface)
// through a presence map.  A thread never leaves its sheet, so any two of its points lie on
// the same winding: that is what makes the tracks valuable as votes.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

typedef int64_t idx;

namespace {
struct Volume {
    idx nz, ny, nx;
    const uint8_t* data;
    float at(idx z, idx y, idx x) const {
        return z < 0 || y < 0 || x < 0 || z >= nz || y >= ny || x >= nx ? 0.f : data[(z * ny + y) * nx + x];
    }
    // Moves p sideways (never along d) onto the centre of the thread.  Returns the local
    // maximum of the presence, 0 when there is no thread.
    float centre(const float* p, const float* d, float* out) const {
        float sum = 0, shift[3] = {0, 0, 0}, peak = 0;
        const idx z0 = lroundf(p[0]), y0 = lroundf(p[1]), x0 = lroundf(p[2]);
        for (int dz = -2; dz <= 2; dz++)
            for (int dy = -2; dy <= 2; dy++)
                for (int dx = -2; dx <= 2; dx++) {
                    const float q[3] = {z0 + dz - p[0], y0 + dy - p[1], x0 + dx - p[2]};
                    const float r2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
                    if (r2 > 5.f) continue;
                    const float along = q[0] * d[0] + q[1] * d[1] + q[2] * d[2];
                    if (fabsf(along) > 1.1f) continue;
                    const float v = at(z0 + dz, y0 + dy, x0 + dx);
                    if (v < 40) continue;
                    const float w = v * v * expf(-.35f * (r2 - along * along));
                    sum += w;
                    for (int k = 0; k < 3; k++) shift[k] += w * (q[k] - along * d[k]);
                    if (v > peak) peak = v;
                }
        if (sum <= 0) return 0;
        for (int k = 0; k < 3; k++) out[k] = p[k] + shift[k] / sum;
        return peak;
    }
};
}  // namespace

extern "C" {

// dz_, dy_, dx_: expected thread direction per coarse cell (B voxels wide, cz x cy x cx cells).
// Points are written as (z, y, x) in voxels, 1.5 voxels apart, with the track they belong to.
idx wv_trace(idx nz, idx ny, idx nx, const uint8_t* presence, int B, idx cz, idx cy, idx cx, const float* dz_,
             const float* dy_, const float* dx_, int threshold, int min_points, int max_gap, float min_align,
             int seed_step_z, int seed_step_xy, idx cap, float* points, int32_t* track, int32_t* n_tracks) {
    const Volume vol{nz, ny, nx, presence};
    std::vector<uint8_t> seen(nz * ny * nx, 0);  // 1: too short, 2: part of a kept track
    const int M = 20000;
    std::vector<float> path(3 * (2 * M + 2));
    idx n = 0;
    int32_t found = 0;
    for (int level = 230; level >= threshold; level -= 30)
        for (idx z = 0; z < nz; z++)
            for (idx y = 0; y < ny; y++)
                for (idx x = 0; x < nx; x++) {
                    const idx i = (z * ny + y) * nx + x;
                    if (z % seed_step_z || (y + x) % seed_step_xy || presence[i] < level || seen[i]) continue;
                    if (z / B >= cz || y / B >= cy || x / B >= cx) continue;
                    const idx c = ((z / B) * cy + y / B) * cx + x / B;
                    float d0[3] = {dz_[c], dy_[c], dx_[c]};
                    const float m = sqrtf(d0[0] * d0[0] + d0[1] * d0[1] + d0[2] * d0[2]);
                    if (m < .5f) continue;
                    for (float& q : d0) q /= m;
                    const float p0[3] = {(float)z, (float)y, (float)x};
                    float start[3];
                    if (vol.centre(p0, d0, start) <= 0) {
                        seen[i] = 1;
                        continue;
                    }
                    int a = M, b = M;
                    memcpy(&path[3 * M], start, 12);
                    for (int side = 0; side < 2; side++) {
                        float d[3], p[3];
                        for (int k = 0; k < 3; k++) {
                            d[k] = side ? -d0[k] : d0[k];
                            p[k] = start[k];
                        }
                        int gap = 0;
                        for (int it = 0; it < M - 1; it++) {
                            float ahead[3], q[3];
                            for (int k = 0; k < 3; k++) ahead[k] = p[k] + 1.5f * d[k];
                            if (vol.centre(ahead, d, q) < threshold * .6f) {
                                if (++gap > max_gap) break;
                                memcpy(q, ahead, 12);
                            } else {
                                gap = 0;
                            }
                            if (q[0] < 1 || q[1] < 1 || q[2] < 1 || q[0] > nz - 2 || q[1] > ny - 2 || q[2] > nx - 2)
                                break;
                            const idx j = ((idx)lroundf(q[0]) * ny + (idx)lroundf(q[1])) * nx + (idx)lroundf(q[2]);
                            if (seen[j] == 2 && gap == 0) break;  // ran into another track
                            float step[3], len = 0;
                            for (int k = 0; k < 3; k++) {
                                step[k] = q[k] - p[k];
                                len += step[k] * step[k];
                            }
                            len = sqrtf(len) + 1e-6f;
                            const idx cc = (((idx)q[0] / B) * cy + (idx)q[1] / B) * cx + (idx)q[2] / B;
                            const float g[3] = {dz_[cc], dy_[cc], dx_[cc]};
                            const float sign = g[0] * d[0] + g[1] * d[1] + g[2] * d[2] < 0 ? -1 : 1;
                            float next[3], nn = 0;  // momentum + last step + sheet direction
                            for (int k = 0; k < 3; k++) {
                                next[k] = .75f * d[k] + .2f * step[k] / len + .05f * sign * g[k];
                                nn += next[k] * next[k];
                            }
                            nn = sqrtf(nn) + 1e-9f;
                            for (float& v : next) v /= nn;
                            if (fabsf(next[0] * g[0] + next[1] * g[1] + next[2] * g[2]) < min_align) break;
                            memcpy(d, next, 12);
                            memcpy(p, q, 12);
                            memcpy(&path[3 * (side ? --a : ++b)], p, 12);
                        }
                    }
                    const int len = b - a + 1;
                    const bool keep = len >= min_points;
                    for (int t = a; t <= b; t++) {
                        const idx z1 = lroundf(path[3 * t]), y1 = lroundf(path[3 * t + 1]), x1 = lroundf(path[3 * t + 2]);
                        for (int dz = -1; dz <= 1; dz++)
                            for (int dy = -1; dy <= 1; dy++)
                                for (int dx = -1; dx <= 1; dx++) {
                                    const idx p = z1 + dz, q = y1 + dy, r = x1 + dx;
                                    if (p >= 0 && q >= 0 && r >= 0 && p < nz && q < ny && r < nx)
                                        seen[(p * ny + q) * nx + r] = keep ? 2 : 1;
                                }
                    }
                    if (keep && n + len < cap) {
                        for (int t = a; t <= b; t++) {
                            memcpy(points + 3 * n, &path[3 * t], 12);
                            track[n++] = found;
                        }
                        found++;
                    }
                }
    *n_tracks = found;
    return n;
}

// Median of `value`, and median distance from it, over the points of the same track that are at
// most `reach` places away.  NaN marks a point without a value; too few of them give NaN.
void wv_track_median(idx n, const float* value, const int32_t* track, int reach, float* median, float* spread) {
#pragma omp parallel
    {
        std::vector<float> v;
#pragma omp for schedule(dynamic, 4096)
        for (idx i = 0; i < n; i++) {
            v.clear();
            for (idx j = std::max<idx>(i - reach, 0); j <= std::min(i + reach, n - 1); j += 2)
                if (track[j] == track[i] && value[j] == value[j]) v.push_back(value[j]);
            median[i] = spread[i] = NAN;
            if (v.size() < 3) continue;
            const auto middle = v.begin() + v.size() / 2;
            std::nth_element(v.begin(), middle, v.end());
            const float m = median[i] = *middle;
            for (float& q : v) q = fabsf(q - m);
            std::nth_element(v.begin(), middle, v.end());
            spread[i] = *middle;
        }
    }
}

// The eight cells around a point (z, y, x), and their trilinear weights.
static bool corners(idx nz, idx ny, idx nx, const float* p, idx* cell, float* w) {
    if (!(p[0] >= 0 && p[1] >= 0 && p[2] >= 0 && p[0] <= nz - 1 && p[1] <= ny - 1 && p[2] <= nx - 1)) return false;
    const idx z = std::min((idx)p[0], nz - 2), y = std::min((idx)p[1], ny - 2), x = std::min((idx)p[2], nx - 2);
    const float f[3] = {p[0] - z, p[1] - y, p[2] - x};
    for (int k = 0; k < 8; k++) {
        const int a = k >> 2, b = (k >> 1) & 1, c = k & 1;
        cell[k] = ((z + a) * ny + y + b) * nx + x + c;
        w[k] = (a ? f[0] : 1 - f[0]) * (b ? f[1] : 1 - f[1]) * (c ? f[2] : 1 - f[2]);
    }
    return true;
}

// Value of `field` at each point; NaN where most of the cells around it are off the papyrus.
void wv_at_points(idx nz, idx ny, idx nx, const float* field, const float* mask, idx n, const float* points, float* out) {
#pragma omp parallel for schedule(static)
    for (idx i = 0; i < n; i++) {
        idx cell[8];
        float w[8], sum = 0, total = 0;
        out[i] = NAN;
        if (!corners(nz, ny, nx, points + 3 * i, cell, w)) continue;
        for (int k = 0; k < 8; k++)
            if (mask[cell[k]] > 0) {
                sum += w[k] * field[cell[k]];
                total += w[k];
            }
        if (total > .5f) out[i] = sum / total;
    }
}

// Adds each point's value (times its weight) and its weight to the cells around it.
void wv_spread_points(idx nz, idx ny, idx nx, idx n, const float* points, const float* value, const float* weight,
                      float* sum, float* total) {
    idx cell[8];
    float w[8];
    for (idx i = 0; i < n; i++)
        if (weight[i] > 0 && corners(nz, ny, nx, points + 3 * i, cell, w))
            for (int k = 0; k < 8; k++) {
                sum[cell[k]] += weight[i] * w[k] * value[i];
                total[cell[k]] += weight[i] * w[k];
            }
}
}  // extern "C"
