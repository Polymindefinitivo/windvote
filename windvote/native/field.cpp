// windvote / field.cpp
//
// Everything that happens on the voxel grid:
//   * orient the sheet normals outwards from the scroll axis
//   * measure where each cell sits between two neighbouring sheets (local phase)
//   * grow small patches whose cells agree, and collect integer votes between patches
//   * fill the cells that no patch covers
//   * robust, sheet-aware smoothing of the final winding field
//
// Conventions.  Arrays are C-ordered (z, y, x).  `nz, ny, nx` name the grid size and
// `vz, vy, vx` the oriented normal times the winding density, i.e. windings per cell.
// theta is the polar angle around the scroll axis and `chi` = +1/-1 the rolling sense.
// The winding number is W; the solver works with the single-valued field
//     u = W + chi * theta / (2 pi),
// so an expected step between neighbouring cells a -> b is  v . d + chi * dtheta / (2 pi).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <unordered_map>
#include <vector>

using std::vector;
typedef int64_t idx;

static const float TWO_PI = 6.2831853f;
static const float PI = 3.14159265f;

static inline float wrap(float a) {
    while (a > PI) a -= TWO_PI;
    while (a <= -PI) a += TWO_PI;
    return a;
}

static inline float norm3(float a, float b, float c) { return sqrtf(a * a + b * b + c * c); }

struct Grid {
    idx nz, ny, nx;
    idx size() const { return nz * ny * nx; }
    idx at(idx z, idx y, idx x) const { return (z * ny + y) * nx + x; }
    bool inside(idx z, idx y, idx x) const {
        return z >= 0 && y >= 0 && x >= 0 && z < nz && y < ny && x < nx;
    }
};

// The nine undirected neighbour steps that carry votes.
static const int STEP[9][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1},  {0, 1, 1}, {0, 1, -1},
                               {1, 1, 0}, {1, -1, 0}, {1, 0, 1}, {1, 0, -1}};

extern "C" {

// ---------------------------------------------------------------------------------------
// 1. Orientation.  Cells whose normal clearly points towards or away from the axis are
//    seeds; the sign then spreads to the most similar neighbour first.  Flips v in place.
// ---------------------------------------------------------------------------------------
idx wv_orient(idx nz, idx ny, idx nx, const uint8_t* mask, float* vz, float* vy, float* vx,
              const float* axis_y, const float* axis_x, float seed_cos, int8_t* sign) {
    const Grid g{nz, ny, nx};
    struct Item {
        float priority;
        int32_t cell;
        int8_t sign;
        bool operator<(const Item& o) const { return priority < o.priority; }
    };
    std::priority_queue<Item> heap;
    auto length = [&](idx i) { return norm3(vz[i], vy[i], vx[i]) + 1e-9f; };
    idx seeds = 0;
    for (idx z = 0; z < nz; z++)
        for (idx y = 0; y < ny; y++)
            for (idx x = 0; x < nx; x++) {
                const idx i = g.at(z, y, x);
                sign[i] = 0;
                if (!mask[i]) continue;
                const float ry = y - axis_y[z], rx = x - axis_x[z];
                const float r = sqrtf(ry * ry + rx * rx) + 1e-6f;
                const float c = (vy[i] * ry + vx[i] * rx) / (r * length(i));
                if (fabsf(c) > seed_cos && r > 6) {
                    sign[i] = c > 0 ? 1 : -1;
                    seeds++;
                }
            }
    auto push_neighbours = [&](idx i) {
        const idx z = i / (ny * nx), y = (i / nx) % ny, x = i % nx;
        for (int e = 0; e < 6; e++) {
            const idx p = z + (e == 0) - (e == 1), q = y + (e == 2) - (e == 3), r = x + (e == 4) - (e == 5);
            if (!g.inside(p, q, r)) continue;
            const idx j = g.at(p, q, r);
            if (!mask[j] || sign[j]) continue;
            const float c = (vz[i] * vz[j] + vy[i] * vy[j] + vx[i] * vx[j]) / (length(i) * length(j));
            heap.push({fabsf(c), (int32_t)j, (int8_t)(c > 0 ? sign[i] : -sign[i])});
        }
    };
    const idx n = g.size();
    for (idx i = 0; i < n; i++)
        if (sign[i]) push_neighbours(i);
    while (!heap.empty()) {
        const Item it = heap.top();
        heap.pop();
        if (sign[it.cell]) continue;
        sign[it.cell] = it.sign;
        push_neighbours(it.cell);
    }
#pragma omp parallel for
    for (idx i = 0; i < n; i++)
        if (sign[i] < 0) {
            vz[i] = -vz[i];
            vy[i] = -vy[i];
            vx[i] = -vx[i];
        }
    return seeds;
}

// ---------------------------------------------------------------------------------------
// 2. Local phase.  `cosmap` oscillates once per winding across the sheets and has two
//    samples per grid cell.  It is read along the normal; the output is a complex amplitude
//    (re, im) whose angle / 2 pi is the fractional winding of the cell centre.
// ---------------------------------------------------------------------------------------
namespace {
// Up to 33 values of the cos map along the normal of one cell, `pos` windings from its centre.
struct Profile {
    float value[33];
    bool ok[33];
    bool read(const Grid& g, const uint8_t* cosmap, idx z, idx y, idx x, float vz, float vy, float vx, const float* pos,
              int M, float least_density) {
        const int B = 2;
        const idx cz = B * g.nz, cy = B * g.ny, cx = B * g.nx;
        const float density = norm3(vz, vy, vx);
        if (density * density < 1e-6f) return false;
        const float per_winding = B / std::max(density, least_density) / density;  // samples per winding / |v|
        const float dz = vz * per_winding, dy = vy * per_winding, dx = vx * per_winding;
        const float p0 = B * z + .5f * (B - 1), p1 = B * y + .5f * (B - 1), p2 = B * x + .5f * (B - 1);
        for (int k = 0; k < M; k++) {
            float fz = p0 + pos[k] * dz;
            const float fy = p1 + pos[k] * dy, fx = p2 + pos[k] * dx;
            ok[k] = false;
            value[k] = 0;
            fz = std::min(std::max(fz, 0.f), cz - 1.001f);
            if (fy < 0 || fx < 0 || fy >= cy - 1 || fx >= cx - 1) continue;
            const idx iz = (idx)fz, iy = (idx)fy, ix = (idx)fx;
            const float tz = fz - iz, ty = fy - iy, tx = fx - ix;
            const uint8_t* o = cosmap + (iz * cy + iy) * cx + ix;
            float v = (1 - tz) * ((1 - ty) * ((1 - tx) * o[0] + tx * o[1]) + ty * ((1 - tx) * o[cx] + tx * o[cx + 1]));
            o += cy * cx;
            v += tz * ((1 - ty) * ((1 - tx) * o[0] + tx * o[1]) + ty * ((1 - tx) * o[cx] + tx * o[cx + 1]));
            value[k] = v / 255;
            ok[k] = true;
        }
        return true;
    }
};
}  // namespace

// Demodulation with a Hann window of +-1 winding: robust, blurred over the neighbouring sheets.
void wv_local_phase(idx nz, idx ny, idx nx, const uint8_t* cosmap, const float* mask, const float* vz,
                    const float* vy, const float* vx, float* re, float* im) {
    const int M = 17;
    const Grid g{nz, ny, nx};
    float pos[M], window[M], cs[M], sn[M], window_sum = 0;
    for (int k = 0; k < M; k++) {
        pos[k] = -1 + k * .125f;
        window[k] = cosf(1.5707963f * pos[k]);
        window[k] *= window[k];
        window_sum += window[k];
        cs[k] = cosf(TWO_PI * pos[k]);
        sn[k] = sinf(TWO_PI * pos[k]);
    }
#pragma omp parallel for schedule(dynamic, 2)
    for (idx z = 0; z < nz; z++)
        for (idx y = 0; y < ny; y++)
            for (idx x = 0; x < nx; x++) {
                const idx i = g.at(z, y, x);
                re[i] = im[i] = 0;
                Profile q;
                if (mask[i] <= 0 || !q.read(g, cosmap, z, y, x, vz[i], vy[i], vx[i], pos, M, .08f)) continue;
                float mean = 0, weight = 0;
                for (int k = 0; k < M; k++)
                    if (q.ok[k]) {
                        mean += window[k] * q.value[k];
                        weight += window[k];
                    }
                if (weight < .7f * window_sum) continue;
                mean /= weight;
                float a = 0, b = 0;
                for (int k = 0; k < M; k++)
                    if (q.ok[k]) {
                        const float v = window[k] * (q.value[k] - mean);
                        a += v * cs[k];
                        b -= v * sn[k];
                    }
                re[i] = a / weight;
                im[i] = b / weight;
            }
}

// Weighted least squares fit of  m + a cos + b sin  within `reach` windings (0.3 to 1) of the
// cell.  With a short reach it sees one sheet and is not misled by uneven gaps beside it.
void wv_fit_phase(idx nz, idx ny, idx nx, const uint8_t* cosmap, const float* mask, const float* vz, const float* vy,
                  const float* vx, float reach, float* re, float* im) {
    const int M = 33;
    const Grid g{nz, ny, nx};
    float pos[M], window[M], base[M][3], window_sum = 0;
    for (int k = 0; k < M; k++) {
        pos[k] = reach * (-1 + k * 2.f / (M - 1));
        window[k] = cosf(1.5235771f * pos[k] / reach);
        window[k] *= window[k];
        window_sum += window[k];
        base[k][0] = 1;
        base[k][1] = cosf(TWO_PI * pos[k]);
        base[k][2] = sinf(TWO_PI * pos[k]);
    }
#pragma omp parallel for schedule(dynamic, 2)
    for (idx z = 0; z < nz; z++)
        for (idx y = 0; y < ny; y++)
            for (idx x = 0; x < nx; x++) {
                const idx i = g.at(z, y, x);
                re[i] = im[i] = 0;
                Profile q;
                if (mask[i] <= 0 || !q.read(g, cosmap, z, y, x, vz[i], vy[i], vx[i], pos, M, .03f)) continue;
                double A[3][4] = {};
                for (int k = 0; k < M; k++)
                    if (q.ok[k])
                        for (int r = 0; r < 3; r++) {
                            const double w = window[k] * base[k][r];
                            for (int c = 0; c < 3; c++) A[r][c] += w * base[k][c];
                            A[r][3] += w * q.value[k];
                        }
                if (A[0][0] < .7 * window_sum) continue;
                for (int r = 1; r < 3; r++) A[r][r] += 1e-3 * A[0][0];
                for (int c = 0; c < 3; c++)  // Gauss-Jordan; the matrix is positive definite
                    for (int r = 0; r < 3; r++)
                        if (r != c) {
                            const double f = A[r][c] / A[c][c];
                            for (int k = c; k < 4; k++) A[r][k] -= f * A[c][k];
                        }
                re[i] = (float)(A[1][3] / A[1][1]);
                im[i] = (float)(-A[2][3] / A[2][2]);
            }
}

// Averages the phase along the sheet: neighbours are rotated by the expected phase step
// first, and weighted down (width `sigma_n`, cells) when they lie off the tangent plane.
void wv_smooth_phase(idx nz, idx ny, idx nx, const float* mask, const float* vz, const float* vy, const float* vx,
                     float* re, float* im, float sigma_n, int passes) {
    const Grid g{nz, ny, nx};
    const idx n = g.size();
    vector<float> nre(n), nim(n);
    const float k2 = 1 / (2 * sigma_n * sigma_n);
    for (int pass = 0; pass < passes; pass++) {
#pragma omp parallel for schedule(dynamic, 2)
        for (idx z = 0; z < nz; z++)
            for (idx y = 0; y < ny; y++)
                for (idx x = 0; x < nx; x++) {
                    const idx i = g.at(z, y, x);
                    nre[i] = nim[i] = 0;
                    if (mask[i] <= 0) continue;
                    const float r = norm3(vz[i], vy[i], vx[i]) + 1e-9f;
                    float sr = 0, si = 0, sw = 0;
                    for (int dz = -1; dz <= 1; dz++)
                        for (int dy = -1; dy <= 1; dy++)
                            for (int dx = -1; dx <= 1; dx++) {
                                if (!g.inside(z + dz, y + dy, x + dx)) continue;
                                const idx j = i + (dz * ny + dy) * nx + dx;
                                if (mask[j] <= 0) continue;
                                const float step = .5f * ((vz[i] + vz[j]) * dz + (vy[i] + vy[j]) * dy +
                                                          (vx[i] + vx[j]) * dx);
                                const float off = (vz[i] * dz + vy[i] * dy + vx[i] * dx) / r;
                                const float w = expf(-off * off * k2 - .25f * (dz * dz + dy * dy + dx * dx));
                                const float c = cosf(TWO_PI * step), s = sinf(TWO_PI * step);
                                sr += w * (re[j] * c + im[j] * s);
                                si += w * (im[j] * c - re[j] * s);
                                sw += w;
                            }
                    nre[i] = sr / sw;
                    nim[i] = si / sw;
                }
#pragma omp parallel for
        for (idx i = 0; i < n; i++) {
            re[i] = nre[i];
            im[i] = nim[i];
        }
    }
}

// ---------------------------------------------------------------------------------------
// 3. Patches and votes.  Cells are joined most reliable link first into patches of at most
//    `max_cells`; inside a patch the winding is known up to one integer.  Every link that
//    crosses two patches votes for the integer difference between them.
//    Returns the number of patches; votes come out as (a, b, k, lo, hi): "m[b] - m[a] = k",
//    at a cost of `lo` per unit below k and `hi` per unit above it.
//
//    A sheet can hide (torn off, or pressed onto its neighbour) but it cannot appear out of
//    nothing.  A link that crosses windings therefore costs `hidden` times more when the
//    solution has fewer windings than the link saw than when it has more.
// ---------------------------------------------------------------------------------------
struct UnionFind {
    vector<int32_t> parent, offset, size;
    explicit UnionFind(idx n) : parent(n), offset(n, 0), size(n, 1) {
        for (idx i = 0; i < n; i++) parent[i] = i;
    }
    // integer(i) = integer(root) + off
    int32_t root(int32_t i, int& off) {
        int32_t r = i;
        int t = 0;
        while (parent[r] != r) {
            t += offset[r];
            r = parent[r];
        }
        off = t;
        int32_t c = i;
        int rest = t;
        while (parent[c] != r && c != r) {
            const int32_t next = parent[c];
            const int o = offset[c];
            parent[c] = r;
            offset[c] = rest;
            rest -= o;
            c = next;
        }
        return r;
    }
    void join(int32_t a, int32_t b, int d) {  // integer(b) = integer(a) + d
        if (size[a] >= size[b]) {
            parent[b] = a;
            offset[b] = d;
            size[a] += size[b];
        } else {
            parent[a] = b;
            offset[a] = -d;
            size[b] += size[a];
        }
    }
};

struct VoteKey {
    int32_t a, b, k;
    bool operator==(const VoteKey& o) const { return a == o.a && b == o.b && k == o.k; }
};
struct VoteHash {
    size_t operator()(const VoteKey& q) const {
        return ((size_t)q.a * 1000003u) ^ ((size_t)q.b * 7919u << 7) ^ (size_t)(q.k + 512);
    }
};
struct Cost {
    float lo = 0, hi = 0;
};
struct VoteMap : std::unordered_map<VoteKey, Cost, VoteHash> {
    void add(int32_t a, int32_t b, int32_t k, float lo, float hi) {
        if (a > b) {
            std::swap(a, b);
            std::swap(lo, hi);
            k = -k;
        }
        Cost& c = (*this)[{a, b, k}];
        c.lo += lo;
        c.hi += hi;
    }
    idx write(idx cap, int32_t* ea, int32_t* eb, int32_t* ek, float* lo, float* hi) const {
        idx m = 0;
        for (const auto& q : *this) {
            if (m < cap) {
                ea[m] = q.first.a;
                eb[m] = q.first.b;
                ek[m] = q.first.k;
                lo[m] = q.second.lo;
                hi[m] = q.second.hi;
            }
            m++;
        }
        return m;
    }
};

idx wv_patches(idx nz, idx ny, idx nx, const float* mask, const float* vz, const float* vy, const float* vx,
               const float* theta, float chi, const float* re, const float* im, float strong, float t0,
               float max_misfit, float floor_w, float density_scale, float hidden, idx max_cells, int32_t* patch,
               int32_t* inner, idx cap, int32_t* ea, int32_t* eb, int32_t* ek, float* lo, float* hi, idx* n_votes) {
    const Grid g{nz, ny, nx};
    const idx n = g.size();
    const int BINS = 2048;
    const float kt = chi / TWO_PI;
    vector<float> frac(n, 0), amp(n, 0);
#pragma omp parallel for
    for (idx i = 0; i < n; i++)
        if (mask[i] > 0) {
            amp[i] = sqrtf(re[i] * re[i] + im[i] * im[i]);
            frac[i] = atan2f(im[i], re[i]) / TWO_PI + kt * theta[i];
        }
    // One link: does it hold, for which integer, and how much is it worth?
    // t = windings from i to j, outwards positive.
    auto link = [&](idx i, int d, idx z, idx y, idx x, idx& j, int& k, float& w, float& t) -> bool {
        const idx a = z + STEP[d][0], b = y + STEP[d][1], c = x + STEP[d][2];
        if (!g.inside(a, b, c)) return false;
        j = g.at(a, b, c);
        if (mask[j] <= 0 || amp[i] <= 0 || amp[j] <= 0) return false;
        t = density_scale * .5f *
            ((vz[i] + vz[j]) * STEP[d][0] + (vy[i] + vy[j]) * STEP[d][1] + (vx[i] + vx[j]) * STEP[d][2]);
        const float q = t + kt * wrap(theta[j] - theta[i]) - (frac[j] - frac[i]);
        const float kk = floorf(q + .5f);
        k = (int)kk;
        const float misfit = fabsf(q - kk) / max_misfit;
        if (misfit >= 1) return false;
        const float m = std::min(std::min(amp[i], amp[j]) / strong, 1.f);
        w = m * (1 - misfit * misfit) / (1 + (t / t0) * (t / t0));  // links along the sheet (small t) count most
        return w > floor_w;
    };
    auto for_links = [&](auto&& fn) {
        for (idx z = 0; z < nz; z++)
            for (idx y = 0; y < ny; y++)
                for (idx x = 0; x < nx; x++) {
                    const idx i = g.at(z, y, x);
                    if (mask[i] <= 0) continue;
                    for (int d = 0; d < 9; d++) {
                        idx j;
                        int k;
                        float w, t;
                        if (link(i, d, z, y, x, j, k, w, t)) fn(i, d, w);
                    }
                }
    };
    auto bin = [&](float w) { return BINS - 1 - std::min(BINS - 1, (int)(w * BINS)); };
    vector<idx> start(BINS + 1, 0);
    for_links([&](idx, int, float w) { start[bin(w) + 1]++; });
    for (int b = 0; b < BINS; b++) start[b + 1] += start[b];
    const idx E = start[BINS];
    vector<uint32_t> order(E);
    {
        vector<idx> next(start.begin(), start.end() - 1);
        for_links([&](idx i, int d, float w) { order[next[bin(w)]++] = ((uint32_t)i << 4) | d; });
    }
    UnionFind uf(n);
    auto unpack = [&](uint32_t e, idx& i, idx& j, int& k, float& w, float& t) {
        i = e >> 4;
        link(i, e & 15, i / (ny * nx), (i / nx) % ny, i % nx, j, k, w, t);
    };
    for (idx q = 0; q < E; q++) {
        idx i = 0, j = 0;
        int k = 0, oa, ob;
        float w = 0, t = 0;
        unpack(order[q], i, j, k, w, t);
        const int32_t ra = uf.root(i, oa), rb = uf.root(j, ob);
        if (ra == rb || (idx)uf.size[ra] + uf.size[rb] > max_cells) continue;
        uf.join(ra, rb, oa + k - ob);
    }
    vector<int32_t> id(n, -1);
    int32_t n_patches = 0;
    for (idx i = 0; i < n; i++)
        if (mask[i] > 0 && amp[i] > 0 && uf.parent[i] == i && uf.size[i] > 1) id[i] = n_patches++;
    VoteMap votes;
    for (idx q = 0; q < E; q++) {
        idx i = 0, j = 0;
        int k = 0, oa, ob;
        float w = 0, t = 0;
        unpack(order[q], i, j, k, w, t);
        const int32_t a = id[uf.root(i, oa)], b = id[uf.root(j, ob)];
        if (a == b || a < 0 || b < 0) continue;
        const float dear = w * (1 + (hidden - 1) * std::min(1.f, fabsf(t) / .3f));
        votes.add(a, b, oa + k - ob, t > 0 ? dear : w, t > 0 ? w : dear);
    }
    *n_votes = votes.write(cap, ea, eb, ek, lo, hi);
    for (idx i = 0; i < n; i++) {
        patch[i] = -1;
        inner[i] = 0;
        if (mask[i] > 0 && amp[i] > 0) {
            int o;
            const int32_t r = uf.root(i, o);
            if (id[r] < 0) continue;
            patch[i] = id[r];
            inner[i] = o;
        }
    }
    return n_patches;
}

// ---------------------------------------------------------------------------------------
// 4. Cells without a patch take the value their neighbours predict, layer by layer.
//    `g` is the value inside the patch (fraction + inner integer).  Returns what is left.
// ---------------------------------------------------------------------------------------
idx wv_fill(idx nz, idx ny, idx nx, const uint8_t* mask, const float* vz, const float* vy, const float* vx,
            float density_scale, int32_t* patch, float* g_, int max_layers) {
    const Grid g{nz, ny, nx};
    const idx n = g.size();
    vector<idx> front, next;
    vector<uint8_t> queued(n, 0);
    auto neighbours = [&](idx i, auto&& fn) {
        const idx z = i / (ny * nx), y = (i / nx) % ny, x = i % nx;
        for (int a = -1; a <= 1; a++)
            for (int b = -1; b <= 1; b++)
                for (int c = -1; c <= 1; c++) {
                    if ((!a && !b && !c) || !g.inside(z + a, y + b, x + c)) continue;
                    const idx j = g.at(z + a, y + b, x + c);
                    if (mask[j]) fn(j, a, b, c);
                }
    };
    for (idx i = 0; i < n; i++)
        if (mask[i] && patch[i] < 0) {
            bool touches = false;
            neighbours(i, [&](idx j, int, int, int) { touches |= patch[j] >= 0; });
            if (touches) {
                front.push_back(i);
                queued[i] = 1;
            }
        }
    vector<int32_t> new_patch;
    vector<float> new_value;
    for (int layer = 0; layer < max_layers && !front.empty(); layer++) {
        const idx m = front.size();
        new_patch.assign(m, -1);
        new_value.assign(m, 0);
#pragma omp parallel for schedule(dynamic, 4096)
        for (idx q = 0; q < m; q++) {
            const idx i = front[q];
            int32_t who[26];
            float w[26], s[26];
            int c = 0;
            neighbours(i, [&](idx j, int a, int b, int d) {
                if (patch[j] < 0) return;
                const float t = density_scale * .5f * ((vz[i] + vz[j]) * a + (vy[i] + vy[j]) * b + (vx[i] + vx[j]) * d);
                const float e = 1 / (.01f + t * t) / (a * a + b * b + d * d), value = g_[j] - t;
                for (int h = 0; h < c; h++)
                    if (who[h] == patch[j]) {
                        w[h] += e;
                        s[h] += e * value;
                        return;
                    }
                who[c] = patch[j];
                w[c] = e;
                s[c] = e * value;
                c++;
            });
            int best = -1;
            for (int h = 0; h < c; h++)
                if (best < 0 || w[h] > w[best]) best = h;
            if (best >= 0) {
                new_patch[q] = who[best];
                new_value[q] = s[best] / w[best];
            }
        }
        for (idx q = 0; q < m; q++)
            if (new_patch[q] >= 0) {
                patch[front[q]] = new_patch[q];
                g_[front[q]] = new_value[q];
            }
        next.clear();
        for (idx q = 0; q < m; q++)
            if (new_patch[q] >= 0)
                neighbours(front[q], [&](idx j, int, int, int) {
                    if (patch[j] < 0 && !queued[j]) {
                        queued[j] = 1;
                        next.push_back(j);
                    }
                });
        front.swap(next);
    }
    idx left = 0;
    for (idx i = 0; i < n; i++) left += mask[i] && patch[i] < 0;
    return left;
}

// Votes between touching patches of different connected groups, so that no group floats free.
idx wv_bridge_votes(idx nz, idx ny, idx nx, const uint8_t* mask, const float* vz, const float* vy, const float* vx,
                    float density_scale, const int32_t* patch, const float* g_, const int32_t* group, float t0,
                    float weight, idx cap, int32_t* ea, int32_t* eb, int32_t* ek, float* lo, float* hi) {
    const Grid g{nz, ny, nx};
    VoteMap votes;
    for (idx z = 0; z < nz; z++)
        for (idx y = 0; y < ny; y++)
            for (idx x = 0; x < nx; x++) {
                const idx i = g.at(z, y, x);
                if (!mask[i] || patch[i] < 0) continue;
                for (int d = 0; d < 9; d++) {
                    if (!g.inside(z + STEP[d][0], y + STEP[d][1], x + STEP[d][2])) continue;
                    const idx j = g.at(z + STEP[d][0], y + STEP[d][1], x + STEP[d][2]);
                    if (!mask[j] || patch[j] < 0 || group[patch[i]] == group[patch[j]]) continue;
                    const float t = density_scale * .5f * ((vz[i] + vz[j]) * STEP[d][0] + (vy[i] + vy[j]) * STEP[d][1] +
                                                           (vx[i] + vx[j]) * STEP[d][2]);
                    const float q = t + g_[i] - g_[j], k = floorf(q + .5f), e = fabsf(q - k) * 2;
                    const float w = weight * (1 - e * e) / (1 + (t / t0) * (t / t0));
                    votes.add(patch[i], patch[j], (int)k, w, w);
                }
            }
    return votes.write(cap, ea, eb, ek, lo, hi);
}

// ---------------------------------------------------------------------------------------
// 5. Smoothing.  Minimises, for a correction e on top of the current field u,
//      sum_cubes  w (G e - b)' [beta nn' + alpha (I - nn')] (G e - b)   (follow the sheet)
//    + sum_edges  iso (e_j - e_i - t)^2                                  (weak, isotropic)
//    + sum_cells  d (e - r)^2                                            (stay on the data)
//    alpha acts along the sheet, beta across it.  G is the mean gradient of a 2x2x2 cube.
// ---------------------------------------------------------------------------------------
#define FOR_GRID                       \
    for (idx z = 0; z < nz; z++)       \
        for (idx y = 0; y < ny; y++)   \
            for (idx x = 0; x < nx; x++)

void wv_sheet_tensor(idx nz, idx ny, idx nx, const float* mask, const float* vz, const float* vy, const float* vx,
                     const float* theta, const float* u, float chi, float alpha, float beta, float* T, float* R) {
    const idx n = nz * ny * nx, P = nx * ny;
    idx corner[8];
    for (int k = 0; k < 8; k++) corner[k] = ((k >> 2) & 1) * P + ((k >> 1) & 1) * nx + (k & 1);
    const float kt = chi / TWO_PI;
#pragma omp parallel for schedule(static)
    FOR_GRID {
        const idx i = (z * ny + y) * nx + x;
        for (int a = 0; a < 6; a++) T[a * n + i] = 0;
        for (int a = 0; a < 3; a++) R[a * n + i] = 0;
        if (z == nz - 1 || y == ny - 1 || x == nx - 1) continue;
        float w = 1e9;
        for (int k = 0; k < 8; k++) w = fminf(w, mask[i + corner[k]]);
        if (w <= 0) continue;
        float m[3] = {0, 0, 0};
        for (int k = 0; k < 8; k++) {
            const idx j = i + corner[k];
            const float s = vz[j] * vz[i] + vy[j] * vy[i] + vx[j] * vx[i] < 0 ? -1 : 1;
            m[0] += s * vz[j] / 8;
            m[1] += s * vy[j] / 8;
            m[2] += s * vx[j] / 8;
        }
        const float r = norm3(m[0], m[1], m[2]) + 1e-9f, q[3] = {m[0] / r, m[1] / r, m[2] / r};
        const int bit[3] = {2, 1, 0};
        float b[3];
        for (int a = 0; a < 3; a++) {
            float du = 0, dt = 0;
            for (int k = 0; k < 8; k++)
                if (!((k >> bit[a]) & 1)) {
                    const idx j = i + corner[k], l = i + corner[k | (1 << bit[a])];
                    du += u[l] - u[j];
                    dt += wrap(theta[l] - theta[j]);
                }
            b[a] = m[a] + kt * dt / 4 - du / 4;
        }
        float A[3][3];
        for (int a = 0; a < 3; a++)
            for (int d = 0; d < 3; d++) A[a][d] = w * ((a == d ? alpha : 0) + (beta - alpha) * q[a] * q[d]);
        int e = 0;
        for (int a = 0; a < 3; a++)
            for (int d = a; d < 3; d++) T[(e++) * n + i] = A[a][d];
        for (int a = 0; a < 3; a++) R[a * n + i] = A[a][0] * b[0] + A[a][1] * b[1] + A[a][2] * b[2];
    }
}

void wv_edges(idx nz, idx ny, idx nx, const float* mask, const float* vz, const float* vy, const float* vx,
              const float* theta, const float* u, float chi, float iso, float* w, float* t) {
    const idx n = nz * ny * nx, off[3] = {nx * ny, nx, 1};
    const float* v[3] = {vz, vy, vx};
    const float kt = chi / TWO_PI;
    for (int a = 0; a < 3; a++) {
#pragma omp parallel for schedule(static)
        FOR_GRID {
            const idx i = (z * ny + y) * nx + x;
            w[a * n + i] = t[a * n + i] = 0;
            if ((a == 0 && z == nz - 1) || (a == 1 && y == ny - 1) || (a == 2 && x == nx - 1)) continue;
            const idx j = i + off[a];
            if (mask[i] <= 0 || mask[j] <= 0) continue;
            w[a * n + i] = iso * fminf(mask[i], mask[j]);
            t[a * n + i] = .5f * (v[a][i] + v[a][j]) + kt * wrap(theta[j] - theta[i]) - (u[j] - u[i]);
        }
    }
}

// o = G' F: every cube hands its flux to its eight corners.  F is zero on the last row of
// each direction, where no cube starts.
static void gather(idx nz, idx ny, idx nx, const float* F, float* o) {
    const idx n = nz * ny * nx, P = nx * ny;
#pragma omp parallel for schedule(static)
    for (idx z = 0; z < nz; z++)
        for (idx y = 0; y < ny; y++) {
            float* __restrict out = o + z * P + y * nx;
            for (idx x = 0; x < nx; x++) out[x] = 0;
            for (int a = 0; a < 2; a++)
                for (int b = 0; b < 2; b++) {
                    if (z - a < 0 || y - b < 0) continue;
                    const float* f0 = F + (z - a) * P + (y - b) * nx;
                    const float *f1 = f0 + n, *f2 = f1 + n;
                    const float sa = a ? .25f : -.25f, sb = b ? .25f : -.25f;
                    out[0] += sa * f0[0] + sb * f1[0] - .25f * f2[0];
#pragma omp simd
                    for (idx x = 1; x < nx; x++)
                        out[x] += sa * (f0[x] + f0[x - 1]) + sb * (f1[x] + f1[x - 1]) + .25f * (f2[x - 1] - f2[x]);
                }
        }
}

// o = (G' T G + edge Laplacian) p.  The innermost loops have no branches, so they vectorise.
static void apply(idx nz, idx ny, idx nx, const float* T, const float* we, const float* p, float* F, float* o) {
    const idx n = nz * ny * nx, P = nx * ny;
#pragma omp parallel for schedule(static)
    for (idx z = 0; z < nz; z++)
        for (idx y = 0; y < ny; y++) {
            const idx i = z * P + y * nx;
            float *__restrict f0 = F + i, *__restrict f1 = f0 + n, *__restrict f2 = f1 + n;
            if (z == nz - 1 || y == ny - 1) {
                for (idx x = 0; x < nx; x++) f0[x] = f1[x] = f2[x] = 0;
                continue;
            }
            const float *a = p + i, *b = a + nx, *c = a + P, *d = c + nx;
            const float *t0 = T + i, *t1 = t0 + n, *t2 = t1 + n, *t3 = t2 + n, *t4 = t3 + n, *t5 = t4 + n;
#pragma omp simd
            for (idx x = 0; x < nx - 1; x++) {
                const float A = a[x] + a[x + 1], B = b[x] + b[x + 1], C = c[x] + c[x + 1], D = d[x] + d[x + 1];
                const float gz = .25f * (C + D - A - B), gy = .25f * (B + D - A - C);
                const float gx = .25f * (a[x + 1] - a[x] + b[x + 1] - b[x] + c[x + 1] - c[x] + d[x + 1] - d[x]);
                f0[x] = t0[x] * gz + t1[x] * gy + t2[x] * gx;
                f1[x] = t1[x] * gz + t3[x] * gy + t4[x] * gx;
                f2[x] = t2[x] * gz + t4[x] * gy + t5[x] * gx;
            }
            f0[nx - 1] = f1[nx - 1] = f2[nx - 1] = 0;
        }
    gather(nz, ny, nx, F, o);
    const float *wz = we, *wy = we + n, *wx = we + 2 * n;  // zero on the last row of their direction
#pragma omp parallel for schedule(static)
    for (idx z = 0; z < nz; z++)
        for (idx y = 0; y < ny; y++) {
            const idx i = z * P + y * nx;
            float* __restrict out = o + i;
            const float *c = p + i, *w = wx + i;
            auto across = [&](const float* weight, const float* other) {
#pragma omp simd
                for (idx x = 0; x < nx; x++) out[x] += weight[x] * (c[x] - other[x]);
            };
            if (z < nz - 1) across(wz + i, c + P);
            if (z > 0) across(wz + i - P, c - P);
            if (y < ny - 1) across(wy + i, c + nx);
            if (y > 0) across(wy + i - nx, c - nx);
#pragma omp simd
            for (idx x = 0; x < nx - 1; x++) out[x] += w[x] * (c[x] - c[x + 1]);
#pragma omp simd
            for (idx x = 1; x < nx; x++) out[x] += w[x - 1] * (c[x] - c[x - 1]);
        }
}

// Jacobi-preconditioned conjugate gradients; returns the iterations used.
int wv_solve(idx nz, idx ny, idx nx, const float* T, const float* R, const float* we, const float* te, const float* d_,
             const float* r_, float* e, int max_iter, double tol) {
    const idx n = nz * ny * nx, P = nx * ny;
    vector<float> F(3 * n), b(n), inv(n, 0), r(n), p(n), q(n);
    const float *wz = we, *wy = we + n, *wx = we + 2 * n, *tz = te, *ty = te + n, *tx = te + 2 * n;
    gather(nz, ny, nx, R, b.data());
#pragma omp parallel for schedule(static)
    FOR_GRID {
        const idx i = (z * ny + y) * nx + x;
        float s = d_[i] * r_[i], g = d_[i];
        if (z < nz - 1) s -= wz[i] * tz[i], g += wz[i];
        if (z > 0) s += wz[i - P] * tz[i - P], g += wz[i - P];
        if (y < ny - 1) s -= wy[i] * ty[i], g += wy[i];
        if (y > 0) s += wy[i - nx] * ty[i - nx], g += wy[i - nx];
        if (x < nx - 1) s -= wx[i] * tx[i], g += wx[i];
        if (x > 0) s += wx[i - 1] * tx[i - 1], g += wx[i - 1];
        b[i] += s;
        for (int k = 0; k < 8; k++) {
            const int a = (k >> 2) & 1, c = (k >> 1) & 1, h = k & 1;
            if (z - a < 0 || y - c < 0 || x - h < 0) continue;
            const idx j = i - a * P - c * nx - h;
            const float sa = a ? 1 : -1, sc = c ? 1 : -1, sh = h ? 1 : -1;
            g += (T[j] + T[3 * n + j] + T[5 * n + j] +
                  2 * (sa * sc * T[n + j] + sa * sh * T[2 * n + j] + sc * sh * T[4 * n + j])) / 16;
        }
        inv[i] = g > 1e-9f ? 1 / g : 0;
    }
    apply(nz, ny, nx, T, we, e, F.data(), q.data());
    double rz = 0, b0 = 0;
#pragma omp parallel for reduction(+ : rz, b0)
    for (idx i = 0; i < n; i++) {
        r[i] = b[i] - q[i] - d_[i] * e[i];
        p[i] = inv[i] * r[i];
        rz += (double)r[i] * p[i];
        b0 += (double)b[i] * inv[i] * b[i];
    }
    int it = 0;
    for (; it < max_iter; it++) {
        apply(nz, ny, nx, T, we, p.data(), F.data(), q.data());
        double pq = 0;
#pragma omp parallel for reduction(+ : pq)
        for (idx i = 0; i < n; i++) {
            q[i] += d_[i] * p[i];
            pq += (double)p[i] * q[i];
        }
        if (pq <= 0) break;
        const float a = rz / pq;
        double rn = 0;
#pragma omp parallel for reduction(+ : rn)
        for (idx i = 0; i < n; i++) {
            e[i] += a * p[i];
            r[i] -= a * q[i];
            rn += (double)r[i] * inv[i] * r[i];
        }
        if (rn < tol * tol * b0) {
            it++;
            break;
        }
        const float be = rn / rz;
        rz = rn;
#pragma omp parallel for
        for (idx i = 0; i < n; i++) p[i] = inv[i] * r[i] + be * p[i];
    }
    return it;
}
}  // extern "C"
