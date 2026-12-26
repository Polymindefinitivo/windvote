// windvote / sheet.cpp
//
// Unrolls the winding field: the papyrus is the level set W = constant.  It is followed
// turn after turn in one slice, extended up and down along the sheet, and then laid flat
// with least-squares natural coordinates (s along the sheet, t up the sheet).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

typedef int64_t idx;
static const double TWO_PI = 6.283185307179586;

namespace {
struct Field {
    idx nz, ny, nx;
    const float *u, *mask, *axis_y, *axis_x;
    double chi;

    double sample(const float* A, double z, double y, double x, bool& ok) const {
        z = std::min(std::max(z, 0.), nz - 1.0001);
        if (y < 0 || x < 0 || y >= ny - 1 || x >= nx - 1) {
            ok = false;
            return 0;
        }
        const idx i = (idx)z, j = (idx)y, k = (idx)x;
        const double a = z - i, b = y - j, c = x - k;
        const float* p = A + (i * ny + j) * nx + k;
        const double v0 = (1 - b) * ((1 - c) * p[0] + c * p[1]) + b * ((1 - c) * p[nx] + c * p[nx + 1]);
        p += ny * nx;
        const double v1 = (1 - b) * ((1 - c) * p[0] + c * p[1]) + b * ((1 - c) * p[nx] + c * p[nx + 1]);
        return (1 - a) * v0 + a * v1;
    }
    void axis(double z, double& cy, double& cx) const {
        z = std::min(std::max(z, 0.), nz - 1.0001);
        const idx i = (idx)z;
        const double a = z - i;
        cx = (1 - a) * axis_x[i] + a * axis_x[i + 1];
        cy = (1 - a) * axis_y[i] + a * axis_y[i + 1];
    }
    double angle(double z, double y, double x) const {
        double cy, cx;
        axis(z, cy, cx);
        return atan2(y - cy, x - cx);
    }
    // winding number, continuous near the reference angle `theta` (updated)
    double winding(double z, double y, double x, double& theta, bool& ok) const {
        double t = angle(z, y, x);
        t += TWO_PI * floor((theta - t) / TWO_PI + .5);
        theta = t;
        return sample(u, z, y, x, ok) - chi * t / TWO_PI;
    }
    bool gradient(const double* p, double theta, double* g) const {
        const double h = .6;
        bool ok = true;
        for (int a = 0; a < 3; a++) {
            double t1 = theta, t2 = theta;
            const double e[3] = {a == 0 ? h : 0, a == 1 ? h : 0, a == 2 ? h : 0};
            const double w1 = winding(p[0] + e[0], p[1] + e[1], p[2] + e[2], t1, ok);
            const double w2 = winding(p[0] - e[0], p[1] - e[1], p[2] - e[2], t2, ok);
            double d = 2 * h;
            if (a == 0) d = std::max(.2, std::min(p[0] + h, nz - 1.0001) - std::max(p[0] - h, 0.));
            g[a] = (w1 - w2) / d;
        }
        return ok;
    }
    // Newton steps back onto W = target; `flat` keeps z fixed
    bool snap(double* p, double& theta, double target, bool flat, int max_steps = 6) const {
        for (int it = 0; it < max_steps; it++) {
            bool ok = true;
            double t = theta;
            const double e = winding(p[0], p[1], p[2], t, ok) - target;
            double g[3];
            if (!ok || !gradient(p, t, g)) return false;
            if (flat) g[0] = 0;
            const double m = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            if (m < 1e-4) return false;
            theta = t;
            if (fabs(e) < 1e-3) return true;
            double q = e / m;
            const double len = fabs(e) / sqrt(m);
            if (len > 1.5) q *= 1.5 / len;
            for (int k = 0; k < 3; k++) p[k] -= q * g[k];
        }
        bool ok = true;
        double t = theta;
        return fabs(winding(p[0], p[1], p[2], t, ok) - target) < .05 && ok;
    }
    bool on_papyrus(const double* p) const {
        bool ok = true;
        return sample(mask, p[0], p[1], p[2], ok) >= .5 && ok;
    }
};
}  // namespace

extern "C" {

// Extends the field into the gaps between sheets, up to `reach` cells away from papyrus, so
// that a sheet can be followed across a crack.  A coarse-to-fine average gives the start,
// red-black relaxation smooths it.  `inside` becomes 1 wherever u is usable.
void wv_inpaint(idx nz, idx ny, idx nx, float* u, const float* mask, int reach, int sweeps, float* inside) {
    struct Level {
        idx nz, ny, nx;
        std::vector<float> value, weight;
    };
    std::vector<Level> pyramid(1);
    Level& base = pyramid[0];
    base.nz = nz, base.ny = ny, base.nx = nx;
    base.value.assign(u, u + nz * ny * nx);
    base.weight.assign(mask, mask + nz * ny * nx);
    for (float& w : base.weight) w = w > 0;
    while (std::max({pyramid.back().ny, pyramid.back().nx}) > 4 && pyramid.size() < 7) {
        const Level& fine = pyramid.back();
        Level c;
        c.nz = (fine.nz + 1) / 2, c.ny = (fine.ny + 1) / 2, c.nx = (fine.nx + 1) / 2;
        c.value.assign(c.nz * c.ny * c.nx, 0), c.weight.assign(c.nz * c.ny * c.nx, 0);
#pragma omp parallel for
        for (idx z = 0; z < c.nz; z++)
            for (idx y = 0; y < c.ny; y++)
                for (idx x = 0; x < c.nx; x++) {
                    float s = 0, w = 0;
                    for (idx a = 2 * z; a < std::min(2 * z + 2, fine.nz); a++)
                        for (idx b = 2 * y; b < std::min(2 * y + 2, fine.ny); b++)
                            for (idx d = 2 * x; d < std::min(2 * x + 2, fine.nx); d++) {
                                const idx i = (a * fine.ny + b) * fine.nx + d;
                                s += fine.weight[i] * fine.value[i];
                                w += fine.weight[i];
                            }
                    const idx i = (z * c.ny + y) * c.nx + x;
                    c.value[i] = w > 0 ? s / w : 0;
                    c.weight[i] = w > 0;
                }
        pyramid.push_back(std::move(c));
    }
    for (int l = (int)pyramid.size() - 2; l >= 0; l--) {
        Level& fine = pyramid[l];
        const Level& c = pyramid[l + 1];
#pragma omp parallel for
        for (idx z = 0; z < fine.nz; z++)
            for (idx y = 0; y < fine.ny; y++)
                for (idx x = 0; x < fine.nx; x++) {
                    const idx i = (z * fine.ny + y) * fine.nx + x;
                    if (fine.weight[i] > 0) continue;
                    const float fz = std::min(std::max(z * .5f - .25f, 0.f), c.nz - 1.f);
                    const float fy = std::min(std::max(y * .5f - .25f, 0.f), c.ny - 1.f);
                    const float fx = std::min(std::max(x * .5f - .25f, 0.f), c.nx - 1.f);
                    const idx z0 = fz, y0 = fy, x0 = fx;
                    float s = 0, w = 0;
                    for (int k = 0; k < 8; k++) {
                        const idx a = std::min(z0 + (k >> 2), c.nz - 1), b = std::min(y0 + ((k >> 1) & 1), c.ny - 1);
                        const idx d = std::min(x0 + (k & 1), c.nx - 1), j = (a * c.ny + b) * c.nx + d;
                        const float q = c.weight[j] * ((k >> 2) ? fz - z0 : 1 - fz + z0) *
                                        (((k >> 1) & 1) ? fy - y0 : 1 - fy + y0) * ((k & 1) ? fx - x0 : 1 - fx + x0);
                        s += q * c.value[j];
                        w += q;
                    }
                    if (w > 1e-6f) {
                        fine.value[i] = s / w;
                        fine.weight[i] = 1;
                    }
                }
    }
    // distance to papyrus, in steps along the axes, up to `reach`
    const idx n = nz * ny * nx, off[6] = {nx * ny, -nx * ny, nx, -nx, 1, -1};
    std::vector<uint8_t> near(n);
#pragma omp parallel for
    for (idx i = 0; i < n; i++) near[i] = mask[i] > 0 ? 1 : 0;
    auto neighbour = [&](idx z, idx y, idx x, int k) {
        return k == 0 ? z + 1 < nz : k == 1 ? z > 0 : k == 2 ? y + 1 < ny : k == 3 ? y > 0 : k == 4 ? x + 1 < nx : x > 0;
    };
    for (int step = 1; step <= reach; step++) {
#pragma omp parallel for
        for (idx z = 0; z < nz; z++)
            for (idx y = 0; y < ny; y++)
                for (idx x = 0; x < nx; x++) {
                    const idx i = (z * ny + y) * nx + x;
                    if (near[i]) continue;
                    for (int k = 0; k < 6; k++)
                        if (neighbour(z, y, x, k) && near[i + off[k]] && near[i + off[k]] <= step) {
                            near[i] = step + 1;
                            break;
                        }
                }
    }
#pragma omp parallel for
    for (idx i = 0; i < n; i++) {
        inside[i] = near[i] > 0;
        if (near[i] > 1) u[i] = pyramid[0].value[i];
    }
    for (int sweep = 0; sweep < 2 * sweeps; sweep++)
#pragma omp parallel for
        for (idx z = 0; z < nz; z++)
            for (idx y = 0; y < ny; y++)
                for (idx x = (z + y + sweep) & 1; x < nx; x += 2) {
                    const idx i = (z * ny + y) * nx + x;
                    if (near[i] < 2) continue;
                    float s = 0;
                    int c = 0;
                    for (int k = 0; k < 6; k++)
                        if (neighbour(z, y, x, k) && near[i + off[k]]) {
                            s += u[i + off[k]];
                            c++;
                        }
                    u[i] += 1.7f * (s / c - u[i]);
                }
}

// Follows the sheet nearest to (z, y, x) in one slice, inwards (direction -1) or outwards
// (+1): the level set W = integer + offset.  Writes points every `step` cells and the
// unwrapped angle; returns how many.  `mask` tells where u is usable (see wv_inpaint).
idx wv_sheet_curve(idx nz, idx ny, idx nx, const float* u, const float* mask, const float* axis_y, const float* axis_x,
                   double chi, double z, double y, double x, double offset, double step, int substeps, int direction,
                   double r_min, idx cap, double* points, double* angles) {
    const Field f{nz, ny, nx, u, mask, axis_y, axis_x, chi};
    double p[3] = {z, y, x}, theta = f.angle(z, y, x), last1 = 0, last2 = 0;
    bool ok = true;
    const double target = round(f.winding(z, y, x, theta, ok) - offset) + offset, h = step / substeps;
    if (!ok || !f.snap(p, theta, target, true)) return 0;
    idx n = 0;
    while (n < cap) {
        if (n && hypot(p[1] - points[3 * n - 2], p[2] - points[3 * n - 1]) < .4 * step) return n;  // stuck
        std::copy(p, p + 3, points + 3 * n);
        angles[n++] = theta;
        for (int k = 0; k < substeps; k++) {
            double g[3];
            if (!f.gradient(p, theta, g)) return n;
            const double m = hypot(g[1], g[2]);
            if (m < .02) return n;
            double t1 = -g[2] / m, t2 = g[1] / m;
            bool flip;
            if (n == 1 && k == 0) {
                double cy, cx;
                f.axis(p[0], cy, cx);
                const double turn = (p[2] - cx) * t1 - (p[1] - cy) * t2;  // sign of d(theta)
                flip = turn * (chi < 0 ? 1 : -1) * (direction < 0 ? 1 : -1) < 0;
            } else {
                flip = t1 * last1 + t2 * last2 < 0;
            }
            if (flip) {
                t1 = -t1;
                t2 = -t2;
            }
            last1 = t1;
            last2 = t2;
            p[1] += h * t1;
            p[2] += h * t2;
            if (!f.snap(p, theta, target, true) || !f.on_papyrus(p)) return n;
        }
        double cy, cx;
        f.axis(p[0], cy, cx);
        if (hypot(p[1] - cy, p[2] - cx) < r_min) return n;
    }
    return n;
}

// grid: rows x cols x 3, angles: rows x cols, both with row `row0` filled in; the other rows
// are found by walking up and down along the sheet, `step` cells per row.  Cells off the
// papyrus become -1.
void wv_sheet_extend(idx nz, idx ny, idx nx, const float* u, const float* mask, const float* axis_y,
                     const float* axis_x, double chi, idx rows, idx cols, idx row0, double step, int substeps,
                     double* grid, double* angles) {
    const Field f{nz, ny, nx, u, mask, axis_y, axis_x, chi};
#pragma omp parallel for schedule(dynamic, 64)
    for (idx c = 0; c < cols; c++)
        for (int side = -1; side <= 1; side += 2) {
            double p[3], theta = angles[row0 * cols + c];
            std::copy(grid + (row0 * cols + c) * 3, grid + (row0 * cols + c) * 3 + 3, p);
            bool alive = p[0] >= 0;
            const double target = alive ? f.winding(p[0], p[1], p[2], theta, alive) : 0;
            for (idx r = row0 + side; r >= 0 && r < rows; r += side) {
                double* out = grid + (r * cols + c) * 3;
                for (int k = 0; k < substeps && alive; k++) {
                    double g[3];
                    alive = f.gradient(p, theta, g);
                    const double m = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
                    if (!alive || m < 1e-4) {
                        alive = false;
                        break;
                    }
                    const double q = g[0] / m, d[3] = {1 - q * g[0], -q * g[1], -q * g[2]};
                    const double h = side * step / substeps / (sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) + 1e-9);
                    for (int a = 0; a < 3; a++) p[a] += h * d[a];
                    alive = p[0] >= 0 && p[0] <= nz - 1 && f.snap(p, theta, target, false) && f.on_papyrus(p);
                }
                for (int a = 0; a < 3; a++) out[a] = alive ? p[a] : -1;
                angles[r * cols + c] = theta;
            }
        }
}

// Winding number at a point whose unwrapped angle is known.
double wv_sheet_level(idx nz, idx ny, idx nx, const float* u, const float* mask, const float* axis_y,
                      const float* axis_x, double chi, const double* point, double angle) {
    const Field f{nz, ny, nx, u, mask, axis_y, axis_x, chi};
    bool ok = true;
    return f.winding(point[0], point[1], point[2], angle, ok);
}

// Moves every mesh point onto W = target, from as far as `max_steps` steps of 1.5 cells away.
// Points that cannot reach it, or land off the papyrus, are dropped.
void wv_sheet_snap(idx nz, idx ny, idx nx, const float* u, const float* mask, const float* axis_y, const float* axis_x,
                   double chi, idx rows, idx cols, double target, int max_steps, double* grid, double* angles) {
    const Field f{nz, ny, nx, u, mask, axis_y, axis_x, chi};
#pragma omp parallel for schedule(dynamic, 4096)
    for (idx i = 0; i < rows * cols; i++)
        if (grid[3 * i] >= 0 &&
            !(f.snap(grid + 3 * i, angles[i], target, false, max_steps) && f.on_papyrus(grid + 3 * i)))
            grid[3 * i] = -1;
#pragma omp parallel for
    for (idx i = 0; i < rows * cols; i++)
        if (grid[3 * i] < 0) grid[3 * i] = grid[3 * i + 1] = grid[3 * i + 2] = -1;
}

// Wanted steps of the natural coordinates along every grid link: ds/dt towards the next
// column (sh, th) and the next row (sv, tv), from the sheet's own along/up directions.
void wv_flat_targets(idx rows, idx cols, const uint8_t* ok, const float* X, const float* up, float* sh, float* sv,
                     float* th, float* tv, float* dir) {
#pragma omp parallel for
    for (idx i = 0; i < rows; i++)
        for (idx j = 0; j < cols; j++) {
            const idx a = i * cols + j;
            float* D = dir + 6 * a;
            std::fill(D, D + 6, 0.f);
            if (!ok[a]) continue;
            const idx l = j && ok[a - 1] ? a - 1 : a, r = j + 1 < cols && ok[a + 1] ? a + 1 : a;
            const idx u = i && ok[a - cols] ? a - cols : a, d = i + 1 < rows && ok[a + cols] ? a + cols : a;
            double h[3], v[3], n[3], t[3], s[3];
            for (int k = 0; k < 3; k++) {
                h[k] = X[3 * r + k] - X[3 * l + k];
                v[k] = X[3 * d + k] - X[3 * u + k];
            }
            n[0] = h[1] * v[2] - h[2] * v[1];
            n[1] = h[2] * v[0] - h[0] * v[2];
            n[2] = h[0] * v[1] - h[1] * v[0];
            const double m = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            if (m < 1e-9) continue;
            for (double& q : n) q /= m;
            const double en = up[0] * n[0] + up[1] * n[1] + up[2] * n[2];
            double tm = 0;
            for (int k = 0; k < 3; k++) {
                t[k] = up[k] - en * n[k];
                tm += t[k] * t[k];
            }
            tm = sqrt(tm);
            if (tm < 1e-6) continue;
            if (t[0] * v[0] + t[1] * v[1] + t[2] * v[2] < 0) tm = -tm;
            for (double& q : t) q /= tm;
            s[0] = t[1] * n[2] - t[2] * n[1];
            s[1] = t[2] * n[0] - t[0] * n[2];
            s[2] = t[0] * n[1] - t[1] * n[0];
            const double sign = s[0] * h[0] + s[1] * h[1] + s[2] * h[2] < 0 ? -1 : 1;
            for (int k = 0; k < 3; k++) {
                D[k] = sign * s[k];
                D[3 + k] = t[k];
            }
        }
#pragma omp parallel for
    for (idx i = 0; i < rows; i++)
        for (idx j = 0; j < cols; j++) {
            const idx a = i * cols + j;
            sh[a] = sv[a] = th[a] = tv[a] = 0;
            if (!ok[a]) continue;
            for (int down = 0; down < 2; down++) {
                if (down ? i + 1 >= rows : j + 1 >= cols) continue;
                const idx b = down ? a + cols : a + 1;
                if (!ok[b]) continue;
                double ds = 0, dt = 0;
                for (int k = 0; k < 3; k++) {
                    const double d = X[3 * b + k] - X[3 * a + k];
                    ds += .5 * d * (dir[6 * a + k] + dir[6 * b + k]);
                    dt += .5 * d * (dir[6 * a + 3 + k] + dir[6 * b + 3 + k]);
                }
                (down ? sv : sh)[a] = ds;
                (down ? tv : th)[a] = dt;
            }
        }
}

// Least squares  sum (x_b - x_a - d_ab)^2  on the grid: conjugate gradients with a diagonal
// plus whole-column preconditioner (the grid is thousands of times longer than high).
idx wv_flat_solve(idx rows, idx cols, const uint8_t* ok, const float* dh, const float* dv, double* x, int max_iter,
                  double tol) {
    const idx n = rows * cols;
    std::vector<double> b(n, 0), r(n, 0), p(n), q(n), z(n), diag(n, 0), ch(cols, 0), cd(cols, 1e-6), cc(cols, 0), cg(cols);
    for (idx i = 0; i < rows; i++)
        for (idx j = 0; j < cols; j++) {
            const idx a = i * cols + j;
            if (!ok[a]) continue;
            if (j + 1 < cols && ok[a + 1]) {
                b[a] -= dh[a];
                b[a + 1] += dh[a];
                diag[a]++;
                diag[a + 1]++;
                ch[j]++;
                cd[j]++;
                cd[j + 1]++;
            }
            if (i + 1 < rows && ok[a + cols]) {
                b[a] -= dv[a];
                b[a + cols] += dv[a];
                diag[a]++;
                diag[a + cols]++;
            }
        }
    cc[0] = -ch[0] / cd[0];
    for (idx j = 1; j < cols; j++) {
        cd[j] += ch[j - 1] * cc[j - 1];
        cc[j] = -ch[j] / cd[j];
    }
    auto apply = [&](const double* X, double* Y) {
#pragma omp parallel for
        for (idx i = 0; i < rows; i++)
            for (idx j = 0; j < cols; j++) {
                const idx a = i * cols + j;
                Y[a] = 0;
                if (!ok[a]) continue;
                double s = (diag[a] + 1e-9) * X[a];
                if (j && ok[a - 1]) s -= X[a - 1];
                if (j + 1 < cols && ok[a + 1]) s -= X[a + 1];
                if (i && ok[a - cols]) s -= X[a - cols];
                if (i + 1 < rows && ok[a + cols]) s -= X[a + cols];
                Y[a] = s;
            }
    };
    auto precondition = [&]() {
        std::fill(cg.begin(), cg.end(), 0.);
#pragma omp parallel for
        for (idx block = 0; block < (cols + 1023) / 1024; block++)
            for (idx i = 0; i < rows; i++)
                for (idx j = block * 1024; j < std::min(cols, (block + 1) * 1024); j++) cg[j] += r[i * cols + j];
        cg[0] /= cd[0];
        for (idx j = 1; j < cols; j++) cg[j] = (cg[j] + ch[j - 1] * cg[j - 1]) / cd[j];
        for (idx j = cols - 2; j >= 0; j--) cg[j] -= cc[j] * cg[j + 1];
        double rz = 0;
#pragma omp parallel for reduction(+ : rz)
        for (idx i = 0; i < rows; i++)
            for (idx j = 0; j < cols; j++) {
                const idx a = i * cols + j;
                z[a] = diag[a] > 0 ? r[a] / diag[a] + cg[j] : 0;
                rz += r[a] * z[a];
            }
        return rz;
    };
    apply(x, q.data());
    for (idx a = 0; a < n; a++) r[a] = ok[a] && diag[a] > 0 ? b[a] - q[a] : 0;
    double rz = precondition();
    const double r0 = rz;
    p = z;
    int it = 0;
    for (; it < max_iter && rz > tol * tol * r0; it++) {
        apply(p.data(), q.data());
        double pq = 0;
#pragma omp parallel for reduction(+ : pq)
        for (idx a = 0; a < n; a++) pq += p[a] * q[a];
        const double al = rz / pq;
#pragma omp parallel for
        for (idx a = 0; a < n; a++) {
            x[a] += al * p[a];
            r[a] -= al * q[a];
        }
        const double next = precondition(), be = next / rz;
        rz = next;
#pragma omp parallel for
        for (idx a = 0; a < n; a++) p[a] = z[a] + be * p[a];
    }
    return it;
}

// Draws the old mesh into a regular grid of the flat coordinates.  Returns the filled cells.
idx wv_flat_resample(idx rows, idx cols, const uint8_t* ok, const float* X, const double* s, const double* t, double step,
                     idx out_rows, idx out_cols, float* Y, double max_cell) {
    std::fill(Y, Y + 3 * out_rows * out_cols, -1.f);
    idx filled = 0;
    for (idx i = 0; i + 1 < rows; i++)
        for (idx j = 0; j + 1 < cols; j++) {
            const idx q[4] = {i * cols + j, i * cols + j + 1, (i + 1) * cols + j, (i + 1) * cols + j + 1};
            for (int half = 0; half < 2; half++) {
                const idx a = q[half ? 3 : 0], b = q[1], c = q[2];
                if (!ok[a] || !ok[b] || !ok[c]) continue;
                const double xa = s[a] / step, ya = t[a] / step, xb = s[b] / step, yb = t[b] / step;
                const double xc = s[c] / step, yc = t[c] / step;
                const double det = (xb - xa) * (yc - ya) - (xc - xa) * (yb - ya);
                if (fabs(det) < 1e-9) continue;
                const double x0 = std::min({xa, xb, xc}), x1 = std::max({xa, xb, xc});
                const double y0 = std::min({ya, yb, yc}), y1 = std::max({ya, yb, yc});
                if (x1 - x0 > max_cell || y1 - y0 > max_cell) continue;
                for (idx r = (idx)ceil(y0 - 1e-9); r <= y1 + 1e-9; r++)
                    for (idx k = (idx)ceil(x0 - 1e-9); k <= x1 + 1e-9; k++) {
                        if (r < 0 || k < 0 || r >= out_rows || k >= out_cols) continue;
                        const double v = ((k - xa) * (yc - ya) - (xc - xa) * (r - ya)) / det;
                        const double w = ((xb - xa) * (r - ya) - (k - xa) * (yb - ya)) / det;
                        if (v < -1e-6 || w < -1e-6 || v + w > 1 + 1e-6) continue;
                        float* o = Y + 3 * (r * out_cols + k);
                        filled += o[0] < 0;
                        for (int m = 0; m < 3; m++)
                            o[m] = (1 - v - w) * X[3 * a + m] + v * X[3 * b + m] + w * X[3 * c + m];
                    }
            }
        }
    return filled;
}

// Trilinear samples of a uint8 box at p + d n, for every point p (z, y, x in box voxels) and
// every depth d; out[depth][point].  Outside the box the nearest voxel counts.
void wv_sample(idx nz, idx ny, idx nx, const uint8_t* box, idx count, const float* p, const float* n,
               idx layers, const float* depths, uint8_t* out) {
    const float top[3] = {float(nz - 1), float(ny - 1), float(nx - 1)};
#pragma omp parallel for schedule(static)
    for (idx i = 0; i < count; ++i)
        for (idx k = 0; k < layers; ++k) {
            idx lo[3], hi[3];
            float w[3];
            for (int a = 0; a < 3; ++a) {
                const float q = std::min(std::max(p[3 * i + a] + depths[k] * n[3 * i + a], 0.f), top[a]);
                lo[a] = idx(q);
                hi[a] = std::min(lo[a] + 1, idx(top[a]));
                w[a] = q - float(lo[a]);
            }
            float value = 0;
            for (int c = 0; c < 8; ++c) {
                const idx z = c & 4 ? hi[0] : lo[0], y = c & 2 ? hi[1] : lo[1], x = c & 1 ? hi[2] : lo[2];
                value += (c & 4 ? w[0] : 1 - w[0]) * (c & 2 ? w[1] : 1 - w[1]) * (c & 1 ? w[2] : 1 - w[2]) *
                         float(box[(z * ny + y) * nx + x]);
            }
            out[k * count + i] = uint8_t(value + .5f);
        }
}

// Semi-global matching: for every node of a grid, how good each layer is when neighbouring nodes
// may differ by one layer at the price p1 and by more at the price p2.  gain[node][layer], higher
// is better; total[node][layer] is the sum over eight directions, higher is better.
void wv_match(idx rows, idx cols, idx layers, const float* gain, float p1, float p2, float* total) {
    std::fill(total, total + rows * cols * layers, 0.f);
    const int steps[8][2] = {{0, 1}, {0, -1}, {1, 0}, {-1, 0}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    for (const auto& s : steps) {
        const int dr = s[0], dc = s[1];
        // lines of nodes in direction (dr, dc): each starts where the previous node is off the grid
        std::vector<std::pair<idx, idx>> starts;
        for (idx r = 0; r < rows; ++r)
            for (idx c = 0; c < cols; ++c) {
                if (r - dr >= 0 && r - dr < rows && c - dc >= 0 && c - dc < cols) {
                    if (dr == 0) c = dc > 0 ? cols : std::max(c, cols - 2);
                    continue;
                }
                starts.emplace_back(r, c);
            }
#pragma omp parallel
        {
            std::vector<float> last(layers), now(layers);
#pragma omp for schedule(dynamic, 16)
            for (idx q = 0; q < idx(starts.size()); ++q) {
                std::fill(last.begin(), last.end(), 0.f);
                float best = 0;
                for (idx r = starts[q].first, c = starts[q].second; r >= 0 && r < rows && c >= 0 && c < cols; r += dr, c += dc) {
                    const float* g = gain + (r * cols + c) * layers;
                    float* t = total + (r * cols + c) * layers;
                    float top = -1e30f;
                    for (idx k = 0; k < layers; ++k) {
                        float from = std::max(last[k], best - p2);
                        if (k > 0) from = std::max(from, last[k - 1] - p1);
                        if (k + 1 < layers) from = std::max(from, last[k + 1] - p1);
                        now[k] = g[k] + from - best;
                        top = std::max(top, now[k]);
                    }
                    for (idx k = 0; k < layers; ++k)
#pragma omp atomic
                        t[k] += now[k];
                    best = top;
                    last.swap(now);
                }
            }
        }
    }
}
}  // extern "C"
