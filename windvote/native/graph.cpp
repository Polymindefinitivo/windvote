// windvote / graph.cpp
//
// Minimises  E(m) = sum_e c_e(m[b_e] - m[a_e] - k_e)  over integers m, with one unknown per
// patch and one term per vote:  c(x) = lo * |x| for x < 0 and hi * |x| for x > 0.
//
//   wv_reduce    merges patches whose relative integer is already settled.  If the votes
//                between i and j are worth at least as much as all other votes of i
//                together, some optimal solution keeps them at their preferred difference,
//                so i can be folded into j.  This is exact, and is repeated to a fixpoint.
//   wv_mincut    improves m by moves "add d to any subset of patches", d in `jumps`.  The
//                best subset is a minimum cut (own implementation: two search trees that
//                are kept between augmentations).  When no unit move helps, m is optimal,
//                because E is L-natural convex.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <limits>
#include <unordered_map>
#include <vector>

using std::vector;
typedef int64_t idx;

namespace {

struct Vote {
    int32_t k;
    double lo, hi;
    double most() const { return std::max(lo, hi); }
};
typedef vector<Vote> Votes;

inline double cost_of(double x, double lo, double hi) { return x < 0 ? -x * lo : x * hi; }

void add_vote(Votes& v, int32_t k, double lo, double hi) {
    for (auto& q : v)
        if (q.k == k) {
            q.lo += lo;
            q.hi += hi;
            return;
        }
    v.push_back({k, lo, hi});
}

// Preferred difference of a pair and the smaller slope next to it: the least it costs, per
// unit, to move away from it.
double grip(const Votes& v, int32_t& k0) {
    if (v.size() == 1) {
        k0 = v[0].k;
        return std::min(v[0].lo, v[0].hi);
    }
    Votes s(v);
    std::sort(s.begin(), s.end(), [](const Vote& a, const Vote& b) { return a.k < b.k; });
    double slope = 0;  // of the summed cost, left of the first vote
    for (const auto& q : s) slope -= q.lo;
    for (const auto& q : s) {
        const double right = slope + q.lo + q.hi;
        if (right >= 0) {
            k0 = q.k;
            return std::min(right, -slope);
        }
        slope = right;
    }
    k0 = s.back().k;
    return 0;
}

struct MinCut {
    static const int NONE = -1, TERMINAL = -2, ORPHAN = -3;
    struct Arc {
        int32_t head, next;
        double cap;
    };                     // arc 2e runs a -> b, arc 2e+1 runs b -> a
    vector<Arc> arc;
    vector<int32_t> first, parent, stamp, dist;
    vector<double> excess;  // > 0: capacity from the source, < 0: to the sink
    vector<uint8_t> sink_tree, active;
    std::deque<int32_t> queue;
    vector<int32_t> orphans;
    int32_t clock = 0;

    void build(int n, idx m, const int32_t* a, const int32_t* b) {
        arc.resize(2 * m);
        first.assign(n, NONE);
        for (idx e = 0; e < m; e++) {
            arc[2 * e] = {b[e], first[a[e]], 0};
            first[a[e]] = 2 * e;
            arc[2 * e + 1] = {a[e], first[b[e]], 0};
            first[b[e]] = 2 * e + 1;
        }
        parent.resize(n);
        stamp.resize(n);
        dist.resize(n);
        excess.resize(n);
        sink_tree.resize(n);
        active.resize(n);
    }
    void activate(int i) {
        if (!active[i]) {
            active[i] = 1;
            queue.push_back(i);
        }
    }
    void orphan(int i) {
        parent[i] = ORPHAN;
        orphans.push_back(i);
    }
    // capacity in the direction source -> sink of the tree arc between i and its parent
    double& tree_cap(int i) { return sink_tree[i] ? arc[parent[i]].cap : arc[parent[i] ^ 1].cap; }

    void augment(int e) {  // arc e: node of the source tree -> node of the sink tree
        double f = arc[e].cap;
        const int ends[2] = {arc[e ^ 1].head, arc[e].head};
        for (int side = 0; side < 2; side++) {
            int i = ends[side];
            for (; parent[i] != TERMINAL; i = arc[parent[i]].head) f = std::min(f, tree_cap(i));
            f = std::min(f, fabs(excess[i]));
        }
        arc[e].cap -= f;
        arc[e ^ 1].cap += f;
        for (int side = 0; side < 2; side++) {
            int i = ends[side];
            while (parent[i] != TERMINAL) {
                const int p = parent[i], up = arc[p].head;
                double& forward = tree_cap(i);
                double& backward = side ? arc[p ^ 1].cap : arc[p].cap;
                backward += f;
                forward -= f;
                if (forward <= 0) {
                    forward = 0;
                    orphan(i);
                }
                i = up;
            }
            excess[i] += side ? f : -f;
            if (side ? excess[i] >= 0 : excess[i] <= 0) {
                excess[i] = 0;
                orphan(i);
            }
        }
    }
    void adopt(int i) {
        const bool s = sink_tree[i];
        int best = NONE;
        int32_t best_dist = std::numeric_limits<int32_t>::max();
        for (int e = first[i]; e >= 0; e = arc[e].next) {
            if ((s ? arc[e].cap : arc[e ^ 1].cap) <= 0) continue;
            const int j = arc[e].head;
            if ((bool)sink_tree[j] != s || parent[j] == NONE) continue;
            int32_t d = 0;
            bool rooted = false;
            for (int k = j;;) {
                if (stamp[k] == clock) {
                    d += dist[k];
                    rooted = true;
                    break;
                }
                const int p = parent[k];
                d++;
                if (p == TERMINAL) {
                    stamp[k] = clock;
                    dist[k] = 1;
                    rooted = true;
                    break;
                }
                if (p == ORPHAN || p == NONE) break;
                k = arc[p].head;
            }
            if (!rooted) continue;
            if (d < best_dist) {
                best_dist = d;
                best = e;
            }
            for (int k = j; stamp[k] != clock; k = arc[parent[k]].head) {
                stamp[k] = clock;
                dist[k] = d--;
            }
        }
        if (best != NONE) {
            parent[i] = best;
            stamp[i] = clock;
            dist[i] = best_dist + 1;
            return;
        }
        for (int e = first[i]; e >= 0; e = arc[e].next) {
            const int j = arc[e].head;
            if ((bool)sink_tree[j] != s || parent[j] == NONE) continue;
            if ((s ? arc[e].cap : arc[e ^ 1].cap) > 0) activate(j);
            const int p = parent[j];
            if (p >= 0 && arc[p].head == i) orphan(j);
        }
        parent[i] = NONE;
    }
    void run() {
        const int n = first.size();
        queue.clear();
        orphans.clear();
        clock = 0;
        std::fill(stamp.begin(), stamp.end(), 0);
        std::fill(active.begin(), active.end(), 0);
        for (int i = 0; i < n; i++) {
            if (excess[i] == 0) {
                parent[i] = NONE;
                continue;
            }
            sink_tree[i] = excess[i] < 0;
            parent[i] = TERMINAL;
            dist[i] = 1;
            activate(i);
        }
        int current = -1;
        while (true) {
            int i = current;
            if (i >= 0 && parent[i] == NONE) i = -1;
            while (i < 0 && !queue.empty()) {
                i = queue.front();
                queue.pop_front();
                active[i] = 0;
                if (parent[i] == NONE) i = -1;
            }
            if (i < 0) break;
            int bridge = -1;
            const bool s = sink_tree[i];
            for (int e = first[i]; e >= 0; e = arc[e].next) {
                if ((s ? arc[e ^ 1].cap : arc[e].cap) <= 0) continue;
                const int j = arc[e].head;
                if (parent[j] == NONE) {
                    sink_tree[j] = s;
                    parent[j] = e ^ 1;
                    stamp[j] = stamp[i];
                    dist[j] = dist[i] + 1;
                    activate(j);
                } else if ((bool)sink_tree[j] != s) {
                    bridge = s ? (e ^ 1) : e;
                    break;
                } else if (stamp[j] <= stamp[i] && dist[j] > dist[i]) {
                    parent[j] = e ^ 1;
                    stamp[j] = stamp[i];
                    dist[j] = dist[i] + 1;
                }
            }
            clock++;
            current = -1;
            if (bridge >= 0) {
                current = i;
                augment(bridge);
                while (!orphans.empty()) {
                    const int k = orphans.back();
                    orphans.pop_back();
                    if (parent[k] == ORPHAN) adopt(k);
                }
            }
        }
    }
    bool on_sink_side(int i) const { return parent[i] != NONE && sink_tree[i]; }
};

}  // namespace

extern "C" {

// Votes must have a != b.  Output: m[i] = m[root[i]] + shift[i].  Returns the merges made.
idx wv_reduce(idx n, idx n_votes, const int32_t* a, const int32_t* b, const int32_t* k, const double* lo,
              const double* hi, int32_t* root, int32_t* shift) {
    vector<std::unordered_map<int32_t, Votes>> adj(n);
    vector<double> total(n, 0);
    for (idx e = 0; e < n_votes; e++) {
        add_vote(adj[a[e]][b[e]], k[e], lo[e], hi[e]);
        add_vote(adj[b[e]][a[e]], -k[e], hi[e], lo[e]);
        total[a[e]] += std::max(lo[e], hi[e]);
        total[b[e]] += std::max(lo[e], hi[e]);
    }
    vector<int32_t> parent(n), offset(n, 0);
    vector<uint8_t> queued(n, 1);
    std::deque<int32_t> queue;
    for (idx i = 0; i < n; i++) {
        parent[i] = i;
        queue.push_back(i);
    }
    auto enqueue = [&](int32_t i) {
        if (!queued[i]) {
            queued[i] = 1;
            queue.push_back(i);
        }
    };
    idx merges = 0;
    while (!queue.empty()) {
        const int32_t i = queue.front();
        queue.pop_front();
        queued[i] = 0;
        if (parent[i] != i || adj[i].empty()) continue;
        int32_t mate = -1, diff = 0;
        double best = 0;
        for (const auto& q : adj[i]) {
            int32_t k0;
            const double g = grip(q.second, k0);
            double others = total[i];
            for (const auto& r : q.second) others -= r.most();
            if (g >= others && g > best) {
                best = g;
                mate = q.first;
                diff = k0;
            }
        }
        if (mate < 0) continue;
        int32_t x = i, y = mate, d = diff;  // m[y] - m[x] = d; x is folded into y
        if (adj[x].size() > adj[y].size()) {
            std::swap(x, y);
            d = -d;
        }
        parent[x] = y;
        offset[x] = -d;
        merges++;
        for (const auto& r : adj[x][y]) total[y] -= r.most();
        adj[y].erase(x);
        for (const auto& q : adj[x]) {
            const int32_t c = q.first;
            if (c == y) continue;
            adj[c].erase(x);
            Votes &yc = adj[y][c], &cy = adj[c][y];
            for (const auto& r : yc) {
                total[y] -= r.most();
                total[c] -= r.most();
            }
            for (const auto& r : q.second) {  // merged votes can only get cheaper: recount both ends
                total[c] -= r.most();
                add_vote(yc, r.k - d, r.lo, r.hi);
                add_vote(cy, d - r.k, r.hi, r.lo);
            }
            for (const auto& r : yc) {
                total[y] += r.most();
                total[c] += r.most();
            }
            enqueue(c);
        }
        std::unordered_map<int32_t, Votes>().swap(adj[x]);
        enqueue(y);
    }
    for (idx i = 0; i < n; i++) {
        int32_t r = i, s = 0;
        while (parent[r] != r) {
            s += offset[r];
            r = parent[r];
        }
        root[i] = r;
        shift[i] = s;
    }
    return merges;
}

// Votes sorted by pair: pair p owns votes first[p] .. first[p + 1].  `m` holds the start and
// receives the result.  jumps come as +d, -d, +d', -d', ... with d decreasing to 1.
int wv_mincut(int n, const int32_t* a, const int32_t* b, const int32_t* k, const double* lo, const double* hi,
              const idx* first, idx n_pairs, int32_t* m, const int* jumps, int n_jumps, int max_moves, int verbose,
              double* energy) {
    MinCut g;
    g.build(n, n_pairs, a, b);
    auto cost = [&](const int32_t* x) {
        double E = 0;
        for (idx p = 0; p < n_pairs; p++)
            for (idx q = first[p]; q < first[p + 1]; q++) E += cost_of(x[b[p]] - x[a[p]] - k[q], lo[q], hi[q]);
        return E;
    };
    double E = cost(m);
    energy[0] = E;
    vector<int32_t> trial(n);
    int moves = 0, at = 0, failed = 0;
    while (moves < max_moves) {
        const int d = jumps[at];
        std::fill(g.excess.begin(), g.excess.end(), 0.);
        for (idx p = 0; p < n_pairs; p++) {
            double stay = 0, a_moves = 0, b_moves = 0;
            const int diff = m[b[p]] - m[a[p]];
            for (idx q = first[p]; q < first[p + 1]; q++) {
                const double x = diff - k[q];
                stay += cost_of(x, lo[q], hi[q]);
                b_moves += cost_of(x + d, lo[q], hi[q]);
                a_moves += cost_of(x - d, lo[q], hi[q]);
            }
            g.excess[a[p]] += a_moves - stay;
            g.excess[b[p]] += stay - a_moves;
            g.arc[2 * p].cap = std::max(0., a_moves + b_moves - 2 * stay);
            g.arc[2 * p + 1].cap = 0;
        }
        g.run();
        idx moved = 0;
        for (int i = 0; i < n; i++) {
            const bool up = g.on_sink_side(i);
            moved += up;
            trial[i] = m[i] + (up ? d : 0);
        }
        const double E2 = cost(trial.data());
        moves++;
        if (verbose) fprintf(stderr, "    move %+d: %.0f -> %.0f, %lld of %d patches\n", d, E, E2, (long long)moved, n);
        if (E2 < E * (1 - 1e-9)) {
            std::copy(trial.begin(), trial.end(), m);
            E = E2;
            failed = 0;
            continue;
        }
        if (++failed >= 2) {  // neither +d nor -d helps: next smaller jump
            at = 2 * (at / 2 + 1);
            failed = 0;
            if (at >= n_jumps) break;
        } else {
            at ^= 1;
        }
    }
    energy[1] = E;
    return moves;
}
}  // extern "C"
