"""Exact integer solution of the vote graph.

A vote (a, b, k, lo, hi) says "patch b lies k windings above patch a"; it costs `lo` for each
winding that the solution stays below k and `hi` for each winding above it.
"""
import numpy as np

from . import native


def merge_votes(n, votes):
    """Sorts votes by pair with a < b, drops self-votes and adds up equal ones."""
    a, b, k = (np.asarray(q, np.int64) for q in votes[:3])
    lo, hi = (np.asarray(q, np.float64) for q in votes[3:])
    swap = a > b
    a, b, k = np.where(swap, b, a), np.where(swap, a, b), np.where(swap, -k, k)
    lo, hi = np.where(swap, hi, lo), np.where(swap, lo, hi)
    keep = a != b
    a, b, k, lo, hi = (q[keep] for q in (a, b, k, lo, hi))
    if not len(a):
        return [q.astype(np.int32) for q in (a, b, k)] + [lo, hi]
    low = k.min()
    key = (a * n + b) * (k.max() - low + 1) + (k - low)
    order = np.argsort(key, kind="stable")
    first = np.flatnonzero(np.r_[True, np.diff(key[order]) != 0])
    at = order[first]
    return [q[at].astype(np.int32) for q in (a, b, k)] + [np.add.reduceat(q[order], first) for q in (lo, hi)]


def energy(m, votes):
    a, b, k, lo, hi = votes
    x = np.asarray(m)[b] - np.asarray(m)[a] - k
    return float((np.where(x < 0, lo, hi) * np.abs(x)).sum(dtype=np.float64))


def _most_common(group, value, n_groups):
    """Most frequent value of each group."""
    order = np.lexsort((value, group))
    g, v = group[order], value[order]
    first = np.flatnonzero(np.r_[True, (np.diff(g) != 0) | (np.diff(v) != 0)])
    count = np.diff(np.r_[first, len(g)])
    g, v = g[first], v[first]
    order = np.lexsort((count, g))
    last = np.r_[np.diff(g[order]) != 0, True]
    out = np.zeros(n_groups, np.int64)
    out[g[order][last]] = v[order][last]
    return out


def solve(n, votes, start=None, jumps=(4, 2, 1), max_moves=400, log=None):
    """Integers m[0..n-1] of least total cost: a global optimum, up to one constant per
    connected group of patches."""
    start = np.zeros(n, np.int64) if start is None else np.asarray(start, np.int64)
    a, b, k, lo, hi = merge_votes(n, votes)
    if not len(a):
        return start.copy()
    root, shift = np.zeros(n, np.int32), np.zeros(n, np.int32)
    native.reduce(n, len(a), a, b, k, lo, hi, root, shift)
    roots, group = np.unique(root, return_inverse=True)
    group = group.astype(np.int32)
    m = _most_common(group, start - shift, len(roots)).astype(np.int32)
    a, b, k, lo, hi = merge_votes(len(roots), [group[a], group[b], k + shift[a] - shift[b], lo, hi])
    if len(a):
        pair = np.flatnonzero(np.r_[True, (np.diff(a) != 0) | (np.diff(b) != 0)])
        first = np.r_[pair, len(a)].astype(np.int64)
        steps = np.array([s * j for j in jumps for s in (1, -1)], np.int32)
        cost = np.zeros(2)
        moves = native.mincut(len(roots), a[pair], b[pair], k, lo, hi, first, len(pair), m, steps, len(steps), max_moves,
                              0, cost)
        if log:
            log(f"{n} patches, {len(roots)} after reduction, {moves} moves, cost {cost[0]:.0f} -> {cost[1]:.0f}")
    return m[group].astype(np.int64) + shift
