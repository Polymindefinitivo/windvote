"""Does the field count as many sheets as the annotators did?
python benchmarks/hand_points.py out/winding.npz [spiral mesh as tifxyz folder [mesh units per fit voxel]]

The inputs of the team's spiral fits hold points that annotators placed on one sheet after another, each
with its number.  windvote has never used them.  For every pair of points of one set, the difference of
their numbers is compared with the difference that the field gives.  Works for a solved stretch, too.
"""
import json
import re
import sys

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from windvote import check, opendata, render, sheet
from windvote.opendata import CELL


def hand_sets(scroll):
    """Newest set of relative winding numbers of a scroll: (points zyx in fit voxels, numbers) per set."""
    folders = opendata.listing(f"{scroll.name}/representations/spiral/")[0]
    folder = [f for f in folders if re.search(r"-spiral-dataset-\d+/$", f)][-1]
    document = json.loads(opendata.fetch(folder + "relative_windings.json"))
    for one in document["collections"].values():
        rows = [(*p["p"][::-1], p["wind_a"]) for p in one["points"].values() if p.get("wind_a") is not None]
        if len(rows) > 1:
            rows = np.array(sorted(rows, key=lambda r: r[3]))
            yield rows[:, :3], rows[:, 3]


def windings(result, points):
    """Winding number of the field without the part that belongs to the angle; nan outside of the field."""
    at = ((points + .5) / CELL - .5 - result["origin"]).T
    inside = map_coordinates((result["mask"] > 0).astype(np.float32), at, order=1) > .5
    axis = result["axis"]
    y, x = (np.interp(points[:, 0], axis[:, 0], axis[:, k]) for k in (1, 2))
    angle = np.arctan2(points[:, 1] - y, points[:, 2] - x)
    return np.where(inside, map_coordinates(result["u"], at, order=1), np.nan), angle


class Spiral:
    """The same for a mesh whose columns run along the sheet through all turns."""

    def __init__(self, points, axis, chi, low, high):
        u = chi * check.turns(points, axis)
        on = np.isfinite(u) & (points[..., 0] >= low) & (points[..., 0] < high)
        self.points, (self.row, self.column) = points, np.nonzero(on)
        self.node = points[on]
        y, x = (np.interp(self.node[:, 0], axis[:, 0], axis[:, k]) for k in (1, 2))
        self.outward = np.stack([np.zeros(len(y)), self.node[:, 1] - y, self.node[:, 2] - x], 1)
        self.angle = np.arctan2(self.outward[:, 1], self.outward[:, 2])
        self.whole = np.round(u[on] - chi * self.angle / (2 * np.pi)).astype(int)
        self.tree, self.chi = cKDTree(self.node), chi

    def _normal(self, i):
        p, r, c = self.points, self.row[i], self.column[i]
        down = p[min(r + 1, p.shape[0] - 1), c].astype(float) - p[max(r - 1, 0), c]
        along = p[r, min(c + 1, p.shape[1] - 1)].astype(float) - p[r, max(c - 1, 0)]
        normal = np.cross(down, along)
        return normal * np.sign(normal @ self.outward[i]) / (np.linalg.norm(normal) + 1e-9)

    def windings(self, points):
        """Turn of the mesh nearest to each point, plus the share of the way to the turn on its other side."""
        number, angle = np.full(len(points), np.nan), np.full(len(points), np.nan)
        for n, point in enumerate(points):
            near = np.array(self.tree.query_ball_point(point, 45), int)
            near = near[np.argsort(np.linalg.norm(self.node[near] - point, axis=1))]
            found = []
            for winding, first in zip(*np.unique(self.whole[near], return_index=True)):
                step, normal = point - self.node[near[first]], self._normal(near[first])
                side = step @ normal
                if np.linalg.norm(step - normal * side) < 14:                 # the mesh does pass by the point
                    found.append((abs(side), side > 0, winding, near[first]))
            if not found:
                continue
            gap, out, winding, i = min(found)
            other = [f for f in found if f[1] != out and abs(f[2] - winding) == 1]
            if other:
                number[n] = winding + (other[0][2] - winding) * gap / max(gap + other[0][0], 1e-6)
            elif gap <= 8:
                number[n] = winding
            angle[n] = self.angle[i]
        return number + self.chi * angle / (2 * np.pi), angle


def compare(number, theta, chi, truth):
    """(windings that the annotators count, error) for every pair of points of one set."""
    i, j = np.triu_indices(len(truth), 1)
    turn = (theta[j] - theta[i] + np.pi) % (2 * np.pi) - np.pi
    return truth[j] - truth[i], number[j] - number[i] - float(chi) * turn / (2 * np.pi) - (truth[j] - truth[i])


def table(apart, error):
    print("windings apart | pairs | same count | at most one off | mean error")
    for low, high in ((1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, 999)):
        here = (apart >= low) & (apart <= high) & np.isfinite(error)
        if here.sum() >= 5:
            miss = np.abs(error[here])
            print(f"{low}-{high} | {here.sum()} | {100 * np.mean(miss < .5):.1f} % | {100 * np.mean(miss < 1.5):.1f} % | "
                  f"{error[here].mean():+.2f}")


def main():
    result = sheet.load(sys.argv[1])
    chi = float(result["chi"])
    low, high = result["origin"][0] * CELL, (result["origin"][0] + result["u"].shape[0]) * CELL
    spiral = None
    if len(sys.argv) > 2:
        mesh = render.read_tifxyz(sys.argv[2])[0] / np.float32(sys.argv[3] if len(sys.argv) > 3 else 1)
        spiral = Spiral(mesh, result["axis"], chi, low - 50, high + 50)
    pairs, other = [], []
    for points, number in hand_sets(opendata.Scroll(str(result["scroll"]))):
        here = (points[:, 0] >= low) & (points[:, 0] < high)
        if here.sum() < 2:
            continue
        pairs.append(compare(*windings(result, points[here]), chi, number[here]))
        if spiral:
            other.append(compare(*spiral.windings(points[here]), chi, number[here])[1])
    if not pairs:
        sys.exit("no hand points in this stretch")
    print(f"{len(pairs)} sets of points\n\nwindvote")
    apart, error = np.concatenate(pairs, 1)
    if not spiral:
        table(apart, error)
        return
    other = np.concatenate(other)
    both = np.isfinite(error) & np.isfinite(other)                            # pairs that both of them can count
    table(apart[both], error[both])
    print("\nthe mesh, same pairs")
    table(apart[both], other[both])


if __name__ == "__main__":
    main()
