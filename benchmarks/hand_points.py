"""Does the field count as many sheets as the annotators did?   python benchmarks/hand_points.py out/winding.npz

The inputs of the team's spiral fits hold points that annotators placed on one sheet after another, each
with its number.  windvote has never used them.  For every pair of points of one set, the difference of
their numbers is compared with the difference that the field gives.  Works for a solved stretch, too.
"""
import json
import re
import sys

import numpy as np
from scipy.ndimage import map_coordinates

from windvote import opendata, sheet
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


def main():
    result = sheet.load(sys.argv[1])
    apart, error, sets = [], [], 0
    for points, number in hand_sets(opendata.Scroll(str(result["scroll"]))):
        low, high = result["origin"][0] * CELL, (result["origin"][0] + result["u"].shape[0]) * CELL
        here = (points[:, 0] >= low) & (points[:, 0] < high)
        if here.sum() < 2:
            continue
        u, angle = windings(result, points[here])
        i, j = np.triu_indices(here.sum(), 1)
        turn = (angle[j] - angle[i] + np.pi) % (2 * np.pi) - np.pi
        apart.append(number[here][j] - number[here][i])
        error.append(u[j] - u[i] - float(result["chi"]) * turn / (2 * np.pi) - apart[-1])
        sets += 1
    if not sets:
        sys.exit("no hand points in this stretch")
    apart, error = np.concatenate(apart), np.concatenate(error)
    good = np.isfinite(error) & (apart > 0)
    apart, error = apart[good], np.abs(error[good])
    print(f"{sets} sets\n\nwindings apart | pairs | same count | at most one off")
    for low, high in ((1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, 999)):
        k = (apart >= low) & (apart <= high)
        if k.any():
            name = str(low) if low == high else f"{low}-{high}" if high < 999 else f"{low}+"
            print(f"{name:>14} | {k.sum():5} | {100 * np.mean(error[k] < .5):8.1f} % | {100 * np.mean(error[k] < 1.5):.1f} %")


if __name__ == "__main__":
    main()
