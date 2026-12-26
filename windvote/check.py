"""A second opinion on a mesh: at which places does it change sheet?

A mesh that stays on one sheet gains exactly one winding per turn around the scroll.  So the winding
number of the field, minus the turns that the mesh itself has made, is the same whole number all over
the mesh.  Where that number changes, either the mesh or the field has jumped to another sheet.  The
comparison does not say which of the two; it says where to look.
"""
import functools
import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, label, map_coordinates, uniform_filter

from .opendata import CELL
from .render import _nodes, otsu

NOWHERE = -32768


def turns(points, axis, block=2000):
    """Turns around the axis at every mesh point, counted along the columns; nan where it is empty."""
    on = points[..., 0] >= 0
    angle = np.full(on.shape, np.nan, np.float32)
    mean = np.zeros(on.shape[1], np.complex128)
    for c in range(0, on.shape[1], block):
        z, y, x = np.moveaxis(points[:, c:c + block], -1, 0)
        a = np.arctan2(y - np.interp(z, axis[:, 0], axis[:, 1]), x - np.interp(z, axis[:, 0], axis[:, 2]))
        here = on[:, c:c + block]
        angle[:, c:c + block][here] = a[here]
        mean[c:c + block] = np.sum(np.exp(1j * a) * here, 0)
    used = np.flatnonzero(on.any(0))
    column = np.interp(np.arange(on.shape[1]), used, np.unwrap(np.angle(mean[used]))).astype(np.float32)
    angle += 2 * np.pi * np.round((column - angle) / (2 * np.pi))
    return angle / (2 * np.pi)


def compare(result, points, block=2000):
    """(slip, sure) at every mesh point.

    slip  whole windings by which the field counts more than the mesh, 0 for the count that most of
          the mesh shares with the field; NOWHERE outside of the field and where the mesh runs
          between two sheets, more than a quarter of a winding from both
    sure  confidence of the field, 0..1
    """
    mask = (result["mask"] > 0).view(np.uint8)
    confidence = result["confidence"] if "confidence" in result else np.full(mask.shape, 255, np.uint8)
    away = np.full(points.shape[:2], np.nan, np.float32)
    sure = np.zeros(points.shape[:2], np.float32)
    around = float(result["chi"]) * turns(points, result["axis"])
    for c in range(0, points.shape[1], block):
        part = points[:, c:c + block]
        on = part[..., 0] >= 0
        at = ((part[on] + .5) / CELL - .5 - result["origin"]).T
        inside = map_coordinates(mask, at, order=1, mode="constant", output=np.float32) > .9
        here = on.copy()
        here[on] = inside
        at = at[:, inside]
        away[:, c:c + block][here] = map_coordinates(result["u"], at, order=1, mode="nearest") - around[:, c:c + block][here]
        sure[:, c:c + block][here] = map_coordinates(confidence, at, order=1, mode="nearest", output=np.float32) / 255
    seen = np.isfinite(away)
    if not seen.any():
        raise ValueError("the mesh and the field have no point in common")
    phase = np.angle(np.exp(2j * np.pi * away[seen]).mean()) / (2 * np.pi)
    away -= phase
    seen[seen] = np.abs(away[seen] - np.round(away[seen])) < .25
    slip = np.full(away.shape, NOWHERE, np.int16)
    slip[seen] = np.round(away[seen])
    values, counts = np.unique(slip[seen], return_counts=True)
    slip[seen] -= values[counts.argmax()]
    return slip, sure


def coarser(points, step=10):
    """How many rows and columns to go on at a time so that the nodes are about `step` fit voxels apart."""
    take = []
    for axis in (0, 1):
        few = max(1, points.shape[1 - axis] // 300)
        part = points[:, ::few] if axis == 0 else points[::few]
        ends = np.minimum(np.take(part[..., 0], range(1, part.shape[axis]), axis), np.take(part[..., 0], range(part.shape[axis] - 1), axis))
        length = np.linalg.norm(np.diff(part, axis=axis), axis=-1)[ends >= 0]
        take.append(max(1, round(step / max(float(np.median(length)), 1e-3))) if len(length) else 1)
    return take


def inspect(result, points, count=100, scan=None):
    """(slip, places) of a mesh in fit voxels.  Finely sampled meshes are read at every n-th node."""
    a, b = coarser(points)
    thin = points[::a, ::b]
    slip, sure = compare(result, thin)
    chosen = places(slip, sure, count, view=None if scan is None else functools.partial(look, scan, thin))
    slip = np.repeat(np.repeat(slip, a, 0), b, 1)[:points.shape[0], :points.shape[1]]
    slip[points[..., 0] < 0] = NOWHERE
    return slip, [(r1 * a, c1 * b, r2 * a, c2 * b, *rest) for r1, c1, r2, c2, *rest in chosen]


def regions(slip, least=60, bridge=4):
    """Pieces of the mesh with one and the same slip: labels from 1, small pieces and gaps closed."""
    pieces = np.zeros(slip.shape, np.int32)
    total = 0
    for value in np.unique(slip[slip != NOWHERE]):
        found, n = label(slip == value)
        size = np.bincount(found.ravel(), minlength=n + 1)
        new = np.zeros(n + 1, np.int32)
        large = np.flatnonzero(size[1:] >= least) + 1
        new[large] = total + 1 + np.arange(len(large))
        pieces += new[found]
        total += len(large)
    distance, nearest = distance_transform_edt(pieces == 0, return_indices=True)
    return np.where(distance <= bridge, pieces[tuple(nearest)], 0)


def look(scan, points, chosen, voxel=1, thick=5, around=12):
    """What the scan shows at each place: do both ends lie on papyrus, and through how many fit voxels
    of air does the mesh go in between?  Papyrus counts when it is within `thick` voxels of the mesh."""
    offsets = np.arange(-thick, thick + 1)
    count, found = np.zeros(256), []
    scan.remember()
    for r1, c1, r2, c2, *_ in chosen:
        r0, c0 = max(r1 - 3, 0), max(c1 - 3, 0)
        p, normal = _nodes(points[r0:r2 + 4, c0:c2 + 4])
        cut = np.s_[r1 - r0:r2 - r0 + 1, c1 - c0:c2 - c0 + 1]
        p, normal = p[cut].reshape(-1, 3), normal[cut].reshape(-1, 3)
        on = np.isfinite(p).all(1)
        p, normal = p[on], normal[on]
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        steps = np.r_[np.arange(0, length[-1], voxel), length[-1]]
        p, normal = (np.stack([np.interp(steps, length, q) for q in a.T], 1) for a in (p, normal))
        at = p[:, None] + offsets[:, None] * (normal / np.linalg.norm(normal, axis=1, keepdims=True))[:, None]
        low = np.floor((p.min(0) - around) / voxel).astype(int)
        high = np.ceil((p.max(0) + around) / voxel).astype(int) + 1
        box = uniform_filter(scan.read(tuple(q for pair in zip(low, high) for q in pair)), 3)
        count += np.bincount(box.ravel(), minlength=256)
        cell = np.floor((at + .5) / voxel).astype(int) - low
        found.append(box[tuple(np.moveaxis(cell, -1, 0))].max(1))
    limit = otsu(count, np.arange(256))
    good, air = [], []
    for bright in found:
        change = np.flatnonzero(np.diff(np.r_[False, bright <= limit, False].astype(int)))
        good.append(bright[0] > limit and bright[-1] > limit)
        air.append(float(np.max(change[1::2] - change[::2], initial=0) * voxel))
    return np.array(good), np.array(air)


KINDS = ("the mesh jumps", "the mesh crosses over slowly", "the field is torn or the sheets touch")


def places(slip, sure, count=100, apart=40, reach=6, view=None):
    """Where neighbouring pieces meet: (row, col, row, col, windings, kind, confidence) each.

    kind 0  the mesh leaves its sheet and reaches the next one within a few nodes, through the air
    kind 1  it needs longer, or there is no air between the two sheets
    kind 2  it stays on its sheet and only the count of the field changes: look at the field first
    Within a kind the surest come first.  `view` looks at the scan; without it the air is not known,
    and places where the mesh runs through empty space are not left out.
    """
    pieces = regions(slip)
    steady = uniform_filter(sure, 2 * reach + 1)
    between = slip == NOWHERE
    found = []
    for down, right in ((0, 1), (1, 0)):
        a, b = pieces[:pieces.shape[0] - down, :pieces.shape[1] - right], pieces[down:, right:]
        r, c = np.nonzero((a != b) & (a > 0) & (b > 0))
        # both ends some steps away from the border, where there is no doubt about the sheet
        ends, width = [], np.zeros(len(r), int)
        for sign, base in ((-1, (r, c)), (1, (r + down, c + right))):
            mine, still = pieces[base], np.ones(len(r), bool)
            row, col = base[0].copy(), base[1].copy()
            for k in range(reach + 1):
                rr, cc = base[0] + sign * k * down, base[1] + sign * k * right
                ok = (rr >= 0) & (rr < slip.shape[0]) & (cc >= 0) & (cc < slip.shape[1])
                off = ok.copy()
                off[ok] = between[rr[ok], cc[ok]]
                still &= off                                    # nodes next to the border that lie on neither sheet
                width += still
                ok[ok] = (pieces[rr[ok], cc[ok]] == mine[ok]) & ~between[rr[ok], cc[ok]]
                row[ok], col[ok] = rr[ok], cc[ok]
            ends.append((row, col))
        (r1, c1), (r2, c2) = ends
        good = ~between[r1, c1] & ~between[r2, c2]
        step = np.where(good, slip[r2, c2].astype(int) - slip[r1, c1], 0)
        kind = np.where(width == 0, 2, np.where(width <= 4, 0, 1))
        found.append(np.stack([r1, c1, r2, c2, step, kind, np.minimum(steady[r1, c1], steady[r2, c2])], 1)[step != 0])
    found = np.concatenate(found)
    taken, chosen = set(), []
    for row in found[np.lexsort((-found[:, 6], found[:, 5]))]:
        cell = int(row[0] // apart), int(row[1] // apart)
        if any((cell[0] + i, cell[1] + j) in taken for i in (-1, 0, 1) for j in (-1, 0, 1)):
            continue
        taken.add(cell)
        chosen.append((*(int(q) for q in row[:6]), float(row[6])))
        if len(chosen) == (count if view is None else 5 * count):
            break
    if view is not None and chosen:
        good, air = view(chosen)
        chosen = [(*row[:5], max(row[5], int(not 3 <= gap <= 60)), row[6]) for row, ok, gap in zip(chosen, good, air) if ok]
        chosen.sort(key=lambda row: (row[5], -row[6]))
    return chosen[:count]


def write(folder, points, slip, chosen):
    """slip.tif, pixel for pixel on the mesh, and places.json, a point collection for VC3D.

    Every place is a pair of points.  The mesh has both on one sheet; `wind_a` is what the field says.
    `points` are in the units of the mesh.
    """
    from PIL import Image
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.where(slip == NOWHERE, np.nan, slip).astype(np.float32)).save(folder / "slip.tif")
    now, collections = int(time.time() * 1000), {}
    for n, (r1, c1, r2, c2, step, kind, sure) in enumerate(chosen, 1):
        pair = {str(2 * n + k): {"creation_time": now, "p": [float(q) for q in points[r, c, ::-1]], "wind_a": float(w)}
                for k, (r, c, w) in enumerate(((r1, c1, 0), (r2, c2, step)))}
        collections[str(n)] = {"name": f"{n}: {step:+d} at row {r1}, column {c1}; {KINDS[kind]}; confidence {sure:.2f}",
                               "color": [[1., .1, 0.], [1., .7, 0.], [.3, .6, 1.]][kind],
                               "metadata": {"winding_is_absolute": False}, "points": pair}
    (folder / "places.json").write_text(json.dumps({"collections": collections, "vc_pointcollections_json_version": "1"}, indent=1))


def summary(slip):
    seen = slip[slip != NOWHERE]
    return (f"{100 * len(seen) / slip.size:.0f} % of the mesh lies on a sheet of the field; there the two counts agree at "
            f"{100 * np.mean(seen == 0):.1f} % of the points and differ by one at {100 * np.mean(np.abs(seen) == 1):.1f} %")
