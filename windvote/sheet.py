"""Unrolls a winding field into one flat sheet and writes it as a tifxyz mesh."""
import json
import uuid
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter

from . import native
from .field import _c, axis_in_cells
from .opendata import CELL


def load(path):
    q = np.load(path)
    return {k: q[k] for k in q.files}


def _setup(result):
    u, mask = _c(result["u"]), _c(result["mask"], np.uint8)
    z0, y0, x0 = (int(q) for q in result["origin"])
    box = (y0, y0 + u.shape[1], x0, x0 + u.shape[2])
    cy, cx = axis_in_cells(result["axis"], z0, z0 + u.shape[0], box)
    return u, mask, _c(cy), _c(cx), float(result["chi"])


def _flatten(grid, angles, step, widest=80., max_iter=1500, tolerance=1e-5):
    """Least-squares natural coordinates, then a regular mesh in them.  Mesh cells that the
    sheet has pulled apart, up to `widest` steps, are filled by interpolation."""
    h = step / CELL
    X = _c(grid)
    rows, cols = X.shape[:2]
    ok = _c(X[..., 0] >= 0, np.uint8)
    sh, sv, th, tv = (np.zeros((rows, cols), np.float32) for _ in range(4))
    native.flat_targets(rows, cols, ok, X, np.array([1, 0, 0], np.float32), sh, sv, th, tv,
                        np.zeros((rows, cols, 6), np.float32))
    s = np.tile(np.arange(cols) * h, (rows, 1)).astype(np.float64)
    t = np.tile((np.arange(rows) * h)[:, None], (1, cols)).astype(np.float64)
    native.flat_solve(rows, cols, ok, sh, sv, s, max_iter, tolerance)
    native.flat_solve(rows, cols, ok, th, tv, t, max_iter, tolerance)
    on = ok > 0
    s, t = np.ascontiguousarray(s - s[on].min()), np.ascontiguousarray(t - t[on].min())
    shape = int(t[on].max() / h) + 2, int(s[on].max() / h) + 2
    out, turned = (np.zeros((*shape, 3), np.float32) for _ in range(2))
    native.flat_resample(rows, cols, ok, X, s, t, h, *shape, out, widest)
    low = angles[on].min() - 1                                  # carried along as a positive number
    native.flat_resample(rows, cols, ok, _c(np.dstack([angles - low] * 3)), s, t, h, *shape, turned, widest)
    return out.astype(np.float64), np.ascontiguousarray(turned[..., 0].astype(np.float64) + low)


def _trim(grid, share=.02):
    """Drops the empty rows and columns at the border."""
    on = grid[..., 0] >= 0
    rows, cols = np.flatnonzero(on.mean(1) > share), np.flatnonzero(on.any(0))
    return grid[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def _first_curve(field, base, step, offset, r_min, room=200_000):
    """The longest curve W = integer + offset in slice `base`, from the outside inwards."""
    nz, ny, nx, u, inside, cy, cx, chi = field
    i, best = int(base), None
    for theta in np.radians(np.arange(0, 360, 45)):
        r = np.arange(5, max(u.shape) * .9, .25)
        y, x = cy[i] + r * np.sin(theta), cx[i] + r * np.cos(theta)
        ok = (y > 1) & (x > 1) & (y < ny - 2) & (x < nx - 2)
        y, x = y[ok], x[ok]
        on = inside[i, y.astype(int), x.astype(int)] > 0
        w = u[i, np.round(y).astype(int), np.round(x).astype(int)] - chi * theta / (2 * np.pi) - offset
        w = np.where(on, w, -1e9)
        hits = np.flatnonzero((np.floor(w[1:]) > np.floor(w[:-1])) & on[1:] & on[:-1] & (np.abs(np.diff(w)) < 1))
        for j in hits[-3::-max(len(hits) // 6, 3)]:              # from the outer windings inwards
            arms = []
            for direction in (1, -1):
                points, angle = np.zeros((room, 3)), np.zeros(room)
                m = native.sheet_curve(*field, base, y[j], x[j], offset, step / CELL, 8, direction, r_min, room, points, angle)
                arms.append((points[:m].copy(), angle[:m].copy()))
            (p1, a1), (p2, a2) = arms
            if not len(p1) or not len(p2):
                continue
            turns = abs(a2[-1] - a1[-1]) / (2 * np.pi)            # not the length: a closed loop has no end
            if best is None or turns > best[0]:
                best = turns, np.vstack([p1[::-1], p2[1:]]), np.r_[a1[::-1], a2[1:]]
    return best


def _calm(u, inside, sigma=1.5, block=64):
    """The field without its ripples, which are shorter than a millimetre and trip up a walk of fifty turns."""
    out, pad = np.empty_like(u), int(4 * sigma) + 1
    for a in range(0, len(u), block):
        low, top = max(a - pad, 0), min(a + block + pad, len(u))
        on = inside[low:top] > 0
        weight = gaussian_filter(on.astype(np.float32), sigma)
        value = gaussian_filter(np.where(on, u[low:top], 0), sigma) / np.maximum(weight, 1e-3)
        out[a:a + block] = np.where(on, value, u[low:top])[a - low:a - low + block]
    return out


def _torn(grid, step, limit=1.5):
    """Nodes where the mesh is stretched or squeezed more than `limit` times: it left the sheet there."""
    on = grid[..., 0] >= 0
    bad = np.zeros(on.shape, np.float32)
    for axis in (0, 1):
        size = np.linalg.norm(np.diff(grid, axis=axis), axis=-1) / (step / CELL)
        ok = np.logical_and(*((on[1:], on[:-1]) if axis == 0 else (on[:, 1:], on[:, :-1])))
        wrong = ok & ((size > limit) | (size < 1 / limit))
        if axis == 0:
            bad[1:] += wrong
            bad[:-1] += wrong
        else:
            bad[:, 1:] += wrong
            bad[:, :-1] += wrong
    share = uniform_filter((bad > 0).astype(np.float32), 5) / np.maximum(uniform_filter(on.astype(np.float32), 5), 1e-3)
    return on & (share > .5)


def unroll(result, step=20, offset=0., slice_index=None, r_min=5., rounds=2, bridge=15, log=print, consume=False):
    """The papyrus as a flat, evenly spaced mesh: the level set W = integer + offset.

    step    mesh spacing in fit voxels
    rounds  how often the mesh is laid flat, resampled and pulled back onto the sheet
    bridge  gaps up to twice this wide (in cells) are crossed; the mesh is empty there, but it
            goes on behind them at the right distance
    consume takes the field out of `result` in place of copying it, which saves memory
    Returns points[row, column] = (z, y, x) in cells of the result, -1 where there is no
    papyrus.  Columns follow the sheet from the outside to the centre and rows run down the
    page, so that text written on the inner face, starting on the outside, reads the right way
    round (checked on the published segments of PHerc. Paris 4 and PHerc. 139, one of each sense).
    """
    u, mask, cy, cx, chi = _setup(result)
    if consume:
        del result["u"]
    else:
        u = u.copy()
    n, h, inside = u.shape[0], step / CELL, np.zeros_like(u)
    native.inpaint(*u.shape, u, mask, bridge, 40, inside)
    field, calm = ((*u.shape, v, inside, cy, cx, chi) for v in (u, _calm(u, inside)))
    bases = [n * k / 10 for k in range(1, 10)] if slice_index is None else [float(slice_index)]
    found = [(c[0], base, *c[1:]) for base in bases if (c := _first_curve(calm, base, step, offset, r_min))]
    if not found:
        raise RuntimeError("no sheet found in the start slice")
    turns, base, curve, angle = max(found, key=lambda q: q[0])
    rows, row0 = int((n - 1) // h) + 1, int(base // h)
    grid = np.full((rows, len(curve), 3), -1.)
    grid[row0] = curve
    angles = np.ascontiguousarray(np.tile(angle, (rows, 1)))
    level = native.sheet_level(*calm, np.ascontiguousarray(curve[0]), angle[0])
    native.sheet_extend(*calm, rows, len(curve), row0, h, 6, grid, angles)
    for k in range(rounds):
        grid, angles = _flatten(grid, angles, step)
        native.sheet_snap(*(calm if k < rounds - 1 else field), *grid.shape[:2], level, 40, grid, angles)
        if k == rounds - 2:
            del calm                                            # not needed any more, and memory is
    on = grid[..., 0] >= 0
    on[on] = map_coordinates(mask, grid[on].T, order=1, mode="nearest", output=np.float32) >= .5
    grid[~on] = -1
    grid[_torn(grid, step)] = -1
    grid = _trim(grid)
    if chi > 0:
        grid = grid[::-1]
    if log:
        um = step * float(result["fit_um"])
        area = (grid[..., 0] >= 0).sum() * (um * 1e-4) ** 2
        log(f"sheet: {turns:.1f} windings, {grid.shape[1] * um * 1e-6:.2f} m x {grid.shape[0] * um * 1e-3:.1f} mm, {area:.0f} cm2")
    return np.ascontiguousarray(grid, np.float32)


def distortion(grid, step=20):
    """Percentiles (5, 50, 95) of the length ratio along and up the sheet; 1 = undistorted."""
    on, report = grid[..., 0] >= 0, {}
    for name, axis in (("along", 1), ("up", 0)):
        d = np.linalg.norm(np.diff(grid, axis=axis), axis=-1) / (step / CELL)
        ok = on[:, 1:] & on[:, :-1] if axis else on[1:] & on[:-1]
        report[name] = [round(float(q), 3) for q in np.percentile(d[ok], [5, 50, 95])]
    return report


def to_fit_voxels(grid, result):
    """Cells of the result -> (z, y, x) in fit voxels of the scan, -1 kept."""
    points = (grid.astype(np.float64) + .5 + result["origin"]) * CELL - .5
    points[grid[..., 0] < 0] = -1
    return points.astype(np.float32)


def write_tifxyz(folder, points, step, fit_um, source="windvote"):
    """points: (rows, cols, 3) zyx in fit voxels.  Readable by VC3D and by the spiral fit."""
    from PIL import Image
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, k in (("z", 0), ("y", 1), ("x", 2)):
        Image.fromarray(points[..., k]).save(folder / f"{name}.tif")
    on = points[..., 0] >= 0
    quads = on[1:, 1:] & on[1:, :-1] & on[:-1, 1:] & on[:-1, :-1]
    area = int(quads.sum()) * step ** 2
    meta = {"type": "seg", "format": "tifxyz", "uuid": str(uuid.uuid4()), "scale": [1 / step, 1 / step],
            "bbox": [points[on].min(0)[::-1].tolist(), points[on].max(0)[::-1].tolist()], "area_vx2": area,
            "area_cm2": area * (fit_um * 1e-4) ** 2, "source": source}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta
