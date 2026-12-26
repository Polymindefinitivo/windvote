"""The axis (umbilicus) of a scroll that has no published one.

With a guess of the centre every normal can be given a sign, outwards.  Integrating density x
normal over a slice then gives a bowl, and the bottom of the bowl is a better guess.  A few
rounds at a few dozen heights are enough, because the axis bends slowly.
"""
import json

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, median_filter

from . import native
from .opendata import CELL


def _bowl(density, ny, nx, centre, start):
    """Least-squares winding number of every slice for the given centres (y, x)."""
    n, h, w = density.shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    ry = y[None] - centre[:, 0, None, None]
    rx = x[None] - centre[:, 1, None, None]
    along = ry * ny + rx * nx
    sign = np.where(along < 0, -1, 1).astype(np.float32)
    sure = np.minimum(1, np.abs(along) / (np.hypot(ry, rx) * np.hypot(ny, nx) + 1e-6) / .3) * (density > 0)
    vy, vx = sign * ny * density, sign * nx * density
    weight, wanted = np.zeros((3, n, h, w), np.float32), np.zeros((3, n, h, w), np.float32)
    for axis, a, b in ((1, np.s_[:, :-1], np.s_[:, 1:]), (2, np.s_[:, :, :-1], np.s_[:, :, 1:])):
        agree = vy[a] * vy[b] + vx[a] * vx[b] > 0
        weight[axis][a] = np.minimum(sure[a], sure[b]) * agree
        wanted[axis][a] = .5 * ((vy, vx)[axis - 1][a] + (vy, vx)[axis - 1][b])
    zero = np.zeros((6, n, h, w), np.float32)
    hold = np.full((n, h, w), 1e-5, np.float32)
    u = np.zeros((n, h, w), np.float32)
    native.solve(n, h, w, zero, zero[:3], weight, wanted, hold, start, u, 400, 1e-3)
    return u


def find_axis(grad_mag, nx, ny, z0=0, every=16, rounds=8, stride=2, fit_um=9.6, log=print):
    """Rows of (z, y, x) in fit voxels, one every `every` slices.

    grad_mag, nx, ny  the uint8 maps of the lasagna model, one voxel per cell, whole slices;
                      z0 is the slice they start at
    """
    heights = np.arange(min(every, len(grad_mag)) // 2, len(grad_mag), every)
    density, nx, ny = (np.asarray(m[heights])[:, ::stride, ::stride].astype(np.float32) for m in (grad_mag, nx, ny))
    full = (density > 0).mean((1, 2))
    good = full > .2 * full.max()                                 # leaves out slices beyond the ends of the scroll
    heights, density, nx, ny = heights[good], density[good], nx[good], ny[good]
    density *= CELL / 1000 * stride
    ny, nx = (ny - 128) / 127, (nx - 128) / 127
    on = density > 0
    total = on.sum((1, 2))
    y, x = np.mgrid[:on.shape[1], :on.shape[2]]
    centre = np.stack([(on * y).sum((1, 2)) / total, (on * x).sum((1, 2)) / total], 1)
    blur = gaussian_filter(on.astype(np.float32), (0, 1.5, 1.5))
    u = np.zeros(on.shape, np.float32)
    for k in range(rounds):
        u = _bowl(density, ny, nx, centre, u)
        soft = np.where(blur > .5, gaussian_filter(np.where(on, u, 0), (0, 1.5, 1.5)) / np.maximum(blur, 1e-3), 1e9)
        found = []
        for q in soft:
            p = np.exp(-np.minimum(q - q.min(), 50) / .35) * (q < q.min() + 1.2)
            found.append(((p * y).sum() / p.sum(), (p * x).sum() / p.sum()))
        found = np.array(found)
        if len(found) > 4:
            found = np.stack([gaussian_filter1d(median_filter(q, 5, mode="nearest"), 1, mode="nearest") for q in found.T], 1)
        moved = np.hypot(*(found - centre).T) * stride * CELL * fit_um / 1000
        centre = found
        if log:
            log(f"axis, round {k}: moved {np.median(moved):.2f} mm")
        if np.percentile(moved, 90) < .05:
            break
    return np.column_stack([(z0 + heights + .5) * CELL - .5, (centre * stride + .5) * CELL - .5])


def write_axis(path, axis, factor=1):
    """umbilicus.json as published; `factor` = scan voxels per fit voxel."""
    points = [{"z": float(z), "y": float(y), "x": float(x)} for z, y, x in np.asarray(axis) * factor]
    with open(path, "w") as file:
        json.dump({"control_points": points}, file, indent=1)
