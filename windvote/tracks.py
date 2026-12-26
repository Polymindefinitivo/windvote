"""Tracks: threads that stay on one sheet, and the votes they cast."""
import numpy as np

from . import native

VOXELS = 4              # track voxels (2 fit voxels) per cell
SPACING = 6             # samples between two votes of the same track
SEPARATIONS = (1, 2, 4, 8, 16, 32, 64)   # vote distances, in units of SPACING
WEIGHT = 40.            # one track vote against one neighbour vote


def horizontal(slab):
    """Direction of the horizontal fibres: along the sheet, across the scroll axis."""
    nz, ny, nx = slab.normal
    size = np.sqrt(nz ** 2 + ny ** 2 + nx ** 2) + 1e-9
    dy, dx = nx / size, -ny / size
    length = np.sqrt(dy ** 2 + dx ** 2) + 1e-9
    on = slab.mask > 0
    return [np.zeros(slab.shape, np.float32)] + [np.ascontiguousarray(np.where(on, q / length, 0), np.float32) for q in (dy, dx)]


def _trace(presence, direction, threshold, min_points, seed_step_z=1, room=12_000_000):
    points, track = np.zeros((room, 3), np.float32), np.zeros(room, np.int32)
    count = np.zeros(1, np.int32)
    n = native.trace(*presence.shape, presence, VOXELS, *direction[0].shape, *direction, threshold, min_points, 3, .6,
                     seed_step_z, 1, room, points, track, count)
    return points[:n].copy(), track[:n].copy()


def _box(slab):
    z, (y0, y1, x0, x1) = slab.z0, slab.box
    return tuple(int(q) * VOXELS for q in (z, z + slab.shape[0], y0, y1, x0, x1))


def fibre_tracks(slab, maps, strip=64, sheet=8):
    """Horizontal fibres from the published fibre maps.  Points in track voxels of the slab.

    The maps are read `strip` slices at a time (their chunk size) and converted `sheet` slices
    at a time, which keeps the memory small.
    """
    z0, z1, y0, y1, x0, x1 = _box(slab)
    presence = np.zeros((z1 - z0, y1 - y0, x1 - x0), np.uint8)
    for z in range(z0, z1, strip):
        box = (z, min(z + strip, z1), y0, y1, x0, x1)
        read = [maps[k].read(box) for k in ("presence", "nx", "ny")]
        for k in range(0, box[1] - z, sheet):
            p, a, b = (q[k:k + sheet] for q in read)
            ux, uy = ((q.astype(np.float32) - 128) / 127 for q in (a, b))
            upright = np.clip(1 - ux ** 2 - uy ** 2, 0, 1)    # squared z component of the fibre
            signed = np.where(p > 0, p.astype(np.float32) * ((2 * upright - 1) / 255), 0)
            level = np.round(128 + 127 * signed).astype(np.int16)
            presence[z - z0 + k:z - z0 + k + sheet] = np.clip(128 - level, 0, 127).astype(np.uint8) * 2
        del read, p, a, b
    return _trace(presence, horizontal(slab), threshold=110, min_points=40)


def surface_tracks(slab, zarr):
    """The same along the predicted sheet surfaces, for scrolls without fibre maps."""
    return _trace(zarr.read(_box(slab)), horizontal(slab), threshold=110, min_points=30, seed_step_z=6)


def track_votes(points, track, slab, re, im, patches, chi, weight=WEIGHT, max_misfit=.45):
    """Votes between points of one track that lie in different patches."""
    none = [np.zeros(0, np.int32)] * 3 + [np.zeros(0, np.float32)] * 2
    if not len(points):
        return none
    shape = np.array(slab.shape)
    q = (points + .5) / VOXELS - .5
    cell = np.floor(q + .5).astype(np.int64)
    ok = ((cell >= 0) & (cell < shape)).all(1)
    rest = q - cell
    at = np.where(ok, (cell[:, 0] * shape[1] + cell[:, 1]) * shape[2] + cell[:, 2], 0)
    pick = lambda a: a.ravel()[at]
    theta, patch, inside = pick(slab.theta), pick(patches.patch), pick(patches.inner)
    fraction = np.arctan2(pick(im), pick(re)) / (2 * np.pi) + chi * theta / (2 * np.pi)
    amplitude = np.hypot(pick(re), pick(im))
    ok &= (pick(slab.mask) > 0) & (amplitude > 0) & (patch >= 0)
    if not ok.any():
        return none
    offset = sum(pick(n) * rest[:, k] for k, n in enumerate(slab.normal))
    turn = np.diff(theta, prepend=theta[:1])
    turn -= 2 * np.pi * np.round(turn / (2 * np.pi))
    turn[np.r_[0, np.flatnonzero(np.diff(track)) + 1]] = 0
    angle = np.cumsum(turn)
    strong = np.percentile(amplitude[ok], 90)
    out = []
    start = np.arange(0, len(track), SPACING)
    for separation in SEPARATIONS:
        a = start[start + separation * SPACING < len(track)]
        b = a + separation * SPACING
        same = (track[a] == track[b]) & ok[a] & ok[b] & (patch[a] != patch[b])
        a, b = a[same], b[same]
        x = offset[a] - offset[b] + chi * (angle[b] - angle[a]) / (2 * np.pi) - (fraction[b] - fraction[a])
        k = np.round(x)
        misfit = np.abs(x - k) / max_misfit
        w = weight * np.clip(np.minimum(amplitude[a], amplitude[b]) / strong, .1, 1) * (1 - misfit ** 2)
        good = misfit < 1
        w = w[good].astype(np.float32)
        out.append((patch[a][good], patch[b][good], (inside[a] + k - inside[b])[good].astype(np.int32), w, w))
    return [np.concatenate(q) for q in zip(*out)]


def winding_along(points, track, slab, u, chi):
    """Winding number of the field `u` at every point, free of the jump that the angle makes behind
    the axis: it should be constant along a track.  NaN off the papyrus.  Also returns the points in cells."""
    cells = np.ascontiguousarray((points + .5) / VOXELS - .5, np.float32)
    value = np.zeros(len(cells), np.float32)
    if not len(cells):
        return value, cells
    native.at_points(*slab.shape, u, slab.mask, len(cells), cells, value)
    rows = np.arange(slab.shape[0])
    theta = np.arctan2(cells[:, 1] - np.interp(cells[:, 0], rows, slab.axis_y),
                       cells[:, 2] - np.interp(cells[:, 0], rows, slab.axis_x))
    first = np.r_[True, np.diff(track) != 0]
    turn = np.diff(theta, prepend=theta[:1])
    turn -= 2 * np.pi * np.round(turn / (2 * np.pi))
    turn[first] = 0
    angle = np.cumsum(turn)
    start = np.flatnonzero(first)[np.cumsum(first) - 1]
    angle += theta[start] - angle[start]
    return np.ascontiguousarray(value - chi * angle / (2 * np.pi), np.float32), cells


def pull(points, track, slab, u, chi, shift=0., reach=64, limit=1.2):
    """How far each cell must move, in windings, for the field to be constant along the tracks.

    The integer that belongs to a point is settled by the median over `reach` points to either
    side; `shift` is the fraction of a winding at which the tracks run.  Returns (sum, weight).
    """
    total, weight = np.zeros(slab.shape, np.float32), np.zeros(slab.shape, np.float32)
    if len(points):
        value, cells = winding_along(points, track, slab, u, chi)
        value -= np.float32(shift)
        median, spread = np.zeros_like(value), np.zeros_like(value)
        native.track_median(len(value), value, np.ascontiguousarray(track, np.int32), reach, median, spread)
        integer = np.round(median)
        move = integer - value
        with np.errstate(invalid="ignore"):
            w = np.clip(1 - 4 * (median - integer) ** 2, .05, 1) / (1 + (spread / .2) ** 2)
            w = np.where(np.abs(move) < limit, w, 0).astype(np.float32)
        native.spread_points(*slab.shape, len(value), cells, np.nan_to_num(move), w, total, weight)
    return total, weight
