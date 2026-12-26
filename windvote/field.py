"""From maps to a winding field on one slab of the scroll."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import native
from .opendata import CELL

TWO_PI = 2 * np.pi
MAP_DENSITY = .9        # the maps overstate the winding density by about 10 %
PATCH_CELLS = 1000      # largest patch
VOTE_T0 = .15           # a link that crosses this many windings counts half


def _c(a, dtype=np.float32):
    return np.ascontiguousarray(a, dtype)


@dataclass
class Slab:
    """Maps of one slab: rows z0..z1 of the grid, inside `box` = (y0, y1, x0, x1), all in cells."""
    z0: int
    box: tuple
    mask: np.ndarray    # float32, 1 on papyrus
    normal: list        # oriented normal times windings per cell: [z, y, x]
    theta: np.ndarray   # angle around the axis
    cosmap: np.ndarray  # uint8, two samples per cell
    axis_y: np.ndarray  # axis position per slice, in cells of the box
    axis_x: np.ndarray
    sign: np.ndarray = None  # sign given to the normals of the maps

    @property
    def shape(self):
        return self.mask.shape

    def core(self, a, b):
        """Rows a..b of the slab, without copying the cos map."""
        pick = lambda q: np.ascontiguousarray(q[a:b])
        return Slab(self.z0 + a, self.box, pick(self.mask), [pick(q) for q in self.normal], pick(self.theta), None,
                    self.axis_y[a:b], self.axis_x[a:b])


def axis_in_cells(axis, z0, z1, box):
    """Axis position (y, x) at the centre of slices z0..z1, in cells of the box."""
    z = (np.arange(z0, z1) + .5) * CELL
    y, x = (np.interp(z, axis[:, 0], axis[:, k]) / CELL - .5 for k in (1, 2))
    return (y - box[0]).astype(np.float32), (x - box[2]).astype(np.float32)


def make_slab(grad_mag, nx, ny, cosmap, axis, z0, box, sign=None):
    """Raw maps (uint8, cut to the box) -> oriented slab.

    The maps store normals without a sign.  `sign` (+1, -1, 0 = leave the cell out) comes from
    an earlier call on a larger piece; without it the normals are oriented here, outwards
    from the axis.
    """
    mask = _c(grad_mag > 0)
    density = grad_mag.astype(np.float32) * (CELL / 1000)
    ux, uy = ((q.astype(np.float32) - 128) / 127 for q in (nx, ny))
    uz = np.sqrt(np.maximum(0, 1 - ux * ux - uy * uy))
    normal = [_c(q * density) for q in (uz, uy, ux)]
    shape = mask.shape
    axis_y, axis_x = axis_in_cells(axis, z0, z0 + shape[0], box)
    if sign is None:
        sign = np.zeros(shape, np.int8)
        native.orient(*shape, _c(mask, np.uint8), *normal, axis_y, axis_x, .3, sign)
    else:
        for q in normal:
            q *= sign
    mask[sign == 0] = 0
    y, x = np.mgrid[:shape[1], :shape[2]].astype(np.float32)
    theta = np.stack([np.arctan2(y - cy, x - cx) for cy, cx in zip(axis_y, axis_x)]).astype(np.float32)
    cosmap = None if cosmap is None else _c(cosmap, np.uint8)
    return Slab(z0, tuple(box), mask, normal, theta, cosmap, axis_y, axis_x, sign)


def gradient(u, slab, chi):
    """Gradient of the winding number (u - chi theta / 2 pi), masked central differences."""
    out = []
    for axis in range(3):
        step = np.diff(slab.theta, axis=axis)
        step -= np.float32(TWO_PI) * np.round(step / np.float32(TWO_PI))
        g = np.diff(u, axis=axis) - np.float32(chi / TWO_PI) * step
        n = u.shape[axis]
        ok = np.minimum(np.take(slab.mask, range(1, n), axis), np.take(slab.mask, range(n - 1), axis)) > 0
        total, count = np.zeros_like(u), np.zeros_like(u)
        low = tuple(slice(0, -1) if a == axis else slice(None) for a in range(3))
        high = tuple(slice(1, None) if a == axis else slice(None) for a in range(3))
        for side in (low, high):
            total[side] += np.where(ok, g, 0)
            count[side] += ok
        out.append(_c(total / np.maximum(count, 1)))
    return out


def refine_normals(slab, u, chi, limit=2.5):
    """Replaces the map's normals and density by those of a solved field, within a factor."""
    new = gradient(u, slab, chi)
    old_size = np.sqrt(sum(q * q for q in slab.normal)) + 1e-6
    size = np.sqrt(sum(q * q for q in new)) + 1e-6
    ratio = np.clip(size, old_size * MAP_DENSITY / limit, old_size * MAP_DENSITY * limit) / size
    slab.normal = [_c(q * ratio) for q in new]


def phase(slab, passes, sigma_n=.5, reach=None):
    """Complex phase of the cos map at every cell: angle / 2 pi = fractional winding.

    reach   None: read over one winding to either side, robust; a number: least squares fit
            within that many windings, sharper, for a field whose windings are settled
    """
    re, im = np.zeros(slab.shape, np.float32), np.zeros(slab.shape, np.float32)
    if reach is None:
        native.local_phase(*slab.shape, slab.cosmap, slab.mask, *slab.normal, re, im)
    else:
        native.fit_phase(*slab.shape, slab.cosmap, slab.mask, *slab.normal, reach, re, im)
    if passes:
        native.smooth_phase(*slab.shape, slab.mask, *slab.normal, re, im, sigma_n, passes)
    return re, im


def strong_amplitude(amplitude, mask):
    return float(np.percentile(amplitude[mask > 0][::7], 90))


@dataclass
class Patches:
    count: int
    patch: np.ndarray   # patch of each cell, -1 = none
    inner: np.ndarray   # integer of each cell relative to its patch
    value: np.ndarray   # u inside the patch: fraction + inner
    votes: list         # [a, b, k, lo, hi], see votes.py


def grow_patches(slab, re, im, strong, chi, density_scale, hidden=1., room=12_000_000):
    shape = slab.shape
    patch, inner = np.zeros(shape, np.int32), np.zeros(shape, np.int32)
    a, b, k = (np.zeros(room, np.int32) for _ in range(3))
    lo, hi, n = np.zeros(room, np.float32), np.zeros(room, np.float32), np.zeros(1, np.int64)
    count = native.patches(*shape, slab.mask, *slab.normal, slab.theta, chi, re, im, strong, VOTE_T0, .4, .02,
                           density_scale, hidden, PATCH_CELLS, patch, inner, room, a, b, k, lo, hi, n)
    n = int(n[0])
    if n > room:
        raise MemoryError("more votes than expected: solve the scroll in thinner slabs")
    value = np.arctan2(im, re) / TWO_PI + chi * slab.theta / TWO_PI + inner
    return Patches(count, patch, inner, _c(value), [q[:n].copy() for q in (a, b, k, lo, hi)])


def fill_gaps(slab, patches, density_scale, bridge_weight=.002, layers=60, room=8_000_000):
    """Gives every papyrus cell a patch, and ties separate groups together with faint votes."""
    mask = _c(slab.mask > 0, np.uint8)
    left = native.fill(*slab.shape, mask, *slab.normal, density_scale, patches.patch, patches.value, layers)
    a, b = patches.votes[:2]
    links = coo_matrix((np.ones(len(a)), (a, b)), shape=(patches.count,) * 2)
    group = connected_components(links, directed=False)[1].astype(np.int32)
    ea, eb, ek = (np.zeros(room, np.int32) for _ in range(3))
    lo, hi = np.zeros(room, np.float32), np.zeros(room, np.float32)
    n = min(room, native.bridge_votes(*slab.shape, mask, *slab.normal, density_scale, patches.patch, patches.value,
                                      group, VOTE_T0, bridge_weight, room, ea, eb, ek, lo, hi))
    patches.votes = [np.concatenate(q) for q in zip(patches.votes, [e[:n] for e in (ea, eb, ek, lo, hi)])]
    return left


def polish(slab, u, amplitude, strong, chi, density_scale, start=None, alpha=4., beta=.1, iso=.01, floor=1.,
           scales=(.6, .4, .3, .2), iterations=80, tolerance=1e-3):
    """Robust smoothing that follows the sheets.

    u           value of each cell after the votes
    alpha, beta stiffness along and across the sheet
    floor       least weight of a cell's own value (1: all cells count the same)
    scales      Cauchy scales, in windings, of the successive reweightings
    """
    shape, mask = slab.shape, slab.mask
    normal = [_c(q * np.float32(density_scale)) for q in slab.normal]
    base = _c(np.where(mask > 0, np.clip(amplitude / strong, floor, 1), 0))
    field = _c(np.where(mask > 0, u, 0)) if start is None else start.astype(np.float32).copy()
    T, R = np.zeros((6, *shape), np.float32), np.zeros((3, *shape), np.float32)
    w, t = np.zeros((3, *shape), np.float32), np.zeros((3, *shape), np.float32)
    for k, scale in enumerate(scales):
        rest = _c(np.where(mask > 0, u - field, 0))
        weight = _c(base / (1 + (rest / scale) ** 2)) if k or start is not None else base
        native.sheet_tensor(*shape, mask, *normal, slab.theta, field, chi, alpha, beta, T, R)
        native.edges(*shape, mask, *normal, slab.theta, field, chi, iso, w, t)
        e = np.zeros(shape, np.float32)
        native.solve(*shape, T, R, w, t, weight, rest, e, iterations * (1 if k else 2), tolerance)
        field += e
    return field


def finish(slab, field, chi, pulled=None, own_weight=.3):
    """Last touch: windings are settled, so each cell snaps to its own phase, lightly smoothed.

    pulled      (sum, weight) of `tracks.pull`: where the tracks want the sheet to be
    own_weight  weight of a cell's own phase against one track point
    Returns the field and a confidence from 0 to 1: how strongly the maps oscillate around a
    cell and how well that oscillation agrees with the final field.
    """
    normal, slab.normal = slab.normal, gradient(field, slab, chi)
    re, im = phase(slab, 1, reach=.4)
    amplitude = np.hypot(re, im)
    strong = strong_amplitude(amplitude, slab.mask)
    own = _c(np.arctan2(im, re) / TWO_PI + chi * slab.theta / TWO_PI)
    own += np.round(field - own)
    target, weight = own, np.clip(amplitude / strong, .1, 1)
    if pulled is not None:
        move, tracked = pulled[0] / np.maximum(pulled[1], 1e-6), np.minimum(pulled[1], 1)
        weight = weight * own_weight
        target = (tracked * (field + move) + weight * own) / (tracked + weight)
        weight = tracked + weight
    out = polish(slab, _c(target), _c(weight), 1., chi, 1., start=field, alpha=.3, floor=0., scales=(.3, .2))
    slab.normal = normal
    on = (slab.mask > 0).astype(np.float32)
    agreement = np.minimum(amplitude / strong, 1) * np.cos(TWO_PI * (own - out)) * on
    confidence = gaussian_filter(agreement, 2) / np.maximum(gaussian_filter(on, 2), 1e-3)
    return out, _c(np.clip(confidence, 0, 1) * on)
