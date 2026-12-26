"""The scan on the unrolled sheet: settling the mesh, layers for the ink models, pictures."""
import concurrent.futures
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from . import native


def read_tifxyz(folder):
    """(rows, cols, 3) zyx in fit voxels, and the mesh spacing."""
    from PIL import Image
    folder = Path(folder)
    points = np.stack([np.array(Image.open(folder / f"{k}.tif")) for k in "zyx"], -1)
    return points, 1 / json.loads((folder / "meta.json").read_text())["scale"][0]


def _nodes(points):
    """Unit normals of the mesh (column direction x row direction), holes filled from the nearest node."""
    from scipy.ndimage import distance_transform_edt
    on = points[..., 0] >= 0
    p = np.where(on[..., None], points, np.nan).astype(np.float64)
    sides = []
    for axis in (1, 0):
        after = np.roll(p, -1, axis) - p
        after[(-1, slice(None)) if axis == 0 else (slice(None), -1)] = np.nan
        before = np.roll(after, 1, axis)
        both = np.where(np.isfinite(before) & np.isfinite(after), (before + after) / 2, np.where(np.isfinite(before), before, after))
        sides.append(both)
    normal = np.cross(*sides)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-12
    good = np.isfinite(normal).all(-1)
    nearest = distance_transform_edt(~good, return_distances=False, return_indices=True)
    return p, normal[tuple(nearest)]


def _each_tile(work, rows, columns, threads=8):
    """Runs `work` on every tile; several at once, because most of the time goes to reading."""
    with concurrent.futures.ThreadPoolExecutor(threads) as pool:
        list(pool.map(work, itertools.product(rows, columns)))


def surface_volume(scan, points, step, pixel=1., depths=range(-10, 11), columns=None, tile=256, voxel=1, rows=None):
    """The scan resampled around the sheet, the input of the public ink models.

    scan    Zarr whose voxels are `voxel` fit voxels wide
    points  mesh in fit voxels, -1 where empty; `step` is its spacing
    pixel   spacing of the result in fit voxels, the same in all three directions
    depths  layers, in pixels along (column direction x row direction), the order of the
            published surface volumes
    columns, rows  (first, last) pixels wanted, default all
    Returns uint8 [depth, row, column], 0 where there is no sheet.
    """
    step, pixel = step / voxel, pixel / voxel
    size = [int(n * step / pixel) for n in points.shape[:2]]
    (top, bottom), (first, last) = ((a, min(b, n)) for (a, b), n in zip((rows or (0, size[0]), columns or (0, size[1])), size))
    above, skip = (max(int(a * pixel / step) - 4, 0) for a in (top, first))     # only the nodes near the wanted pixels
    points = points[above:int(bottom * pixel / step) + 5, skip:int(last * pixel / step) + 5]
    p, normal = _nodes(np.where(points[..., :1] >= 0, (points + .5) / voxel - .5, -1))
    out = np.zeros((len(depths), bottom - top, last - first), np.uint8)
    scan.remember()

    def work(corner):
        r, c = corner
        rows, cols = np.arange(r, min(r + tile, bottom)), np.arange(c, min(c + tile, last))
        at = np.meshgrid((rows + .5) * pixel / step - .5 - above, (cols + .5) * pixel / step - .5 - skip, indexing="ij")
        low = [max(int(q.min()) - 1, 0) for q in at]
        cut = tuple(slice(a, int(q.max()) + 3) for a, q in zip(low, at))
        at = [q - a for q, a in zip(at, low)]
        fine = np.stack([map_coordinates(p[cut][..., k], at, order=1, mode="nearest") for k in range(3)], -1)
        on = np.isfinite(fine).all(-1)
        if not on.any():
            return
        n = np.stack([map_coordinates(normal[cut][..., k], at, order=1, mode="nearest") for k in range(3)], -1)[on]
        n *= pixel / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)
        q = fine[on]
        reach = max(abs(d) for d in depths) * pixel + 2
        a, b = np.floor(q.min(0) - reach).astype(int), np.ceil(q.max(0) + reach).astype(int)
        box = scan.read((a[0], b[0], a[1], b[1], a[2], b[2]))
        layers = np.zeros((len(depths), len(q)), np.uint8)
        native.sample(*box.shape, np.ascontiguousarray(box), len(q), (q - a).astype(np.float32), n.astype(np.float32),
                      len(depths), np.asarray(depths, np.float32), layers)
        block = np.zeros((len(depths), *on.shape), np.uint8)
        block[:, on] = layers
        out[:, rows[0] - top:rows[-1] - top + 1, cols[0] - first:cols[-1] - first + 1] = block

    _each_tile(work, range(top, bottom, tile), range(first, last, tile))
    return out


def write_volume(folder, scroll, points, step, pixel_um=None, depths=range(-8, 13), width=2048, log=print):
    """`surface_volume` of a whole mesh as a zarr v2 group, the input of the public ink models.

    pixel_um  spacing of the result; default the fit voxel of the scan
    depths    the default puts a settled sheet where it lies in the published volumes
    """
    from numcodecs import Blosc
    folder, codec, chunk = Path(folder), Blosc(cname="zstd", clevel=3, shuffle=Blosc.SHUFFLE), 128
    pixel_um = pixel_um or scroll.fit_um
    pixel = pixel_um / scroll.fit_um
    shape = [len(depths), *(int(n * step / pixel) for n in points.shape[:2])]
    (folder / "0").mkdir(parents=True, exist_ok=True)
    (folder / ".zgroup").write_text('{"zarr_format": 2}')
    axes = [{"name": k, "type": "space", "unit": "micrometer"} for k in "zyx"]
    level = {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [pixel_um] * 3}]}
    (folder / ".zattrs").write_text(json.dumps({"multiscales": [{"version": "0.4", "axes": axes, "datasets": [level]}]}))
    (folder / "0" / ".zarray").write_text(json.dumps({
        "zarr_format": 2, "shape": shape, "chunks": [shape[0], chunk, chunk], "dtype": "|u1", "order": "C",
        "fill_value": 0, "filters": None, "dimension_separator": ".", "compressor": codec.get_config()}))
    for c in range(0, shape[2], width):
        volume = surface_volume(scroll.ct(1), points, step, pixel, depths, (c, c + width))
        for i in range(0, shape[1], chunk):
            for j in range(0, volume.shape[2], chunk):
                piece = volume[:, i:i + chunk, j:j + chunk]
                if piece.any():
                    full = np.zeros((shape[0], chunk, chunk), np.uint8)
                    full[:, :piece.shape[1], :piece.shape[2]] = piece
                    (folder / "0" / f"0.{i // chunk}.{(c + j) // chunk}").write_bytes(codec.encode(full))
        if log:
            log(f"layers: {min(c + width, shape[2])} of {shape[2]} columns", flush=True)


def settle(scan, points, step, voxel=2, reach=8, thickness=6, finer=2, stiff=(3., 12.), columns=1500, per=2, log=None):
    """Moves the mesh along its normals onto the papyrus itself.

    The winding field is smooth on the scale of a cell; the sheet waves and frays inside it.
    Every node looks for the brightest band of `thickness` fit voxels within +-`reach`, and
    neighbouring nodes have to agree (semi-global matching).  `scan` has voxels of `voxel` fit
    voxels; `per` x `per` samples are averaged around each node.  Where the mesh runs through the
    air for more than a millimetre or two it is cut away.  Returns a mesh `finer` times as dense,
    its spacing and the shifts in fit voxels.
    """
    from scipy.ndimage import gaussian_filter, uniform_filter1d
    step = step / finer
    side = 3                                                    # layers beyond the reach, to see the gaps
    layers = np.arange(-reach - side - thickness, reach + side + thickness + 1)
    rows, cols = points.shape[0] * finer, points.shape[1] * finer
    at = [np.minimum((np.arange(n) + .5) / finer - .5, n // finer - 1) for n in (rows, cols)]
    p, normal = _nodes(points)
    grid = np.meshgrid(*at, indexing="ij")
    fine = np.stack([map_coordinates(p[..., k], grid, order=1, mode="nearest") for k in range(3)], -1)
    n = np.stack([map_coordinates(normal[..., k], grid, order=1, mode="nearest") for k in range(3)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    on = np.isfinite(fine).all(-1)
    shift, bright = np.zeros((rows, cols), np.float32), np.zeros((rows, cols), np.float32)
    margin = 100
    for c in range(0, cols, columns):
        a, b = max(c - margin, 0), min(c + columns + margin, cols)
        mesh = np.where(on[:, a:b, None], fine[:, a:b], -1).astype(np.float32)
        volume = _stack(scan, mesh, n[:, a:b], step, layers, voxel, per)
        band = uniform_filter1d(volume, thickness, axis=0) - uniform_filter1d(volume, 2 * side + thickness, axis=0)
        gain = np.moveaxis(band[side + thickness:-(side + thickness)], 0, -1)
        gain = np.ascontiguousarray(np.where(on[:, a:b, None], gain, 0), np.float32)
        total = np.empty_like(gain)
        native.match(*gain.shape, gain, *stiff, total)
        k = np.clip(total.argmax(-1), 1, total.shape[-1] - 2)
        i, j = np.ogrid[:k.shape[0], :k.shape[1]]
        l, m, r = (total[i, j, k + d] for d in (-1, 0, 1))
        found = k + np.clip(.5 * (l - r) / np.minimum(l - 2 * m + r, -1e-6), -.5, .5) - reach
        shift[:, c:c + columns] = found[:, c - a:c - a + columns]
        volume = uniform_filter1d(volume, thickness, axis=0)[k + side + thickness, i, j]
        bright[:, c:c + columns] = volume[:, c - a:c - a + columns]
        if log:
            log(f"settled {min(c + columns, cols)} of {cols} columns")
    weight = gaussian_filter(on.astype(np.float32), 1)
    shift = gaussian_filter(np.where(on, shift, 0), 1) / np.maximum(weight, 1e-3)
    on &= ~_in_air(bright, on, 100 / step)
    out = np.where(on[..., None], fine + shift[..., None] * n, -1).astype(np.float32)
    return out, step, np.where(on, shift, 0)


def otsu(count, value):
    """Otsu's threshold between two kinds of brightness, here air and papyrus, from their histogram."""
    below, mean = np.cumsum(count), np.cumsum(count * value)
    apart = (mean[-1] * below - mean * below[-1]) ** 2 / np.maximum(below * (below[-1] - below), 1)
    return value[apart.argmax()]


def _in_air(bright, on, size, least=.1):
    """Nodes with next to no papyrus within `size` nodes: the scan is dark there."""
    from scipy.ndimage import gaussian_filter
    if not on.any():
        return ~on
    count, edge = np.histogram(bright[on], 256)
    papyrus = on & (bright > otsu(count, (edge[1:] + edge[:-1]) / 2))
    share = gaussian_filter(papyrus.astype(np.float32), size) / np.maximum(gaussian_filter(on.astype(np.float32), size), 1e-3)
    return share < least


def _stack(scan, mesh, normal, step, layers, voxel, per):
    """Mean of the scan around each node on some layers: [layer, row, column]."""
    on = mesh[..., 0] >= 0
    out = np.zeros((len(layers), *on.shape), np.float32)
    scan.remember()
    up, along = np.gradient(mesh, axis=0), np.gradient(mesh, axis=1)
    offsets = [(i, j) for i in np.linspace(-.375, .375, per) for j in np.linspace(-.375, .375, per)]
    tile = max(int(256 * voxel / step), 8)

    def work(corner):
        r, c = corner
        cut = np.s_[r:r + tile, c:c + tile]
        here = on[cut]
        if not here.any():
            return
        q, n = mesh[cut][here], normal[cut][here]
        u, v = np.clip(up[cut][here], -2 * step, 2 * step), np.clip(along[cut][here], -2 * step, 2 * step)
        reach = np.abs(layers).max() + step + 2
        a = np.floor((q.min(0) - reach) / voxel).astype(int)
        b = np.ceil((q.max(0) + reach) / voxel).astype(int) + 1
        box = np.ascontiguousarray(scan.read((a[0], b[0], a[1], b[1], a[2], b[2])))
        total = np.zeros((len(layers), len(q)), np.float32)
        for i, j in offsets:
            found = np.zeros((len(layers), len(q)), np.uint8)
            at = (q + i * u + j * v + .5) / voxel - .5 - a
            native.sample(*box.shape, box, len(q), at.astype(np.float32), (n / voxel).astype(np.float32), len(layers),
                          np.asarray(layers, np.float32), found)
            total += found
        block = np.zeros((len(layers), *here.shape), np.float32)
        block[:, here] = total / len(offsets)
        out[(slice(None), *cut)] = block

    _each_tile(work, range(0, on.shape[0], tile), range(0, on.shape[1], tile))
    return out


def render(scroll, points, step, voxel=4, layers=(-1, 0, 1), width=4096, ink=False):
    """Mean of the scan over `layers` (in pixels, along the normal of the sheet), or the strongest
    ink there, when the scroll has a public 3D ink map.

    voxel  size of the scan voxels to read and of the pixels, in fit voxels
    Returns (image, mask).
    """
    scan, columns = scroll.ink(voxel) if ink else scroll.ct(voxel), int(points.shape[1] * step / voxel)
    if scan is None:
        raise ValueError(f"{scroll.name} has no 3D ink map in the open data")
    image, mask = [], []
    for c in range(0, columns, width):
        volume = surface_volume(scan, points, step, voxel, layers, (c, c + width), voxel=voxel)
        image.append(volume.max(0) if ink else np.rint(volume.mean(0, dtype=np.float32)).astype(np.uint8))
        mask.append(volume.any(0))
    return np.concatenate(image, 1), np.concatenate(mask, 1)


def save_png(path, image, mask, low=1, high=99.5):
    from PIL import Image
    Image.fromarray(grey(image, mask, low, high)).save(path)


def grey(image, mask, low=1, high=99.5):
    """Contrast stretched between two percentiles; 0 is kept for "no sheet"."""
    a, b = np.percentile(image[mask][::7], [low, high])
    table = np.rint(np.clip((np.arange(256) - a) / (b - a), 0, 1) * 254 + 1).astype(np.uint8)
    return np.where(mask, table[image], 0).astype(np.uint8)
