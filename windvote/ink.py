"""The ink on a flat sheet, read with the public models for 9 um scans (ink_9um, Reader V3 and V4, Argus V3).

The models are not ours; this file only runs them.  It rebuilds their network from the checkpoint
alone, so the only extra package is PyTorch.  A GPU makes it faster and is not needed.
"""
import concurrent.futures
import ctypes
import os
import time
from pathlib import Path

import numpy as np

from . import render

LAYERS = 17                         # what the models look at
ON_THE_INK = 2.                     # fit voxels from a settled sheet to the middle of those layers
PIECE, SECTORS = 8, 6               # tiles read together, and slices of the cake (see `_order`)


def _keep_memory():
    """glibc hands big blocks back to the system after every use.  Keeping them makes a CPU a third faster."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        for option, value in ((-4, 0), (-1, 2**31 - 1), (-2, 2**28)):    # M_MMAP_MAX, M_TRIM_THRESHOLD, M_TOP_PAD
            libc.mallopt(option, value)
    except (OSError, AttributeError):
        pass


class Reader:
    """One model.  `reader(layers)` gives the ink, 0..1, for a uint8 stack [LAYERS, rows, columns]."""

    def __init__(self, path, device=None, overlap=.25, batch=None):
        import torch
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        saved = torch.load(path, map_location="cpu", weights_only=True)
        config = saved["config"]
        self.tile = int((config.get("crop_size") or config["patch_size"])[-1])
        self.stride = max(int(self.tile * (1 - overlap)), 1)
        self.batch = batch or (1 if self.device.type == "cpu" else 16)
        self.weight = {k: v.float().to(self.device) for k, v in saved["model"].items() if ".all_modules." not in k}
        low, high = np.hanning(self.tile + 2)[1:-1], 1e-3
        self.window = np.maximum(np.outer(low, low), high).astype(np.float32)
        self.half = torch.float16
        if self.device.type == "cpu":
            _keep_memory()
            flags = open("/proc/cpuinfo").read() if os.path.exists("/proc/cpuinfo") else ""
            self.half = torch.bfloat16 if "amx_bf16" in flags or "avx512_bf16" in flags else None

    # --- the network ---------------------------------------------------------------------
    def _norm(self, x, name, act=True):
        f, w, b = self.torch.nn.functional, self.weight[name + ".weight"], self.weight[name + ".bias"]
        if len(x) == 1:                                     # the same for a single tile, and it spares two copies
            x = f.batch_norm(x, None, None, w, b, training=True)
        else:
            x = f.instance_norm(x, weight=w, bias=b)
        return f.leaky_relu(x, .01) if act else x

    def _conv(self, x, name, stride=1, act=True):
        kernel = self.weight[name + ".conv.weight"]
        x = self.torch.nn.functional.conv2d(x, kernel, self.weight.get(name + ".conv.bias"), stride, kernel.shape[-1] // 2)
        return self._norm(x, name + ".norm", act)

    def _network(self, x):
        """Logits [n, 1, rows, columns] of normalised layers [n, 1, LAYERS, rows, columns]."""
        torch, f, w = self.torch, self.torch.nn.functional, self.weight
        x = x.to(memory_format=torch.channels_last_3d)
        for k in (0, 3):                                    # 3D: features of the layers
            x = self._norm(f.conv3d(x, w[f"depth_fusion.features.{k}.weight"], padding=1), f"depth_fusion.features.{k + 1}")
        share = f.conv3d(x, w["depth_fusion.attention_logits.weight"], w["depth_fusion.attention_logits.bias"])
        mean, peak = 0, None                                # over the depth, layer by layer: much faster on a CPU
        for layer, part in zip(x.unbind(2), torch.softmax(share.float(), 2).unbind(2)):
            mean = mean + layer * part
            peak = layer if peak is None else torch.maximum(peak, layer)
        x = torch.cat([mean, peak], 1).to(memory_format=torch.channels_last)
        x = self._conv(x, "network.shared_encoder.stem.convs.0")
        sizes = []                                          # 2D: a residual U-Net
        while (stage := f"network.shared_encoder.stages.{len(sizes)}.blocks.") + "0.conv1.conv.weight" in w:
            block = 0
            while (name := f"{stage}{block}") + ".conv1.conv.weight" in w:
                stride = 2 if sizes and not block else 1
                side = f.avg_pool2d(x, 2) if stride == 2 else x
                if name + ".skip.1.conv.weight" in w:
                    side = self._conv(side, name + ".skip.1", act=False)
                x = f.leaky_relu(self._conv(self._conv(x, name + ".conv1", stride), name + ".conv2", act=False) + side, .01)
                block += 1
            sizes.append(x)
        for k, fine in enumerate(sizes[-2::-1]):
            up = f"network.shared_decoder.transpconvs.{k}."
            x = torch.cat([f.conv_transpose2d(x, w[up + "weight"], w[up + "bias"], 2), fine], 1)
            x = self._conv(x, f"network.shared_decoder.stages.{k}.convs.0")
        return f.conv2d(x, w["network.task_heads.ink.weight"], w["network.task_heads.ink.bias"])

    # --- tiles ---------------------------------------------------------------------------
    @staticmethod
    def normalise(tile):
        """As in training: clipped at the 1st and 99th percentile, then centred on the median, scaled by its spread."""
        count = np.bincount(tile.ravel(), minlength=256)    # of a uint8 tile the histogram tells everything
        grey = np.arange(256, dtype=np.float64)

        def at(value, count, share):
            """np.percentile, from a histogram."""
            order = np.argsort(value, kind="stable")
            below, place = np.cumsum(count[order]), share * (tile.size - 1)
            low, high = (value[order][np.searchsorted(below, q, "right")] for q in (np.floor(place), np.ceil(place)))
            return low + (high - low) * (place % 1)

        grey = grey.clip(at(grey, count, .01), at(grey, count, .99))
        middle = at(grey, count, .5)
        spread = 1.4826 * at(np.abs(grey - middle), count, .5)
        if spread < 1e-6:
            mean = (grey * count).sum() / tile.size
            spread = max(np.sqrt(((grey - mean) ** 2 * count).sum() / tile.size), 1e-6)
        return ((grey - middle) / spread).astype(np.float32)[tile]

    def __call__(self, tiles):
        """Ink, 0..1, of uint8 tiles [n, LAYERS, tile, tile]."""
        torch, out = self.torch, []
        for k in range(0, len(tiles), self.batch):
            x = torch.from_numpy(np.stack([self.normalise(q) for q in tiles[k:k + self.batch]])[:, None])
            with torch.inference_mode(), torch.autocast(self.device.type, self.half, enabled=self.half is not None):
                x = self._network(x.to(self.device))
                out.append(torch.sigmoid(x.float())[:, 0].cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.tile, self.tile), np.float32)

    def starts(self, size):
        """Where the tiles begin on `size` pixels."""
        last = max(size - self.tile, 0)
        return sorted({*range(0, last + 1, self.stride), last})


def _order(points, pieces, nodes):
    """The pieces of a band, turn after turn at the same angle: neighbouring turns lie in the same chunks
    of the scan, which are then fetched once and not once per turn."""
    on = points[..., 0] >= 0
    if not on.any():
        return []
    centre, found = np.median(points[on][:, 1:], 0), []
    for k, piece in enumerate(pieces):
        cut = slice(int(piece[0] / nodes[0]), int(piece[-1] / nodes[0] + nodes[1]) + 1)
        if on[:, cut].any():
            y, x = points[:, cut][on[:, cut]][:, 1:].mean(0) - centre
            found.append((int((np.arctan2(y, x) / (2 * np.pi) + .5) * SECTORS), np.hypot(y, x), k))
    return [k for _, _, k in sorted(found)]


def read_sheet(folder, scroll, points, step, readers, zoom=1, shift=ON_THE_INK, save_every=240., log=print):
    """Reads a whole sheet.  Writes <folder>/<name>.npy per model: uint8, one pixel per fit voxel, 255 = ink.

    readers  {name: Reader}, all with the same tiles
    zoom     2 reads the scan at half the voxel, for small handwriting (letters of 2-3 mm)
    shift    fit voxels along the normal from the mesh to the middle of the layers
    The sheet is read in bands of one tile, over its whole length.  An interrupted run carries on.
    """
    folder, one = Path(folder), next(iter(readers.values()))
    folder.mkdir(parents=True, exist_ok=True)
    tile, small, nodes = one.tile, one.tile // zoom, step * zoom
    shape = [int(n * step) for n in points.shape[:2]]
    bands, across = (one.starts(n * zoom) for n in shape)
    pieces = [across[k:k + PIECE] for k in range(0, len(across), PIECE)]
    middle = int(round(shift * zoom))
    depths = range(middle - LAYERS // 2, middle + LAYERS // 2 + 1)
    scan = scroll.ct(1 / zoom).remember(900)
    images = {}
    for name in readers:
        path = folder / f"{name}.npy"
        images[name] = np.lib.format.open_memmap(path, "r+" if path.exists() else "w+", np.uint8, None if path.exists() else tuple(shape))
    pool = lambda q: q.reshape(small, zoom, small, zoom).mean((1, 3))
    window = pool(one.window)

    wide = max(shape[1], small)
    total = {name: np.zeros((small, wide), np.float32) for name in (*readers, "")}          # "" holds the weights
    band, done, state = 0, np.zeros(len(pieces), bool), folder / "state.npz"
    if state.exists():
        q = np.load(state)
        if q["sum"].shape != total[""].shape or any("sum" + name not in q for name in total):
            raise ValueError(f"{folder} holds another sheet or other models")
        band, done, total = int(q["band"]), q["done"], {name: q["sum" + name] for name in total}

    def save(write=np.savez):
        write(folder / "tmp.npz", band=band, done=done, **{"sum" + name: q for name, q in total.items()})
        os.replace(folder / "tmp.npz", state)

    def cut(k):
        columns = pieces[k][0], pieces[k][-1] + tile
        layers = render.surface_volume(scan, points, step, 1 / zoom, depths, columns, 128, 1 / zoom, (y, y + tile))
        layers = np.pad(layers, [(0, 0), (0, tile - layers.shape[1]), (0, columns[1] - columns[0] - layers.shape[2])])
        spots = [x for x in pieces[k] if (layers[LAYERS // 2, :, x - columns[0]:x - columns[0] + tile] > 0).mean() > .25]
        return spots, np.stack([layers[:, :, x - columns[0]:x - columns[0] + tile] for x in spots]) if spots else None

    began = saved = time.time()
    with concurrent.futures.ThreadPoolExecutor(1) as ahead:
        while band < len(bands):
            y = bands[band]
            end = bands[band + 1] if band + 1 < len(bands) else y + tile
            near = points[int(y / nodes):int((y + tile) / nodes) + 1]
            todo = [k for k in _order(near, pieces, (nodes, tile / nodes)) if not done[k]]
            waiting = [ahead.submit(cut, k) for k in todo[:2]]
            for n, k in enumerate(todo):
                spots, tiles = waiting.pop(0).result()
                if n + 2 < len(todo):
                    waiting.append(ahead.submit(cut, todo[n + 2]))
                for name, reader in readers.items() if spots else ():
                    for x, ink in zip(spots, reader(tiles)):
                        total[name][:, x // zoom:x // zoom + small] += pool(ink * one.window)
                for x in spots:
                    total[""][:, x // zoom:x // zoom + small] += window
                done[k] = True
                if time.time() - saved > save_every:
                    save()
                    saved = time.time()
            ready = (end - y) // zoom                       # rows that no later band touches
            for name, image in images.items():
                part = np.divide(total[name], total[""], out=np.zeros((small, wide), np.float32), where=total[""] > 0)
                rows = slice(y // zoom, min(y // zoom + ready, shape[0]))
                image[rows] = np.rint(255 * part[:rows.stop - rows.start, :shape[1]])
                image.flush()
            for q in total.values():
                q[:small - ready] = q[ready:].copy()
                q[small - ready:] = 0
            band, done[:] = band + 1, False
            save(np.savez if band < len(bands) else np.savez_compressed)
            if log:
                log(f"ink: band {band} of {len(bands)}, {time.time() - began:.0f} s", flush=True)
    return images


def save_picture(path, ink, scale=4, low=70, high=99.3):
    """Dark ink on white, `scale` times smaller, stretched between two percentiles of what was read."""
    from PIL import Image
    rows, columns = (n // scale * scale for n in ink.shape)
    small = np.stack([np.asarray(ink[r:r + scale, :columns], np.float32).mean(0).reshape(-1, scale).mean(1) for r in range(0, rows, scale)])
    a, b = np.percentile(small[small > 0], (low, high)) if (small > 0).any() else (0, 1)
    Image.fromarray(np.rint(255 - 255 * np.clip((small - a) / max(b - a, 1e-6), 0, 1)).astype(np.uint8)).save(path)
