"""Reads the public maps of a scroll from the Vesuvius Challenge open-data bucket.

Units.  Everything downstream is measured in *fit voxels*, the 9.4-9.6 um voxels used by the
official spiral fit: level 2 of the 2.4 um scans, level 0 of the 9.4 um scans.  The winding
field lives on *cells* of 8 fit voxels (about 77 um).
"""
import collections
import concurrent.futures
import functools
import http.client
import itertools
import json
import math
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import numcodecs
import numpy as np

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
CELL = 8  # fit voxels per cell


def _get(address, tries=5):
    """Body of a page.  Downloads that break off are repeated, with growing pauses."""
    for attempt in range(tries):
        try:
            return urllib.request.urlopen(f"{BUCKET}/{address}", timeout=60).read()
        except (OSError, http.client.HTTPException) as error:
            if getattr(error, "code", None) in (403, 404) or attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def fetch(key):
    return _get(urllib.parse.quote(key))


def listing(prefix):
    """(folders, files) directly under a prefix."""
    query = urllib.parse.urlencode({"list-type": 2, "prefix": prefix, "delimiter": "/", "max-keys": 1000})
    text = _get("?" + query).decode()
    folders = re.findall(r"<CommonPrefixes><Prefix>([^<]*)", text)
    return folders, re.findall(r"<Key>([^<]*)</Key>", text)


class Kept:
    """The newest results of `work`, up to `room` of them.  Threads that want the same one at the same
    time wait for a single request."""

    def __init__(self, work, room):
        self.work, self.room, self.lock = work, room, threading.Lock()
        self.kept = collections.OrderedDict()

    def __call__(self, key):
        with self.lock:
            answer = self.kept.pop(key, None)
            new = answer is None
            if new:
                answer = concurrent.futures.Future()
            self.kept[key] = answer                              # the newest goes last
            if len(self.kept) > self.room:
                self.kept.popitem(last=False)
        if new:
            try:
                answer.set_result(self.work(key))
            except BaseException as error:
                with self.lock:
                    self.kept.pop(key, None)
                answer.set_exception(error)
        return answer.result()


class Zarr:
    """One level of a public zarr v2 array, read in parallel."""

    def __init__(self, path):
        self.path = path
        info = json.loads(fetch(path + ".zarray"))
        self.shape, self.chunks = tuple(info["shape"]), tuple(info["chunks"])
        self.dtype = np.dtype(info["dtype"])
        try:
            self.codec = numcodecs.get_codec(info["compressor"]) if info["compressor"] else None
        except ValueError as error:
            name = info["compressor"]["id"]
            raise RuntimeError(f"{path} is packed with {name}: pip install {name} (Python 3.12 or newer)") from error
        self.separator = info.get("dimension_separator", ".")
        self.fill = info.get("fill_value") or 0

    def _chunk(self, index):
        """One chunk, or None when it is not stored (all fill)."""
        try:
            raw = fetch(self.path + self.separator.join(map(str, index)))
        except urllib.error.HTTPError as error:
            if error.code in (403, 404):
                return None
            raise
        return np.frombuffer(self.codec.decode(raw) if self.codec else raw, self.dtype).reshape(self.chunks)

    def remember(self, megabytes=512):
        """Keeps the last chunks read in memory, up to `megabytes`, for overlapping reads."""
        if not isinstance(self._chunk, Kept):
            size = math.prod(self.chunks) * self.dtype.itemsize
            self._chunk = Kept(self._chunk, max(megabytes * 2**20 // size, 1))
        return self

    def read(self, box, workers=48):
        """box = (z0, z1, y0, y1, x0, x1), a pair per axis; outside the array comes back as fill."""
        low, high = np.array(box[::2]), np.array(box[1::2])
        out = np.full(high - low, self.fill, self.dtype)
        a, b = np.maximum(low, 0), np.minimum(high, self.shape)
        if (a >= b).any():
            return out
        spans = [range(p // c, (q - 1) // c + 1) for p, q, c in zip(a, b, self.chunks)]

        def load(index):
            chunk = self._chunk(index)
            if chunk is None:
                return
            origin = np.array(index) * self.chunks
            lo, hi = np.maximum(origin, a), np.minimum(origin + self.chunks, b)
            out[tuple(slice(p, q) for p, q in zip(lo - low, hi - low))] = \
                chunk[tuple(slice(p, q) for p, q in zip(lo - origin, hi - origin))]

        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            list(pool.map(load, itertools.product(*spans)))
        return out


class Channel:
    """One channel of a public zarr of shape (channel, z, y, x), read like a Zarr.

    The channels of a store share their chunks.  Channels made together with `split` are read
    together: the first of them keeps the box for the others.
    """

    def __init__(self, store, number, group):
        self.store, self.number, self.group, self.shape = store, number, group, store.shape[1:]

    @classmethod
    def split(cls, store, numbers):
        group = {"box": None, "data": None, "range": (min(numbers), max(numbers) + 1), "left": 0, "size": len(numbers)}
        return [cls(store, k, group) for k in numbers]

    def read(self, box, workers=48):
        g = self.group
        if g["box"] != tuple(box):
            g["data"], g["box"], g["left"] = self.store.read((*g["range"], *box), workers), tuple(box), g["size"]
        out = g["data"][self.number - g["range"][0]]
        g["left"] -= 1
        if g["left"] == 0:
            g["box"] = g["data"] = None                          # everybody has read it
        return out


class Scroll:
    """Finds the maps of a scroll and the level of each that has the wanted voxel size."""

    def __init__(self, name):
        self.name = name
        base = f"{name}/representations/predictions/lasagna/"
        folders = [f for f in listing(base)[0] if not f.endswith(".zarr/")]
        if not folders:
            raise ValueError(f"{name} has no lasagna maps in the open data")
        self.lasagna = {}
        for folder in reversed(folders):
            found = {k: f for f in listing(folder)[0] for k in ("cos", "grad_mag", "nx", "ny") if f.endswith(f"_{k}.ome.zarr/")}
            if len(found) == 4:
                self.lasagna = found
                self.scan = folder.split("/")[-2].split("-")[0]
                break
        if not self.lasagna:
            raise ValueError(f"{name}: no complete set of lasagna maps")
        volumes = [v for v in listing(f"{name}/volumes/")[0] if v.split("/")[-2].startswith(self.scan)]
        self.volume = [v for v in volumes if v.endswith("-masked.zarr/")][0]
        self.voxel_um = float(re.search(r"-([\d.]+)um", self.volume).group(1))
        self.factor = 2 ** round(math.log2(9.5 / self.voxel_um))  # base voxels per fit voxel
        self.fit_um = self.voxel_um * self.factor

    @functools.lru_cache(None)
    def _scales(self, path):
        info = json.loads(fetch(path + ".zattrs"))["multiscales"][0]["datasets"]
        return {d["coordinateTransformations"][0]["scale"][0]: d["path"] for d in info}

    @functools.lru_cache(None)
    def level(self, path, fit_voxels):
        """The array of `path` whose voxels are `fit_voxels` fit voxels wide."""
        wanted = fit_voxels * self.factor
        scales = self._scales(path)
        if wanted not in scales:
            raise ValueError(f"{path} has no level with voxels of {wanted} base voxels")
        return Zarr(f"{path}{scales[wanted]}/")

    def map(self, kind):
        """kind: grad_mag, nx, ny (one voxel per cell) or cos (two per cell)."""
        return self.level(self.lasagna[kind], CELL // 2 if kind == "cos" else CELL)

    @property
    def cells(self):
        """Grid size of the whole scroll."""
        return self.map("grad_mag").shape

    def fibres(self):
        """Newest fibre maps (presence, nx, ny), or None when the scroll has none."""
        folders = [f for f in reversed(listing(f"{self.name}/representations/predictions/fibers/")[0]) if self.scan in f]
        for folder in folders:
            found = {k: f for f in listing(folder)[0] for k in ("presence", "nx", "ny") if f.endswith(f"_{k}.ome.zarr/")}
            if len(found) == 3:
                return {k: self.level(v, 2) for k, v in found.items()}
        for folder in folders:  # since October 2026 all channels are in one store
            for store in (f for f in listing(folder)[0] if f.endswith(".zarr/")):
                info = json.loads(fetch(store + ".zattrs")).get("lasagna", {})
                for group in info.get("groups", {}).values():
                    level = int(math.log2(2 * self.factor))
                    first = int(group["zarr"].split("/")[-1])
                    if level < first or not set(("presence", "nx", "ny")) <= set(group["channels"]):
                        continue
                    zarr = Zarr(f"{store}{group['zarr'].split('/')[0]}/{level}/")
                    wanted = ("presence", "nx", "ny")
                    return dict(zip(wanted, Channel.split(zarr, [group["channels"].index(k) for k in wanted])))
        return None

    def surface(self):
        """Predicted sheet surfaces (model m7), or None."""
        folders = listing(f"{self.name}/representations/predictions/surfaces/")[0]
        found = [f for f in folders if f.endswith(".zarr/") and "vcd3d" not in f and "-surface-m7-" in f and self.scan in f]
        if not found:
            return None
        # the m7 maps of the 2.4 um scans were made on level 2: their level 0 is one fit voxel
        zarr = Zarr(found[-1] + "1/")
        ratio = zarr.shape[0] / self.cells[0]
        if not 3.8 < ratio < 4.2:
            raise ValueError(f"unexpected scale of {found[-1]}: {ratio:.2f} voxels per cell")
        return zarr

    def ct(self, fit_voxels):
        """The scan itself, with voxels `fit_voxels` fit voxels wide."""
        level = int(round(math.log2(fit_voxels * self.factor)))
        return Zarr(f"{self.volume}{level}/")

    def ink(self, fit_voxels):
        """The newest public 3D ink map with voxels `fit_voxels` fit voxels wide, or None."""
        found = [re.search(r"-L(\d+)\.zarr/$", f) for f in listing(f"{self.name}/representations/predictions/ink-3d/")[0] if self.scan in f]
        found = [m for m in found if m]
        if not found:
            return None
        level = int(round(math.log2(fit_voxels * self.factor))) - int(found[-1].group(1))  # L: the level of the scan it was made on
        return Zarr(f"{found[-1].string}{level}/")

    def axis(self):
        """Published scroll axis: rows of (z, y, x) in fit voxels, or None."""
        files = [f for f in listing(f"{self.name}/representations/umbilicus/")[1] if self.scan in f and f.endswith(".json")]
        return read_axis(json.loads(fetch(files[-1])), self.factor) if files else None


def read_axis(document, factor=1):
    """umbilicus.json -> (z, y, x) rows; `factor` divides scan voxels into fit voxels."""
    points = sorted((p["z"], p["y"], p["x"]) for p in document["control_points"])
    return np.array(points, np.float64) / factor
