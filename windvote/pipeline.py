"""The whole scroll as one problem.

The scroll is cut into slabs only to save memory.  Every slab grows its own patches and
collects its own votes; neighbouring slabs vote on each other through their touching slices;
then ONE integer problem is solved for all patches of the scroll.  Each stage is written to
disk, so an interrupted run carries on where it stopped.
"""
import json
import os
import time
from pathlib import Path

import numpy as np

from . import field, tracks, votes
from .axis import find_axis
from .opendata import CELL

SLAB, MARGIN = 92, 10               # slices solved together, and context on either side
TILE, TILE_MARGIN = 64, 12          # the same for smoothing, in all three directions
SLAB_CELLS, TILE_CELLS, TRACK_CELLS = 36e6, 14e6, 12e6  # limits that keep memory below 6 GB
EDGE = ("mask", "vz", "vy", "vx", "theta", "strength", "value", "patch")
RIM = 12                            # slices kept on either side of a cut, for the threads that cross it


def spans(n, size, least=30):
    starts = list(range(0, n, size))
    if len(starts) > 1 and n - starts[-1] < least:
        starts.pop()
    return list(zip(starts, starts[1:] + [n]))


def cross_votes(low, high, chi, density_scale, t0=field.VOTE_T0, max_misfit=.4, faint=.002, hidden=1.):
    """Votes between the last slice of one slab (`low`) and the first of the next (`high`)."""
    out = []
    ny, nx = low["mask"].shape
    for dy, dx in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        a = (slice(max(0, -dy), ny - max(0, dy)), slice(max(0, -dx), nx - max(0, dx)))
        b = (slice(max(0, dy), ny - max(0, -dy)), slice(max(0, dx), nx - max(0, -dx)))
        A, B = {k: q[a] for k, q in low.items()}, {k: q[b] for k, q in high.items()}
        step = density_scale * .5 * ((A["vz"] + B["vz"]) + (A["vy"] + B["vy"]) * dy + (A["vx"] + B["vx"]) * dx)
        turn = B["theta"] - A["theta"]
        turn -= 2 * np.pi * np.round(turn / (2 * np.pi))
        q = step + chi * turn / (2 * np.pi) - (B["value"] - A["value"])
        k = np.round(q)
        misfit = np.abs(q - k) / max_misfit
        ok = (misfit < 1) & (A["patch"] >= 0) & (B["patch"] >= 0) & (A["mask"] > 0) & (B["mask"] > 0)
        w = np.clip(np.minimum(A["strength"], B["strength"]), faint, 1) * (1 - misfit ** 2) / (1 + (step / t0) ** 2)
        dear = w * (1 + (hidden - 1) * np.minimum(1, np.abs(step) / .3))
        out.append([A["patch"][ok], B["patch"][ok], k[ok].astype(np.int32),
                    np.where(step > 0, dear, w)[ok].astype(np.float32), np.where(step > 0, w, dear)[ok].astype(np.float32)])
    return [np.concatenate(q) for q in zip(*out)]


def cross_track_votes(found, low, high, n_low, z0, box, axis, chi):
    """Votes of the threads that pass from one slab to the next.  `low` and `high` hold the last
    and the first RIM slices of the two; `found` the threads there, counted from the first slice
    of `low`.  Patches of `high` come back numbered from `n_low`."""
    both = lambda name: np.concatenate([low[name], high[name]])
    axis_y, axis_x = field.axis_in_cells(axis, z0, z0 + 2 * RIM, box)
    slab = field.Slab(z0, box, both("mask"), [both(k) for k in ("vz", "vy", "vx")], both("theta"), None, axis_y, axis_x)
    number = np.concatenate([low["patch"], np.where(high["patch"] >= 0, high["patch"] + n_low, -1)])
    patches = field.Patches(0, number, both("inner"), None, [])
    out = []
    for points, track in found:
        v = tracks.track_votes(points, track, slab, both("re"), both("im"), patches, chi)
        across = (v[0] < n_low) != (v[1] < n_low)
        out.append([q[across] for q in v])
    return [np.concatenate(q) for q in zip(*out)] if out else None


def bounding_box(grad_mag, stride=8):
    """(y0, y1, x0, x1) of the papyrus, even and with a small margin."""
    seen = np.zeros(grad_mag.shape[1:], bool)
    for z in range(0, grad_mag.shape[0], stride):
        seen |= np.asarray(grad_mag[z]) > 0
    box = []
    for line in (seen.any(1), seen.any(0)):
        on = np.flatnonzero(line)
        box += [max(int(on[0]) // 2 * 2 - 2, 0), min((int(on[-1]) // 2 + 1) * 2 + 2, len(line) // 2 * 2)]
    return tuple(box)


def rolling_sense(scroll, axis, z, slices=24, radius=None, log=print):
    """Which way the scroll is rolled: +1 or -1.

    With the wrong sense, one trip around the axis is off by two windings, and no choice of
    integers can hide that.  Both senses are solved on a thin slab, and the one that leaves
    the smaller share of the votes unsatisfied wins.  `radius` (cells) keeps to the loose
    centre of the scroll.  Returns (sense, shares).
    """
    _, ny, nx = scroll.cells
    cut = lambda kind, k, box: scroll.map(kind).read((k * z, k * (z + slices), *(k * q for q in box)))
    if radius:
        cy, cx = (int(q[0]) for q in field.axis_in_cells(axis, z + slices // 2, z + slices // 2 + 1, (0, 0, 0, 0)))
        box = tuple(2 * (min(max(q, 0), n) // 2) for q, n in ((cy - radius, ny), (cy + radius, ny), (cx - radius, nx), (cx + radius, nx)))
    else:
        box = bounding_box(cut("grad_mag", 1, (0, ny, 0, nx)), 4)
    slab = field.make_slab(cut("grad_mag", 1, box), cut("nx", 1, box), cut("ny", 1, box), cut("cos", 2, box), axis, z, box)
    re, im = field.phase(slab, 3)
    strong = field.strong_amplitude(np.hypot(re, im), slab.mask)
    fibres, surface = scroll.fibres(), scroll.surface()
    found = tracks.fibre_tracks(slab, fibres) if fibres else tracks.surface_tracks(slab, surface) if surface else None
    shares = {}
    for chi in (-1, 1):
        p = field.grow_patches(slab, re, im, strong, chi, field.MAP_DENSITY)
        ballots = p.votes
        if found:
            ballots = [np.concatenate(q) for q in zip(ballots, tracks.track_votes(*found, slab, re, im, p, chi))]
        shares[chi] = votes.energy(votes.solve(p.count, ballots), ballots) / float(ballots[3].sum(dtype=np.float64))
    best = min(shares, key=shares.get)
    if log:
        log(f"rolling sense {best:+d}: votes outvoted {shares[best]:.3f}, other sense {shares[-best]:.3f}")
    return best, shares


def sense_of(scroll, axis, z0=0, z1=None, looks=5, log=print):
    """Rolling sense by a vote over several heights, looking only at the centre of the scroll."""
    z1 = z1 or scroll.cells[0]
    total = 0.
    for z in np.linspace(z0, z1, looks + 2)[1:-1]:
        z = int(np.clip(z - 12, 0, scroll.cells[0] - 24))
        best, shares = rolling_sense(scroll, axis, z, radius=80, log=None)
        lead = abs(shares[1] - shares[-1]) / min(shares.values())
        total += best * lead
        if log:
            log(f"rolling sense at slice {z}: {best:+d}, ahead by {100 * lead:.1f} %")
    return 1 if total > 0 else -1


class Run:
    """One scroll (or a stretch z0..z1 of it, in cells) solved in `folder`.

    chi   rolling sense, +1 or -1; None = found out (`sense_of`)
    axis  rows of (z, y, x) in fit voxels; None = the published one, or else `axis.find_axis`
    """

    def __init__(self, scroll, folder, chi=None, z0=0, z1=None, axis=None, hidden=1., use="auto", log=print):
        self.scroll, self.folder, self.hidden = scroll, Path(folder), float(hidden)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.z0, self.z1 = z0, min(z1 or scroll.cells[0], scroll.cells[0])
        self.started, self._log = time.time(), log
        self.use = ("fibres" if scroll.fibres() else "surfaces" if scroll.surface() else "none") if use == "auto" else use
        self.box = self._bounding_box()
        self.maps = {kind: self._map(kind) for kind in ("grad_mag", "nx", "ny", "cos")}
        self.axis = scroll.axis() if axis is None else axis
        if self.axis is None:
            self.axis = self._keep("axis", self._find_axis)
        self.chi = float(chi or self._keep("sense", lambda: sense_of(scroll, self.axis, self.z0, self.z1, log=self.log)))
        self.shape = (self.z1 - self.z0, self.box[1] - self.box[0], self.box[3] - self.box[2])
        fit = int(SLAB_CELLS / (self.shape[1] * self.shape[2])) - 2 * MARGIN
        self.slabs = spans(self.shape[0], min(SLAB, max(fit, 12)), min(30, max(fit // 3, 1)))
        self.blocks = spans(self.shape[0], min(64, max(8, int(TRACK_CELLS / (self.shape[1] * self.shape[2])))), 0)
        self.signs = None
        self.log(f"{scroll.name}: slices {self.z0}-{self.z1}, box {self.box}, {len(self.slabs)} slabs, tracks: {self.use}")

    def log(self, text):
        self._log(f"{time.time() - self.started:6.0f} s  {text}", flush=True)

    def _keep(self, name, work):
        """What `work` returns, stored in the folder the first time."""
        path = self.folder / f"{name}.npy"
        if not path.exists():
            np.save(path, work())
        return np.load(path)

    # --- inputs ------------------------------------------------------------------------
    def _read(self, kind, path, box):
        """A map inside `box`, stored slice by slice."""
        zarr, k = self.scroll.map(kind), 2 if kind == "cos" else 1
        y0, y1, x0, x1 = (k * q for q in box)
        shape = (k * (self.z1 - self.z0), y1 - y0, x1 - x0)
        tmp = self.folder / f"tmp_{kind}.npy"
        out = np.lib.format.open_memmap(tmp, "w+", np.uint8, shape)
        for z in range(0, shape[0], 128):
            end = min(z + 128, shape[0])
            out[z:end] = zarr.read((k * self.z0 + z, k * self.z0 + end, y0, y1, x0, x1))
        out.flush()
        del out
        os.replace(tmp, path)
        self.log(f"read map {kind}")

    def _map(self, kind):
        """A map, cut to the bounding box of the papyrus."""
        path = self.folder / f"map_{kind}.npy"
        if not path.exists():
            self._read(kind, path, self.box)
        return np.load(path, mmap_mode="r")

    def _bounding_box(self):
        path, whole = self.folder / "box.json", self.folder / "whole_grad_mag.npy"
        if not path.exists():
            _, ny, nx = self.scroll.cells
            self._read("grad_mag", whole, (0, ny, 0, nx))
            full = np.load(whole, mmap_mode="r")
            y0, y1, x0, x1 = box = bounding_box(full)
            np.save(self.folder / "map_grad_mag.npy", full[:, y0:y1, x0:x1])
            del full
            whole.unlink()
            path.write_text(json.dumps(box))
        return tuple(json.loads(path.read_text()))

    def _find_axis(self):
        found = find_axis(*(self.maps[k] for k in ("grad_mag", "nx", "ny")), self.z0, fit_um=self.scroll.fit_um, log=self.log)
        return found + CELL * np.array([0, self.box[0], self.box[2]])

    def slab(self, a, b, part=None, cosmap=True):
        """Slices a..b; `part` = (y0, y1, x0, x1) inside the bounding box."""
        y0, y1, x0, x1 = part or (0, self.shape[1], 0, self.shape[2])
        cut = lambda k: np.asarray(self.maps[k][a:b, y0:y1, x0:x1])
        fine = np.asarray(self.maps["cos"][2 * a:2 * b, 2 * y0:2 * y1, 2 * x0:2 * x1]) if cosmap else None
        sign = None if self.signs is None else np.array(self.signs[a:b, y0:y1, x0:x1])
        by, _, bx, _ = self.box
        return field.make_slab(cut("grad_mag"), cut("nx"), cut("ny"), fine, self.axis, self.z0 + a,
                               (by + y0, by + y1, bx + x0, bx + x1), sign)

    def orient(self):
        """Gives every normal its sign once, on slabs that reach across the whole scroll."""
        path = self.folder / "sign.npy"
        if not path.exists():
            tmp = self.folder / "tmp_sign.npy"
            out = np.lib.format.open_memmap(tmp, "w+", np.int8, self.shape)
            for x, y in self.slabs:
                a, b = max(x - MARGIN, 0), min(y + MARGIN, self.shape[0])
                out[x:y] = self.slab(a, b, cosmap=False).sign[x - a:y - a]
            out.flush()
            del out
            os.replace(tmp, path)
            self.log("normals oriented")
        self.signs = np.load(path, mmap_mode="r")

    def trace(self):
        """Follows threads block by block and stores them: fibres or surfaces for the votes
        (`tracks_*`) and, when the votes come from fibres, surfaces for the last touch (`sheets_*`)."""
        surface = self.scroll.surface() if self.use != "none" else None
        jobs = {"tracks": (tracks.fibre_tracks, self.scroll.fibres())} if self.use == "fibres" else {}
        if surface is not None:
            jobs["sheets" if jobs else "tracks"] = (tracks.surface_tracks, surface)
        self.guides = list(jobs)[-1] if jobs else None  # what the last touch follows
        for a, b in self.blocks:
            for name, (follow, source) in jobs.items():
                path = self.folder / f"{name}_{self.z0 + a}_{self.z0 + b}.npz"
                if not path.exists():
                    points, track = follow(self.slab(a, b, cosmap=False), source)
                    np.savez(path, points=points, track=track)
                    self.log(f"{name} {self.z0 + a}-{self.z0 + b}: {len(np.unique(track))}")

    def _tracks(self, a, b, name="tracks", part=None):
        """Threads of slices a..b (and of `part` of the box), in track voxels from its corner."""
        if self.use == "none":
            return
        size = tracks.VOXELS * np.array([b - a, *((part[1] - part[0], part[3] - part[2]) if part else self.shape[1:])])
        for x, y in self.blocks:
            if y <= a or x >= b:
                continue
            q = np.load(self.folder / f"{name}_{self.z0 + x}_{self.z0 + y}.npz")
            points = q["points"] + tracks.VOXELS * np.array([x - a, -part[0] if part else 0, -part[2] if part else 0], np.float32)
            keep = ((points >= 0) & (points < size)).all(1)
            yield points[keep], q["track"][keep]

    # --- one pass ----------------------------------------------------------------------
    def _collect(self, number, h, previous, density_scale):
        """Patches and votes of slab h; the slab's own problem is solved as a start."""
        path = self.folder / f"pass{number}_slab{h}.npz"
        if path.exists():
            return path
        x, y = self.slabs[h]
        a, b = max(x - MARGIN, 0), min(y + MARGIN, self.shape[0])
        wide = self.slab(a, b)
        if previous is not None:
            field.refine_normals(wide, np.array(previous[a:b]), self.chi)
        re, im = field.phase(wide, 3 if previous is None else 1)
        core = wide.core(x - a, y - a)
        re, im = (np.ascontiguousarray(q[x - a:y - a]) for q in (re, im))
        del wide
        amplitude = np.hypot(re, im)
        strong = field.strong_amplitude(amplitude, core.mask)
        p = field.grow_patches(core, re, im, strong, self.chi, density_scale, self.hidden)
        rim = {}
        if len(self.slabs) > 1:
            fields = dict(mask=core.mask, vz=core.normal[0], vy=core.normal[1], vx=core.normal[2], theta=core.theta,
                          re=re, im=im, patch=p.patch, inner=p.inner)
            rim = {f"{side}_{name}": q[cut].copy() for side, cut in (("low", slice(0, RIM)), ("top", slice(-RIM, None)))
                   for name, q in fields.items()}
        found = [p.votes] + [tracks.track_votes(*t, core, re, im, p, self.chi) for t in self._tracks(x, y)]
        p.votes = [np.concatenate(q) for q in zip(*found)]
        field.fill_gaps(core, p, density_scale)
        amplitude *= p.patch >= 0
        start = votes.solve(p.count, p.votes)
        edge = {}
        for side, z in (("first", 0), ("last", -1)):
            values = (core.mask[z], *(q[z] for q in core.normal), core.theta[z], np.minimum(amplitude[z] / strong, 1),
                      p.value[z], p.patch[z])
            edge.update({f"{side}_{name}": q for name, q in zip(EDGE, values)})
        if rim:
            np.savez(self.folder / f"rim{number}_slab{h}.npz", **rim)
        tmp = self.folder / f"tmp_slab{h}.npz"
        np.savez(tmp, value=p.value, patch=p.patch, weight=(amplitude / strong).astype(np.float32), start=start,
                 **{f"vote{j}": q for j, q in enumerate(p.votes)}, **edge)
        os.replace(tmp, path)
        self.log(f"pass {number}, slab {h}: {p.count} patches, {len(p.votes[0])} votes")
        return path

    def solve_pass(self, number):
        """number 0 uses the density of the maps, later passes that of the previous field."""
        path = self.folder / f"field{number}.npy"
        if path.exists():
            return
        previous = np.load(self.folder / f"field{number - 1}.npy", mmap_mode="r") if number else None
        scale = 1. if number else field.MAP_DENSITY
        files = [self._collect(number, h, previous, scale) for h in range(len(self.slabs))]
        ballots, starts, edges, first = [], [], [], [0]
        for f in files:
            q = np.load(f)
            v = [q[f"vote{j}"] for j in range(5)]
            ballots.append([v[0] + first[-1], v[1] + first[-1], *v[2:]])
            starts.append(q["start"])
            edges.append({side: {name: q[f"{side}_{name}"] for name in EDGE} for side in ("first", "last")})
            first.append(first[-1] + len(starts[-1]))
        for h in range(len(files) - 1):
            a, b, k, lo, hi = cross_votes(edges[h]["last"], edges[h + 1]["first"], self.chi, scale, hidden=self.hidden)
            across = self._across(number, h, len(starts[h]))
            if across is not None:  # turned so that every vote goes from slab h to slab h + 1
                n = len(starts[h])
                back = across[0] >= n
                ta, tb = np.where(back, across[1], across[0]), np.where(back, across[0], across[1]) - n
                a, b, k = np.r_[a, ta], np.r_[b, tb], np.r_[k, np.where(back, -across[2], across[2])]
                lo, hi = np.r_[lo, across[3]], np.r_[hi, across[4]]
            offset = k - (starts[h + 1][b] - starts[h][a])
            count = np.bincount(offset - offset.min(), weights=lo + hi)
            starts[h + 1] = starts[h + 1] + count.argmax() + offset.min()
            ballots.append([a + first[h], b + first[h + 1], k, lo, hi])
        m = np.concatenate(starts)
        if len(files) > 1:
            m = votes.solve(first[-1], [np.concatenate(q) for q in zip(*ballots)], m, log=self.log)
        del ballots
        u, weight = self._scratch("u"), self._scratch("weight")
        for h, (x, y) in enumerate(self.slabs):
            q = np.load(files[h])
            u[x:y] = q["value"] + m[first[h] + np.maximum(q["patch"], 0)]
            weight[x:y] = q["weight"]

        def smooth(at, part):
            slab = self.slab(at[0].start, at[0].stop, part, cosmap=False)
            if previous is not None:
                field.refine_normals(slab, np.array(previous[at]), self.chi)
            return [field.polish(slab, np.array(u[at]), np.array(weight[at]), 1., self.chi, scale)]

        self._by_tiles([path], smooth)
        for f in [*files, *self.folder.glob(f"rim{number}_*.npz")]:
            f.unlink()
        self.log(f"pass {number} done")

    def _across(self, number, h, n_low):
        """Votes of the threads that cross the cut between slabs h and h + 1."""
        cut = self.slabs[h][1]
        if self.use == "none" or min(y - x for x, y in self.slabs[h:h + 2]) < RIM:
            return None
        rims = [np.load(self.folder / f"rim{number}_slab{j}.npz") for j in (h, h + 1)]
        low, high = ({k[4:]: q[k] for k in q.files if k.startswith(side)} for q, side in zip(rims, ("top", "low")))
        y0, _, x0, _ = self.box
        box = (y0, y0 + self.shape[1], x0, x0 + self.shape[2])
        return cross_track_votes(self._tracks(cut - RIM, cut + RIM), low, high, n_low, self.z0 + cut - RIM, box, self.axis,
                                 self.chi)

    def _scratch(self, name):
        return np.lib.format.open_memmap(self.folder / f"tmp_{name}.npy", "w+", np.float32, self.shape)

    def _by_tiles(self, paths, work):
        """Applies a local operation tile by tile, each with a margin of context; one result per path."""
        outs = [self._scratch(f"out{k}") for k in range(len(paths))]
        nz, ny, nx = self.shape
        wide = lambda n: n + 2 * TILE_MARGIN
        cuts = 1
        while wide(TILE) * wide(ny / cuts) * wide(nx / cuts) > TILE_CELLS:
            cuts += 1
        rows, cols = (spans(n, -(-n // cuts), 0) for n in (ny, nx))
        for core in ((z, y, x) for z in spans(nz, TILE, 0) for y in rows for x in cols):
            grown = [(max(a - TILE_MARGIN, 0), min(b + TILE_MARGIN, n)) for (a, b), n in zip(core, self.shape)]
            at = tuple(slice(*q) for q in grown)
            if not np.any(self.signs[tuple(slice(*q) for q in core)]):
                continue
            inner = tuple(slice(a - g, b - g) for (a, b), (g, _) in zip(core, grown))
            for out, done in zip(outs, work(at, (*grown[1], *grown[2]))):
                out[tuple(slice(*q) for q in core)] = done[inner]
        for k in reversed(range(len(paths))):
            outs.pop().flush()
            os.replace(self.folder / f"tmp_out{k}.npy", paths[k])

    def _guide_shift(self, u):
        """At which fraction of a winding the guiding threads run (0 = the bright ridge of the cos map)."""
        total = 0.
        for a, b in self.blocks[::max(len(self.blocks) // 6, 1)] if self.guides else ():
            slab = self.slab(a, b, cosmap=False)
            for points, track in self._tracks(a, b, self.guides):
                value = tracks.winding_along(points, track, slab, np.array(u[a:b]), self.chi)[0]
                total += np.nansum(np.exp(2j * np.pi * value))
        return float(np.angle(total) / (2 * np.pi)) if total else 0.

    def finish(self, last):
        paths = [self.folder / "confidence.npy", self.folder / "final.npy"]
        if not paths[1].exists():
            u = np.load(self.folder / f"field{last}.npy", mmap_mode="r")
            shift = self._guide_shift(u)

            def touch(at, part):
                a, b = at[0].start, at[0].stop
                slab, mine, pulled = self.slab(a, b, part), np.array(u[at]), None
                if self.guides:
                    pulls = [tracks.pull(*t, slab, mine, self.chi, shift) for t in self._tracks(a, b, self.guides, part)]
                    pulled = [sum(q) for q in zip(*pulls)]
                out, confidence = field.finish(slab, mine, self.chi, pulled)
                return confidence, out

            self._by_tiles(paths, touch)
        return paths

    def run(self, passes=3):
        """Returns the path of the result: winding.npz (see `load`)."""
        out = self.folder / "winding.npz"
        if not out.exists():
            self.orient()
            self.trace()
            for number in range(passes):
                self.solve_pass(number)
            confidence, u = (np.load(p) for p in self.finish(passes - 1))
            y0, _, x0, _ = self.box
            mask = np.asarray(self.signs) != 0
            confidence = np.round(255 * confidence).astype(np.uint8)
            np.savez_compressed(out, u=u, mask=mask, confidence=confidence, origin=np.array([self.z0, y0, x0]), chi=self.chi, axis=self.axis,
                                cell=CELL, scroll=self.scroll.name, scan=self.scroll.scan, fit_um=self.scroll.fit_um)
            for f in self.folder.glob("tmp_*.npy"):
                f.unlink()
        self.log(f"result: {out}")
        return out
