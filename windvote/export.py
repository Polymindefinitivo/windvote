"""Winding constraints for the official spiral fit (its `--winding-inference` option).

Straight rays are cast across the sheets.  Along each ray the field says where every sheet is
crossed; the store keeps those positions and the integer level of each crossing, relative to
the first one.  Format: `winding_inference_crossings`, version 1.
"""
import copy
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from .field import Slab, axis_in_cells, gradient
from .opendata import CELL


def cast_rays(result, count, reach=22., step=.25, least=2, confidence=None, threshold=0., seed=0):
    """Returns origins and steps (fit voxels, zyx), crossing positions, levels and offsets."""
    u, mask, chi = result["u"], result["mask"].astype(np.float32), float(result["chi"])
    z0, y0, x0 = (int(q) for q in result["origin"])
    cy, cx = axis_in_cells(result["axis"], z0, z0 + u.shape[0], (y0, 0, x0, 0))
    y, x = np.mgrid[:u.shape[1], :u.shape[2]].astype(np.float32)
    theta = np.stack([np.arctan2(y - b, x - a) for b, a in zip(cy, cx)]).astype(np.float32)
    g = gradient(u, Slab(z0, (), mask, None, theta, None, cy, cx), chi)
    size = np.sqrt(sum(q * q for q in g))
    good = (mask > 0) & (size > .03)
    if confidence is not None:
        good &= confidence >= threshold
    good = np.flatnonzero(good)
    pick = np.sort(np.random.default_rng(seed).choice(good, min(count, len(good)), replace=False))
    origin = np.stack(np.unravel_index(pick, u.shape), 1).astype(np.float64)
    normal = np.stack([q.ravel()[pick] / size.ravel()[pick] for q in g], 1)
    t = np.arange(-reach, reach + step / 2, step)
    middle, n = len(t) // 2, len(pick)
    values, angles = np.empty((n, len(t)), np.float32), np.empty((n, len(t)))
    valid = np.empty((n, len(t)), bool)
    for j, q in enumerate(t):
        p = origin + q * normal
        values[:, j] = map_coordinates(u, p.T, order=1, mode="nearest")
        valid[:, j] = map_coordinates(mask, p.T, order=1, mode="constant") > .99
        if confidence is not None:
            valid[:, j] &= map_coordinates(confidence, p.T, order=1, mode="nearest") >= threshold
        ay, ax = (np.interp(p[:, 0], np.arange(u.shape[0]), c) for c in (cy, cx))
        angles[:, j] = np.arctan2(p[:, 1] - ay, p[:, 2] - ax)
    winding = values - chi * np.unwrap(angles, axis=1) / (2 * np.pi)
    rise = np.diff(winding, axis=1)
    fine = (rise > 1e-4) & (rise < .6) & valid[:, 1:] & valid[:, :-1]
    last = middle + np.cumprod(fine[:, middle:], axis=1).sum(1)
    first = middle - np.cumprod(fine[:, :middle][:, ::-1], axis=1).sum(1)
    crossings, levels, offsets, kept = [], [], [0], []
    for r in range(n):
        w = winding[r, first[r]:last[r] + 1]
        low, high = int(np.ceil(w[0])), int(np.floor(w[-1]))
        if high - low + 1 < least:
            continue
        whole = np.arange(low, high + 1)
        crossings.append(np.interp(whole, w, t[first[r]:last[r] + 1]))
        levels.append(whole - low)
        offsets.append(offsets[-1] + len(whole))
        kept.append(r)
    if not kept:
        raise ValueError("no ray crosses two sheets")
    start = (origin[kept] + .5 + np.array([z0, y0, x0])) * CELL
    return (start.astype(np.float32), (normal[kept] * CELL).astype(np.float32), np.concatenate(crossings).astype(np.float32),
            np.concatenate(levels).astype(np.int16), np.array(offsets, np.int64))


def write_store(path, rays, attributes):
    """Writes the store atomically and returns its manifest."""
    origin, step, crossing, level, offsets = rays
    path = Path(path)
    partial = path.with_name(path.name + ".partial")
    for old in (partial, path):
        if old.exists():
            shutil.rmtree(old)
    shard = partial / "shard_0"
    shard.mkdir(parents=True)

    def save(name, values):
        values = np.ascontiguousarray(values)
        file = shard / f"{name}.npy"
        np.save(file, values, allow_pickle=False)
        return {"file": file.name, "dtype": values.dtype.str, "shape": list(values.shape),
                "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}

    arrays = {"ray_origin_zyx": save("ray_origin_zyx", origin), "ray_step_zyx": save("ray_step_zyx", step),
              "crossing_offsets": save("crossing_offsets", offsets), "crossing_t": save("crossing_t", crossing),
              "crossing_level": save("crossing_level", level),
              "seed_winding": save("seed_winding", np.zeros(len(origin), np.int16))}
    each = np.diff(offsets)
    summary = {"name": "shard_0", "num_source_rays": len(origin), "num_available_rays": len(origin),
               "num_retained_rays": len(origin), "num_crossings": len(crossing), "elapsed_seconds": 0.,
               "crossings_per_ray": {"min": int(each.min()), "median": float(np.median(each)), "max": int(each.max())},
               "arrays": arrays}
    (shard / "manifest.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    manifest = {"artifact_type": "winding_inference_crossings", "format_version": 1, "coordinate_order": "zyx",
                "export_mode": "direct", "source_cache": None, "source_attributes": attributes, "num_rays": len(origin),
                "num_crossings": len(crossing), "shards": [summary], "elapsed_seconds": 0.}
    content = copy.deepcopy(manifest)
    del content["elapsed_seconds"], content["shards"][0]["elapsed_seconds"]
    manifest["fingerprint"] = hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    (partial / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(partial, path)
    return manifest
