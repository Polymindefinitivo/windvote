"""How much does telling the public ink models where the lines fall help?  Scored on the public hand labels.

python benchmarks/lines_on_labels.py cache/ [--weight 0.5] [--scrolls PHerc0841 ...]

Every segment of the open data that has hand-drawn ink labels is taken, with every ink map published for
it.  Each map (its published preview in ink-detection/downsampled, brought to 0.1 mm) is scored as it is, after `lines.refine`,
with the lines found on the mean of all maps of the segment, and, as a control, with the lines moved by half their
pitch, against the labels, inside the supervision mask and inside the validation mask: area under the ROC curve
and average precision.  One row per map and mask goes to cache/lines_on_labels.csv.

The settings of `lines` were chosen on the segments of DEVELOPMENT and on nothing else; the column
`development` says which rows those are.  Downloads stay in the cache folder (about 100 MB).
"""
import argparse
import concurrent.futures
import csv
import io
import itertools
import json
import os
import re
import zlib
from pathlib import Path

import numcodecs
import numpy as np
from PIL import Image

from windvote import lines, opendata

MM = .1                             # the grid on which everything is scored
DEVELOPMENT = {                     # segments the settings were chosen on: scroll, start of the segment's name
    ("PHerc0009B", "20250919125754"), ("PHerc0139", "20250831000000"), ("PHerc0139", "20260112000000"),
    ("PHerc0139", "20260126000000"), ("PHerc0139", "20260317000000"), ("PHerc0814", "20260226000000"),
    ("PHerc1667", "20240304144031"), ("PHerc1667", "20251208130119"), ("PHerc1667", "20251223230000"),
    ("PHercParis4", "20230929220926"), ("PHercParis4", "20231012184424"), ("PHercParis4", "20231031143852"),
    ("PHercParis4", "20231210121321")}


# --- zarr v3 with shards, the format of the labels ------------------------------------------------------
def _decode(raw, codecs, shape, kind):
    for codec in codecs[::-1]:
        name = codec["name"]
        if name == "bytes":
            return np.frombuffer(raw, np.dtype(kind).newbyteorder("<")).reshape(shape)
        if name == "zstd":
            raw = numcodecs.Zstd().decode(raw)
        elif name == "gzip":
            raw = zlib.decompress(raw, 31)
        elif name == "blosc":
            raw = numcodecs.Blosc().decode(raw)
        elif name == "crc32c":
            raw = raw[:-4]
        elif name != "transpose":
            raise ValueError(f"codec {name}")
    raise ValueError("no bytes codec")


def read_v3(path):
    """A whole zarr v3 array (labels are small)."""
    meta = json.loads(opendata.fetch(path + "zarr.json"))
    shape, chunk = meta["shape"], meta["chunk_grid"]["configuration"]["chunk_shape"]
    kind, codecs = meta["data_type"], meta["codecs"]
    encoding = meta.get("chunk_key_encoding", {})
    separator = encoding.get("configuration", {}).get("separator", "/")
    prefix = "c" + separator if encoding.get("name", "default") == "default" else ""
    out = np.full(shape, meta.get("fill_value") or 0, kind)
    shard = codecs[0]["configuration"] if codecs[0]["name"] == "sharding_indexed" else None
    for index in itertools.product(*[range(-(-s // c)) for s, c in zip(shape, chunk)]):
        try:
            raw = opendata.fetch(path + prefix + separator.join(map(str, index)))
        except OSError:
            continue
        if shard:
            inner = shard["chunk_shape"]
            counts = [a // b for a, b in zip(chunk, inner)]
            number = int(np.prod(counts))
            size = 16 * number + (4 if any(c["name"] == "crc32c" for c in shard["index_codecs"]) else 0)
            table = raw[-size:][:16 * number] if shard.get("index_location", "end") == "end" else raw[:16 * number]
            table = np.frombuffer(table, "<u8").reshape(number, 2)
            block = np.zeros(chunk, kind)
            for k, inside in enumerate(itertools.product(*[range(n) for n in counts])):
                start, length = map(int, table[k])
                if start != 2 ** 64 - 1:
                    block[tuple(slice(i * n, (i + 1) * n) for i, n in zip(inside, inner))] = \
                        _decode(raw[start:start + length], shard["codecs"], inner, kind)
        else:
            block = _decode(raw, codecs, chunk, kind)
        place = tuple(slice(i * c, min((i + 1) * c, s)) for i, c, s in zip(index, chunk, shape))
        out[place] = block[tuple(slice(0, p.stop - p.start) for p in place)]
    return out


def label(folder):
    """A label zarr at the coarsest level finer than 0.1 mm: (array, pixel in mm)."""
    levels = json.loads(opendata.fetch(folder + "zarr.json"))["attributes"]["ome"]["multiscales"][0]["datasets"]
    levels = [(q["path"], q["coordinateTransformations"][0]["scale"][-1]) for q in levels]
    path, scale = [q for q in levels if q[1] <= 1000 * MM][-1]
    return read_v3(folder + path + "/"), scale / 1000


# --- what the open data holds -------------------------------------------------------------------------
def labelled_segments(scrolls=None):
    """(scroll, segment folder, {inklabels|supervision|validation: zarr folder}, [preview jpgs])."""
    found = []
    tops = scrolls or [f.rstrip("/") for f in opendata.listing("")[0] if f.startswith("PHerc")]

    def one(segment):
        if not (sets := opendata.listing(segment + "ink-labels/")[0]):
            return None
        newest = {}
        for volume in sets:                                 # labels per volume and date: the newest of each kind
            for day in sorted(opendata.listing(volume)[0]):
                for zarr in opendata.listing(day)[0]:
                    name = zarr.rstrip("/").split("/")[-1].removesuffix(".zarr")
                    if name in ("inklabels", "supervision", "validation"):
                        newest[name] = zarr
        previews = [k for k in opendata.listing(segment + "ink-detection/downsampled/")[1] if k.endswith(".jpg")]
        whole = "inklabels" in newest and ("supervision" in newest or "validation" in newest)
        return (segment.split("/")[0], segment, newest, previews) if whole and previews else None

    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        for scroll in tops:
            segments = opendata.listing(f"{scroll}/segments/")[0]
            found += [s for s in pool.map(one, segments) if s]
    return found


def preview_mm(key):
    """Pixel of a published preview in mm, from its name: the volume's voxel, its level, and ds4 or ds8."""
    name = key.split("/")[-1]
    voxel = float(re.search(r"-(\d+\.\d+)um-", name).group(1))
    return voxel * (2 if "-L1-" in name else 1) * (4 if "-ds4." in name else 8) / 1000


def model_of(key):
    name = key.split("/")[-1]
    for model in ("argus-v3", "reader-v4", "reader-v3", "hybrid3d2d", "new_canon", "mrg20736", "timesformer"):
        if model in name:
            return model + ("-t2" if "-t2-" in name else "")
    return name[-40:]


def to_grid(image, pixel, shape=None, binary=False):
    """An image brought to MM per pixel (to `shape` if given)."""
    image = Image.fromarray(np.asarray(image, np.uint8) * (255 if binary else 1))
    size = (round(image.width * pixel / MM), round(image.height * pixel / MM)) if shape is None else shape[::-1]
    out = np.asarray(image.resize(size, Image.Resampling.BOX))
    return out > 127 if binary else out


# --- scores ---------------------------------------------------------------------------------------------
def auc(truth, score):
    order = np.argsort(score, kind="stable")
    rank = np.empty(len(score))
    rank[order] = np.arange(1, len(score) + 1)
    ink = truth.sum()
    return (rank[truth].sum() - ink * (ink + 1) / 2) / (ink * (len(truth) - ink))


def average_precision(truth, score):
    hits = truth[np.argsort(-score, kind="stable")]
    found = np.cumsum(hits)
    return float((found[hits] / (np.flatnonzero(hits) + 1)).mean())


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cache")
    parser.add_argument("--weight", type=float, default=lines.WEIGHT)
    parser.add_argument("--scrolls", nargs="+")
    args = parser.parse_args()
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    index = cache / "segments.json"
    if not index.exists():
        index.write_text(json.dumps(labelled_segments(args.scrolls)))
    rows = []
    for scroll, segment, labels, previews in json.loads(index.read_text()):
        if args.scrolls and scroll not in args.scrolls:
            continue
        name = segment.rstrip("/").split("/")[-1]
        keep = cache / f"{scroll}__{name}.npz"
        if not keep.exists():
            maps = {model_of(k): (np.asarray(Image.open(io.BytesIO(opendata.fetch(k))).convert("L")), preview_mm(k))
                    for k in previews}
            truth = {kind: label(folder) for kind, folder in labels.items()}
            ink, pixel = truth["inklabels"]
            shape = to_grid(ink > 0, pixel, binary=True).shape
            np.savez_compressed(keep, **{f"label_{k}": to_grid(v > 0, p, shape, True) for k, (v, p) in truth.items()},
                                **{f"map_{k}": to_grid(v, p, shape) for k, (v, p) in maps.items()})
        data = np.load(keep)
        truth = data["label_inklabels"]
        canon = [k for k in data.files if k.startswith("map_new_canon")]
        sheet = data[canon[0]] > 0 if canon else None             # one papyrus for all maps of the segment
        keys = [k for k in data.files if k.startswith("map_")]
        together = lines.at(data[keys[0]], MM, guide=[data[k] for k in keys])
        papyri = {k: sheet if sheet is not None else data[k] > 0 for k in keys}
        strength = {k: lines.find(np.where(papyri[k], np.maximum(data[k] / 255, .5 / 255), 0), MM, shuffles=0)[0] for k in keys}
        picked = max(strength, key=strength.get)                              # chosen without labels
        for key in keys:
            ink = data[key].astype(np.float32) / 255
            papyrus = sheet if sheet is not None else ink > 0
            before = logit(ink)
            near = lines.at(np.where(papyrus, np.maximum(ink, .5 / 255), 0), MM)
            after, moved = before + lines.nudge(near, args.weight), before + lines.nudge(-near, args.weight)
            guided = before + lines.nudge(together, args.weight)               # lines found on the mean of all maps
            for mask in ("supervision", "validation"):
                if f"label_{mask}" not in data.files:
                    continue
                where = data[f"label_{mask}"] & papyrus
                hand = truth[where]
                if hand.any() and not hand.all():
                    rows.append(dict(scroll=scroll, segment=name, model=key[4:], mask=mask, ink_pixels=int(hand.sum()),
                                     development=(scroll, name[:14]) in DEVELOPMENT,
                                     auc_before=auc(hand, before[where]), auc_after=auc(hand, after[where]),
                                     ap_before=average_precision(hand, before[where]),
                                     ap_after=average_precision(hand, after[where]),
                                     auc_moved=auc(hand, moved[where]), ap_moved=average_precision(hand, moved[where]),
                                     maps=len(keys), auc_guided=auc(hand, guided[where]),
                                     ap_guided=average_precision(hand, guided[where]),
                                     line_strength=strength[key], picked=key == picked))
        print(scroll, name, len(rows), flush=True)
    with open(cache / "lines_on_labels.csv", "w", newline="") as out:
        table = csv.DictWriter(out, rows[0])
        table.writeheader()
        table.writerows(rows)
    many = {(r["segment"], r["mask"]) for r in rows if r["maps"] > 1}
    for development in (True, False):
        some = [r for r in rows if r["development"] == development and (r["segment"], r["mask"]) in many]
        chosen = [r for r in some if r["picked"]]
        best = {}
        for r in some:
            best[r["segment"], r["mask"]] = max(best.get((r["segment"], r["mask"]), 0), r["auc_guided"])
        if chosen:
            hits = sum(r["auc_guided"] == best[r["segment"], r["mask"]] for r in chosen)
            print(f"{'development' if development else 'not used for tuning':20} segments with several maps: {len(chosen)} masks  "
                  f"AUC of a map taken at random {np.mean([r['auc_before'] for r in some]):.4f}, of the map with the strongest lines "
                  f"told the lines of all maps {np.mean([r['auc_guided'] for r in chosen]):.4f} (the best map in {hits}), "
                  f"best map told them {np.mean(list(best.values())):.4f}")
    for development in (True, False):
        part = [r for r in rows if r["development"] == development]
        for mask in ("supervision", "validation"):
            some = [r for r in part if r["mask"] == mask]
            if some:
                mean = {k: np.mean([r[k] for r in some]) for k in ("auc_before", "auc_after", "ap_before", "ap_after", "auc_moved",
                                                                  "auc_guided", "ap_guided")}
                print(f"{'development' if development else 'not used for tuning':20} {mask:12} {len(some):3} maps  "
                      f"AUC {mean['auc_before']:.4f} -> {mean['auc_after']:.4f} (better in {sum(r['auc_after'] > r['auc_before'] for r in some)})  "
                      f"AP {mean['ap_before']:.4f} -> {mean['ap_after']:.4f} (better in {sum(r['ap_after'] > r['ap_before'] for r in some)})  "
                      f"lines moved: AUC {mean['auc_moved']:.4f}  lines of the mean of all maps: AUC {mean['auc_guided']:.4f} "
                      f"(better in {sum(r['auc_guided'] > r['auc_before'] for r in some)}) AP {mean['ap_guided']:.4f}")


if __name__ == "__main__":
    main()
