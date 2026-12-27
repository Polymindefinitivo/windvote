"""The same score as lines_on_labels.py, on the published ink maps at their own resolution.

python benchmarks/lines_native.py cache/ PHerc0841 [--models argus-v3 reader-v4 reader-v3 hybrid3d2d]

Needs the segments.json that lines_on_labels.py wrote into the same cache folder.  Every tif of the given models is
downloaded (the 9 µm maps are 5 to 10 MB each); the labels are read at the level closest to the map's pixel and brought
to the map's grid.  The maps are scored as published and as `windvote refine` writes them (uint8), with tied values taken
together.  One row per map and mask goes to cache/lines_native.csv.
"""
import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from windvote import lines, opendata
from lines_on_labels import auc, average_precision, model_of, read_v3

Image.MAX_IMAGE_PIXELS = None


def label_near(folder, pixel_um):
    """A label zarr at the level whose pixel is closest to `pixel_um` without being coarser."""
    levels = json.loads(opendata.fetch(folder + "zarr.json"))["attributes"]["ome"]["multiscales"][0]["datasets"]
    levels = [(q["path"], q["coordinateTransformations"][0]["scale"][-1]) for q in levels]
    path, _ = [q for q in levels if q[1] <= pixel_um * 1.05][-1]
    return read_v3(folder + path + "/")


def to_shape(mask, shape):
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(shape[::-1], Image.Resampling.BOX)) > 127


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cache")
    parser.add_argument("scrolls", nargs="+")
    parser.add_argument("--models", nargs="+", default=["argus-v3", "reader-v4", "reader-v3", "hybrid3d2d"])
    args = parser.parse_args()
    cache = Path(args.cache)
    rows = []
    for scroll, segment, labels, previews in json.loads((cache / "segments.json").read_text()):
        if scroll not in args.scrolls:
            continue
        name = segment.rstrip("/").split("/")[-1]
        maps = [k for k in opendata.listing(segment + "ink-detection/")[1]
                if k.endswith(".tif") and model_of(k).removesuffix("-t2") in args.models]
        inks = {}
        for key in maps:
            local = cache / key.split("/")[-1]
            if not local.exists():
                local.write_bytes(opendata.fetch(key))
            ink = np.asarray(Image.open(local))
            if ink.dtype != np.uint8:
                ink = np.rint(ink.astype(np.float32) / (65535 if ink.max() > 255 else 255) * 255).astype(np.uint8)
            inks[key] = ink
        same = [q for q in inks.values() if q.shape == next(iter(inks.values())).shape]
        for key, ink in inks.items():
            pixel_um = float(key.split("um-")[0].split("-")[-1])
            truth = {kind: to_shape(label_near(folder, pixel_um) > 0, ink.shape) for kind, folder in labels.items()}
            papyrus = ink > 0
            near = lines.at(ink, pixel_um / 1000)
            together = lines.at(ink, pixel_um / 1000, guide=same) if ink.shape == same[0].shape else near
            before = ink.astype(np.float32)                                     # the uint8 maps that the command writes
            after = lines.apply(ink, near).astype(np.float32)                   # windvote refine
            moved = lines.apply(ink, -near).astype(np.float32)                  # control: lines moved by half a pitch
            guided = lines.apply(ink, together).astype(np.float32)              # windvote refine --guide (all maps)
            for mask in ("supervision", "validation"):
                if mask not in truth:
                    continue
                where = truth[mask] & papyrus
                hand = truth["inklabels"][where]
                if hand.any() and not hand.all():
                    rows.append(dict(scroll=scroll, segment=name, model=model_of(key), mask=mask, pixel_um=pixel_um,
                                     pixels=int(where.sum()), ink_pixels=int(hand.sum()),
                                     auc_before=auc(hand, before[where]), auc_after=auc(hand, after[where]),
                                     auc_moved=auc(hand, moved[where]), auc_guided=auc(hand, guided[where]),
                                     ap_guided=average_precision(hand, guided[where]),
                                     ap_before=average_precision(hand, before[where]),
                                     ap_after=average_precision(hand, after[where])))
                    r = rows[-1]
                    print(f"{scroll} {name[:14]} {r['model']:12} {mask:11} AUC {r['auc_before']:.4f} -> {r['auc_after']:.4f} "
                          f"(moved {r['auc_moved']:.4f}, lines of all maps {r['auc_guided']:.4f})  AP {r['ap_before']:.4f} -> {r['ap_after']:.4f}", flush=True)
    with open(cache / "lines_native.csv", "w", newline="") as out:
        table = csv.DictWriter(out, rows[0])
        table.writeheader()
        table.writerows(rows)
    for mask in ("supervision", "validation"):
        some = [r for r in rows if r["mask"] == mask]
        if some:
            print(f"{mask:12} {len(some)} scores  AUC {np.mean([r['auc_before'] for r in some]):.4f} -> {np.mean([r['auc_after'] for r in some]):.4f} "
                  f"(better in {sum(r['auc_after'] > r['auc_before'] for r in some)})  AP {np.mean([r['ap_before'] for r in some]):.4f} -> "
                  f"{np.mean([r['ap_after'] for r in some]):.4f} (better in {sum(r['ap_after'] > r['ap_before'] for r in some)})  "
                  f"lines of all maps: AUC {np.mean([r['auc_guided'] for r in some]):.4f} (better in {sum(r['auc_guided'] > r['auc_before'] for r in some)}) "
                  f"AP {np.mean([r['ap_guided'] for r in some]):.4f}")


if __name__ == "__main__":
    main()
