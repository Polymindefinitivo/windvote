"""The test for Greek on every published ink map: how well can each be read, and which of two maps of a segment better?

python benchmarks/letters_everywhere.py table.csv [--scroll PHerc0172 ...] [--reader letters.npz] [--compare]

One line of the table per map: scroll, segment, volume, ink model, lines, then letters, gain and z held each way round.
Maps already in the table are not done again.  With --compare, the segments of a scroll that were read from several volumes
or by several ink models are set against each other, pair by pair.
"""
import argparse
import csv
import io
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np
from lines_on_labels import preview_mm
from PIL import Image

from windvote import letters, lines, opendata

HEAD = ["scroll", "segment", "volume", "model", "lines"] + [f"{what} {how}" for how in letters.TURNS for what in ("letters", "gain", "z")]


def maps(scroll):
    """The reduced ink maps of every segment of a scroll: (segment, volume, model with its date, key)."""
    for segment in opendata.listing(f"{scroll}/segments/")[0]:
        for key in opendata.listing(segment + "ink-detection/downsampled/")[1]:
            if key.endswith((".jpg", ".jpeg", ".png")) and "-volume-" in key:
                volume, _, model = key.rsplit("/", 1)[1].rsplit(".", 1)[0].split("-volume-")[1].partition("-")
                yield segment.rstrip("/").split("/")[-1], volume, model.split("-tile")[0], key


def test(key, reader):
    ink, pixel = np.asarray(Image.open(io.BytesIO(opendata.fetch(key))).convert("L")), preview_mm(key)
    if min(ink.shape) * pixel < 12:                                     # mm
        return [0]
    found = lines.field(ink, pixel)
    tall = letters.height(ink, pixel, found)
    sheet = letters.strips(ink, pixel, tall, found) if np.isfinite(tall) else []
    held = letters.test(sheet, reader, 100) if sheet else {}
    return [len(sheet)] + [round(float(part[what]), 4) for part in held.values() for what in ("letters", "gain", "z")]


def compare(rows):
    """For every two ways of making a map of the same segment: the mean difference of z, second less first."""
    z = defaultdict(dict)
    for row in rows:
        if row["z as it lies"] not in ("", None, "nan"):
            z[row["scroll"], row["segment"]][row["volume"], row["model"]] = float(row["z as it lies"])
    pairs = defaultdict(list)
    for (scroll, _), made in z.items():
        for one, other in itertools.combinations(sorted(made), 2):
            if (one[0] == other[0]) != (one[1] == other[1]):              # they differ in the volume or in the model, not in both
                pairs[scroll, one, other].append(made[other] - made[one])
    for (scroll, one, other), step in sorted(pairs.items()):
        if len(step) > 9:
            print(f"{scroll}: {' '.join(other)} less {' '.join(one)}: {np.mean(step):+.2f} ± {np.std(step, ddof=1) / len(step) ** .5:.2f}, "
                  f"better in {sum(s > 0 for s in step)} of {len(step)} segments")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("table", type=Path)
    parser.add_argument("--scroll", nargs="+", help="only these (default: all that are published)")
    parser.add_argument("--reader", default=letters.WEIGHTS)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    rows = list(csv.DictReader(open(args.table))) if args.table.exists() else []
    if args.compare:
        return compare(rows)
    done, reader = {tuple(row[k] for k in HEAD[:4]) for row in rows}, letters.Reader(args.reader)
    with open(args.table, "a", newline="") as file:
        out = csv.writer(file)
        if not rows:
            out.writerow(HEAD)
        for scroll in args.scroll or [name.rstrip("/") for name in opendata.listing("")[0] if name.startswith("PHerc")]:
            for segment, volume, model, key in maps(scroll):
                if (scroll, segment, volume, model) not in done:
                    row = [scroll, segment, volume, model] + test(key, reader)
                    out.writerow(row + [""] * (len(HEAD) - len(row)))
                    file.flush()
                    print(*row, flush=True)


if __name__ == "__main__":
    main()
