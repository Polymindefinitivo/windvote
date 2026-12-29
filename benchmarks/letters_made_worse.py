"""Does the test for Greek know how well a map can be read?  The 33 lines whose text is known, made worse step by step.

python benchmarks/letters_made_worse.py cache/ [--reader letters.npz]

The share of letters read wrongly is counted with the published transcription (see letters_on_lines.py).  The gain per letter
and z come from the test alone, which knows nothing of it.  The two should move together.
"""
import argparse
from pathlib import Path

import numpy as np
from letters_on_lines import COLUMNS, errors, load
from scipy.ndimage import gaussian_filter

from windvote import letters

PLACES = {"-8": ("20231210121321", 1), "-7": ("20231012184424", 3), "-2": ("20230702185753", 1), "-1": ("20231016151002", 0)}   # found by letters_on_lines.py
WORSE = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (0, .1), (0, .2), (0, .3), (0, .45), (0, .6), (1.5, .15), (2.5, .15)]          # blur in tenths of a mm, grain in shares of full ink


def worse(strip, blur, grain, chance):
    ink = gaussian_filter(strip.ink, blur) if blur else strip.ink
    if grain:
        ink = ink + grain * gaussian_filter(chance.normal(size=ink.shape), 1.) / .28         # grains of two or three tenths of a mm
    return strip._replace(ink=np.clip(ink, 0, 1).astype(np.float32))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cache", type=Path)
    parser.add_argument("--reader", default=letters.WEIGHTS)
    args = parser.parse_args()
    reader = letters.Reader(args.reader)
    known = []
    for column, (segment, first) in PLACES.items():
        strips = {strip.line: strip for strip in letters.strips(*load(args.cache, segment))}
        known += [(text, strips[k + first]) for k, text in enumerate(COLUMNS[column].split()) if k + first in strips]
    print("blur, mm   grain   letters wrong   fits Greek, per letter      z")
    for blur, grain in WORSE:
        chance = np.random.default_rng(7)
        read = [reader(worse(strip, blur, grain, chance)) for _, strip in known]
        wrong = sum(errors(text, "".join(letters.LETTERS[q[0]] for q in letters.spell(line))) for (text, _), line in zip(known, read))
        found = letters.evidence(read, reader, 200)
        print(f"{blur / 10:8.2f} {grain:7.2f} {wrong / sum(len(text) for text, _ in known):15.1%} {found['gain']:24.3f} {found['z']:6.1f}", flush=True)


if __name__ == "__main__":
    main()
