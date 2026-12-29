"""How many letters does the reader get right?  Counted on published lines of PHercParis4 (Scroll 1).

python benchmarks/letters_on_lines.py cache/ [--reader letters.npz] [--show]

The truth is the preliminary transcription that the Vesuvius Challenge published with the 2023 Grand Prize (scrollprize.org;
papyrologists F. Nicolardi, D. Delattre, G. Del Mastro, R. Fowler and R. Janko): 33 lines of four columns, 502 letters, only
those outside square brackets.  It was never used to train or tune the reader.  Where the lines lie on the maps is not told
either: for every column the published maps of the scroll are searched for the place where its lines, one below the other,
fit best.  Errors are letters wrong, missing or too many between the first and the last letter of the line.
"""
import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image

from windvote import letters, opendata

COLUMNS = {
    "-8": "ΙΜΕΝΤΟΥϹ ΝΟΦΑΝΤΩΙΤΟΙΟΥΤΟΥ ΟΚΑΙΥΠΑΛΛΩΝΔΟΚΕΙ ΓΕΙΝΕϹΘΑΙΠΑΡΑΠΛΗ ϹΙΩϹΔΟΥΔΕΠΑΡΕΤΕΡΩΙ ΙΔΙΟΝΤΟΥΔΟΚΟΥΝΤΟϹ ΕΙΝΑΙΚΑΙΠΑΡΑΠΛΕΙ "
          "ΟϹΙΝΗΔΙΟΝΑΛΛΩϹΚΑΙ ΕΠΙΤΩΝΒΡΩΜΑΤΩΝ ΟΥΚΗΔΗΤΑϹΠΑΝΙΑ ΠΑΝΤΩϹΚΑΙΗΔΙΩ ΤΩΝΔΑΨΙΛΩΝΕΙΝΑΙ ΝΟΜΙΖΟΜΕΝΟΥΓΑΡ",
    "-7": "ΛΕΙΠΑΡΑΤΑΔΑΨΙΛΗ ΘΕΩΡΗΘΗϹΕΤΑΙΔΕΤΑ ΤΟΙΑΥΘΟΥΤΩΙΠΟΛΛΑ ΚΙϹΠΟΤΕΡΟΝΟΤΑΝΠΑ ΡΗΤΟΔΑΨΙΛΕϹΤΕΡΟΝ ΗΦΥϹΙϹΗΔΙΟΝΑΠΑΛΛΑΤ ΤΕΙΤΟΥΤΟΥΚΑΙΠΑΛΙΝ",
    "-2": "ΕΚΑϹΤΗϹΚΡΙΤΗΡΙΩΝ ΘΕΩΡΟΥΝΤΑΙΠΡΟϹΔΕ ΟΥΤΕΚΑΘΟΛΟΥΠΕΡΙ ΗΔΟΝΗϹΕΧΟΝΤΩΝΤΙ ΛΕΓΕΙΝΟΥΤΕΠΕΡΙΤΗϹ ΚΑΤΑΜΕΡΟϹΟΤΕΩ ΡΙϹΜΕΝΟΝΤΙΑΛΛΟΥΝ",
    "-1": "ΑΡΑΠΕΧΟΜΕΘΑΤΑ ΜΕΝΚΡΙΝΕΙΝΤΑΔΕ ΚΑΤΕΧΕΙΝΚΑΙΕΜΦΑΙ ΝΟΙΘΗΜΙΝΑΛΗΘΗΛΕ ΓΕΙΝΩϹΠΕΡΠΟΛΛΑΚΙϹ ΑΝΕΜΦΑΝΕΙΗΙ"}
SEGMENTS = "20230702185753", "20231012184424", "20231016151002", "20231210121321"          # flattened in 2023, read with new_canon


def load(cache, segment):
    """The published preview of the team's ink map of a segment: (uint8 map, mm per pixel)."""
    path = cache / f"{segment}.jpg"
    folder = f"PHercParis4/segments/{segment}/ink-detection/downsampled/"
    key = next(k for k in opendata.listing(folder)[1] if "new_canon" in k and k.endswith("-ds8.jpg"))
    if not path.exists():
        path.write_bytes(opendata.fetch(key))
    voxel = float(next(p for p in key.split("/")[-1].split("-") if p.endswith("um"))[:-2])
    return np.asarray(Image.open(io.BytesIO(path.read_bytes())).convert("L")), voxel * 8 / 1000


def errors(line, seen):
    """Letters wrong, missing or too many where `line` fits best into what was read."""
    row = [0] * (len(seen) + 1)
    for k, a in enumerate(line):
        new = [k + 1]
        for j, b in enumerate(seen):
            new.append(min(new[j] + 1, row[j + 1] + 1, row[j] + (a != b)))
        row = new
    return min(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cache", type=Path)
    parser.add_argument("--reader", default=letters.WEIGHTS)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    reader, books, maps = letters.Reader(args.reader), letters.greek(), {}
    for segment in SEGMENTS:
        maps[segment] = {strip.line: reader(strip) for strip in letters.strips(*load(args.cache, segment))}
    total = np.zeros(3, int)
    for name, text in COLUMNS.items():
        text, best = text.split(), (-np.inf,)
        for segment, lines in maps.items():
            score = {(k, n): max((q[0] for q in letters.search(chances, line, reader, best=1)), default=-3.)
                     for k, line in enumerate(text) for n, chances in lines.items()}
            for first in range(min(lines) - len(text), max(lines) + 1):
                best = max(best, (sum(max(score.get((k, k + first), -3.), -3.) for k in range(len(text))), segment, first))
        found, segment, first = best
        count = np.zeros(3, int)
        for k, line in enumerate(text):
            if (chances := maps[segment].get(k + first)) is None:
                continue
            seen, told = ("".join(letters.LETTERS[q[0]] for q in read) for read in (letters.spell(chances), letters.guess(chances, books)))
            count += len(line), errors(line, seen), errors(line, told)
            if args.show:
                print(f"{line:20} {seen}\n{'':20} {told}")
        total += count
        print(f"column {name}: {segment}, line {first} on (score {found:.0f}); {count[0]} letters, wrong {count[1]}, with the help of Greek {count[2]}")
    print(f"{total[0]} letters: wrong {total[1] / total[0]:.1%}, with the help of Greek {total[2] / total[0]:.1%}")


if __name__ == "__main__":
    main()
