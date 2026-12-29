"""What `letters.guess` knows of Greek: how often every run of five letters occurs in Greek prose.

    git clone --depth 1 https://github.com/PerseusDL/canonical-greekLit
    python training/greek.py canonical-greekLit windvote/greek.npz

328 works of twelve prose writers from the Perseus Digital Library (CC BY-SA 4.0), 23 million letters: Plutarch, Dionysius of
Halicarnassus, Plato, Aristotle, Diodorus, Athenaeus, Polybius, Lucian, Xenophon, Diogenes Laertius, Epictetus and Marcus
Aurelius.  No papyrus from Herculaneum is among them.  Letters are written as the scribes wrote them: capitals, round sigma, no
accents, no spaces.
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from windvote.letters import LETTERS, RUN, capitals                                       # noqa: E402

WRITERS = "0007 0081 0059 0086 0060 0008 0543 0062 0032 0004 0557 0562".split()          # numbers of the Thesaurus Linguae Graecae
ASIDE = re.compile(r"<(note|bibl|head|speaker|title)\b[^>]*>.*?</\1>", re.S)


def text(path):
    page = path.read_text("utf8", errors="replace")
    return capitals(re.sub(r"<[^>]+>", "", ASIDE.sub(" ", page[max(page.find("<body"), 0):])))


def main(folder, out):
    files = sorted(f for w in WRITERS for f in Path(folder).glob(f"data/tlg{w}/*/*grc*.xml"))
    number = {c: k for k, c in enumerate(LETTERS)}
    found, letters = {}, 0
    for path in files:
        read = np.array([number[c] for c in text(path)], np.int64)
        letters += len(read)
        if len(read) >= RUN:
            code = sum(read[k:len(read) - RUN + 1 + k] * 24 ** (RUN - 1 - k) for k in range(RUN))
            found[path] = np.unique(code, return_counts=True)
    code, where = np.unique(np.concatenate([c for c, _ in found.values()]), return_inverse=True)
    times = np.bincount(where, np.concatenate([n for _, n in found.values()]))
    np.savez_compressed(out, step=np.diff(code, prepend=0).astype(np.uint32), times=np.minimum(times, 65535).astype(np.uint16))
    print(f"{len(files)} works, {letters / 1e6:.1f} million letters, {len(code)} different runs of {RUN}")


if __name__ == "__main__":
    main(*sys.argv[1:])
