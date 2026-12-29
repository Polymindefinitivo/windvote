"""How the reader of `windvote letters` learns its letters: from lines drawn by this file, and from no transcription.

    python training/letters.py draw  drawn 40000                      lines of capitals in random order  (10 minutes)
    python training/letters.py train one 5000 drawn                   the first reader                   (1 hour)
    python training/letters.py harvest one real 20000 MAP ... --um 9.362      letters it is sure of, cut from ink maps on which
                                                                       the test has found Greek, and pasted in random order
    python training/letters.py train two 3000 drawn:.4 real:.6 --start one    learns what ink on papyrus looks like
    python training/letters.py export two windvote/letters.npz        the witness: it has seen no Greek
    python training/letters.py harvest two told 24000 MAP ... --um 9.362 --sure .85 --greek    the same, named with the help of Greek
    python training/letters.py train three 6000 drawn:.3 told:.7 --start two
    python training/letters.py export three windvote/pupil.npz        the pupil: reads better, and proves nothing

Two CPU cores are enough, a GPU is not used.  Needs opencv-python-headless and torch besides windvote.

Nothing here knows Greek but one list, OFTEN: how often each letter occurs.  Letters are drawn and pasted one by one, so the
reader never sees which follows which.  The real letters of the second round carry no labels either: they are called what the
first reader called them, and kept only where they look like the average of their kind.
"""
import argparse
import json
import math
import multiprocessing
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from windvote import letters, lines                                                       # noqa: E402
from windvote.letters import LETTERS, ROWS, Strip, spell                                   # noqa: E402

COLUMNS = 512                                               # of a training line: 5 cm of writing, about 14 letters
FOLDER = Path("letters_training")
OFTEN = np.array([.112, .006, .017, .025, .099, .003, .043, .014, .092, .038, .030, .033, .091, .004, .099, .037, .042, .073,
                  .084, .049, .009, .009, .001, .031])
OFTEN /= OFTEN.sum()


def _arc(x, y, wide, tall, start, end, count=14):
    turn = np.radians(np.linspace(start, end, count))
    return [(x + wide * math.cos(a), y + tall * math.sin(a)) for a in turn]


# Every letter: the ways it is written, each with its width and its strokes.  Heights run from 0 at the top to 1 at the foot.
SHAPES = {
    "Α": [(.95, [[(0, 1), (.42, 0), (.9, 1)], [(.17, .66), (.73, .66)]]),
          (1.05, [[(.1, .02), (.35, .12), (.62, .62), (1.05, .98)], [(.42, .3), (.2, .75), (0, .98)], [(.14, .82), (.45, .66), (.7, .7)]]),
          (1., [[(0, .95), (.45, .3), (.4, 0)], [(.4, .02), (.95, 1)], [(.05, .9), (.7, .62)]]),
          (1.05, [[(.12, .05), (.4, .12), (.7, .6), (1.05, 1)], [(.48, .25), (.12, .92), (.02, .8), (.2, .66), (.72, .68)]])],
    "Β": [(.62, [[(0, 0), (0, 1)], [(0, 0), (.4, .04), (.5, .22), (.35, .44), (0, .47)], [(0, .47), (.5, .55), (.62, .75), (.45, .97), (0, 1)]])],
    "Γ": [(.7, [[(.02, 1), (.02, 0), (.7, 0)]]), (.75, [[(.05, 1), (.03, .03)], [(-.08, .04), (.75, .02), (.75, .12)]])],
    "Δ": [(1., [[(0, 1), (.45, 0), (1, 1), (0, 1)]]), (1., [[(.32, .02), (.5, .15), (1, 1)], [(.5, .15), (.02, .97), (1.02, .97)]])],
    "Ε": [(.7, [_arc(.42, .5, .42, .5, -50, -310), [(.02, .5), (.62, .48)]]), (.62, [[(.6, 0), (0, 0), (0, 1), (.62, 1)], [(0, .5), (.5, .5)]]),
          (.75, [_arc(.4, .5, .4, .5, -35, -320), [(.05, .47), (.8, .47)]]), (.75, [_arc(.45, .5, .45, .5, -40, -300), [(.2, .52), (.78, .5)]])],
    "Ζ": [(.75, [[(.02, 0), (.72, 0), (0, 1), (.75, 1)]]), (.7, [[(0, 0), (.7, 0)], [(.35, 0), (.35, 1)], [(0, 1), (.7, 1)]])],
    "Η": [(.8, [[(0, 0), (0, 1)], [(.8, 0), (.8, 1)], [(0, .5), (.8, .5)]]),
          (.8, [[(.04, 0), (0, 1)], [(.02, .42), (.55, .4), (.76, .55), (.8, 1)], [(.78, 0), (.78, .5)]]),
          (.85, [[(.02, 0), (.02, 1)], [(.8, .02), (.82, 1)], [(.02, .38), (.8, .42)]]),
          (.8, [[(0, 0), (.02, 1)], [(.02, .62), (.4, .45), (.76, .3)], [(.76, 0), (.78, 1)]])],
    "Θ": [(.9, [_arc(.45, .5, .45, .5, 0, 360, 22), [(.05, .5), (.85, .5)]])],
    "Ι": [(.05, [[(.02, 0), (.02, 1)]]), (.1, [[(.05, 0), (.06, .8), (-.06, 1)]]), (.12, [[(-.06, .02), (.1, 0)], [(.04, 0), (.04, 1)]])],
    "Κ": [(.8, [[(0, 0), (0, 1)], [(.72, 0), (.03, .52)], [(.2, .42), (.8, 1)]]),
          (.85, [[(.02, 0), (0, 1)], [(.7, .02), (.3, .4), (.05, .5), (.4, .62), (.85, 1)]])],
    "Λ": [(.95, [[(0, 1), (.45, 0), (.92, 1)]]), (1.05, [[(.12, .02), (.35, .08), (.62, .6), (1.05, 1)], [(.42, .25), (.22, .75), (0, 1)]])],
    "Μ": [(1.15, [[(0, 1), (.12, 0), (.57, .75), (1.02, 0), (1.15, 1)]]),
          (1.2, [[(0, 1), (.08, .05), (.2, .1), (.45, .62), (.75, .62), (1.02, .08), (1.12, .1), (1.2, 1)]]),
          (1.15, [[(0, 1), (.1, .02), (.3, .5), (.55, .8), (.8, .5), (1.02, .02), (1.15, 1)]])],
    "Ν": [(.85, [[(0, 1), (0, 0), (.85, 1), (.85, 0)]]), (.9, [[(.02, .98), (.06, .02), (.8, .85), (.86, .9)], [(.88, 0), (.84, .95)]]),
          (.95, [[(0, 1), (.08, .05), (.2, .08), (.7, .92), (.85, .9)], [(.9, 0), (.86, .92)]])],
    "Ξ": [(.75, [[(0, 0), (.75, 0)], [(.1, .5), (.65, .5)], [(0, 1), (.75, 1)]]),
          (.75, [[(0, 0), (.75, 0)], [(.7, .02), (.2, .4), (.6, .5), (.1, .75), (.75, .98)]])],
    "Ο": [(.85, [_arc(.42, .5, .42, .5, 0, 360, 22)]), (.65, [_arc(.32, .48, .32, .38, 0, 360, 20)])],
    "Π": [(.85, [[(0, 1), (0, 0), (.85, 0), (.85, 1)]]), (.95, [[(.12, .02), (.1, .98)], [(-.02, .04), (.95, .02)], [(.78, .02), (.76, .8), (.92, 1)]]),
          (.95, [[(0, .1), (.05, .02), (.95, .05)], [(.2, .04), (.18, .9), (.05, 1)], [(.76, .05), (.76, .85), (.95, 1)]])],
    "Ρ": [(.6, [[(0, 1.28), (0, 0), (.4, .02), (.58, .25), (.4, .5), (0, .53)]]),
          (.55, [[(.02, 1.3), (.04, .02)], [(.03, .06), (.42, 0), (.55, .22), (.35, .45), (.05, .5)]]),
          (.55, [[(.05, 1.28), (.05, 0), (.35, .02), (.5, .2), (.35, .4), (.05, .42)]])],
    "Ϲ": [(.7, [_arc(.45, .5, .45, .5, -48, -312)]), (.65, [_arc(.4, .5, .4, .5, -30, -300)])],
    "Τ": [(.85, [[(0, 0), (.85, 0)], [(.42, 0), (.42, 1)]]), (.95, [[(0, .12), (.02, .02), (.95, .02)], [(.55, .03), (.55, .85), (.42, 1)]]),
          (.9, [[(0, .1), (.1, 0), (.8, .04), (.9, .12)], [(.45, .03), (.45, 1)]])],
    "Υ": [(.85, [[(0, 0), (.42, .5), (.85, 0)], [(.42, .5), (.42, 1.1)]]),
          (.9, [[(0, .08), (.12, .02), (.42, .42), (.8, .02), (.9, .1)], [(.43, .4), (.42, 1.15)]]),
          (.85, [[(0, .02), (.2, .1), (.42, .5), (.42, 1.1)], [(.42, .5), (.62, .12), (.85, 0)]])],
    "Φ": [(1., [_arc(.5, .5, .5, .36, 0, 360, 22), [(.5, -.25), (.5, 1.3)]]), (.95, [_arc(.47, .5, .47, .28, 0, 360, 22), [(.48, -.2), (.47, 1.3)]])],
    "Χ": [(.85, [[(0, 0), (.85, 1)], [(.85, 0), (0, 1)]]), (.95, [[(0, .05), (.15, .05), (.75, .95), (.95, .95)], [(.88, 0), (.02, 1)]])],
    "Ψ": [(.95, [[(0, .05), (.08, .5), (.47, .62), (.88, .5), (.95, .05)], [(.47, -.2), (.47, 1.3)]])],
    "Ω": [(1.2, [[(.18, .1), (.02, .5), (.15, .95), (.45, .95), (.6, .6), (.62, .35)], [(.6, .6), (.78, .95), (1.05, .95), (1.18, .5), (1.02, .1)]]),
          (1.15, [[(.05, .05), (0, .6), (.2, .98), (.5, .85), (.58, .3)], [(.57, .8), (.8, 1), (1.1, .8), (1.12, .05)]]),
          (1.2, [[(.1, .02), (.02, .5), (.12, .96), (.42, .98), (.6, .7), (.78, .98), (1.08, .94), (1.18, .5), (1.1, .02)]])]}
FOOTED = set("ΑΓΗΙΚΛΜΝΠΡΤΥΦΧΨ")                              # letters whose strokes may end in a foot or a serif


# --- lines drawn by a computer -------------------------------------------------------------------
def hand(rng):
    """One way of writing: which form of each letter, how thick, wide, slanted, shaky, close together, with what feet."""
    return dict(form={c: int(rng.integers(len(SHAPES[c]))) for c in LETTERS}, thick=rng.uniform(3., 7.), slant=rng.normal(0, .07),
                wide=rng.uniform(.82, 1.25), gap=rng.uniform(1.5, 13), tall=rng.uniform(27, 36), shaky=rng.uniform(.4, 2.4),
                bent=rng.uniform(0, .09), up=rng.normal(0, 1.2), change=rng.uniform(0, .25),
                feet=rng.uniform(.3, 1) if rng.random() < .7 else 0., drops=rng.uniform(1., 1.9) if rng.random() < .5 else 0.,
                touch=rng.uniform(0, .35))


def letter(canvas, c, x, y, own, rng, fine=3):
    """Draws the letter c with its left edge at x and its top at y, on a canvas `fine` times as fine; returns its width."""
    form = own["form"][c] if rng.random() > own["change"] else int(rng.integers(len(SHAPES[c])))
    width, strokes = SHAPES[c][form]
    tall = own["tall"] * rng.normal(1, .05)
    wide = tall * own["wide"] * rng.normal(1, .06)
    thick, y = max(own["thick"] * rng.normal(1, .1), 2.), y + rng.normal(0, .8)
    bend = rng.normal(0, own["bent"], (3, 3, 2))             # the whole letter is bent a little, by a 3 x 3 net
    for stroke in strokes:
        p = np.array(stroke, float)
        u, v = np.clip(p[:, 0] / max(width, .3), 0, 1) * 2, np.clip(p[:, 1], 0, 1) * 2
        i, j = np.minimum(u.astype(int), 1), np.minimum(v.astype(int), 1)
        u, v = (u - i)[:, None], (v - j)[:, None]
        p = p + (1 - u) * (1 - v) * bend[j, i] + u * (1 - v) * bend[j, i + 1] + (1 - u) * v * bend[j + 1, i] + u * v * bend[j + 1, i + 1]
        count = max(int(np.abs(np.diff(p, axis=0)).sum() * 7), len(p))
        far = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        at = np.linspace(0, far[-1], count)
        p = np.stack([np.interp(at, far, p[:, 0]), np.interp(at, far, p[:, 1])], 1)
        shake = cv2.GaussianBlur(rng.normal(0, 1, p.shape).astype(np.float32), (1, 9), 2.5, borderType=cv2.BORDER_REPLICATE) * own["shaky"] * 1.6
        px, py = x + p[:, 0] * wide + (1 - p[:, 1]) * tall * own["slant"] * 3 + shake[:, 0], y + p[:, 1] * tall + shake[:, 1]
        dots = np.round(np.stack([px, py], 1) * fine * 8).astype(np.int32)
        cv2.polylines(canvas, [dots[:, None]], False, 255, max(int(round(thick * fine * rng.uniform(.85, 1.15))), 1), cv2.LINE_AA, 3)
        for end in (0, -1):                                  # drops of ink, feet and serifs where a stroke ends
            low, ex, ey = p[end, 1], px[end], py[end]
            if own["drops"] and rng.random() < .6:
                cv2.circle(canvas, (int(ex * fine), int(ey * fine)), max(int(thick * fine * own["drops"] / 2), 1), 255, -1, cv2.LINE_AA)
            if own["feet"] and c in FOOTED and (low > .85 or low < .12) and rng.random() < own["feet"] * (1 if low > .85 else .45):
                left = rng.uniform(.04, .26) * tall if rng.random() < .8 else 0
                right = rng.uniform(.03, .2) * tall if rng.random() < .55 else 0
                tilt = rng.normal(0, .05) * tall
                cv2.line(canvas, (int((ex - left) * fine), int((ey + tilt) * fine)), (int((ex + right) * fine), int((ey - tilt) * fine)),
                         255, max(int(thick * fine * rng.uniform(.6, 1.)), 1), cv2.LINE_AA)
    return width * wide


def line(rng, columns=COLUMNS, fine=3):
    """One line in one hand, letters at random, with bits of the lines above and below: (uint8 [ROWS, columns], its letters)."""
    own = hand(rng)
    canvas = np.zeros((ROWS * fine, columns * fine), np.uint8)
    top, x, end, text = (ROWS - own["tall"]) / 2 + own["up"], rng.uniform(2, 40), columns - rng.uniform(4, 20), ""
    while True:
        c = LETTERS[rng.choice(24, p=OFTEN)] if rng.random() < .75 else LETTERS[rng.integers(24)]
        if x + 1.3 * own["tall"] * own["wide"] * SHAPES[c][0][0] + 3 > end:
            break
        x += letter(canvas, c, x, top, own, rng, fine)
        text += c
        x += rng.uniform(-.1, .5) * own["thick"] if rng.random() <= own["touch"] else max(own["gap"] + own["thick"] * .6 + rng.normal(0, 1.8), own["thick"] * .2)
        if rng.random() < .04:
            x += rng.uniform(10, 45)
    for side in (-1, 1):
        if rng.random() < .5:
            x, away = rng.uniform(0, columns), rng.uniform(46, 60) * side
            while x < columns:
                x += letter(canvas, LETTERS[rng.choice(24, p=OFTEN)], x, top + away, own, rng, fine) + own["gap"] + rng.uniform(0, 4)
    return cv2.resize(canvas, (columns, ROWS), interpolation=cv2.INTER_AREA), text


def _some(job):
    seed, count = job
    rng = np.random.default_rng(seed)
    made = [line(rng) for _ in range(count)]
    return np.stack([m[0] for m in made]), [m[1] for m in made]


def draw(name, count, seed=0, together=250):
    FOLDER.mkdir(exist_ok=True)
    jobs = [([seed, k], together) for k in range(count // together)]
    out = np.lib.format.open_memmap(FOLDER / f"{name}.npy", "w+", np.uint8, (len(jobs) * together, ROWS, COLUMNS))
    texts = []
    with multiprocessing.get_context("spawn").Pool() as pool:
        for k, (part, text) in enumerate(pool.imap(_some, jobs)):
            out[k * together:(k + 1) * together] = part
            texts += text
    out.flush()
    (FOLDER / f"{name}.json").write_text(json.dumps(texts))


# --- wear ----------------------------------------------------------------------------------------
class Noise:
    """Smooth noise of several grains, made once; every use takes another stretch of it."""
    GRAIN = dict(hole=(3.2, 3.2), gap=(6.5, 6.5), patch=(30, 30), uneven=(4., 4.), stain=(45, 45), spots=(4.5, 4.5), fibre=(4., 22.))

    def __init__(self, seed=0, count=24, columns=4096):
        rng = np.random.default_rng(seed)
        self.columns, self.made = columns, {}
        for kind, (tall, wide) in self.GRAIN.items():
            small = (int(ROWS / tall) + 4, int(columns / wide) + 4)
            cut = slice(int(tall), int(tall) + ROWS), slice(int(wide), int(wide) + columns)
            q = np.stack([cv2.resize(rng.normal(0, 1, small).astype(np.float32), None, fx=wide, fy=tall, interpolation=cv2.INTER_CUBIC)[cut]
                          for _ in range(count)])
            self.made[kind] = q / q.std()

    def __call__(self, kind, columns, rng):
        sheet = self.made[kind][rng.integers(len(self.made[kind]))]
        start = int(rng.integers(self.columns - columns))
        part = sheet[:, start:start + columns]
        part = part[::-1] if rng.random() < .5 else part
        return part[:, ::-1] if rng.random() < .5 else part


def move(ink, rng):
    """A little larger or smaller, slanted, turned, up or down."""
    rows, columns = ink.shape
    wide, tall, slant, turn = rng.uniform(.9, 1.1), rng.uniform(.88, 1.12), rng.uniform(-.15, .15), rng.uniform(-.02, .02) * columns / COLUMNS
    x, y = columns / 2, rows / 2
    how = np.array([[wide, slant, x - wide * x - slant * y], [turn, tall, y - turn * x - tall * y + rng.uniform(-3.2, 3.2)]], np.float32)
    return cv2.warpAffine(ink, how, (columns, rows), flags=cv2.INTER_LINEAR)


def wear(ink, rng, noise):
    """Clean drawn ink (uint8) as an ink map would show it, 0..1: strokes with holes, faded patches, dirt, stains, blur."""
    rows, columns = ink.shape
    bad, thicker = rng.random() ** .7, rng.random()
    if thicker < .4:
        ink = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)) if thicker < .15 else np.ones((3, 3), np.uint8))
    if rng.random() < .3:
        ink = cv2.dilate(ink, np.ones((3, 1), np.uint8))
    ink = ink.astype(np.float32) / 255
    out = ink.copy()
    for kind, often, high, less in (("fibre", .6, 2.5, 1.7), ("hole", .8, 2.5, 1.6), ("gap", .8, 2.4, 1.5)):
        if rng.random() < often:
            out[noise(kind, columns, rng) > high - less * bad] = 0
    out *= np.clip(.5 + (noise("patch", columns, rng) + 2.4 - 1.9 * bad), 0, 1)
    out += .35 * bad * ink * noise("uneven", columns, rng)
    for size, many in ((1, 9.), (2, 6.), (3, 2.)):           # specks
        count = int(rng.poisson(rng.random() ** 2 * many * bad / 1000 * rows * columns))
        if count:
            strength, specks = rng.uniform(.5, 1), np.zeros((rows, columns), np.uint8)
            for x, y in zip(rng.integers(-1, columns + 1, count).tolist(), rng.integers(-1, rows + 1, count).tolist()):
                cv2.ellipse(specks, (x, y), (size, max(size - (x & 1), 1)), (y * 37) % 180, 0, 360, 255, -1)
            out = np.maximum(out, specks.astype(np.float32) * (strength / 255))
    if bad > .25:
        dirt = (noise("stain", columns, rng) > 2.3 - .7 * bad) & (noise("spots", columns, rng) > .9)
        out[dirt] = np.maximum(out[dirt], rng.uniform(.5, 1))
    out = cv2.GaussianBlur(out, (9, 9), rng.uniform(.7, 1.7))
    middle, steep = rng.uniform(.28, .55), rng.uniform(5, 16)      # ink models answer nearly yes or no
    out = 1 / (1 + np.exp(np.clip((middle - out) * steep, -30, 30)))
    low = 1 / (1 + math.exp(middle * steep))
    out = (out - low) / (1 - low) * rng.uniform(.8, 1.1)
    if rng.random() < .2:
        start = int(rng.random() * columns)
        out[:, start:start + int(5 + rng.random() * 40)] = 0
    return np.clip(out + .02 * noise("hole", columns, rng), 0, 1).astype(np.float32)


def soften(ink, rng, noise):
    """For lines pasted from real letters, which are worn already: only a little noise."""
    out = ink.astype(np.float32) / 255
    if rng.random() < .5:
        out[noise("hole", ink.shape[1], rng) > 2.2] = 0
    if rng.random() < .3:
        out = cv2.GaussianBlur(out, (5, 5), rng.uniform(.5, 1.1))
    return np.clip(out * rng.uniform(.85, 1.1) + .04 * noise("hole", ink.shape[1], rng), 0, 1)


# --- the reader and its lessons ------------------------------------------------------------------
def network():
    """[n, ROWS, columns] -> [n, columns / STEP, 25]: 1.8 million weights.  It sees 6 mm of a line at a time, not a word."""
    import torch
    from torch import nn
    from torch.nn import functional as f

    def conv(a, b, size, **how):
        return nn.Conv2d(a, b, size, bias=False, **how), nn.BatchNorm2d(b)

    class Block(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.main = nn.Sequential(*conv(a, b, 3, padding=1), nn.ReLU(True), *conv(b, b, 3, padding=1))
            self.side = nn.Conv2d(a, b, 1, bias=False)

        def forward(self, x):
            return f.relu(self.main(x) + self.side(x), True)

    class Along(nn.Module):
        def __init__(self, size, reach):
            super().__init__()
            self.main = nn.Sequential(*conv(size, size, (1, 3), padding=(0, reach), dilation=(1, reach)), nn.ReLU(True), nn.Dropout(.1),
                                      *conv(size, size, 1))

        def forward(self, x):
            return f.relu(x + self.main(x))

    class Net(nn.Module):
        def __init__(self, sizes=(32, 48, 96, 160), size=224):
            super().__init__()
            self.stem = nn.Sequential(*conv(1, sizes[0], 5, stride=2, padding=2), nn.ReLU(True))
            self.a, self.b, self.c = (Block(p, q) for p, q in zip(sizes, sizes[1:]))
            self.flat = nn.Sequential(*conv(sizes[3], size, (6, 3), padding=(0, 1)), nn.ReLU(True))
            self.along = nn.ModuleList([Along(size, reach) for reach in (1, 2, 1)])
            self.letters = nn.Conv2d(size, 25, 1)

        def forward(self, x):
            x = f.max_pool2d(self.a(self.stem((x[:, None] * 2 - .5).contiguous(memory_format=torch.channels_last))), 2)
            x = self.flat(self.c(f.max_pool2d(self.b(x), (2, 1))))
            for part in self.along:
                x = part(x)
            return self.letters(x)[:, :, 0].transpose(1, 2)

    return Net()


def train(name, steps, banks, start=None, rate=2e-3, batch=64, seed=0):
    """Learns from the lines of `banks`, ["drawn:.4", "real:.6"]: names and shares.  Saves every 250 steps and carries on from there."""
    import torch
    from torch.nn import functional as f
    path = FOLDER / f"{name}.pt"
    torch.manual_seed(seed)
    cv2.setNumThreads(1)
    sources = []
    for bank in banks:
        bank, _, share = bank.partition(":")
        sources.append((bank, float(share or 1), np.load(FOLDER / f"{bank}.npy", mmap_mode="r"), json.loads((FOLDER / f"{bank}.json").read_text())))
    share = np.array([s[1] for s in sources]) / sum(s[1] for s in sources)
    net, mean, done = network().to(memory_format=torch.channels_last), network(), 0
    if start:
        net.load_state_dict(torch.load(FOLDER / f"{start}.pt", weights_only=True)["mean"])
    mean.load_state_dict(net.state_dict())
    learn = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=.02)
    if path.exists():
        saved = torch.load(path, weights_only=True)
        net.load_state_dict(saved["net"]), mean.load_state_dict(saved["mean"]), learn.load_state_dict(saved["learn"])
        done = saved["done"]
    code, ready, noise = {c: k + 1 for k, c in enumerate(LETTERS)}, queue.Queue(3), Noise(seed)

    def serve():
        rng = np.random.default_rng([seed, done])
        while True:
            lines_, texts = np.empty((batch, ROWS, COLUMNS), np.float32), []
            for k in range(batch):
                bank, _, inks, words = sources[rng.choice(len(sources), p=share)]
                j = int(rng.integers(len(inks)))
                ink = move(np.asarray(inks[j]), rng)
                lines_[k] = (wear if bank.startswith("drawn") else soften)(ink, rng, noise)
                texts.append(torch.tensor([code[c] for c in words[j]]))
            ready.put((torch.from_numpy(lines_), texts))

    threading.Thread(target=serve, daemon=True).start()
    losses, clock = [], time.time()
    for step in range(done + 1, steps + 1):
        for group in learn.param_groups:
            group["lr"] = rate * min(1, step / 200) * .5 * (1 + math.cos(math.pi * step / steps)) + 1e-6
        x, texts = ready.get()
        net.train()
        with torch.autocast("cpu", torch.bfloat16):
            y = net(x)
        y = y.float().log_softmax(2).transpose(0, 1)
        loss = f.ctc_loss(y, torch.cat(texts), torch.full((batch,), len(y)), torch.tensor([len(t) for t in texts]), zero_infinity=True)
        learn.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
        learn.step()
        losses.append(float(loss.detach()))
        keep = min(.998, (step + 1) / (step + 10))
        with torch.no_grad():
            for old, new in zip(mean.parameters(), net.parameters()):
                old.lerp_(new, 1 - keep)
            for old, new in zip(mean.buffers(), net.buffers()):
                old.copy_(new)
        if step % 100 == 0:
            print(f"step {step}  loss {np.mean(losses[-100:]):.3f}  {time.time() - clock:.0f} s", flush=True)
        if step % 250 == 0 or step == steps:
            torch.save(dict(net=net.state_dict(), mean=mean.state_dict(), learn=learn.state_dict(), done=step), path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)


def export(name, output, books=None):
    """The trained reader as `windvote.letters` wants it: batch norms folded into the convolutions, half precision, and the
    table of Greek, which the reader itself never sees (from `books`, a folder of Greek texts, or as it was in `output`)."""
    import torch
    net = network()
    net.load_state_dict(torch.load(FOLDER / f"{name}.pt", weights_only=True)["mean"])
    net.eval()
    out = {}

    def put(key, conv, norm=None):
        weight, bias = conv.weight.detach(), torch.zeros(conv.weight.shape[0]) if conv.bias is None else conv.bias.detach()
        if norm is not None:
            scale = norm.weight.detach() / (norm.running_var + norm.eps).sqrt()
            weight, bias = weight * scale[:, None, None, None], norm.bias.detach() - norm.running_mean * scale
        out[key + ".weight"], out[key + ".bias"] = weight.numpy().astype(np.float16), bias.numpy().astype(np.float16)

    put("stem", net.stem[0], net.stem[1])
    for key in "abc":
        block = getattr(net, key)
        put(key + ".1", block.main[0], block.main[1])
        put(key + ".2", block.main[3], block.main[4])
        put(key + ".side", block.side)
    put("flat", net.flat[0], net.flat[1])
    for k, part in enumerate(net.along):
        put(f"along{k}.1", part.main[0], part.main[1])
        put(f"along{k}.2", part.main[4], part.main[5])
    put("letters", net.letters)
    if books:
        out["_follow"], out["_often"] = greek(books)
    else:
        with np.load(output) as old:
            out["_follow"], out["_often"] = old["_follow"], old["_often"]
    np.savez_compressed(output, _late=np.float32(0), **out)
    np.savez_compressed(output, _late=np.float32(late(letters.Reader(output))), **out)


def greek(books):
    """P(letter | the two before it) and P(letter) in a folder of TEI texts of Greek authors, as capitals without spaces."""
    import re
    import unicodedata
    text = ""
    for book in sorted(Path(books).glob("*.xml")):
        words = book.read_text(encoding="utf8")
        words = re.sub(r"<(note|bibl|head)[^>]*>.*?</\1>", " ", words[words.find("<body"):], flags=re.S)
        words = unicodedata.normalize("NFD", re.sub(r"<[^>]+>", " ", words)).replace("\u0345", "ι").upper().replace("Σ", "Ϲ")
        text += "".join(c for c in words if c in LETTERS)
    x = np.array([LETTERS.index(c) for c in text])
    one = np.bincount(x, minlength=24) + 1.
    one /= one.sum()
    two = np.zeros((24, 24))
    np.add.at(two, (x[:-1], x[1:]), 1)
    two = (two + 5 * one) / (two.sum(1, keepdims=True) + 5)
    three = np.zeros((24, 24, 24))
    np.add.at(three, (x[:-2], x[1:-1], x[2:]), 1)
    three = (three + 8 * two) / (three.sum(2, keepdims=True) + 8)
    return (.9 * three + .08 * two + .02 * one).astype(np.float32), one.astype(np.float32)


# --- real letters --------------------------------------------------------------------------------
def late(reader, count=150, seed=7):
    """Columns from the middle of a letter to where the reader signals it, measured on clean drawn lines it reads without a fault."""
    rng, off = np.random.default_rng(seed), []
    for _ in range(count):
        own = hand(rng) | dict(drops=0., feet=0.)
        own["thick"] = min(own["thick"], 5.)
        canvas, x, text, middle = np.zeros((ROWS * 3, COLUMNS * 3), np.uint8), 20., "", []
        while x < 455:
            c = LETTERS[rng.integers(24)]
            wide = letter(canvas, c, x, (ROWS - own["tall"]) / 2, own, rng)
            text, x = text + c, x + wide + 8
            middle.append(x - 8 - wide / 2)
        ink = cv2.resize(canvas, (COLUMNS, ROWS), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        seen = spell(reader(Strip(ink, np.ones(COLUMNS, bool), 0, None, None)))
        if "".join(LETTERS[c] for c, _, _ in seen) == text:
            off += [first * letters.STEP - m for (_, first, _), m in zip(seen, middle)]
    return float(np.median(off)) if off else 0.


def cut(strip, chances, shift, sure, table=None, reach=23):
    """The letters of a strip that the reader is `sure` of, cut out where there is least ink between them: [(letter, picture)].

    With a `table` of Greek they are called what their neighbours make of them: right more often, but whoever learns from them has
    been told a little Greek and is no witness any more.
    """
    size, plain = strip.ink.shape[1], spell(chances)
    if table is None:
        seen = [(c, first, float(np.exp(chances[first:last + 1, c + 1].max()))) for c, first, last in plain]
    else:
        begin = {(first + last) / 2: first for _, first, last in plain}
        seen = [(c, begin[place], how) for c, place, how in letters.guess(chances, table)]
    ink = cv2.GaussianBlur((strip.ink[7:46] * strip.there).sum(0)[None].astype(np.float32), (0, 0), 1.3)[0]
    middle = [int(round(np.clip(first * letters.STEP - shift, 0, size - 1))) for _, first, _ in seen]

    def edge(a, b, near):
        a, b = max(a, 0), min(b, size - 1)
        where = np.arange(a, b + 1)
        return int(where[np.argmin(ink[a:b + 1] + .012 * (where - near) ** 2)]) if b > a else a

    out = []
    for k, (c, _, how) in enumerate(seen):
        if how < sure:
            continue
        x = middle[k]
        before = middle[k - 1] if k and x - middle[k - 1] <= 2 * reach else None
        after = middle[k + 1] if k + 1 < len(seen) and middle[k + 1] - x <= 2 * reach else None
        left = edge(x - reach, x - 4, x - 14) if before is None else edge(before + 3, x - 3, (before + x) / 2)
        right = edge(x + 4, x + reach, x + 14) if after is None else edge(x + 3, after - 3, (x + after) / 2)
        if 5 <= right - left <= 48 and strip.there[left:right].all():
            out.append((c, (strip.ink[:, left:right] * 255).astype(np.uint8)))
    return out


def sort_out(found, share=.75, least=4, margin=.05):
    """Keeps the pictures that look like the average of their letter, and not more like another: {letter: [pictures]}, averages."""
    norm = lambda q: (q - q.mean(-1, keepdims=True)) / (np.linalg.norm(q - q.mean(-1, keepdims=True), axis=-1, keepdims=True) + 1e-6)
    kinds = {}
    for c in range(24):
        pictures = [p for k, p in found if k == c]
        if len(pictures) < least:
            continue
        flat = norm(np.stack([cv2.resize(p, (30, ROWS), interpolation=cv2.INTER_AREA).astype(np.float32)[6:47].ravel() for p in pictures]))
        mean = flat.mean(0)
        for _ in range(4):
            best = np.argsort(-flat @ norm(mean))[:max(int(len(pictures) * share), least)]
            mean = flat[best].mean(0)
        kinds[c] = pictures, flat, best, norm(mean), np.median([np.log(pictures[k].shape[1]) for k in best])
    kept, averages, names = {}, {}, list(kinds)
    for c, (pictures, flat, best, mean, _) in kinds.items():
        width = np.log([p.shape[1] for p in pictures])
        like = flat @ np.stack([kinds[k][3] for k in names]).T - .25 * np.abs(width[:, None] - np.array([kinds[k][4] for k in names]))
        good = [k for k in best if like[k, names.index(c)] >= like[k].max() - margin and flat[k] @ mean > .3]
        if len(good) >= max(least, .25 * len(pictures)):
            kept[c] = [pictures[k] for k in good]
            wide = int(np.median([p.shape[1] for p in kept[c]]))
            averages[c] = np.mean([cv2.resize(p, (wide, ROWS), interpolation=cv2.INTER_AREA).astype(np.float32) for p in kept[c]], 0)
    return kept, averages


def paste(scrolls, count, seed=0):
    """Lines of real letters in random order, each line from one scroll: (uint8 [count, ROWS, COLUMNS], texts)."""
    rng, names = np.random.default_rng(seed), list(scrolls)
    share = np.array([sum(map(len, scrolls[n].values())) for n in names], float) ** .5
    out, texts = np.zeros((count, ROWS, COLUMNS), np.uint8), []
    for k in range(count):
        own = scrolls[names[rng.choice(len(names), p=share / share.sum())]]
        kinds = list(own)
        often = np.array([.6 * OFTEN[c] + .4 / 24 for c in kinds])
        x, end, text = int(rng.uniform(0, 40)), COLUMNS - int(rng.uniform(0, 20)), ""
        while True:
            c = kinds[rng.choice(len(kinds), p=often / often.sum())]
            picture = own[c][rng.integers(len(own[c]))].copy()
            if rng.random() < .3:
                picture = cv2.resize(picture, (max(int(picture.shape[1] * rng.uniform(.88, 1.14)), 4), ROWS), interpolation=cv2.INTER_LINEAR)
            wide = picture.shape[1]
            if x + wide > end:
                break
            picture[:, 0] //= 2
            picture[:, -1] //= 2
            out[k, :, x:x + wide] = np.maximum(out[k, :, x:x + wide], picture)
            x, text = max(x + wide + int(rng.integers(-2, 3)), 0), text + LETTERS[c]
            if rng.random() < .05:
                x += int(rng.uniform(6, 40))
        texts.append(text)
    return out, texts


def harvest(name, output, count, maps, pixel, sure=.6, proven=4., table=None):
    """Lines of real letters from ink maps named SCROLL__anything: only maps on which the test finds Greek, z above `proven`
    as they lie and at least 2 above every other way to hold them."""
    weights = FOLDER / f"{name}.npz"
    if not weights.exists():
        weights.write_bytes(letters.WEIGHTS.read_bytes())         # for its table of Greek, which the test needs
        export(name, weights)
    reader, found = letters.Reader(weights), {}
    for path in maps:
        sheet = letters.strips(lines.load(path), pixel)
        test = {how: q["z"] for how, q in letters.test(sheet, reader).items()} if sheet else {}
        own = test.pop("as it lies", np.nan)
        good = own > max([proven] + [z + 2 for z in test.values() if np.isfinite(z)])
        print(f"{Path(path).name}  z {own:.1f}  {'taken' if good else 'left out'}", flush=True)
        if good:
            found.setdefault(Path(path).name.split("__")[0], []).extend(c for strip in sheet for c in cut(strip, reader(strip), reader.late, sure, table))
    scrolls = {scroll: sort_out(cuts)[0] for scroll, cuts in found.items() if len(cuts) >= 60}
    print({scroll: sum(map(len, kinds.values())) for scroll, kinds in scrolls.items()}, "letters kept")
    ink, texts = paste(scrolls, count)
    np.save(FOLDER / f"{output}.npy", ink)
    (FOLDER / f"{output}.json").write_text(json.dumps(texts))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("draw")
    one.add_argument("name"), one.add_argument("count", type=int), one.add_argument("--seed", type=int, default=0)
    one = commands.add_parser("train")
    one.add_argument("name"), one.add_argument("steps", type=int), one.add_argument("banks", nargs="+")
    one.add_argument("--start"), one.add_argument("--rate", type=float, default=2e-3), one.add_argument("--seed", type=int, default=0)
    one = commands.add_parser("harvest")
    one.add_argument("name"), one.add_argument("output"), one.add_argument("count", type=int), one.add_argument("maps", nargs="+")
    one.add_argument("--um", type=float, required=True), one.add_argument("--sure", type=float, default=.6)
    one.add_argument("--greek", action="store_true", help="call the letters what the context makes of them; use with --sure .85")
    one = commands.add_parser("export")
    one.add_argument("name"), one.add_argument("output"), one.add_argument("--books")
    args = parser.parse_args()
    if args.command == "draw":
        draw(args.name, args.count, args.seed)
    elif args.command == "train":
        train(args.name, args.steps, args.banks, args.start, args.rate, seed=args.seed)
    elif args.command == "harvest":
        harvest(args.name, args.output, args.count, args.maps, args.um / 1000, args.sure, table=letters.greek() if args.greek else None)
    else:
        export(args.name, args.output, args.books)


if __name__ == "__main__":
    main()
