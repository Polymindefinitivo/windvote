"""Is it Greek?  A reader of letters that was never shown a word of Greek, and a test that needs no labels.

A model trained on transcriptions can write down what it expects.  This one cannot.  It learned its letters from lines that
a computer drew: the 24 capitals in many invented hands, one after the other AT RANDOM, worn and blurred the way ink maps are.
It knows how letters look and has no idea which one follows which.  So if what it reads on a map turns out to be Greek, the
Greek was on the papyrus.

`strips` lays every line of writing straight, the letters all at one height.  `Reader` says for each place along a line how
likely each letter is.  `evidence` then asks how much better those chances fit Greek, where some letters like to follow others,
than letters drawn one by one with the same frequencies.  It adds up every possible reading, not only the likeliest one: a
reader that errs in every second letter still tells a lot when there are a few hundred of them.  How sure that is comes
from the same pieces of papyrus in shuffled order, which have the same letters, the same ink and the same mistakes, and no
Greek.  Looked at in a mirror or upside down the same map must fail, and that is a test of the test.
"""
import unicodedata
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

from . import lines

LETTERS = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϹΤΥΦΧΨΩ"
LATIN = "ABGDEZHQIKLMNXOPRCTUFJYW"          # where a picture has no Greek font
ROWS, CORE = 53, 32                 # a strip: its rows, and how many of them a letter such as Η fills
STEP = 4                            # columns of a strip per reading
INK = .08, .9                       # between bare papyrus and the darkest ink of a map: where ink begins, and where it is full
SURE, COVERED = .35, .8             # a line is followed where `lines.field` is this sure of it and papyrus is there
TRUST = .5                          # the reader is taken at half its word: it has never seen papyrus
NOTHING = .1                        # chance beforehand that a piece cut from a line holds no letter, against one
WEIGHTS = Path(__file__).with_name("letters.npz")
PUPIL = Path(__file__).with_name("letters_pupil.npz")          # a second reader, taught with the help of Greek: it errs less, and is no witness
BOOKS, RUN = Path(__file__).with_name("greek.npz"), 5         # how often every run of so many letters occurs in Greek prose
TURNS = {"as it lies": (1, 1), "mirrored": (1, -1), "upside down": (-1, -1), "flipped": (-1, 1)}      # rows, columns


class Strip(NamedTuple):
    ink: np.ndarray                 # [ROWS, columns], 0..1
    there: np.ndarray               # [columns]: is there a line, on papyrus?
    line: int                       # lines of a sheet are numbered from the top
    y: np.ndarray                   # where the middle of the line lies on the map, for each column, in mm
    x: np.ndarray

    def turned(self, how):
        """The same strip as it would be cut from the map held another way: one of TURNS."""
        rows, columns = TURNS[how]
        return Strip(self.ink[::rows, ::columns], self.there[::columns], self.line, self.y[::columns], self.x[::columns])


# --- from a map to strips ------------------------------------------------------------------------
def _map(ink, pixel, wave=None):
    """The map at about 0.1 mm, NaN where there is no papyrus; with the lines (`wave`) also from 0, bare, to 1, full ink:
    every ink model has its own grey for both."""
    coarse, pixel = lines._coarse(ink, pixel)
    coarse /= 255 if np.asarray(ink[:1]).dtype == np.uint8 else 1
    if wave is not None:
        near = coarse[(wave.real > .3) & np.isfinite(coarse)]
        bare, full = np.percentile(near, (20, 99.5)) if len(near) else (0., 1.)
        full = max(full, bare + .4)                                     # a map that sees no ink at all is not made to show some
        low, high = (bare + share * (full - bare) for share in INK)
        coarse = (coarse - low) / (high - low)
    return coarse, pixel


def height(ink, pixel, found=None):
    """How tall the letters are, in mm: the width at half height of the ink across a line, taken over all lines."""
    wave, step, pitch = found or lines.field(ink, pixel)
    ink, _ = _map(ink, pixel)
    good = np.isfinite(ink) & (np.abs(wave) > SURE)
    if not np.isfinite(pitch) or good.sum() < 1000:
        return np.nan
    away = np.angle(wave[good]) / (2 * np.pi) * pitch                  # mm from the middle of the line
    count, edges = np.histogram(away, int(pitch / step), (-pitch / 2, pitch / 2))
    ink = np.histogram(away, edges, weights=ink[good])[0] / np.maximum(count, 1)
    middle = (edges[1:] + edges[:-1]) / 2
    ink = gaussian_filter1d(ink, 1.5, mode="wrap")
    level = (np.percentile(ink, 90) + np.percentile(ink, 10)) / 2
    top, bottom = middle[ink > level].min(), middle[ink > level].max()
    return float(bottom - top + step)


def strips(ink, pixel, tall=None, found=None, least=12.):
    """The lines of writing on an ink map, each laid straight: a list of `Strip`.

    `pixel` is the size of a pixel in mm, `tall` the height of the letters (default: `height`), `least` the shortest line
    that counts, both in mm as the letters would be if 3.2 mm tall.  Lines are followed through `lines.field`, so they may
    lean and bend, and are cut out square to their own direction.
    """
    wave, step, pitch = found = found or lines.field(ink, pixel)
    if not np.isfinite(pitch):
        return []
    tall = tall or height(ink, pixel, found)
    if not np.isfinite(tall):
        return []
    zoom = float(np.clip(CORE * step / tall, .8, 2.))                  # strip pixels per map pixel
    ink, _ = _map(ink, pixel, wave)
    rows, columns = wave.shape
    y = np.arange(rows) * step
    turn = np.exp(-2j * np.pi * y / pitch)[:, None]                    # what is left turns slowly, and can be smoothed
    slow = wave * turn
    slow = np.angle(gaussian_filter(slow.real, 1.5 / step) + 1j * gaussian_filter(slow.imag, 1.5 / step))
    half = rows // 2                                                    # unwrapped from the middle row, up and down
    upper, lower = np.unwrap(slow[:half + 1][::-1], axis=0)[::-1], np.unwrap(slow[half:], axis=0)
    slow = np.concatenate([upper[:-1], lower]) + np.unwrap(slow[half]) - slow[half]
    phase = y[:, None] / pitch + slow / (2 * np.pi)                    # whole in the middle of each line
    there = np.isfinite(ink)
    ink, there, sure = np.where(there, ink, 0), there.astype(np.float32), np.abs(wave)
    off = (np.arange(ROWS) - ROWS // 2)[:, None] / zoom
    out = []
    for line in range(int(np.floor(phase.min())), int(np.ceil(phase.max())) + 1):
        seen = np.arange(0, columns, 4)
        seen = seen[(phase[0, seen] < line) & (line < phase[-1, seen])]
        if len(seen) < 10:
            continue
        where = np.array([np.interp(line, phase[:, x], np.arange(rows)) for x in seen])
        x = np.arange(seen[0], seen[-1] + .01, 1 / zoom)
        middle = np.interp(x, seen, where)
        lean = np.gradient(gaussian_filter1d(middle, 25 * zoom), x)
        along, down = lean / np.hypot(1, lean), 1 / np.hypot(1, lean)
        place = [middle + off * down, x - off * along]
        cover = map_coordinates(there, place, order=1)
        strip = np.where(cover > .5, map_coordinates(ink, place, order=1) / np.maximum(cover, .5), 0)
        good = (cover.mean(0) > COVERED) & (map_coordinates(sure, [middle, x], order=1) > SURE)
        good &= np.interp(x, seen, np.r_[np.diff(seen), 4]) < 5          # not across a stretch where the line is lost
        if good.sum() * .1 < least:
            continue
        cut = slice(np.flatnonzero(good)[0], np.flatnonzero(good)[-1] + 1)
        out.append(Strip(strip[:, cut].clip(0, 1).astype(np.float32), good[cut], line, middle[cut] * step, x[cut] * step))
    return out


# --- from strips to letters ----------------------------------------------------------------------
class Reader:
    """`reader(strip)` gives the log chances [places, 25]: first of no letter, then of each of LETTERS.  Needs PyTorch."""

    def __init__(self, path=WEIGHTS):
        import torch
        self.torch = torch
        with np.load(path) as saved:
            self.weight = {k: torch.from_numpy(v.astype(np.float32)) for k, v in saved.items() if k[0] not in "_"}
            self.follow = saved["_follow"].astype(np.float64)            # P(letter | the two before it) in Greek books
            self.often = saved["_often"].astype(np.float64)              # P(letter)
            self.late = float(saved["_late"])                           # columns from the middle of a letter to its sign

    def _network(self, x):
        """Plain convolutions, 6 mm wide in all: they see a letter and its neighbours, not a word."""
        f, w = self.torch.nn.functional, self.weight

        def conv(x, name, **how):
            return f.conv2d(x, w[name + ".weight"], w[name + ".bias"], **how)

        def block(x, name):
            return f.relu(conv(f.relu(conv(x, name + ".1", padding=1)), name + ".2", padding=1) + conv(x, name + ".side"))

        x = f.relu(conv(x * 2 - .5, "stem", stride=2, padding=2))
        x = f.max_pool2d(block(x, "a"), 2)
        x = f.max_pool2d(block(x, "b"), (2, 1))
        x = f.relu(conv(block(x, "c"), "flat", padding=(0, 1)))
        for k, reach in enumerate((1, 2, 1)):
            x = f.relu(x + conv(f.relu(conv(x, f"along{k}.1", padding=(0, reach), dilation=(1, reach))), f"along{k}.2"))
        return conv(x, "letters")[:, :, 0]

    def __call__(self, strip):
        torch, size = self.torch, strip.ink.shape[1]
        x = np.zeros((1, 1, ROWS, -(-(size + 32) // 16) * 16), np.float32)
        x[0, 0, :, 16:16 + size] = strip.ink * strip.there
        with torch.inference_mode():
            x = self._network(torch.from_numpy(x)).log_softmax(1)[0, :, 16 // STEP:16 // STEP + -(-size // STEP)]
        return x.T.numpy()


def spell(chances):
    """The likeliest letter at every place, read off without any Greek: a list of (letter number, first place, last place)."""
    best, out = chances.argmax(1), []
    for place, k in enumerate(best):
        if k and place and k == best[place - 1]:
            out[-1][2] = place
        elif k:
            out.append([int(k) - 1, place, place])
    return out


# --- from letters to Greek -----------------------------------------------------------------------
def pieces(chances, gap=14):
    """A line cut between its letters, where it is surest that there is none, so that every piece holds about one letter.

    A list of stretches of at least three letters without a wide gap, each a list of (first place, end, middle of the letter).
    """
    stretches = []
    for _, first, last in spell(chances):
        if not stretches or first - stretches[-1][-1][1] > gap:
            stretches.append([])
        stretches[-1].append((first, last))
    out = []
    for run in stretches:
        if len(run) > 2:
            edge = [max(run[0][0] - 3, 0)]
            for (_, last), (first, _) in zip(run, run[1:]):
                edge.append(last + 1 + int(chances[last + 1:first, 0].argmax()) if first > last + 1 else first)
            edge.append(min(run[-1][1] + 4, len(chances)))
            out.append([(a, b, (first + last) / 2) for a, b, (first, last) in zip(edge, edge[1:], run)])
    return out


def _hold(piece, trust=TRUST):
    """The chance [25] that a piece holds nothing, or exactly one letter: which, summed over where it begins and ends."""
    p = np.exp(piece * trust)
    before, inside, after = 1., np.zeros(24), np.zeros(24)
    for none, letter in zip(p[:, 0], p[:, 1:]):
        inside, after, before = (inside + before) * letter, (after + inside) * none, before * none
    out = np.r_[before * NOTHING, inside + after]
    return out / out.sum()


def _fit(chance, follow, together=1500):
    """log of the chance of whole runs under a table P(letter | two before), over all readings.  chance: [runs, letters, 25]."""
    if len(chance) > together:
        return np.concatenate([_fit(chance[k:k + together], follow) for k in range(0, len(chance), together)])
    often = follow.mean((0, 1))
    often = often / often.sum()
    state = np.broadcast_to(np.outer(often, often)[:, None].astype(np.float32), (24, len(chance), 24))   # [last, run, before it]
    table = np.ascontiguousarray(follow.transpose(1, 0, 2), np.float32)                                   # [last, before it, new]
    total = np.zeros(len(chance))
    for piece in chance.transpose(1, 0, 2).astype(np.float32):
        new = np.matmul(state, table) * piece[:, 1:]                    # [last, run, new]
        state = new.transpose(2, 1, 0) + state * piece[:, :1]
        size = state.sum((0, 2))
        state = np.ascontiguousarray(state / size[:, None])
        total += np.log(size)
    return total


def evidence(chances, reader, shuffles=100, seed=0):
    """Is it Greek?  `chances` are the readings of all lines of a sheet: dict(letters, gain, z).

    gain: how much better each letter fits Greek than letters drawn with the same frequencies, in nats, beyond what the same
    pieces give in shuffled order.  z: that, in units of the spread of the shuffled ones.
    """
    runs = [[_hold(line[a:b]) for a, b, _ in run] for line in chances for run in pieces(line)]
    size = [len(run) for run in runs]
    if sum(size) < 20:
        return dict(letters=sum(size), gain=np.nan, z=np.nan)
    single = np.array([piece for run in runs for piece in run])
    chance = np.random.default_rng(seed)
    order = np.array([np.arange(len(single))] + [chance.permutation(len(single)) for _ in range(shuffles)])
    plain = np.broadcast_to(reader.often, (24, 24, 24))
    starts, gain = np.cumsum([0] + size[:-1]), np.zeros(shuffles + 1)
    for long in sorted(set(size)):                                     # runs of one length together
        which = order[:, starts[np.array(size) == long][:, None] + np.arange(long)].reshape(-1, long)
        gain += (_fit(single[which], reader.follow) - _fit(single[which], plain)).reshape(shuffles + 1, -1).sum(1)
    real, other = gain[0], gain[1:]
    return dict(letters=len(single), gain=float((real - other.mean()) / len(single)), z=float((real - other.mean()) / other.std()))


def test(sheet, reader, shuffles=100, turns=TURNS):
    """`evidence` for a sheet, a list of strips, held each way round: {how: dict(letters, gain, z)}.  Greek shows one way only."""
    return {how: evidence([reader(strip.turned(how)) for strip in sheet], reader, shuffles) for how in turns}


def greek(path=BOOKS):
    """P(letter | the four before it) in Greek prose, an array [24] * RUN.

    Where four letters were seldom met together the last three have a say, then two, then one (Witten and Bell, 1991).
    """
    with np.load(path) as saved:
        run, times = np.cumsum(saved["step"].astype(np.int64)), saved["times"]
    table = np.full((1, 24), 1 / 24)
    for size in range(1, RUN + 1):
        count = np.bincount(run % 24 ** size, times, 24 ** size).reshape(-1, 24)
        kinds = (count > 0).sum(1, keepdims=True)
        shorter = np.tile(table, (24, 1)) if size > 1 else table
        table = np.where(kinds > 0, (count + kinds * shorter) / np.maximum(count.sum(1, keepdims=True) + kinds, 1), shorter)
    return table.reshape((24,) * RUN).astype(np.float32)


def guess(chances, table):
    """The letters of a line once told which like to follow which: [(letter number, place, how sure 0..1)].

    `table` is P(letter | those before it), of any length: that of `greek`, or `Reader.follow`.  For every piece of the line
    the likeliest letter, all readings of the rest weighed together.  Where it differs from `spell` it is a guess, and
    Greek-looking by construction: no proof of anything.
    """
    table = np.asarray(table, np.float32)
    back, often = table.ndim - 1, table.reshape(-1, 24).mean(0)
    begin = np.ones((1,) * back, np.float32)
    for k in range(back):                                                # before the first letter: any others, as often as they are
        begin = begin * often.reshape([24 if k == axis else 1 for axis in range(back)])
    out = []
    for run in pieces(chances):
        hold = [_hold(chances[a:b]).astype(np.float32) for a, b, _ in run]
        ahead = [begin]                                                  # chance of the last letters, given the pieces so far
        for piece in hold[:-1]:
            state = (ahead[-1][..., None] * table).sum(0) * piece[1:] + ahead[-1] * piece[0]
            ahead.append(state / state.sum())
        behind = np.ones((24,) * back, np.float32)                       # chance of the pieces still to come, given the last letters
        read = []
        for piece, state, (_, _, place) in zip(hold[::-1], ahead[::-1], run[::-1]):
            on = table * (behind[None] * piece[1:])                      # [letters before, new letter]
            letter = (state[..., None] * on).reshape(-1, 24).sum(0)
            nothing = float((state * behind).sum() * piece[0])
            if letter.max() > nothing:
                read.append((int(letter.argmax()), place, float(letter.max() / (letter.sum() + nothing))))
            behind = on.sum(-1) + behind * piece[0]
            behind /= behind.max()
        out += read[::-1]
    return out


def capitals(text):
    """Greek as the scribes wrote it: capitals, round sigma, no accents, no spaces, iota beside its vowel."""
    text = unicodedata.normalize("NFD", text).replace("\u0345", "ι").upper().replace("Σ", "Ϲ").replace("C", "Ϲ")
    return "".join(c for c in text if c in LETTERS)


def search(chances, word, reader, lost=.03, best=5):
    """Where may a line say `word`?  [(score, first place, last place)], the best first, none of them overlapping.

    The score is the log of how much better the ink there fits the word than it fits letters drawn one by one; a place may
    hold nothing, and a letter of the word may be `lost`, at a price.  What a score is worth, `worth` tells.
    """
    want, out = [LETTERS.index(c) for c in capitals(word)], []
    for run in pieces(chances):
        hold = np.array([_hold(chances[a:b]) for a, b, _ in run])
        plain = np.log(hold[:, 0] + hold[:, 1:] @ reader.often)
        letter, nothing = np.log(hold[:, 1:][:, want] + 1e-9) - plain[:, None], np.log(hold[:, 0] + 1e-9) - plain
        size, price = len(want), np.log(lost)
        score = np.full((len(run) + 1, size + 1), -np.inf)               # best score with k pieces seen and n letters of the word read
        begin = np.zeros((len(run) + 1, size + 1), int)
        for k in range(len(run) + 1):
            score[k, 0], begin[k, 0] = 0., k                            # the word may begin anywhere
            for n in range(1, size + 1):
                ways = [(score[k, n - 1] + price, begin[k, n - 1])]
                if k:
                    ways += [(score[k - 1, n - 1] + letter[k - 1, n - 1], begin[k - 1, n - 1]), (score[k - 1, n] + nothing[k - 1], begin[k - 1, n])]
                score[k, n], begin[k, n] = max(ways)
        ends = score[1:, size].copy()
        for _ in range(best):
            k = int(ends.argmax())
            if not np.isfinite(ends[k]):
                break
            first = min(int(begin[k + 1, size]), k)
            out.append((float(ends[k]), run[first][0], run[k][1]))
            ends[max(first - size, 0):k + size] = -np.inf
    return sorted(out, reverse=True)[:best]


def worth(chances, word, reader, others=60, seed=0):
    """How good must a score of `search` be?  The best scores on all these lines of other words with the same letters in
    another order: what the word would get by chance, highest first."""
    letters_, chance, found = list(capitals(word)), np.random.default_rng(seed), []
    for _ in range(others):
        other = "".join(chance.permutation(letters_))
        if other != "".join(letters_):
            found.append(max((hit[0][0] for line in chances if (hit := search(line, other, reader, best=1))), default=-np.inf))
    return np.sort(found)[::-1]


def words(read, gap=14):
    """Letters as text, with a dot for a wide gap.  `read` is what `spell` or `guess` gives."""
    out, end = "", None
    for letter, place, _ in read:
        out += (" · " if end is not None and place - end > gap else "") + LETTERS[letter]
        end = place
    return out


def picture(path, sheet, chances, late=0., font=None):
    """Writes the lines of a sheet, laid straight, one below the other, with what `spell` reads under each letter:
    black where the reader is sure, the paler the less."""
    from PIL import Image, ImageDraw, ImageFont
    names = [font] if font else ["DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf", "Arial Unicode.ttf"]
    for name in names:
        try:
            font = ImageFont.truetype(name, 19)
            break
        except OSError:
            font = None
    left = min(strip.x.min() for strip in sheet)
    zoom = max(1 / np.abs(np.median(np.diff(strip.x))) for strip in sheet)                       # strip columns per mm
    wide = int(max((strip.x.max() - left) * zoom for strip in sheet)) + 40
    page = Image.new("L", (wide, (ROWS + 28) * len(sheet) + 6), 255)
    draw = ImageDraw.Draw(page)
    for k, (strip, chance) in enumerate(zip(sheet, chances)):
        top, start = 4 + (ROWS + 28) * k, int((strip.x.min() - left) * zoom) + 20
        page.paste(Image.fromarray(np.uint8(255 - 215 * strip.ink * strip.there)), (start, top))
        for letter, first, last in spell(chance):
            sure = float(np.exp(chance[first:last + 1, letter + 1].max()))
            text = LETTERS[letter] if font else LATIN[letter]
            draw.text((start + (first + last) / 2 * STEP - late, top + ROWS + 11), text, int(170 * (1 - sure)), font, "mm")
    page.save(path)
