"""Are there lines of writing on an ink map?  How far apart are they, and how sure is that?

Ink models find strokes, and on bare papyrus they find fibres and dirt that look like strokes.  But they
look through small windows: a model whose window is narrower than the gap between two lines knows nothing
about lines.  So lines that keep the same distance, and that go on from strip to strip across the sheet,
come from the papyrus and not from the model.  This file measures that, without looking at any letter.

The map is cut into upright strips.  In each, the ink is summed along the rows.  Where there is writing the
strips agree, and what they agree on repeats at a fixed distance.  The strength of a pitch is how much the sum of
all strips has in common with itself, moved by that pitch, against what strips that do not agree would give:
0 on a sheet without lines, and up to the number of strips.  How sure it is comes from sliding every strip
up or down at random, which leaves the strokes of each as they are and takes only the lines away.

`field` then tells where every place lies between two lines, from the ink of its own line further away, and
`refine` tells the model so: ink in the gaps becomes less likely, ink in the lines more.
"""
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates, uniform_filter

PITCH = 3.5, 9.                     # mm between two lines: what Herculaneum scrolls have, with room to spare
STRIP = 3.                          # mm: wide enough for a letter
SLOPES = np.arange(-15, 16) / 50     # how much a line may fall to the right, mm per mm: some sheets lie askew
PIXEL = .1                          # mm: finer maps are brought to this size
APART = 3.                          # mm: what the models see to either side of a place; ink further away is news
WEIGHT = .5                         # how much `refine` lets the lines count, chosen on development segments only


def _coarse(ink, pixel):
    """The map at about PIXEL mm, NaN where there is no papyrus; (map, its pixel in mm).

    `ink` may also be a list of maps of the same size: then the mean of those that have papyrus at each place, every map
    taken as 0..1 (uint8 maps are divided by 255).  Maps of any size are read a few rows at a time.
    """
    if isinstance(ink, (list, tuple)):
        parts = [_coarse(q, pixel) for q in ink]
        scale = [1 / 255 if np.asarray(q[:1]).dtype == np.uint8 else 1. for q in ink]
        stack = np.stack([part * k for (part, _), k in zip(parts, scale)])
        with warnings.catch_warnings():                              # places with no papyrus in any map stay NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(stack, 0).astype(np.float32), parts[0][1]
    n = max(int(PIXEL / pixel + .5), 1)
    rows, cols = (size // n * n for size in np.shape(ink))
    out = np.full((rows // n, cols // n), np.nan, np.float32)
    block = max(1, (1 << 22) // max(cols * n, 1)) * n                # rows read at once: a few million pixels
    for top in range(0, rows, block):
        part = np.asarray(ink[top:min(top + block, rows), :cols], np.float32)
        there = np.isfinite(part) & (part > 0)
        cells = lambda x: x.reshape(part.shape[0] // n, n, cols // n, n).sum((1, 3), dtype=np.float32)
        count = cells(there)
        out[top // n:(top + part.shape[0]) // n] = np.where(count > n * n / 2, cells(np.where(there, part, 0)) / np.maximum(count, 1), np.nan)
    return out, pixel * n


def _even(ink, pixel, reach=15.):
    """Takes away what changes slowly, and gives every place the same contrast; 0 where there is no papyrus."""
    blur = lambda x: uniform_filter(uniform_filter(x, int(reach / pixel), mode="constant"), int(reach / pixel), mode="constant")
    there = np.isfinite(ink)
    ink, weight = np.where(there, ink, 0).astype(np.float32), blur(there.astype(np.float32)) + 1e-3
    ink = np.where(there, ink - blur(ink) / weight, 0)
    return ink / (np.sqrt(blur(ink * ink).clip(0) / weight) + 1e-6), there


def _strips(even, there, pixel):
    width = max(int(STRIP / pixel), 1)
    starts = range(0, max(even.shape[1] - width, 0) + 1, width)
    out = np.array([even[:, i:i + width].sum(1) / width for i in starts], np.float32)
    out = gaussian_filter1d(out, .3 / pixel, axis=1) - gaussian_filter1d(out, 9. / pixel, axis=1)
    kept = np.array([there[:, i:i + width].mean() for i in starts]) > .3
    return out[kept], np.array(list(starts))[kept]


def _repeat(profiles, first, last):
    """For each profile the best agreement with itself when moved by first..last rows, and that move."""
    size = profiles.shape[-1]
    spectrum = np.fft.rfft(profiles, 2 * size, axis=-1)
    match = np.fft.irfft(spectrum.real ** 2 + spectrum.imag ** 2, axis=-1)[..., :last + 1]
    match = match[..., first:] / (size - np.arange(first, last + 1))
    best = match.argmax(-1)
    return np.take_along_axis(match, best[..., None], -1)[..., 0], best + first


def find(ink, pixel, pitch=PITCH, slopes=SLOPES, shuffles=200, seed=0):
    """Lines on one piece of an ink map, rows along the writing: (strength, pitch in mm, slope, p).

    `ink` may hold any unit, 0 or NaN where there is no papyrus; `pixel` is its size in mm.  A piece of 4 to
    6 cm square is best: smaller ones hold too few lines, on larger ones the lines need not be straight.
    """
    ink, pixel = _coarse(ink, pixel)
    return _find(*_even(ink, pixel), pixel, pitch, slopes, shuffles, seed)


def _find(even, there, pixel, pitch=PITCH, slopes=SLOPES, shuffles=200, seed=0):
    strips, starts = _strips(even, there, pixel)
    count, size = strips.shape
    first, last = int(round(pitch[0] / pixel)), min(int(round(pitch[1] / pixel)), int(size * .6))
    if count < 4 or last <= first:
        return 0., np.nan, np.nan, 1.
    alone = (strips ** 2).mean(1).sum() + 1e-9              # what strips that do not agree add up to
    slopes = np.asarray(slopes)
    lean = np.rint(np.outer(slopes, starts - starts.mean())).astype(int)           # [slope, strip]
    rows = np.arange(size)

    def strongest(shift):                                    # shift [..., strip] -> over all slopes
        total = np.zeros((len(shift), size), np.float32)
        for k in range(count):
            total += strips[k][(rows + shift[:, k, None]) % size]
        return _repeat(total, first, last)

    value, move = strongest(lean)
    best = int(value.argmax())
    chance = np.random.default_rng(seed)
    beaten = 0
    for _ in range(shuffles):
        other, _ = strongest(lean + chance.integers(0, size, count))
        beaten += other.max() >= value[best]
    return float(value[best] / alone), float(move[best] * pixel), float(slopes[best]), (1 + beaten) / (1 + shuffles)


def survey(ink, pixel, window=50., step=25., **options):
    """`find` on a whole sheet, piece by piece: rows of (top mm, left mm, strength, pitch, slope, p)."""
    ink, pixel = _coarse(ink, pixel)
    even, there = _even(ink, pixel)
    size, stride = int(window / pixel), int(step / pixel)
    out = []
    for top in range(0, max(ink.shape[0] - size // 2, 1), stride):
        for left in range(0, max(ink.shape[1] - size // 2, 1), stride):
            piece = slice(top, top + size), slice(left, left + size)
            if there[piece].sum() > .4 * size * size:
                out.append((top * pixel, left * pixel, *_find(even[piece], there[piece], pixel, **options)))
    return np.array(out).reshape(-1, 6)


def _phase(even, pixel, pitch, slope, along=12., across=14.):
    """Where every place of a piece lies between its lines: exp(i phase), 0 in the middle of a line, times how sure.

    Told only by the ink more than APART mm to the left or right, most of all by its own line and its neighbours.
    """
    y, x = (np.arange(n) * pixel for n in even.shape)
    wave = np.exp(-2j * np.pi * (y[:, None] - slope * (x - x.mean())) / pitch).astype(np.complex64)
    step = max(int(.4 / pixel), 1)                          # columns taken together
    ink = np.add.reduceat(even * wave, np.arange(0, len(x), step), axis=1)
    ink = sum(unit * gaussian_filter1d(part, across / pixel, axis=0, mode="constant") for unit, part in ((1, ink.real), (1j, ink.imag)))
    x = (np.arange(ink.shape[1]) + .5) * step * pixel
    away = np.abs(x[:, None] - x)
    weight = (np.exp(-away ** 2 / (2 * along ** 2)) * (away > APART)).astype(np.float32)
    told = ink @ weight
    chance = np.sqrt(np.abs(ink) ** 2 @ weight ** 2) + 1e-9        # what ink that keeps to no line would give
    sure = np.abs(told) / chance
    told *= (sure / 4).clip(0, 1) / np.maximum(np.abs(told), 1e-9)
    return np.conj(wave) * np.repeat(told, step, 1)[:, :even.shape[1]]


def field(ink, pixel, window=50., step=25., pitch=PITCH, slopes=SLOPES):
    """The lines of a whole sheet as one complex picture: (picture, its pixel in mm, pitch in mm).

    `ink` is a map, or a list of maps of the same sheet and size whose mean shows the lines better.

    Its angle is 0 in the middle of a line, pi in the middle of a gap; its size, 0 to 1, says how sure that is.
    All pieces of a sheet get one pitch, the one most of them agree on; the slope is every piece's own.
    """
    ink, pixel = _coarse(ink, pixel)
    even, there = _even(ink, pixel, 12.)
    size, stride = int(window / pixel), int(step / pixel)
    pieces = []
    for top in range(0, max(ink.shape[0] - size // 2, 1), stride):
        for left in range(0, max(ink.shape[1] - size // 2, 1), stride):
            piece = slice(top, min(top + size, ink.shape[0])), slice(left, min(left + size, ink.shape[1]))
            if there[piece].sum() > .15 * size * size:
                found = _find(even[piece], there[piece], pixel, pitch, slopes, 0)
                if np.isfinite(found[1]):
                    pieces.append((piece, *found[:3]))
    total, weight, common = np.zeros(ink.shape, np.complex64), np.zeros(ink.shape, np.float32), np.nan
    if pieces:
        _, strength, pitches, _ = (np.array(q) for q in zip(*((0, *p[1:]) for p in pieces)))
        grid = np.arange(pitch[0], pitch[1] + .01, .05)
        common = grid[(strength.clip(.05)[:, None] * np.exp(-((pitches[:, None] - grid) / .2) ** 2 / 2)).sum(0).argmax()]
    for piece, _, own, slope in pieces:
        if abs(own - common) > .5:
            _, own, slope, _ = _find(even[piece], there[piece], pixel, (common - .45, common + .45), slopes, 0)
        if np.isfinite(own):
            part = _phase(even[piece], pixel, own, slope)
            fade = np.outer(*(np.hanning(n + 2)[1:-1] for n in part.shape)).astype(np.float32) + 1e-3
            total[piece] += fade * part
            weight[piece] += fade
    return total / np.maximum(weight, 1e-6), pixel, float(common)


def _sample(lines, coarse, pixel, rows, columns):
    """The real part of `field`, +1 in a line and -1 in a gap, at the given rows of a map of `columns` columns."""
    where = [np.clip((q + .5) * pixel / coarse - .5, 0, m - 1) for q, m in ((rows, lines.shape[0]), (np.arange(columns), lines.shape[1]))]
    y, x = np.meshgrid(*where, indexing="ij")
    return map_coordinates(lines.real, (y, x), order=1)


def nudge(near, weight=WEIGHT):
    """What the lines add to the logit of the ink: up in a line, down in a gap, nothing where they are not known."""
    return weight * (np.log(.1 + (1 + near) / 2) - np.log(.6))


def at(ink, pixel, guide=None, **options):
    """+1 in the middle of a line, -1 in the middle of a gap, 0 where no lines were found; as big as the map."""
    lines, coarse, _ = field(ink if guide is None else guide, pixel, **options)
    return _sample(lines, coarse, pixel, np.arange(np.shape(ink)[0]), np.shape(ink)[1]).astype(np.float32)


def refine(ink, pixel, weight=WEIGHT, guide=None, **options):
    """An ink map (uint8, or 0..1) told where the lines fall.  Nothing is drawn: every pixel only gets more or less likely.

    `guide`, another map of the same sheet and size, or a list of them, may show the lines better than the map itself:
    the lines are then found on their mean.  On the public labels, the mean of all maps of a segment is the best guide.
    Maps of any size work: only a coarse copy of 0.1 mm is held whole.
    """
    ink = np.asarray(ink)
    whole = ink.dtype == np.uint8
    lines, coarse, _ = field(ink if guide is None else guide, pixel, **options)
    out = np.empty_like(ink)
    for rows in np.array_split(np.arange(ink.shape[0]), ink.shape[0] // 512 + 1):
        out[rows] = apply(ink[rows], _sample(lines, coarse, pixel, rows, ink.shape[1]), weight)
    return out


def apply(ink, near, weight=WEIGHT):
    """The map nudged by `near` (+1 in a line, -1 in a gap, as `at` gives it), in the kind of the map: what `refine` does
    once it knows where the lines are.  Places without papyrus (0) stay 0; a uint8 map stays uint8."""
    ink = np.asarray(ink)
    whole = ink.dtype == np.uint8
    chance = (ink.astype(np.float32) + .5) / 256 if whole else ink.astype(np.float32).clip(1e-6, 1 - 1e-6)
    new = 1 / (1 + np.exp(-(np.log(chance / (1 - chance)) + nudge(near, weight))))
    return np.where(ink > 0, np.rint(new * 256 - .5).clip(1, 255) if whole else new, 0).astype(ink.dtype)


def load(path):
    """An ink map from a png, tif or npy file: uint8 as it is, other kinds as 0..1."""
    path = str(path)
    if path.endswith(".npy"):
        out = np.load(path, mmap_mode="r")
    else:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as image:
            out = np.asarray(image)
    if out.ndim == 3:                                       # a picture in colour or with alpha: its first channel
        out = out[..., 0]
    if out.dtype == np.uint8:
        return out
    out = np.asarray(out, np.float32)
    top = out.max() if out.size else 1
    return out / (65535 if top > 255 else 255 if top > 1 else 1)


def save(path, ink):
    """Writes a map that `load` gave or `refine` made, in the kind of file its name says."""
    path = str(path)
    if path.endswith(".npy"):
        np.save(path, ink)
        return
    from PIL import Image
    if ink.dtype != np.uint8:
        ink = np.rint(np.clip(ink, 0, 1) * 255).astype(np.uint8)
    picture = Image.fromarray(ink)
    if path.lower().endswith((".tif", ".tiff")):
        try:
            picture.save(path, compression="tiff_deflate")       # as small as the published maps
            return
        except (OSError, ValueError, KeyError):
            pass
    picture.save(path)
