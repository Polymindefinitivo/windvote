"""The search for lines of writing, on maps made for it: strokes with and without lines."""
import numpy as np

from windvote import lines

MM = .1


def strokes(rows=500, columns=500, pitch=5.5, slope=0., ink=.35, seed=0, in_lines=True):
    """Dabs of ink the size of strokes.  In lines, or the same number of them anywhere."""
    chance = np.random.default_rng(seed)
    sheet = chance.normal(100, 25, (rows, columns)).clip(1, 255)
    number = int(ink * rows * columns * MM * MM)
    for _ in range(number):
        x = chance.uniform(0, columns)
        y = chance.uniform(0, rows)
        if in_lines:
            line = chance.integers(0, int(rows * MM / pitch) + 2)
            y = (line * pitch + 1.2 + chance.normal(0, .6)) / MM + slope * x
        tall, wide = (12, 3) if chance.random() < .5 else (3, 12)
        top, left = int(y), int(x)
        sheet[max(top, 0):max(top + tall, 0), left:left + wide] += 60
    return sheet.clip(1, 255)


def test_lines_are_found_with_their_pitch():
    for pitch in (4.2, 5.5, 7.8):
        strength, found, slope, p = lines.find(strokes(pitch=pitch), MM)
        assert strength > 1 and p < .01
        assert abs(found - pitch) < .3 and slope == 0


def test_a_leaning_sheet():
    strength, found, slope, p = lines.find(strokes(slope=.04), MM)
    assert p < .01 and abs(found - 5.5) < .3 and abs(slope - .04) < .011


def test_strokes_without_lines_are_not_lines():
    sure = [lines.find(strokes(seed=seed, in_lines=False), MM, shuffles=100)[3] < .02 for seed in range(12)]
    assert sum(sure) <= 1


def test_lines_do_not_run_upright():
    assert lines.find(strokes().T, MM, shuffles=100)[3] > .02


def test_bare_places_and_small_pieces():
    sheet = strokes()
    sheet[:, :200] = 0
    assert lines.find(sheet, MM)[3] < .01
    assert lines.find(sheet[:, :150], MM)[3] == 1
    assert lines.find(np.zeros((500, 500)), MM)[3] == 1


def test_a_whole_sheet_piece_by_piece():
    sheet = np.hstack([strokes(columns=500), strokes(columns=500, in_lines=False, seed=1)])
    found = lines.survey(sheet, MM, step=50, shuffles=100)
    assert len(found) == 2 and found[0, 5] < .02 and found[0, 2] > 3 * abs(found[1, 2])


def test_the_field_is_zero_degrees_on_a_line():
    pitch = 5.5
    lines_at = (np.arange(500) * MM - 1.2 - .1 * MM) / pitch % 1            # 0 on a line, .5 in a gap
    picture, pixel, found = lines.field(strokes(pitch=pitch, ink=.5), MM)
    assert picture.shape == (500, 500) and pixel == MM and abs(found - pitch) < .3
    turn = np.exp(2j * np.pi * lines_at)[:, None]
    inside = slice(60, -60)
    assert (picture / turn).real[inside].mean() > .6 or (picture * turn).real[inside].mean() > .6
    assert picture.real[inside][np.minimum(lines_at, 1 - lines_at)[inside] < .1].mean() > .5
    assert picture.real[inside][np.abs(lines_at - .5)[inside] < .1].mean() < -.5


def test_the_field_does_not_look_at_the_place_itself():
    """What it says about a place must not change with the ink there: else it would only repeat the map."""
    sheet = strokes(ink=.5)
    other = sheet.copy()
    other[200:260, 240:260] = 250                                   # a blot of 6 x 2 mm
    first, second = (lines.field(q, MM, window=80)[0][200:260, 247:253] for q in (sheet, other))
    assert np.abs(first - second).max() < .25


def test_refine_helps_and_keeps_the_kind_of_the_map():
    sheet = strokes(ink=.5).astype(np.uint8)
    sheet[:40] = 0
    out = lines.refine(sheet, MM)
    assert out.dtype == np.uint8 and out.shape == sheet.shape and (out[:40] == 0).all() and (out[40:] > 0).all()
    share = lines.refine(sheet.astype(np.float32) / 255, MM)
    assert np.abs(share * 255 - out).max() < 3
    on = np.minimum(q := (np.arange(500) * MM - 1.2) / 5.5 % 1, 1 - q) < .12
    off = np.abs(q - .5) < .12
    gain = out.astype(float) - sheet
    assert gain[60:440][on[60:440]].mean() > 3 and gain[60:440][off[60:440]].mean() < -8


def test_refine_works_on_a_finer_map():
    sheet = strokes(ink=.5).astype(np.uint8)
    fine = np.repeat(np.repeat(sheet, 3, 0), 3, 1)
    out = lines.refine(fine, MM / 3)
    assert out.shape == fine.shape
    assert np.abs(out[1::3, 1::3].astype(int) - lines.refine(sheet, MM)).mean() < 2


def test_maps_are_read_and_written_as_they_were(tmp_path):
    from PIL import Image
    sheet = strokes(rows=120, columns=90).astype(np.uint8)
    for name in ("a.png", "a.tif", "a.npy"):
        lines.save(tmp_path / name, sheet)
        back = lines.load(tmp_path / name)
        assert back.dtype == np.uint8 and (back == sheet).all()
    wide = (sheet.astype(np.uint16) * 257)
    Image.fromarray(wide).save(tmp_path / "b.tif")
    assert np.abs(lines.load(tmp_path / "b.tif") - sheet / 255).max() < 1e-6


def test_a_guide_shows_the_lines_of_a_weak_map():
    strong = strokes(ink=.5).astype(np.uint8)
    noise = np.random.default_rng(5).normal(100, 25, strong.shape).clip(1, 255)
    weak = (.03 * strong + .97 * noise).astype(np.uint8)                   # the same lines, hard to see
    lines_at = np.minimum(q := (np.arange(500) * MM - 1.2) / 5.5 % 1, 1 - q)
    gap = np.abs(q - .5) < .12
    alone, guided = (lines.refine(weak, MM, guide=g).astype(float) - weak for g in (None, [weak, strong]))
    assert guided[60:440][gap[60:440]].mean() < alone[60:440][gap[60:440]].mean() - 5


def test_apply_is_what_refine_writes():
    sheet = strokes(ink=.5).astype(np.uint8)
    sheet[:30] = 0
    other = np.roll(sheet, 3, 1)
    assert (lines.apply(sheet, lines.at(sheet, MM)) == lines.refine(sheet, MM)).all()
    assert (lines.apply(sheet, lines.at(sheet, MM, guide=[sheet, other])) == lines.refine(sheet, MM, guide=[sheet, other])).all()

