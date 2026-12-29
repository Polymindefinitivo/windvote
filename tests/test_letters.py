"""The reader of letters and the test for Greek: on readings made up for it, and on lines drawn for it."""
import sys
from pathlib import Path

import numpy as np
import pytest

from windvote import letters
from windvote.letters import LETTERS

MM = .1
ILIAD = ("ΜΗΝΙΝΑΕΙΔΕΘΕΑΠΗΛΗΙΑΔΕΩΑΧΙΛΗΟϹΟΥΛΟΜΕΝΗΝΗΜΥΡΙΑΧΑΙΟΙϹΑΛΓΕΕΘΗΚΕΠΟΛΛΑϹΔΙΦΘΙΜΟΥϹΨΥΧΑϹΑΙΔΙΠΡΟΙΑΨΕΝΗΡΩΩΝΑΥΤΟΥϹΔΕ"
         "ΕΛΩΡΙΑΤΕΥΧΕΚΥΝΕϹϹΙΝΟΙΩΝΟΙϹΙΤΕΠΑϹΙΔΙΟϹΔΕΤΕΛΕΙΕΤΟΒΟΥΛΗΕΞΟΥΔΗΤΑΠΡΩΤΑΔΙΑϹΤΗΤΗΝΕΡΙϹΑΝΤΕΑΤΡΕΙΔΗϹΤΕΑΝΑΞΑΝΔΡΩΝ"
         "ΚΑΙΔΙΟϹΑΧΙΛΛΕΥϹΤΙϹΤΑΡϹΦΩΕΘΕΩΝΕΡΙΔΙΞΥΝΕΗΚΕΜΑΧΕϹΘΑΙΛΗΤΟΥϹΚΑΙΔΙΟϹΥΙΟϹΟΓΑΡΒΑϹΙΛΗΙΧΟΛΩΘΕΙϹΝΟΥϹΟΝΑΝΑϹΤΡΑΤΟΝ"
         "ΩΡϹΕΚΑΚΗΝΟΛΕΚΟΝΤΟΔΕΛΑΟΙΟΥΝΕΚΑΤΟΝΧΡΥϹΗΝΗΤΙΜΑϹΕΝΑΡΗΤΗΡΑΑΤΡΕΙΔΗϹ")


NOTHING = np.r_[.96, np.full(24, .04 / 24)]                       # a place between two letters


class Table:
    """The part of a reader that `evidence` needs, without its network."""
    def __init__(self):
        with np.load(letters.WEIGHTS) as saved:
            self.follow, self.often = saved["_follow"].astype(float), saved["_often"].astype(float)


def readings(text, right=.8, seed=0, long=18):
    """What a poor reader might say of a text: the right letter first in a share `right` of the places, else another one."""
    chance, out = np.random.default_rng(seed), []
    for start in range(0, len(text), long):
        places = []
        for c in text[start:start + long]:
            p = chance.dirichlet(np.full(24, .2)) * .5
            p[LETTERS.index(c) if chance.random() < right else chance.integers(24)] += .5
            places += [NOTHING, np.r_[.1, p * .9], NOTHING]
        out.append(np.log(np.array(places) + 1e-9).astype(np.float32))
    return out


def test_greek_is_told_from_the_same_letters_in_another_order():
    table = Table()
    assert np.mean([letters.evidence(readings(ILIAD, seed=seed), table)["z"] for seed in range(4)]) > 4
    chance = np.random.default_rng(1)
    mixed = ["".join(chance.permutation(list(ILIAD))) for _ in range(8)]
    assert all(abs(letters.evidence(readings(text), table)["z"]) < 3.5 for text in mixed)
    assert letters.evidence(readings(ILIAD[::-1]), table)["z"] < 3.5       # backwards it has the same letters, and is no Greek


def test_search_finds_a_word_where_it_is_and_nowhere_else():
    table, sheet = Table(), readings(ILIAD, seed=3)
    line = next(k for k in range(len(sheet)) if "ΠΟΛΛΑϹ" in ILIAD[18 * k:18 * k + 18])
    best = [max((q[0] for q in letters.search(chances, "πολλάς", table)), default=-np.inf) for chances in sheet]
    assert int(np.argmax(best)) == line
    assert best[line] > letters.worth(sheet, "πολλάς", table, 20)[1]


def test_a_reader_that_guesses_proves_nothing():
    assert all(abs(letters.evidence(readings(ILIAD, right=0, seed=seed), Table())["z"]) < 3.5 for seed in range(4))


def test_too_few_letters_are_no_evidence():
    found = letters.evidence(readings(ILIAD[:15]), Table())
    assert found["letters"] == 15 and np.isnan(found["z"])


def test_spelling():
    line = readings("ΚΑΙ", right=1)[0]
    assert letters.words(letters.spell(line)) == "ΚΑΙ"
    assert letters.words(letters.guess(line, Table().follow)) == "ΚΑΙ"
    gap = np.repeat(np.log(np.r_[.999, np.full(24, .001 / 24)])[None], 20, 0).astype(np.float32)
    assert letters.words(letters.spell(np.concatenate([line, gap, line]))) == "ΚΑΙ · ΚΑΙ"


def test_strips_follow_leaning_lines_and_letters_get_one_height():
    pitch, slope, tall = 5.6, .03, 2.4
    chance = np.random.default_rng(0)
    y, x = np.mgrid[:600, :900] * MM
    away = (y - slope * x + pitch / 2) % pitch - pitch / 2                 # mm from the nearest line
    strokes = np.repeat(chance.random((1, 180)) < .45, 5, 1)              # upright strokes, as tall as the letters
    sheet = np.where((np.abs(away) < tall / 2) & strokes, 230, 30) + chance.normal(0, 8, y.shape)
    sheet = sheet.clip(1, 255).astype(np.uint8)
    assert abs(letters.height(sheet, MM) - tall) < .35
    found = letters.strips(sheet, MM)
    assert 7 <= len(found) <= 11
    for strip in found:
        rows = strip.ink[:, strip.there].mean(1)
        middle = (rows * np.arange(letters.ROWS)).sum() / rows.sum()
        assert abs(middle - letters.ROWS // 2) < 1.5                       # the line lies in the middle
        assert abs((rows > rows.max() / 2).sum() - letters.CORE) < 5       # and its letters fill the core
        fit = np.polyfit(strip.x, strip.y, 1)
        assert abs(fit[0] - slope) < .01


def test_a_sheet_without_lines_has_no_strips():
    assert letters.strips(np.zeros((400, 400), np.uint8), MM) == []


def test_strips_can_be_turned():
    ink = np.random.default_rng(0).random((letters.ROWS, 40), np.float32)
    strip = letters.Strip(ink, np.arange(40) > 3, 0, np.zeros(40), np.arange(40) * MM)
    for how in letters.TURNS:
        again = strip.turned(how).turned(how)
        assert (again.ink == ink).all() and (again.there == strip.there).all()
    assert strip.turned("upside down").ink[0, 0] == ink[-1, -1]


@pytest.mark.parametrize("weights", [letters.WEIGHTS, letters.PUPIL], ids=["witness", "pupil"])
def test_the_reader_reads_drawn_letters(weights):
    pytest.importorskip("torch"), pytest.importorskip("cv2")
    sys.path.insert(0, str(Path(__file__).parent.parent / "training"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("lessons", Path(__file__).parent.parent / "training" / "letters.py")
    lessons = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lessons)
    reader, wrong, total = letters.Reader(weights), 0, 0
    for seed in range(20):
        ink, text = lessons.line(np.random.default_rng(seed))
        seen = "".join(LETTERS[c] for c, _, _ in letters.spell(reader(letters.Strip(ink.astype(np.float32) / 255, np.ones(ink.shape[1], bool), 0, None, None))))
        row = list(range(len(seen) + 1))                                  # edit distance
        for i, a in enumerate(text):
            new = [i + 1]
            for j, b in enumerate(seen):
                new.append(min(new[j] + 1, row[j + 1] + 1, row[j] + (a != b)))
            row = new
        wrong, total = wrong + row[-1], total + len(text)
    assert wrong < .12 * total
