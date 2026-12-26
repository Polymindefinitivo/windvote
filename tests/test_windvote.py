"""python -m pytest tests   (about a minute on two cores; needs no network)"""
import itertools

import numpy as np
import pytest

from synthetic import SyntheticScroll
from windvote import axis, check, export, pipeline, render, sheet, votes
from windvote.opendata import CELL


def brute_force(n, ballots, span):
    best = min(itertools.product(range(-span, span + 1), repeat=n - 1), key=lambda m: votes.energy((0, *m), ballots))
    return votes.energy((0, *best), ballots)


@pytest.mark.parametrize("seed", range(8))
def test_solver_finds_the_optimum(seed):
    rng = np.random.default_rng(seed)
    n, m = 5, 14
    a = rng.integers(0, n - 1, m)
    b = np.minimum(a + rng.integers(1, 3, m), n - 1)
    ballots = [a, b, rng.integers(-2, 3, m), rng.random(m) * 3, rng.random(m)]
    solution = votes.solve(n, ballots)
    assert votes.energy(solution, ballots) == pytest.approx(brute_force(n, ballots, 5))


@pytest.fixture(scope="module", params=[-1, 1])
def solved(request, tmp_path_factory):
    scroll = SyntheticScroll(chi=request.param)
    path = pipeline.Run(scroll, tmp_path_factory.mktemp("run"), scroll.chi).run(passes=2)
    return scroll, sheet.load(path)


def test_field_matches_the_truth(solved):
    scroll, result = solved
    z0, y0, x0 = result["origin"]
    nz, ny, nx = result["u"].shape
    cut = (slice(z0, z0 + nz), slice(y0, y0 + ny), slice(x0, x0 + nx))
    error = (result["u"] - scroll.u[cut])[scroll.on[cut]]
    error -= np.round(np.median(error))
    assert np.mean(np.abs(error) < .1) > .98
    assert np.mean(np.abs(error) < .5) > .995


def test_threads_vote_across_the_cuts(tmp_path, monkeypatch):
    """A scroll solved in thin slabs, with predicted surfaces to follow: the count must not slip at a cut."""
    monkeypatch.setattr(pipeline, "SLAB", 16)
    scroll = SyntheticScroll(shape=(48, 90, 90), noise=.5, surface=True)
    run = pipeline.Run(scroll, tmp_path, scroll.chi)
    assert len(run.slabs) > 1 and run.use == "surfaces"
    result = sheet.load(run.run(passes=2))
    z0, y0, x0 = result["origin"]
    nz, ny, nx = result["u"].shape
    cut = (slice(z0, z0 + nz), slice(y0, y0 + ny), slice(x0, x0 + nx))
    error = (result["u"] - scroll.u[cut])[scroll.on[cut]]
    error -= np.round(np.median(error))
    assert np.mean(np.abs(error) < .15) > .97
    assert np.mean(np.abs(error) < .5) > .995


def test_a_stretch_without_papyrus(tmp_path):
    """The ends of a scroll are empty slices: no patches, no votes and no threads there."""
    scroll = SyntheticScroll(shape=(100, 60, 60), noise=.1, surface=True)
    empty = slice(0, 66)
    scroll.maps["grad_mag"][empty] = 0
    scroll.surface().data[:4 * 66] = 0
    result = sheet.load(pipeline.Run(scroll, tmp_path, scroll.chi).run(passes=1))
    z0, y0, x0 = result["origin"]
    cut = tuple(slice(a, a + n) for a, n in zip((z0, y0, x0), result["u"].shape))
    error = (result["u"] - scroll.u[cut])[(scroll.on & (np.arange(100) >= 66)[:, None, None])[cut]]
    assert np.mean(np.abs(error - np.round(np.median(error))) < .15) > .95


def off_sheet(scroll, result, points):
    """Distance, in windings, between mesh points and the nearest true sheet."""
    z, y, x = (points[points[..., 0] >= 0] + .5 + result["origin"]).T
    u, theta, _ = scroll.truth(z, y, x)
    winding = u - scroll.chi * theta / (2 * np.pi)
    return np.abs(winding - np.round(winding))


def test_sheet_is_flat_and_complete(solved):
    scroll, result = solved
    grid = sheet.unroll(result, log=None)
    assert np.mean(off_sheet(scroll, result, grid) < .06) > .97
    for low, _, high in sheet.distortion(grid).values():
        assert .9 < low and high < 1.1
    r = min(scroll.cells[1:]) / 2 - 6
    total = np.pi * (r ** 2 - 5 ** 2) / scroll.pitch * scroll.cells[0]          # papyrus, in cells^2
    found = (grid[..., 0] >= 0).sum() * (20 / 8) ** 2
    assert .75 * total < found < 1.0 * total      # the outermost, incomplete windings are left out


def test_sheet_walks_around_a_hole(solved):
    scroll, result = solved
    broken = dict(result, mask=result["mask"].copy())
    cy, cx = scroll.centre - result["origin"][1:]
    broken["mask"][20:40, int(cy) - 8:int(cy) + 8, int(cx) + 25:] = False     # a notch through all outer windings
    grid = sheet.unroll(broken, log=None)
    assert np.mean(off_sheet(scroll, result, grid) < .06) > .97               # still on one sheet
    lowest = grid[(grid[..., 0] >= 0) & (grid[..., 0] < 15)]                  # points under the notch
    y, x = (lowest[:, 1:] - (cy, cx)).T
    assert np.mean((np.abs(y) < 6) & (x > 25)) > .02                          # reached from the sides


def test_rays_cross_one_sheet_per_winding(solved, tmp_path):
    scroll, result = solved
    origin, step, t, level, offsets = export.cast_rays(result, 300)
    ray = np.repeat(np.arange(len(origin)), np.diff(offsets))
    y, x = ((origin[ray] + t[:, None] * step[ray]) / 8)[:, 1:].T
    z = (origin[ray] + t[:, None] * step[ray])[:, 0] / 8
    u, theta, _ = scroll.truth(z, y, x)
    winding = u - scroll.chi * theta / (2 * np.pi)
    off = winding - np.round(winding)
    assert np.mean(np.abs(off) < .12) > .95
    manifest = export.write_store(tmp_path / "store", (origin, step, t, level, offsets), {})
    assert manifest["num_crossings"] == len(t)


@pytest.mark.parametrize("chi", [-1, 1])
def test_axis_is_found(chi):
    scroll = SyntheticScroll(chi=chi)
    found = axis.find_axis(*(scroll.maps[k] for k in ("grad_mag", "nx", "ny")), every=32, log=None)
    truth = scroll.centre * CELL
    assert np.hypot(*(found[:, 1:] - truth).T).max() < CELL


def test_run_finds_the_axis_in_the_whole_scroll(tmp_path, monkeypatch):
    """The maps are kept cut to the papyrus; the axis must come back in coordinates of the whole scroll."""
    scroll = SyntheticScroll(shape=(40, 130, 130))
    truth = scroll.axis()
    for kind, k in (("grad_mag", 1), ("nx", 1), ("ny", 1), ("cos", 2)):
        scroll.maps[kind] = np.pad(scroll.maps[kind], ((0, 0), (20 * k, 0), (30 * k, 0)))
    scroll.cells = scroll.maps["grad_mag"].shape
    monkeypatch.setattr(scroll, "axis", lambda: None, raising=False)
    run = pipeline.Run(scroll, tmp_path, scroll.chi, log=lambda *a, **k: None)
    assert run.maps["cos"].shape == tuple(2 * n for n in run.shape) and run.box[0] >= 20 and run.box[2] >= 30
    y, x = (np.interp(20 * CELL, run.axis[:, 0], run.axis[:, k]) for k in (1, 2))
    assert np.hypot(y - truth[0, 1] - 20 * CELL, x - truth[0, 2] - 30 * CELL) < .6 * CELL


def test_page_is_the_right_way_up(solved):
    """Text on the inner face starts outside: columns run inwards, and down is set by the sense."""
    scroll, result = solved
    grid = sheet.unroll(result, log=None)
    on = grid[..., 0] >= 0
    radius = np.where(on, np.hypot(grid[..., 1] + result["origin"][1] - scroll.centre[0],
                                   grid[..., 2] + result["origin"][2] - scroll.centre[1]), np.nan)
    assert np.nanmean(radius[:, :20]) > np.nanmean(radius[:, -20:])
    down = np.diff(grid[..., 0], axis=0)[on[1:] & on[:-1]].mean()
    assert np.sign(down) == -scroll.chi


class Scan:
    """A small block with wavy sheets 17 voxels apart; reads outside it give zeros."""

    def __init__(self, shape=(120, 90, 260)):
        z, y, x = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
        away = (y - self.sheet(z, x) + 8.5) % 17 - 8.5
        noise = np.random.default_rng(0).normal(0, 15, shape)
        self.data = np.clip(40 + 120 * np.exp(-(away / 3) ** 4) + noise, 0, 255).astype(np.uint8)

    @staticmethod
    def sheet(z, x):
        return 45 + 3 * np.sin(x / 17) + 2 * np.cos(z / 13)

    def remember(self):
        return self

    def read(self, box):
        low, high = np.array(box[::2]), np.array(box[1::2])
        out = np.zeros(high - low, np.uint8)
        a, b = np.maximum(low, 0), np.minimum(high, self.data.shape)
        if (a < b).all():
            out[tuple(slice(p, q) for p, q in zip(a - low, b - low))] = self.data[tuple(slice(p, q) for p, q in zip(a, b))]
        return out


def test_mesh_settles_on_the_papyrus():
    scan, step = Scan(), 10
    z, x = np.meshgrid(np.arange(5, 115, step), np.arange(5, 255, step), indexing="ij")
    flat = np.stack([z, np.full(z.shape, 45), x], -1).astype(np.float32)   # the smooth guess: up to 5 voxels off
    flat[4:6, 10:12] = -1                                                  # and a hole
    mesh, spacing, shift = render.settle(scan, flat, step, voxel=1)
    assert spacing == step / 2 and (mesh[8:12, 20:24] == -1).all()
    on = mesh[..., 0] >= 0
    off = np.where(on, mesh[..., 1] - scan.sheet(mesh[..., 0], mesh[..., 2]), np.nan)
    assert np.nanstd(flat[..., 1] - scan.sheet(z, x)) > 2 and np.nanpercentile(np.abs(off), 95) < 1
    volume = render.surface_volume(scan, mesh, spacing, depths=range(-8, 9))
    profile = np.array([layer[volume[8] > 0].mean() for layer in volume])
    assert profile[7:10].min() > 140 and profile[[0, 16]].max() < 70


def test_mesh_is_cut_where_it_runs_through_the_air():
    scan = Scan(shape=(120, 90, 700))
    scan.data[:, :, 350:] = np.minimum(scan.data[:, :, 350:], 45)            # the papyrus ends here
    z, x = np.meshgrid(np.arange(30, 90, 10.), np.arange(30, 670, 10.), indexing="ij")
    mesh = np.stack([z, scan.sheet(z, x), x], -1).astype(np.float32)
    moved, step, _ = render.settle(scan, mesh, 10, voxel=1)
    on, x = moved[..., 0] >= 0, np.arange(moved.shape[1]) * step + 30
    assert on[:, x < 340].mean() > .95
    assert on[:, x > 550].mean() < .05


def _jumping_mesh(scroll, dz, turn):
    """Two and a half turns of the true sheet, with a jump to the next sheet outwards after 9 rad."""
    z, angle = np.meshgrid(np.arange(30, 100, dz) + .5, np.arange(0, 5 * np.pi, turn), indexing="ij")
    u = 16 + angle / (2 * np.pi) + (angle >= 9 - 1e-6)
    theta = scroll.chi * angle
    r = (u - .01 * z) * scroll.pitch / (1 + .06 * np.cos(2 * theta + .3) + .02 * np.cos(5 * theta))
    return np.stack([z, scroll.centre[0] + r * np.sin(theta), scroll.centre[1] + r * np.cos(theta)], -1) * CELL - .5


def test_check_finds_the_place_where_a_mesh_changes_sheet(solved, tmp_path):
    import json
    scroll, result = solved
    points = _jumping_mesh(scroll, 2., .03)
    points[10:14, 100:120] = -1
    slip, sure = check.compare(result, points)
    clean = slip != check.NOWHERE
    assert clean.mean() > .95
    assert np.mean(np.diff(slip[:, ::20].astype(int), axis=1)[clean[:, ::20][:, 1:] & clean[:, ::20][:, :-1]] != 0) < .05
    chosen = check.places(slip, sure, count=5, apart=10)
    assert chosen and all(abs((c1 + c2) / 2 - 300) < 5 and step == 1 for _, c1, _, c2, step, *_ in chosen)
    check.write(tmp_path, points, slip, chosen)
    first = json.loads((tmp_path / "places.json").read_text())["collections"]["1"]
    assert [q["wind_a"] for q in first["points"].values()] == [0, 1]


def test_check_does_not_depend_on_how_finely_a_mesh_is_sampled(solved):
    scroll, result = solved
    fine = _jumping_mesh(scroll, .4, .003)
    rows, columns = check.coarser(fine)
    assert rows == 3 and columns > 3                                          # 3.2 fit voxels between two rows
    slip, chosen = check.inspect(result, fine, count=5)
    assert slip.shape == fine.shape[:2]
    assert chosen and all(abs((c1 + c2) / 2 - 3000) < 5 * columns and step == 1 for _, c1, _, c2, step, *_ in chosen)


def test_check_sees_a_mesh_cross_the_gap_between_two_sheets():
    """One mesh stays on its sheet, the other goes over to the next one, 17 voxels away."""
    scan = Scan()
    z, x = np.meshgrid(np.arange(40, 80, 10.), np.arange(40, 220, 10.), indexing="ij")
    for shift, crosses in ((0, False), (17, True)):
        points = np.stack([z, scan.sheet(z, x) + shift * (x > 125), x], -1).astype(np.float32)
        good, air = check.look(scan, points, [(2, 4, 2, 13)])
        assert good.all()
        assert (air[0] >= 4) == crosses


def test_a_download_that_breaks_off_is_repeated(monkeypatch):
    import http.client
    import urllib.error
    from windvote import opendata
    answers = [http.client.IncompleteRead(b"half", 4), urllib.error.HTTPError("", 503, "busy", None, None), b"whole"]
    asked = []

    class Page:
        def __init__(self, address, timeout):
            asked.append(address)

        def read(self):
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

    monkeypatch.setattr(opendata.urllib.request, "urlopen", Page)
    monkeypatch.setattr(opendata.time, "sleep", lambda seconds: None)
    assert opendata.fetch("some/key") == b"whole" and len(asked) == 3
    answers.append(urllib.error.HTTPError("", 404, "nothing there", None, None))
    with pytest.raises(urllib.error.HTTPError):
        opendata.fetch("other/key")
    assert len(asked) == 4                                                   # a missing chunk is no reason to try again


def test_a_missing_codec_says_what_to_install(monkeypatch):
    from windvote import opendata
    info = b'{"shape": [4], "chunks": [2], "dtype": "|u1", "compressor": {"id": "some-codec"}}'
    monkeypatch.setattr(opendata, "fetch", lambda key: info)
    with pytest.raises(RuntimeError, match="pip install some-codec"):
        opendata.Zarr("maps.zarr/0/")
