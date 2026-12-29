"""The network itself is compared with the team's in REPORT.md; here a tiny one stands in for it."""
import copy
import threading
import time

import numpy as np
import pytest

from test_windvote import Scan
from windvote import ink, opendata, render

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def reader(tmp_path_factory):
    """A checkpoint with the names of the real ones, few channels, random weights and tiles of 32 pixels."""
    torch.set_num_threads(1)
    make, w, wide = torch.Generator().manual_seed(0), {}, (4, 8, 8)

    def layer(name, *shape, norm=".norm", bias=True):
        w[name + ".conv.weight" if norm == ".norm" else name + ".weight"] = torch.randn(shape, generator=make) / np.prod(shape[1:]) ** .5
        if bias:
            w[name + ".conv.bias" if norm == ".norm" else name + ".bias"] = torch.zeros(shape[0])
        if norm == ".norm":
            w[name + ".norm.weight"], w[name + ".norm.bias"] = torch.ones(shape[0]), torch.zeros(shape[0])

    for k, inputs in ((0, 1), (3, 2)):
        layer(f"depth_fusion.features.{k}", 2, inputs, 3, 3, 3, norm="", bias=False)
        w[f"depth_fusion.features.{k + 1}.weight"], w[f"depth_fusion.features.{k + 1}.bias"] = torch.ones(2), torch.zeros(2)
    layer("depth_fusion.attention_logits", 1, 2, 1, 1, 1, norm="")
    layer("network.shared_encoder.stem.convs.0", wide[0], 4, 3, 3)
    for stage, n in enumerate(wide):
        before, block = wide[max(stage - 1, 0)], f"network.shared_encoder.stages.{stage}.blocks.0"
        layer(block + ".conv1", n, before, 3, 3)
        layer(block + ".conv2", n, n, 3, 3)
        if n != before:
            layer(block + ".skip.1", n, before, 1, 1, bias=False)
    for k, n in enumerate(wide[-2::-1]):
        up = f"network.shared_decoder.transpconvs.{k}"
        w[up + ".weight"], w[up + ".bias"] = torch.randn((wide[-1 - k], n, 2, 2), generator=make) / 4, torch.zeros(n)
        layer(f"network.shared_decoder.stages.{k}.convs.0", n, 2 * n, 3, 3)
    layer("network.task_heads.ink", 1, wide[0], 1, 1, norm="")
    path = tmp_path_factory.mktemp("model") / "tiny.pth"
    torch.save({"model": w, "config": {"patch_size": [17, 32, 32]}}, path)
    return ink.Reader(path, "cpu")


def test_tiles_are_normalised_as_in_training():
    rng = np.random.default_rng(1)
    for tile in (rng.integers(0, 256, (17, 32, 32)), rng.normal(90, 12, (17, 32, 32)), rng.integers(0, 2, (17, 32, 32)) * rng.integers(9, 99, (17, 32, 32)),
                 np.full((17, 32, 32), 7)):
        tile = tile.astype(np.uint8)
        x = tile.astype(np.float32)
        x = x.clip(*np.percentile(x, (1, 99)))
        middle = np.median(x)
        spread = 1.4826 * np.median(np.abs(x - middle))
        want = (x - middle) / (spread if spread >= 1e-6 else max(x.std(), 1e-6))
        assert np.allclose(ink.Reader.normalise(tile), want, atol=1e-4)


class Scroll:
    def ct(self, voxel):
        scan = Scan()
        scan.data = scan.data.repeat(round(1 / voxel), 0).repeat(round(1 / voxel), 1).repeat(round(1 / voxel), 2)
        scan.remember = lambda *room: scan
        return scan


def wavy(rows=(5, 115), columns=(5, 255), step=10):
    z, x = np.meshgrid(np.arange(*rows, step), np.arange(*columns, step), indexing="ij")
    mesh = np.stack([z, Scan.sheet(z, x), x], -1).astype(np.float32)
    mesh[3:5, 8:11] = -1
    return mesh


def with_tiles(reader, tile):
    """The same model, read in tiles of another size."""
    other = copy.copy(reader)
    other.tile, other.stride = tile, tile * 3 // 4
    side = np.hanning(tile + 2)[1:-1]
    other.window = np.maximum(np.outer(side, side), 1e-3).astype(np.float32)
    return other


@pytest.mark.parametrize("zoom, tile", [(1, 32), (2, 32), (1.5, 48)])
def test_a_sheet_read_in_pieces_is_the_sheet_read_at_once(reader, tmp_path, monkeypatch, zoom, tile):
    reader = with_tiles(reader, tile)
    mesh, step, voxel = wavy(), 10, 1 / np.ceil(zoom)
    middle = round(ink.ON_THE_INK * zoom)
    layers = render.surface_volume(Scroll().ct(voxel), mesh, step, 1 / zoom, range(middle - 8, middle + 9), voxel=voxel)
    size = layers.shape[1:]
    parts, fine = {1: (1, 1), 2: (1, 2), 1.5: (2, 3)}[zoom]                  # `fine` parts of a pixel make a fit voxel
    total, weight = np.zeros([n + tile for n in size]), np.zeros([n + tile for n in size])
    starts = lambda n: sorted({*range(0, max(n - tile, 0) + 1, reader.stride), -(-max(n - tile, 0) // fine) * fine})
    for y in starts(size[0]):
        for x in starts(size[1]):
            piece = layers[:, y:y + tile, x:x + tile]
            piece = np.pad(piece, [(0, 0), (0, tile - piece.shape[1]), (0, tile - piece.shape[2])])
            if (piece[8] > 0).mean() > .25:
                total[y:y + tile, x:x + tile] += reader(piece[None])[0] * reader.window
                weight[y:y + tile, x:x + tile] += reader.window
    rows, columns = int(size[0] / zoom), int(size[1] / zoom)

    def pool(q):
        q = q.repeat(parts, 0).repeat(parts, 1)[:rows * fine, :columns * fine]
        return q.reshape(rows, fine, columns, fine).mean((1, 3))

    want = np.rint(255 * np.divide(pool(total), pool(weight), out=np.zeros_like(pool(total)), where=pool(weight) > 0))

    monkeypatch.setattr(ink, "PIECE", 3)
    calls = []

    def cut(scan, points, step, pixel, depths, columns, tile, voxel, rows):
        calls.append(1)
        if len(calls) == 9:
            raise OSError("the network is gone")
        return layers[:, slice(*rows), slice(*columns)]

    monkeypatch.setattr(render, "surface_volume", cut)
    with pytest.raises(OSError):
        ink.read_sheet(tmp_path, Scroll(), mesh, step, {"tiny": reader}, zoom, save_every=0, log=None)
    found = ink.read_sheet(tmp_path, Scroll(), mesh, step, {"tiny": reader}, zoom, save_every=0, log=None)["tiny"]
    assert found.shape == (110, 250) and want.std() > 5
    assert np.abs(found.astype(float) - want).max() <= 1
    before = len(calls)
    ink.read_sheet(tmp_path, Scroll(), mesh, step, {"tiny": reader}, zoom, log=None)
    assert len(calls) == before                                              # nothing left to do
    with pytest.raises(ValueError):
        ink.read_sheet(tmp_path, Scroll(), mesh[:, :-4], step, {"tiny": reader}, zoom, log=None)


def test_several_zooms_are_averaged(reader, tmp_path):
    reader = with_tiles(reader, 48)
    alone = [ink.read_sheet(tmp_path / f"{z}", Scroll(), wavy(), 10, {"tiny": reader}, z, log=None)["tiny"] for z in (1, 1.5, 2)]
    found = ink.read_zooms(tmp_path / "all", Scroll(), wavy(), 10, {"tiny": reader}, (1, 1.5, 2), log=None)["tiny"]
    assert found.shape == alone[0].shape and np.array_equal(found, ink.blend(alone))
    on = np.all([a > 0 for a in alone], 0)
    assert np.array_equal(found > 0, on) and on.mean() > .8
    low, high = np.min(alone, 0), np.max(alone, 0)
    assert (found[on] >= low[on]).all() and (found[on] <= high[on]).all()
    assert np.array_equal(ink.blend([alone[1]]), alone[1])
    with pytest.raises(ValueError):
        ink.read_sheet(tmp_path / "odd", Scroll(), wavy(), 10, {"tiny": with_tiles(reader, 32)}, 1.5, log=None)


@pytest.mark.parametrize("zoom", [1, 2])
def test_part_of_the_layers_is_a_cut_of_all_of_them(zoom):
    options = Scroll().ct(1 / zoom), wavy(), 10, 1 / zoom, range(-3, 4)
    whole = render.surface_volume(*options, voxel=1 / zoom)
    part = render.surface_volume(*options, (45, 160), 32, 1 / zoom, (30, 95))
    off = np.abs(whole[:, 30:95, 45:160].astype(int) - part)
    assert part.std() > 5 and off.max() <= 1 and off.mean() < 1e-3


def test_a_strip_lower_than_a_tile_can_be_read(reader, tmp_path):
    found = ink.read_sheet(tmp_path, Scroll(), wavy(rows=(30, 50)), 10, {"tiny": reader}, log=None)["tiny"]
    assert found.shape == (20, 250) and (found > 0).mean() > .9
    ink.save_picture(tmp_path / "strip.png", found)


def test_a_chunk_is_asked_for_once(monkeypatch):
    asked = []

    def slow(key):
        asked.append(key)
        time.sleep(.05)
        if key == "bad" and asked.count("bad") == 1:
            raise OSError
        return key * 2

    kept = opendata.Kept(slow, room=2)
    threads = [threading.Thread(target=kept, args=("a",)) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert asked == ["a"] and kept("a") == "aa"
    kept("b"), kept("a"), kept("c")                                          # "b" is the one used longest ago
    kept("a")
    assert asked == ["a", "b", "c"]
    kept("b")
    assert asked == ["a", "b", "c", "b"]
    with pytest.raises(OSError):
        kept("bad")
    assert kept("bad") == "badbad"
