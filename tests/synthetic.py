"""A made-up scroll whose winding number is known everywhere."""
import numpy as np

from windvote.opendata import CELL


class ArrayMap:
    def __init__(self, data):
        self.data, self.shape = data, data.shape

    def read(self, box):
        z0, z1, y0, y1, x0, x1 = box
        return np.ascontiguousarray(self.data[z0:z1, y0:y1, x0:x1])


class SyntheticScroll:
    """An oval, wavy spiral with `pitch` cells per winding, seen through noisy maps."""
    name, scan, fit_um, factor = "synthetic", "0", 9.6, 1

    def __init__(self, shape=(130, 150, 150), pitch=1.7, chi=-1, noise=.15, seed=0, surface=False):
        self.with_surface, self._surface = surface, None
        self.cells, self.chi, self.pitch = shape, chi, pitch
        self.centre = np.array([shape[1] / 2 + 3, shape[2] / 2 - 2])
        rng = np.random.default_rng(seed)
        z, y, x = np.meshgrid(*[np.arange(n) + .5 for n in shape], indexing="ij")
        u, theta, r = self.truth(z, y, x)
        h = .01
        grad = [(self.truth(z + a * h, y + b * h, x + c * h)[0] - self.truth(z - a * h, y - b * h, x - c * h)[0]) / (2 * h)
                for a, b, c in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
        ry, rx = y - self.centre[0], x - self.centre[1]
        r2 = np.maximum(ry ** 2 + rx ** 2, .25)
        grad[1] = grad[1] - chi / (2 * np.pi) * rx / r2      # W = u - chi theta / 2 pi
        grad[2] = grad[2] + chi / (2 * np.pi) * ry / r2
        size = np.sqrt(sum(g * g for g in grad))
        on = (r > 5) & (r < min(shape[1:]) / 2 - 6)
        self.u, self.on = u, on
        nz, ny, nx = (g / size for g in grad)
        flip = np.where(nz < 0, -1, 1)                        # the maps store normals without a sign
        code = lambda n: np.clip(np.round(128 + 127 * n * flip + rng.normal(0, 4, shape)), 0, 255).astype(np.uint8)
        density = size * rng.normal(1.1, .1, shape)           # and overstate the density
        grad_mag = np.where(on, np.clip(np.round(density * 1000 / CELL), 1, 255), 0).astype(np.uint8)
        z, y, x = np.meshgrid(*[(np.arange(2 * n) + .5) / 2 for n in shape], indexing="ij")
        fine, theta, _ = self.truth(z, y, x)
        wave = .5 + .5 * np.cos(2 * np.pi * (fine - chi * theta / (2 * np.pi))) + rng.normal(0, noise, fine.shape)
        cos = np.clip(np.round(255 * wave), 0, 255).astype(np.uint8)
        self.maps = {"grad_mag": grad_mag, "nx": code(nx), "ny": code(ny), "cos": cos}

    def truth(self, z, y, x):
        ry, rx = y - self.centre[0], x - self.centre[1]
        r, theta = np.hypot(ry, rx), np.arctan2(ry, rx)
        return r * (1 + .06 * np.cos(2 * theta + .3) + .02 * np.cos(5 * theta)) / self.pitch + .01 * z, theta, r

    def map(self, kind):
        return ArrayMap(self.maps[kind])

    def fibres(self):
        return None

    def surface(self):
        """Predicted sheet surfaces, four voxels per cell; only when asked for."""
        if not self.with_surface:
            return None
        if self._surface is None:
            z, y, x = np.meshgrid(*[(np.arange(4 * n, dtype=np.float32) + .5) / 4 for n in self.cells], indexing="ij")
            u, theta, r = self.truth(z, y, x)
            winding = u - self.chi * theta / (2 * np.pi)
            distance = np.abs(winding - np.round(winding)) * self.pitch * 4
            on = (r > 5) & (r < min(self.cells[1:]) / 2 - 6)
            self._surface = ArrayMap(np.where(on, 255 * np.exp(-distance ** 2 / 2), 0).astype(np.uint8))
        return self._surface

    def axis(self):
        z = np.array([0., self.cells[0] * CELL])
        return np.stack([z, np.full(2, self.centre[0] * CELL), np.full(2, self.centre[1] * CELL)], 1)
