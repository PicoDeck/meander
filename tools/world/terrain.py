"""The valley: height, material, light and shadow, ported from the mockup with its seeds and its
numbers, so it builds the same land. An 800 x 800 m map on a 1024 x 1024 grid. Every coordinate
here is the mockup's: x across the valley, z along it, the river running towards +z. Only the
file (build_world.py) negates z, for the C API's right-handed space."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, zoom

from worldfile import TEX_FOREST, TEX_MEADOW, TEX_ROCK, TEX_SAND, TEX_SNOW

N = 1024
WORLD = 800.0
CELL = WORLD / N
X0, Z0 = -400.0, -100.0

SUN = np.array([-0.46, 0.60, -0.62])
SUN /= np.linalg.norm(SUN)
SUN_COL = np.array([1.30, 1.06, 0.78])
SKY_COL = np.array([0.40, 0.48, 0.62])


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def fbm(octs, base, seed, persist=0.5, size=N):
    r = np.random.default_rng(seed)
    out = np.zeros((size, size))
    amp, k = 1.0, base
    for _ in range(octs):
        g = r.normal(size=(k + 4, k + 4))
        out += amp * zoom(g, size / k, order=3)[:size, :size]
        amp *= persist
        k *= 2
        if k > size // 2:
            break
    return (out - out.mean()) / out.std()


def river_x(z):
    return 38 * np.sin(z * 0.011 + 0.4) + 16 * np.sin(z * 0.027 + 2.1) + 6 * np.sin(z * 0.07)


def sample(arr, px, pz, order=1):
    """arr at world points, bilinear by default; past the edge, the edge."""
    gx = (np.asarray(px, dtype=float) - X0) / CELL - 0.5
    gz = (np.asarray(pz, dtype=float) - Z0) / CELL - 0.5
    out = map_coordinates(arr, [np.atleast_1d(gz), np.atleast_1d(gx)], order=order, mode="nearest")
    return out if gx.ndim else out[0]


def _bake_shadow(height):
    xz = np.array([SUN[0], SUN[2]])
    nxz = np.linalg.norm(xz)
    xz /= nxz
    tan_e = SUN[1] / nxz
    shade = np.ones_like(height)
    dist = 1.5
    while dist < 420:
        ox = int(round(xz[0] * dist / CELL))
        oz = int(round(xz[1] * dist / CELL))
        xi = np.clip(np.arange(N) + ox, 0, N - 1)
        zi = np.clip(np.arange(N) + oz, 0, N - 1)
        hs = height[np.ix_(zi, xi)]
        occl = hs - (height + tan_e * dist)
        shade = np.minimum(shade, np.clip(1 - occl / (0.05 * dist + 0.6), 0, 1))
        dist *= 1.09
    return gaussian_filter(shade, 0.8)


@dataclass
class Terrain:
    height: np.ndarray  # the land, the river's bed below 0
    ground_map: np.ndarray  # what stands on it or flies over it: the land, or the water at 0
    d: np.ndarray  # distance from the river, along x
    vertex_col: np.ndarray  # baked colour times light, rgb in 0..1
    shadow: np.ndarray  # the sun's share, 0..1: what the rocks are lit with
    forest: np.ndarray
    rock: np.ndarray
    snow: np.ndarray
    bank: np.ndarray
    meadow_mask: np.ndarray
    n_patch: np.ndarray  # flower drifts
    n_hue: np.ndarray

    def height_at(self, x, z):
        return sample(self.height, x, z)

    def ground(self, x, z):
        return sample(self.ground_map, x, z)

    def material_at(self, x, z):
        """A triangle's material from its centre, as its texture slot, in the mockup's order of
        precedence: snow, rock, forest, sand, meadow."""
        out = np.full(np.shape(x), TEX_MEADOW, dtype=np.uint8)
        out[sample(self.bank, x, z) > 0.45] = TEX_SAND
        out[sample(self.forest, x, z) > 0.5] = TEX_FOREST
        out[sample(self.rock, x, z) > 0.5] = TEX_ROCK
        out[sample(self.snow, x, z) > 0.5] = TEX_SNOW
        return out


def build_terrain():
    xs = X0 + (np.arange(N) + 0.5) * CELL
    zs = Z0 + (np.arange(N) + 0.5) * CELL
    X, Z = np.meshgrid(xs, zs)

    n_large = fbm(6, 4, 1)
    n_ridge = np.clip(1.0 - np.abs(fbm(7, 5, 2)) * 0.75, 0, 1.2)
    n_roll = fbm(4, 14, 3)
    d = np.abs(X - river_x(Z))
    wall = np.clip((d - 60) / 250, 0, 1) ** 1.45
    height = 1.5 + 0.9 * n_roll + np.clip(d / 60, 0, 1) * 3.5
    height += wall * 150 * (0.40 + 0.72 * n_ridge) + wall * 24 * n_large
    close = smooth(430, 690, Z)
    height += close * 125 * (0.5 + 0.7 * n_ridge)
    bed = smooth(4.0, 11.0, d)
    height = height * bed + (-1.5) * (1 - bed)
    gz_, gx_ = np.gradient(height, CELL)
    nrm = np.dstack((-gx_, np.ones_like(height), -gz_))
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    slope = 1 - nrm[..., 1]

    shadow = _bake_shadow(height)
    ao = np.clip(1 - np.maximum(gaussian_filter(height, 10) - height, 0) / 18, 0.45, 1)
    ndl = np.clip((nrm * SUN).sum(axis=2), 0, 1)
    light_map = ndl[..., None] * shadow[..., None] * SUN_COL + ao[..., None] * SKY_COL

    n_mat = fbm(5, 20, 4)
    n_fine = fbm(3, 180, 5)
    n_clump = fbm(4, 26, 6)
    snow = smooth(118, 150, height + 12 * n_mat) * (1 - smooth(0.34, 0.62, slope))
    rock = np.maximum(smooth(0.33, 0.5, slope + 0.05 * n_mat), smooth(88, 112, height + 10 * n_mat))
    forest = smooth(10, 26, height + 7 * n_mat) * (1 - smooth(68, 92, height + 8 * n_mat))
    forest *= smooth(-0.55, 0.15, n_clump + 0.4)
    meadow_col = np.array([0.40, 0.57, 0.19]) + (n_mat[..., None] * 0.05 + n_fine[..., None] * 0.035) * np.array([1.2, 0.8, 0.3])
    forest_col = np.array([0.10, 0.23, 0.12]) * (1 + 0.45 * np.clip(fbm(2, 256, 7), -1.5, 1.5))[..., None]
    rock_col = np.array([0.43, 0.39, 0.35]) * (1 + 0.2 * n_fine + 0.1 * n_mat)[..., None]
    snow_col = np.array([0.93, 0.94, 0.97])
    sand_col = np.array([0.50, 0.45, 0.34]) * (1 + 0.15 * n_fine)[..., None]

    albedo = meadow_col.copy()
    albedo = albedo * (1 - forest[..., None]) + forest_col * forest[..., None]
    albedo = albedo * (1 - rock[..., None]) + rock_col * rock[..., None]
    albedo = albedo * (1 - snow[..., None]) + snow_col * snow[..., None]
    bank = 1 - smooth(9.5, 14.0, d + 1.2 * n_fine)
    albedo = albedo * (1 - bank[..., None]) + sand_col * bank[..., None]

    n_patch = fbm(4, 30, 8)
    n_hue = fbm(2, 7, 9)
    meadow_mask = (forest < 0.2) & (rock < 0.2) & (bank < 0.1) & (height > 0.3)
    vertex_col = np.clip(gaussian_filter(albedo, (1.0, 1.0, 0)) * light_map, 0, 1)

    return Terrain(
        height=height,
        ground_map=np.maximum(height, 0.0),
        d=d,
        vertex_col=vertex_col,
        shadow=shadow,
        forest=forest,
        rock=rock,
        snow=snow,
        bank=bank,
        meadow_mask=meadow_mask,
        n_patch=n_patch,
        n_hue=n_hue,
    )
