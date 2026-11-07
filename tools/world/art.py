"""Placeholder art, regenerated from the mockup's seeds: tile textures, sprites and the sky.

Every tile is a modulator: a texel times the vertex colour, which carries the colour itself. The
C API takes a texel at its maximum times a vertex colour at its maximum as x1.5, so a modulator's
mean belongs at 2/3 of the maximum, or the whole world shifts in brightness. Only vertex colours
are fogged, so water's colour is in its vertices too (water_colour), or far water would stay as
saturated as near water."""
import functools
import math

import numpy as np
from scipy.ndimage import gaussian_filter

from terrain import fbm, smooth

KEY = 0xF81F
TILE_NAMES = ("meadow", "forest", "rock", "snow", "sand", "water")
TEXEL_MAX_MEANS = 1.5  # a texel at its maximum times a vertex colour at its maximum

FLOWER_COLS = np.array([[0.98, 0.42, 0.68], [1.0, 0.84, 0.18], [0.98, 0.98, 0.92], [0.62, 0.42, 0.95]])
FOG = np.array([0.76, 0.78, 0.82])
HORIZON = np.array([0.99, 0.82, 0.62])
MID = np.array([0.66, 0.76, 0.88])
ZENITH = np.array([0.22, 0.40, 0.72])

_PALETTES = (
    ([[0.29, 0.44, 0.14], [0.36, 0.53, 0.17], [0.43, 0.60, 0.20], [0.52, 0.67, 0.24], [0.61, 0.72, 0.30]], 1, 0.8),
    ([[0.05, 0.13, 0.07], [0.08, 0.19, 0.10], [0.12, 0.26, 0.13], [0.17, 0.33, 0.16]], 2, 1.4),
    ([[0.28, 0.25, 0.23], [0.38, 0.34, 0.31], [0.47, 0.43, 0.39], [0.58, 0.54, 0.49]], 3, 1.1),
    ([[0.80, 0.84, 0.92], [0.90, 0.92, 0.96], [0.97, 0.98, 1.0]], 4, 1.4),
    ([[0.55, 0.48, 0.36], [0.65, 0.58, 0.44], [0.74, 0.67, 0.52]], 5, 0.8),
    ([[0.20, 0.42, 0.56], [0.26, 0.50, 0.64], [0.33, 0.58, 0.72], [0.62, 0.82, 0.92]], 6, 0.9),
)


def rgb565(col):
    """Host-order RGB565 of colours in 0..1, nearest."""
    c = np.clip(col, 0, 1)
    r = (c[..., 0] * 31 + 0.5).astype(np.uint16)
    g = (c[..., 1] * 63 + 0.5).astype(np.uint16)
    b = (c[..., 2] * 31 + 0.5).astype(np.uint16)
    return (r << 11) | (g << 5) | b


def _pixel_tile(pal, seed, blob):
    r = np.random.default_rng(seed)
    n = gaussian_filter(r.normal(size=(64, 64)), blob, mode="wrap")
    n = (n - n.min()) / (n.max() - n.min())
    idx = np.clip((n * len(pal)).astype(int), 0, len(pal) - 1)
    return np.array(pal)[idx]


def _mips(t):
    out = [t]
    while out[-1].shape[0] > 4:
        p = out[-1]
        out.append((p[::2, ::2] + p[1::2, ::2] + p[::2, 1::2] + p[1::2, 1::2]) / 4)
    return out


def _biased_mips(t):
    """Levels 64 .. 4, each past the first holding what the next coarser one would: the renderer
    keeps a level until 2.83 texels a pixel, and the mockup, whose uv ran slower than it assumed,
    was in effect a level coarser. Without this far rock and meadow shimmer into noise."""
    levels = _mips(t)
    two = levels[-1]
    two = (two[::2, ::2] + two[1::2, ::2] + two[::2, 1::2] + two[1::2, 1::2]) / 4
    coarser = levels[2:] + [two]
    return [levels[0]] + [np.repeat(np.repeat(c, 2, axis=0), 2, axis=1) for c in coarser]


def _quantise_modulator(m):
    """A modulator of mean 1 as RGB565 whose mean is still 1 after clipping and rounding."""
    px = np.zeros(m.shape[:2], dtype=np.uint16)
    for ch, top, shift in ((0, 31, 11), (1, 63, 5), (2, 31, 0)):
        gain, best, best_err = 1.0, None, math.inf
        for _ in range(12):
            q = np.clip(np.round(m[..., ch] * gain / TEXEL_MAX_MEANS * top), 0, top)
            mean = q.mean() / top * TEXEL_MAX_MEANS
            if abs(mean - 1.0) < best_err:
                best, best_err = q, abs(mean - 1.0)
            if mean == 0:
                break
            gain /= mean
        px |= best.astype(np.uint16) << shift
    return px


def build_tiles():
    """Each tile's five mips (64 .. 4) as one flat RGB565 array, in texture slot order."""
    tiles = []
    for pal, seed, blob in _PALETTES:
        levels = _biased_mips(_pixel_tile(pal, seed, blob))
        packed = [_quantise_modulator(m / m.reshape(-1, 3).mean(axis=0)) for m in levels]
        tiles.append(np.concatenate([p.ravel() for p in packed]))
    return tiles


@functools.cache
def water_colour():
    """The water tile's mean colour, RGB565: what water's vertices carry."""
    pal, seed, blob = _PALETTES[TILE_NAMES.index("water")]
    return int(rgb565(_pixel_tile(pal, seed, blob).reshape(-1, 3).mean(axis=0)))


# ── Sprites ──────────────────────────────────────────────────────────────────
PINE_SIZE, FLOWER_SIZE, TUFT_SIZE = (40, 88), (16, 26), (22, 16)  # width, height


def _pine_sprite(w=PINE_SIZE[0], h=PINE_SIZE[1], seed=0):
    r = np.random.default_rng(seed)
    img = np.zeros((h, w, 4))
    for y in range(h - 10):
        layer = (y % 15) / 15.0
        half = (y / (h - 10)) * (w / 2 - 1) * (0.62 + 0.38 * layer)
        for x in range(w):
            dx = x + 0.5 - w / 2
            if abs(dx) <= half + r.normal(0, 0.8):
                lit = 0.5 + 0.55 * (-dx / max(half, 1)) * 0.6 + 0.24 * layer + r.normal(0, 0.09)
                img[y, x, :3] = np.array([0.10, 0.27, 0.13]) * (0.55 + 0.95 * max(lit, 0.05))
                img[y, x, 3] = 1
    for y in range(h - 12, h):
        for x in range(w // 2 - 2, w // 2 + 2):
            img[y, x] = [0.24, 0.17, 0.11, 1]
    return img


def _flower_sprite(col, seed):
    r = np.random.default_rng(seed)
    w, h = FLOWER_SIZE
    img = np.zeros((h, w, 4))
    for y in range(9, h):
        x = 8 + int(round(1.2 * math.sin(y * 0.4 + seed)))
        img[y, x] = [0.22, 0.46, 0.16, 1]
    for _ in range(2):
        y0 = int(r.integers(14, 22))
        side = int(r.choice([-1, 1]))
        for i in range(4):
            yy, xx = y0 - i // 2, 8 + side * i
            img[yy, xx] = [0.30, 0.55, 0.19, 1]
    c = np.array(col)
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            rr = math.hypot(dx, dy)
            if rr <= 4.2:
                shade = 1.0 if (dx - dy) % 3 else 0.8
                if rr < 1.6:
                    img[5 + dy, 8 + dx] = [0.98, 0.78, 0.2, 1]
                else:
                    img[5 + dy, 8 + dx, :3] = c * shade
                    img[5 + dy, 8 + dx, 3] = 1
    return img


def _tuft_sprite(seed):
    r = np.random.default_rng(seed)
    w, h = TUFT_SIZE
    img = np.zeros((h, w, 4))
    for _ in range(11):
        x = r.uniform(3, w - 4)
        lean = r.uniform(-0.45, 0.45)
        tall = int(r.integers(7, h))
        g = r.uniform(0.75, 1.25)
        for i in range(tall):
            xx = int(x + lean * i)
            if 0 <= xx < w:
                img[h - 1 - i, xx, :3] = np.array([0.30, 0.50, 0.14]) * g * (0.72 + 0.5 * i / tall)
                img[h - 1 - i, xx, 3] = 1
    return img


def _keyed(img):
    px = rgb565(img[..., :3])
    px[px == KEY] = KEY - 1
    px[img[..., 3] <= 0.5] = KEY
    return px


def build_images():
    """Sprite images in slot order, as (height, width) RGB565 arrays: pines, flowers, tufts."""
    imgs = [_pine_sprite(seed=s) for s in range(3)]
    imgs += [_flower_sprite(FLOWER_COLS[i], i + 20) for i in range(4)]
    imgs += [_tuft_sprite(s + 40) for s in range(3)]
    return [_keyed(i) for i in imgs]


# ── Sky ──────────────────────────────────────────────────────────────────────
SKY_W, SKY_H = 1024, 128
SKY_HORIZON_ROW = 120  # the first row below the horizon

_BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16.0 - 0.5


def build_sky(focal):
    """The panorama: the mockup's gradient and clouds round a full turn, joined at the seam.
    The renderer scrolls one texel per pixel and a radian is `focal` pixels, so the 1024 columns
    span 1024 / focal = 4 radians, not 2 pi: the panorama repeats after 4 rad of yaw, and the
    clouds, laid out here round a whole turn, have their bearings squeezed 1.57 times. The shot's
    yaw stays within 0.7 rad, so no repeat shows."""
    rows = np.arange(SKY_H) + 0.5
    cols = np.arange(SKY_W) + 0.5
    e = (SKY_HORIZON_ROW - rows) / focal  # elevation, as a tangent
    t = np.clip(e / 0.42, 0, 1)
    a = np.clip(t * 2, 0, 1)[..., None]
    b = np.clip(t * 2 - 1, 0, 1)[..., None]
    grad = (HORIZON * (1 - a) + MID * a) * (1 - b) + ZENITH * b
    img = np.repeat(grad[:, None, :], SKY_W, axis=1)

    # Clouds on a plane overhead: range 1/e at each bearing, sampled from the mockup's noise.
    cloud_n = fbm(5, 4, 11, size=512)
    theta = cols / SKY_W * 2.0 * math.pi
    er = np.clip(e, 0.004, 2)[:, None]
    u = (np.sin(theta)[None, :] / er * 26).astype(int)
    v = (np.cos(theta)[None, :] / er * 42).astype(int)
    c = cloud_n[np.abs((v % 1022) - 511), np.abs((u % 1022) - 511)]
    # Above the top row the renderer repeats it, so the clouds are gone by then.
    mask = smooth(0.35, 1.3, c) * smooth(0.02, 0.10, er) * (1 - smooth(0.40, 0.46, er)) * 0.85
    tint = np.array([1.0, 0.93, 0.86])
    img = img * (1 - mask[..., None]) + tint * mask[..., None]

    v8 = np.clip(img, 0, 1) * 255.0
    dither = _BAYER[np.ix_(np.arange(SKY_H) % 4, np.arange(SKY_W) % 4)]
    v8 = np.clip(v8 + dither[..., None] * np.array([8.0, 4.0, 8.0]), 0, 255).astype(np.uint16)
    return ((v8[..., 0] >> 3) << 11) | ((v8[..., 1] >> 2) << 5) | (v8[..., 2] >> 3)
