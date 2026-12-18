"""The art: tile modulators and sprite images made from PixelLab's PNGs, which
tools/assets/manifest.json names (assets/prompts.md has how each was made), and the sky
panorama, procedural from the mockup's seeds.

Every tile is a modulator: a texel times the vertex colour, which carries the colour itself. The
C API takes a texel at its maximum times a vertex colour at its maximum as x1.5, so a modulator's
mean belongs at 2/3 of the maximum, or the whole world shifts in brightness. Only vertex colours
are fogged, so water's colour is in its vertices too (water_colour), or far water would stay as
saturated as near water. A tile's PNG is made to repeat (_seamless) and its contrast set to the
manifest's, then divided by its mean, channel by channel: what is left is its pattern.

A sprite's PNG is cut to what it draws, evened to whole pairs of pixels (a row added at the top, a
column at the right), so that it stands on its bottom row (a sprite stands on its point's ground,
centred size / 2 above it) and fills its box, as no pixel of the box is free to draw; then made at
each of its kind's levels, finest first: that image, then halves (flowers' last level 12 rows or
so, about 8 x 12). Where the alpha is under half the pixel is the key colour, KEY, which no opaque
pixel may be."""
import functools
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from terrain import fbm, smooth

ROOT = Path(__file__).resolve().parent.parent.parent
MANIFEST = ROOT / "tools" / "assets" / "manifest.json"
KEY = 0xF81F
TILE_NAMES = ("meadow", "forest", "rock", "snow", "sand", "water")
TEXEL_MAX_MEANS = 1.5  # a texel at its maximum times a vertex colour at its maximum
TILE_SIDE = 64

FOG = np.array([0.76, 0.78, 0.82])
HORIZON = np.array([0.99, 0.82, 0.62])
MID = np.array([0.66, 0.76, 0.88])
ZENITH = np.array([0.22, 0.40, 0.72])

# Sprite kinds in image slot order (worldfile.py's PINE_SLOTS, FLOWER_SLOTS, TUFT_SLOTS), as
# chunks.py numbers them (TREE, FLOWER, TUFT): the manifest's list, the levels after the first a
# batch may be drawn at (visibility.sprite_level), and smaller ones after those that only the app
# draws, sprite by sprite (run.c). A level is "half" (of the level before), or a height in rows (the
# width the nearest to the image's shape, of rows - 1 to rows + 1). Pines have a quarter too: most
# of a valley's trees stand far off, a few pixels wide, and a smaller image there reads fewer of
# its lines (Task 14c). The app's levels are for sprites far beyond their batch's nearest point: one
# drawn from an image much taller than it shows samples a different few of its texels as it moves
# and grows, and twinkles; one of about its own height is each pixel's mean colour, and holds still.
SPRITE_KINDS = (
    ("pines", ("half", "half"), (12, 6)),
    ("flowers", ("half", 12), (6, 3)),
    ("tufts", ("half",), (6, 3)),
)
ALPHA_LEVEL = 0.4  # coverage at which a smaller level's pixel is drawn: thin stems survive a halving


@functools.cache
def manifest():
    return json.loads(MANIFEST.read_text())


def rgb565(col):
    """Host-order RGB565 of colours in 0..1, nearest."""
    c = np.clip(col, 0, 1)
    r = (c[..., 0] * 31 + 0.5).astype(np.uint16)
    g = (c[..., 1] * 63 + 0.5).astype(np.uint16)
    b = (c[..., 2] * 31 + 0.5).astype(np.uint16)
    return (r << 11) | (g << 5) | b


def _load(entry, mode):
    return np.asarray(Image.open(ROOT / entry["file"]).convert(mode), dtype=np.float64) / 255.0


# ── Tiles ────────────────────────────────────────────────────────────────────


def _seamless(t):
    """The tile made to repeat: blended with itself moved half a tile each way, the moved copy
    weighing most at the edges, where its own middle (which repeats) lies."""
    n = t.shape[0]
    ramp = 1.0 - np.abs(np.arange(n) + 0.5 - n / 2) / (n / 2)
    w = (ramp[:, None] * ramp[None, :])[..., None]
    moved = np.roll(t, (n // 2, n // 2), axis=(0, 1))
    return t * w + moved * (1 - w)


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


LUMA = np.array([0.30, 0.59, 0.11])


@functools.cache
def _tile_source(name):
    """A tile's PNG, inside its frame and at 64 x 64, made to repeat, its contrast set so that as a modulator (divided by its mean)
    its brightness varies by the manifest's `detail` (a standard deviation): how strongly the
    pattern shows over the vertex colours. The placeholder's ran from 0.04 (snow) to 0.21 (forest)."""
    entry = manifest()["tiles"][name]
    img = Image.open(ROOT / entry["file"]).convert("RGB")
    # PixelLab framed its textures: `inset` pixels each side are the frame, not the texture.
    inset = int(entry.get("inset", 0))
    img = img.crop((inset, inset, img.width - inset, img.height - inset))
    if img.size != (TILE_SIDE, TILE_SIDE):
        img = img.resize((TILE_SIDE, TILE_SIDE), Image.Resampling.BICUBIC)
    t = _seamless(np.asarray(img, dtype=np.float64) / 255.0)
    mean = t.reshape(-1, 3).mean(axis=0)
    spread = float(((t / mean) @ LUMA).std())
    return mean + (t - mean) * (float(entry["detail"]) / max(spread, 1e-6))


def build_tiles():
    """Each tile's five mips (64 .. 4) as one flat RGB565 array, in texture slot order."""
    tiles = []
    for name in TILE_NAMES:
        levels = _biased_mips(np.clip(_tile_source(name), 0.0, None))
        packed = [_quantise_modulator(m / m.reshape(-1, 3).mean(axis=0)) for m in levels]
        tiles.append(np.concatenate([p.ravel() for p in packed]))
    return tiles


@functools.cache
def water_colour():
    """The water tile's mean colour, RGB565: what water's vertices carry."""
    entry = manifest()["tiles"]["water"]
    col = entry.get("colour")
    if col is None:
        col = _tile_source("water").reshape(-1, 3).mean(axis=0)
    return int(rgb565(np.array(col, dtype=float)))


# ── Sprites ──────────────────────────────────────────────────────────────────


def _cut(rgba):
    """What the image draws (alpha over half), cut out, a row added at the top and a column at the
    right where they are odd, so that a halving is exact."""
    drawn = rgba[..., 3] > 0.5
    rows, cols = np.nonzero(drawn.any(axis=1))[0], np.nonzero(drawn.any(axis=0))[0]
    cut = rgba[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    h, w = cut.shape[0] + cut.shape[0] % 2, cut.shape[1] + cut.shape[1] % 2
    out = np.zeros((h, w, 4))
    out[h - cut.shape[0]:, :cut.shape[1]] = cut
    out[..., 3] = (out[..., 3] > 0.5).astype(float)
    return out


def _small_size(first, rows):
    """(width, height) of a small level about `rows` tall: of rows - 1 .. rows + 1, the one whose
    whole width keeps the image's shape best."""
    aspect = first.shape[1] / first.shape[0]
    best = min(((max(1, round(h * aspect)), h) for h in (rows - 1, rows, rows + 1)),
               key=lambda wh: (abs(wh[0] / wh[1] / aspect - 1), abs(wh[1] - rows)))
    return best


def _resample(rgba, w, h, dominant=False):
    """A smaller level: each pixel the alpha-weighted mean colour of what it covers, drawn where
    the covered area is at least ALPHA_LEVEL drawn. With `dominant`, the mean of only the colours
    nearest the one that covers most of it (in bins of 1/8 a channel): a few pixels of a daisy stay
    white and yellow, where the mean of petals, heart and stem is a pale blur."""
    a = rgba[..., 3:4]
    pre = np.concatenate((rgba[..., :3] * a, a), axis=-1)
    sy, sx = rgba.shape[0] / h, rgba.shape[1] / w
    out = np.zeros((h, w, 4))
    for y in range(h):
        for x in range(w):
            y0, y1 = y * sy, min((y + 1) * sy, rgba.shape[0])
            x0, x1 = x * sx, min((x + 1) * sx, rgba.shape[1])
            iy = np.arange(int(math.floor(y0)), int(math.ceil(y1)))
            ix = np.arange(int(math.floor(x0)), int(math.ceil(x1)))
            wy = np.minimum(iy + 1, y1) - np.maximum(iy, y0)
            wx = np.minimum(ix + 1, x1) - np.maximum(ix, x0)
            wgt = wy[:, None] * wx[None, :]
            block = pre[np.ix_(iy, ix)]
            cover = (block[..., 3] * wgt).sum() / wgt.sum()
            if cover >= ALPHA_LEVEL:
                aw = block[..., 3] * wgt
                if dominant:
                    col = np.where(block[..., 3:4] > 0, block[..., :3] / np.maximum(block[..., 3:4], 1e-9), 0.0)
                    bins = np.minimum((col * 8).astype(int), 7)
                    key = (bins[..., 0] * 64 + bins[..., 1] * 8 + bins[..., 2]).ravel()
                    votes = np.bincount(key, weights=aw.ravel(), minlength=512)
                    aw = aw * (key.reshape(aw.shape) == int(np.argmax(votes)))
                    out[y, x, :3] = (col * aw[..., None]).sum(axis=(0, 1)) / aw.sum()
                else:
                    out[y, x, :3] = (block[..., :3] * wgt[..., None]).sum(axis=(0, 1)) / aw.sum()
                out[y, x, 3] = 1.0
    return out


def _keyed(rgba):
    px = rgb565(rgba[..., :3])
    px[px == KEY] = KEY - 1
    px[rgba[..., 3] <= 0.5] = KEY
    return px


@functools.cache
def _sprite_levels():
    """Every sprite image in slot order as RGBA floats, and per kind its levels' heights."""
    images, heights = [], []
    for name, levels, small in SPRITE_KINDS:
        tallest = [0] * (len(levels) + 1)
        for entry in manifest()[name]:
            first = _cut(_load(entry, "RGBA"))
            # A manifest's `tint` scales the colour, channel by channel: what PixelLab drew, set to
            # the world's light (its tufts came out greyer than the meadow they stand in).
            first[..., :3] = np.clip(first[..., :3] * np.array(entry.get("tint", (1.0, 1.0, 1.0))), 0.0, 1.0)
            made = [first]
            for k, lv in enumerate(levels + small):
                w, h = (made[-1].shape[1] // 2, made[-1].shape[0] // 2) if lv == "half" else _small_size(first, lv)
                made.append(_resample(first, w, h, dominant=k >= len(levels)))
            images.extend(made)
            tallest = [max(t, m.shape[0]) for t, m in zip(tallest, made)]
        heights.append(tuple(tallest))
    return images, tuple(heights)


def build_images():
    """Sprite images in slot order, as (height, width) RGB565 arrays: pines, flowers, tufts, each
    variant at its levels."""
    return [_keyed(im) for im in _sprite_levels()[0]]


def coarser_levels():
    """Per slot, how many smaller levels of the same variant follow it: a variant's level k has
    levels - 1 - k (worldfile.py's images[] record keeps it)."""
    out = []
    for name, levels, small in SPRITE_KINDS:
        for _ in manifest()[name]:
            out.extend(range(len(levels) + len(small), -1, -1))
    return out


# Per slot, an image's width over its height: where a sprite's box lands on screen.
ASPECT = np.array([im.shape[1] / im.shape[0] for im in _sprite_levels()[0]])
# Per kind (TREE, FLOWER, TUFT), the image heights of the levels a batch may be drawn at, the
# tallest of its variants: what a batch's level is chosen by (visibility.py).
LEVEL_HEIGHTS = _sprite_levels()[1]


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
