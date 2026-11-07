"""The generated art, as the world build reads it: tools/assets/manifest.json names every source
file (PixelLab PNGs, Tripo3D models) with its sha256, and the baked rocks mesh_bake.py made from
the models. art.py turns the PNGs into sprites and tile modulators; chunks.py places the rocks."""
import hashlib
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "world"))

import art  # noqa: E402
import worldfile  # noqa: E402
from worldfile import (FLOWER_KINDS, FLOWER_LEVELS, FLOWER_SLOTS, PINE_LEVELS, PINE_SLOTS, PINE_VARIANTS,  # noqa: E402
                       TUFT_LEVELS, TUFT_SLOTS, TUFT_VARIANTS)

MANIFEST = ROOT / "tools" / "assets" / "manifest.json"
NEAR_FLOWER_MAX = (48, 64)  # width, height: the finest flower level
TREE_MAX = (64, 128)
ROCK_MAX_TRIS = 300
TILE_MIPS = 5


@pytest.fixture(scope="module")
def manifest():
    return json.loads(MANIFEST.read_text())


@pytest.fixture(scope="module")
def images():
    return art.build_images()


def _files(node):
    """Every {"file": ..., "sha256": ...} in the manifest, wherever it is."""
    if isinstance(node, dict):
        if "file" in node:
            yield node
        for v in node.values():
            yield from _files(v)
    elif isinstance(node, list):
        for v in node:
            yield from _files(v)


def test_manifest_files_exist(manifest):
    entries = list(_files(manifest))
    assert len(entries) >= 6 + 4 + 3 + 3 + 8, "the manifest lists too little: tiles, flowers, pines, tufts, rocks"
    for e in entries:
        path = ROOT / e["file"]
        assert path.is_file(), e["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == e["sha256"], f"{e['file']} changed since the manifest"
    for kind in ("tiles", "pines", "flowers", "tufts", "rocks"):
        assert manifest[kind], kind


def test_sprite_sizes(images):
    """Flowers at three levels, the finest at most 48 x 64, then half that, then about 8 x 12;
    pines at two, at most 64 x 128; tufts at two. A sprite's levels keep its shape (the renderer
    sizes a sprite by its image's aspect: the smallest within 5%, being whole pixels), and no opaque
    pixel is the key colour."""
    assert len(images) == TUFT_SLOTS.stop
    assert len(PINE_SLOTS) == PINE_VARIANTS * PINE_LEVELS and PINE_LEVELS == 2
    assert len(FLOWER_SLOTS) == FLOWER_KINDS * FLOWER_LEVELS and FLOWER_KINDS >= 4 and FLOWER_LEVELS == 3
    assert len(TUFT_SLOTS) == TUFT_VARIANTS * TUFT_LEVELS

    def levels(slots, variant, count):
        return [images[slots.start + variant * count + k] for k in range(count)]

    for kind in range(FLOWER_KINDS):
        lv = levels(FLOWER_SLOTS, kind, FLOWER_LEVELS)
        h, w = lv[0].shape
        assert w <= NEAR_FLOWER_MAX[0] and h <= NEAR_FLOWER_MAX[1] and h >= 40, (kind, w, h)
        assert lv[1].shape == (h // 2, w // 2) and 11 <= lv[2].shape[0] <= 13 and 6 <= lv[2].shape[1] <= 10, \
            (kind, [im.shape for im in lv])
    for variant in range(PINE_VARIANTS):
        lv = levels(PINE_SLOTS, variant, PINE_LEVELS)
        h, w = lv[0].shape
        assert w <= TREE_MAX[0] and h <= TREE_MAX[1] and h >= 80, (variant, w, h)
        assert lv[1].shape == (h // 2, w // 2)
    for variant in range(TUFT_VARIANTS):
        lv = levels(TUFT_SLOTS, variant, TUFT_LEVELS)
        assert lv[1].shape == (lv[0].shape[0] // 2, lv[0].shape[1] // 2)
    for slots, count, variants in ((PINE_SLOTS, PINE_LEVELS, PINE_VARIANTS), (FLOWER_SLOTS, FLOWER_LEVELS, FLOWER_KINDS),
                                   (TUFT_SLOTS, TUFT_LEVELS, TUFT_VARIANTS)):
        for variant in range(variants):
            lv = levels(slots, variant, count)
            aspect = lv[0].shape[1] / lv[0].shape[0]
            for k, im in enumerate(lv):
                assert im.shape[1] / im.shape[0] == pytest.approx(aspect, rel=0.05 if k == 2 else 1e-9)
                assert im.shape[0] < lv[0].shape[0] or im is lv[0]
    for i, im in enumerate(images):
        opaque = im != art.KEY
        assert opaque.any() and not opaque.all(), f"image {i}: nothing keyed, or nothing opaque"
        assert (im[opaque] != art.KEY).all()


def test_tile_modulators():
    """Each land and water tile, 64 x 64 with its five mips: every level's mean is 1.0 after the
    x1.5 of a texel at its maximum, channel by channel, so no tile shifts the world's brightness."""
    tiles = art.build_tiles()
    assert len(tiles) == len(art.TILE_NAMES) == 6
    for name, flat in zip(art.TILE_NAMES, tiles):
        off = 0
        for k in range(TILE_MIPS):
            side = 64 >> k
            mip = flat[off:off + side * side]
            off += side * side
            for top, shift, mask in ((31, 11, 31), (63, 5, 63), (31, 0, 31)):
                mean = ((mip >> shift) & mask).astype(float).mean() / top * art.TEXEL_MAX_MEANS
                assert mean == pytest.approx(1.0, abs=0.02), (name, k, shift, mean)
            # Some pattern left at every level but the last, the 2 x 2 shown at 4 x 4 (art._biased_mips);
            # snow's is faint (a modulator of little contrast) and quantises to few values when coarse.
            if k < TILE_MIPS - 1:
                assert len(np.unique(mip)) > (8 if k == 0 else 1), f"{name}, level {k}: flat, no detail left"
        assert off == len(flat), name


def test_rock_budget(manifest):
    """Every baked rock at every level of detail is at most 300 triangles, each level fewer than
    the last, closed enough to face outwards, and standing on its base (y from 0 up)."""
    assert len(manifest["rocks"]) == 8
    assert sum(r["kind"] == "boulder" for r in manifest["rocks"]) == 2
    for rock in manifest["rocks"]:
        baked = np.load(ROOT / rock["baked"]["file"])
        tris = [int(baked[f"idx{k}"].shape[0]) for k in range(int(baked["lods"]))]
        assert tris[0] <= ROCK_MAX_TRIS, (rock["name"], tris)
        assert all(a > b for a, b in zip(tris, tris[1:])), (rock["name"], tris)
        for k in range(len(tris)):
            xyz = baked[f"xyz{k}"].astype(float)
            idx = baked[f"idx{k}"].astype(int)
            assert idx.max() < len(xyz) and len(baked[f"albedo{k}"]) == len(xyz)
            assert xyz[:, 1].min() == pytest.approx(0.0, abs=1e-4)
            a, b, c = xyz[idx[:, 0]], xyz[idx[:, 1]], xyz[idx[:, 2]]
            n = np.cross(b - a, c - a)
            out = ((a + b + c) / 3 - xyz.mean(axis=0))
            assert (np.einsum("ij,ij->i", n, out) > 0).mean() > 0.9, (rock["name"], k, "faces inwards")
