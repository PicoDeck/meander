#!/usr/bin/env python3
"""Draws frames of a baked world.bin in software, by the C API's rules (sdk/native/os.h): Ry(yaw) *
Rx(pitch), depth buckets painted far to near with no depth buffer, a texel times the vertex colour
with the maximum of both meaning x1.5, per-vertex linear fog, keyed sprites centred on their point.
For checking the bake's look and geometry away from the device. Not a timing tool, and colour is
only confirmed on the device.

Usage: preview.py WORLD --frames 0,360,720 --out DIR [--holes] [--jobs N]
--holes paints the background magenta and no sprites, and reports how many magenta pixels have
land above them in their column: holes and cracks, as the land is a height field."""
import argparse
import math
import multiprocessing
import os
import pathlib
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from worldfile import NONE, read_world  # noqa: E402

W = H = 320
BUCKETS = 1024
MIP_RATIO = 2.83
MAGENTA = np.array([255, 0, 255], dtype=np.float32)


def unpack565(c):
    """Host RGB565 to floats in 0..1, channels last."""
    c = np.asarray(c).astype(np.uint32)
    return np.stack((((c >> 11) & 31) / 31.0, ((c >> 5) & 63) / 63.0, (c & 31) / 31.0), axis=-1).astype(np.float32)


class Scene:
    def __init__(self, world):
        self.w = world
        self.g = world.globals
        self.focal = (H / 2) / math.tan(self.g.fov_y / 2)
        self.fog = unpack565(self.g.fog_colour)
        self.tex = [[unpack565(m) for m in t.mips] for t in world.textures]
        self.img = [(unpack565(i.pixels), i.pixels != i.key) for i in world.images]

    def view(self, frame):
        f = self.w.frames[frame]
        cy, sy = math.cos(float(f["yaw"])), math.sin(float(f["yaw"]))
        cp, sp = math.cos(float(f["pitch"])), math.sin(float(f["pitch"]))
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        return (ry @ rx).T, np.array(f["eye"], dtype=float), float(f["yaw"]), float(f["pitch"])

    def sky(self, yaw, pitch):
        px = self.tex[self.g.sky_tex][0]
        height, width = px.shape[:2]
        turn = int(math.floor(yaw * self.focal + 0.5))
        horizon_y = int(math.floor(H / 2 + self.focal * math.tan(pitch) + 0.5))
        rows = np.clip(self.g.sky_horizon_row + np.arange(H) - horizon_y, 0, height - 1)
        cols = (np.arange(W) - turn) & (width - 1)
        return px[np.ix_(rows, cols)].copy()


def bucket_of(znear, zfar, depth):
    t = (depth - znear) / (zfar - znear)
    if t <= 0.0:
        return 0
    if t >= 1.0:
        return BUCKETS - 1
    return int(math.sqrt(t) * (BUCKETS - 1))


def fog_vertices(scene, color, depth):
    t = np.clip((depth - scene.g.fog_near) / (scene.g.fog_far - scene.g.fog_near), 0, 1)[..., None]
    return color + (scene.fog - color) * t


def clip_near(p, znear):
    """A triangle as (view xyz, uv, colour) corners, cut by the near plane: its fan's corners."""
    out = []
    for i in range(3):
        a, b = p[i], p[(i + 1) % 3]
        da, db = -a[0][2] - znear, -b[0][2] - znear
        if da >= 0:
            out.append(a)
        if (da >= 0) != (db >= 0):
            t = da / (da - db)
            out.append(tuple(a[k] + (b[k] - a[k]) * t for k in range(3)))
    return out


def file_mesh(scene, m, V, eye, buckets, stats, holes):
    zn, zf = scene.g.znear, scene.g.zfar
    stats["tris_in"] += m.ntris
    v = (m.xyz.astype(float) - eye) @ V.T
    depth = -v[:, 2]
    color = fog_vertices(scene, unpack565(m.color), depth) if not holes else unpack565(m.color)
    safe = np.maximum(depth, 1e-3)
    sx = W / 2 + v[:, 0] * scene.focal / safe
    sy = H / 2 - v[:, 1] * scene.focal / safe
    idx = m.idx
    d = depth[idx]
    behind = (d < zn).all(axis=1) | (d > zf).all(axis=1)
    cut = (d < zn).any(axis=1) & ~behind
    x, y = sx[idx], sy[idx]
    area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    off = (x.max(axis=1) < 0) | (x.min(axis=1) > W) | (y.max(axis=1) < 0) | (y.min(axis=1) > H)
    keep = ~behind & ~cut & (area < 0) & ~off
    stats["culled"] += int((behind | (~cut & ~keep)).sum())
    for t in np.nonzero(keep)[0]:
        i = idx[t]
        rec = ("t", x[t], y[t], 1 / d[t], m.uv[i], color[i], int(m.tex[t]))
        b = bucket_of(zn, zf, float(d[t].mean()) + m.bias)
        buckets[b].append(rec)
        stats["drawn"] += 1
    for t in np.nonzero(cut)[0]:
        i = idx[t]
        fan = clip_near([(v[j], m.uv[j].astype(float), color[j]) for j in i], zn)
        if len(fan) < 3:
            continue
        pv = np.array([c[0] for c in fan])
        k = scene.focal / -pv[:, 2]
        fx, fy = W / 2 + pv[:, 0] * k, H / 2 - pv[:, 1] * k
        a0 = (fx[1] - fx[0]) * (fy[2] - fy[0]) - (fx[2] - fx[0]) * (fy[1] - fy[0])
        if a0 >= 0:
            continue
        stats["clipped"] += 1
        b = bucket_of(zn, zf, float(np.maximum(d[t], zn).mean()) + m.bias)
        for j in range(1, len(fan) - 1):
            s = [0, j, j + 1]
            buckets[b].append(("t", fx[s], fy[s], -1 / pv[s, 2], np.array([fan[q][1] for q in s]),
                               np.array([fan[q][2] for q in s]), int(m.tex[t])))
            stats["drawn"] += 1


def file_sprites(scene, sprites, V, eye, buckets, stats):
    zn, zf = scene.g.znear, scene.g.zfar
    if len(sprites) == 0:
        return
    p = np.column_stack((sprites["x"], sprites["y"], sprites["z"])).astype(float)
    v = (p - eye) @ V.T
    depth = -v[:, 2]
    for i in range(len(sprites)):
        dp = depth[i]
        if not dp >= zn or dp > zf:
            continue
        slot = int(sprites["slot"][i])
        pix, _ = scene.img[slot]
        k = scene.focal / dp
        h = float(sprites["size"][i]) * k
        w = h * pix.shape[1] / pix.shape[0]
        fx = W / 2 + v[i, 0] * k - 0.5 * w + 0.5
        fy = H / 2 - v[i, 1] * k - 0.5 * h + 0.5
        iw, ih = int(w + 0.5), int(h + 0.5)
        ix, iy = int(math.floor(fx)), int(math.floor(fy))
        if iw < 1 or ih < 1 or ix >= W or iy >= H or ix + iw <= 0 or iy + ih <= 0:
            continue
        ft = (dp - scene.g.fog_near) / (scene.g.fog_far - scene.g.fog_near)
        level = 0 if ft <= 0 else 31 if ft >= 1 else int(ft * 31 + 0.5)
        buckets[bucket_of(zn, zf, dp)].append(("s", ix, iy, iw, ih, slot, level))
        stats["sprites"] += 1


def mip_of(mips, x, y, uv):
    n = len(mips)
    if n == 1:
        return mips[0]
    ex = np.array([x[1] - x[0], x[2] - x[1], x[0] - x[2]])
    ey = np.array([y[1] - y[0], y[2] - y[1], y[0] - y[2]])
    ls = ex * ex + ey * ey
    e = int(ls.argmax())
    p, q = e, (e + 1) % 3
    th, tw = mips[0].shape[:2]
    du, dv = (uv[q][0] - uv[p][0]) * tw, (uv[q][1] - uv[p][1]) * th
    texels = du * du + dv * dv
    limit = ls[e] * MIP_RATIO * MIP_RATIO
    level = 0
    while level < n - 1 and texels >= limit:
        level += 1
        limit *= 4.0
    return mips[level]


def draw_tri(scene, fb, rec, stats, holes):
    _, x, y, iw, uv, col, tex = rec
    x0, x1 = max(int(math.floor(x.min())), 0), min(int(math.ceil(x.max())), W - 1)
    y0, y1 = max(int(math.floor(y.min())), 0), min(int(math.ceil(y.max())), H - 1)
    if x0 > x1 or y0 > y1:
        return
    area = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])
    if abs(area) < 1e-9:
        return
    cols = np.arange(x0, x1 + 1) + 0.5
    rows = np.arange(y0, y1 + 1) + 0.5
    px, py = np.meshgrid(cols, rows)
    w0 = ((x[1] - px) * (y[2] - py) - (x[2] - px) * (y[1] - py)) / area
    w1 = ((x[2] - px) * (y[0] - py) - (x[0] - px) * (y[2] - py)) / area
    w2 = 1.0 - w0 - w1
    # The same pixels whichever triangle owns a shared edge: >= on the ones that matter is close
    # enough here that a hole reported by --holes is the bake's and not this rasteriser's.
    m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
    if not m.any():
        return
    stats["pixels"] += int(m.sum())
    c = w0[m, None] * col[0] + w1[m, None] * col[1] + w2[m, None] * col[2]
    if holes:
        fb[y0:y1 + 1, x0:x1 + 1][m] = c
        return
    mip = mip_of(scene.tex[tex], x, y, uv)
    a0, a1, a2 = w0[m] * iw[0], w1[m] * iw[1], w2[m] * iw[2]
    z = 1 / (a0 + a1 + a2)
    u = (a0 * uv[0][0] + a1 * uv[1][0] + a2 * uv[2][0]) * z
    v = (a0 * uv[0][1] + a1 * uv[1][1] + a2 * uv[2][1]) * z
    th, tw = mip.shape[:2]
    texel = mip[np.floor(v * th).astype(int) & (th - 1), np.floor(u * tw).astype(int) & (tw - 1)]
    fb[y0:y1 + 1, x0:x1 + 1][m] = np.minimum(texel * c * 1.5, 1.0)


def draw_sprite(scene, fb, rec, stats):
    _, ix, iy, iw, ih, slot, level = rec
    pix, opaque = scene.img[slot]
    x0, x1, y0, y1 = max(ix, 0), min(ix + iw, W), max(iy, 0), min(iy + ih, H)
    sx = np.minimum(((np.arange(x0, x1) - ix + 0.5) * pix.shape[1] / iw).astype(int), pix.shape[1] - 1)
    sy = np.minimum(((np.arange(y0, y1) - iy + 0.5) * pix.shape[0] / ih).astype(int), pix.shape[0] - 1)
    m = opaque[np.ix_(sy, sx)]
    stats["pixels"] += (x1 - x0) * (y1 - y0)
    src = pix[np.ix_(sy, sx)][m]
    if level:
        src = src + (scene.fog - src) * (level / 31.0)
    fb[y0:y1, x0:x1][m] = src


def render(scene, frame, holes=False):
    world = scene.w
    V, eye, yaw, pitch = scene.view(frame)
    stats = {"tris_in": 0, "culled": 0, "clipped": 0, "drawn": 0, "sprites": 0, "pixels": 0}
    buckets = [[] for _ in range(BUCKETS)]
    fb = np.tile(MAGENTA / 255.0, (H, W, 1)) if holes else scene.sky(yaw, pitch)
    for e in world.segment_entries(int(world.frames[frame]["segment"])):
        if e["mesh"] != NONE:
            file_mesh(scene, world.meshes[int(e["mesh"])], V, eye, buckets, stats, holes)
        if e["batch"] != NONE and not holes:
            file_sprites(scene, world.batch_sprites(int(e["batch"]), int(e["count"])), V, eye, buckets, stats)
    for b in range(BUCKETS - 1, -1, -1):
        for rec in buckets[b]:
            if rec[0] == "t":
                draw_tri(scene, fb, rec, stats, holes)
            else:
                draw_sprite(scene, fb, rec, stats)
    image = (np.clip(fb, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    if holes:
        magenta = (image[..., 0] == 255) & (image[..., 1] == 0) & (image[..., 2] == 255)
        land_above = np.logical_or.accumulate(~magenta, axis=0)
        stats["holes"] = int((magenta & land_above).sum())
    return image, stats


_scene = None


def _init(path):
    global _scene
    _scene = Scene(read_world(path))


def _job(args):
    frame, out, holes = args
    image, stats = render(_scene, frame, holes)
    name = f"frame{frame:04d}{'_holes' if holes else ''}.png"
    Image.fromarray(image).save(pathlib.Path(out) / name)
    return frame, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("world")
    ap.add_argument("--frames", required=True, help="comma-separated frame numbers")
    ap.add_argument("--out", required=True)
    ap.add_argument("--holes", action="store_true")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    args = ap.parse_args()
    pathlib.Path(args.out).mkdir(parents=True, exist_ok=True)
    frames = [int(f) for f in args.frames.split(",")]
    with multiprocessing.get_context("fork").Pool(args.jobs, _init, (args.world,)) as pool:
        for frame, stats in pool.imap(_job, [(f, args.out, args.holes) for f in frames]):
            print(frame, " ".join(f"{k}={v}" for k, v in stats.items()))


if __name__ == "__main__":
    main()
