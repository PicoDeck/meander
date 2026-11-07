"""The world's geometry and props, as pieces the visibility pass can pick from.

Terrain is a tree of square chunks over the map: a level's chunk gives way to the finer level's
chunks that cover the same ground when the camera comes near (LEVELS). Which chunks a frame draws
never overlap. A chunk's surface mesh is separate from its skirts: a skirt hangs from one side,
only where the neighbour is at another level and only for a camera that can see it, so most
frames draw few of them. River water is strips of two sorts (see WATER_LEVELS), and props are
binned into square cells with one batch per kind, so each kind thins on its own.

Coordinates are the mockup's (z along the valley) until a mesh or sprite array is produced, whose
z is negated for the C API (see worldfile.py).
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

import art
from art import rgb565
from path import FOCAL, camera_axes
from terrain import CELL, N, SKY_COL, SUN, SUN_COL, WORLD, X0, Z0, river_x, sample
from worldfile import (FLOWER_KINDS, FLOWER_LEVELS, FLOWER_SLOTS, MESH_LAND, MESH_ROCK, MESH_SKIRT, MESH_WATER,
                       PINE_LEVELS, PINE_SLOTS, PINE_VARIANTS, SPRITE_DT, TEX_FOREST, TEX_ROCK, TEX_SNOW, TEX_WATER,
                       TUFT_LEVELS, TUFT_SLOTS, TUFT_VARIANTS, image_slot)

# ── Terrain levels ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Level:
    spacing: float  # metres between grid vertices
    size: float  # a chunk's side, metres
    split: float  # a chunk nearer the camera than this gives way to the next finer level's


# 6 x 6 cells at every level. The tree's shape sets the triangle budget: see the ledger.
LEVELS = (
    Level(2.0, 12.0, 0.0),
    Level(4.0, 24.0, 24.0),
    Level(8.0, 48.0, 48.0),
    Level(16.0, 96.0, 96.0),
    Level(32.0, 192.0, 192.0),
)
TOP_LEVEL = len(LEVELS) - 1
# Levels below this are fine enough to hold the river's shape: their land is cut off at the water.
# Coarser land has no shoreline of its own, and lies at the water's level where it dips below it.
SHORE_LEVELS = 2

UV_REPEAT = 4.0  # metres of ground to a tile, as in the mockup
SKIRT_MARGIN = 0.3  # how far below the neighbour's surface a skirt reaches
SKIRT_MIN_DEPTH = 0.5
WATER_FLOOR = -0.05  # a skirt stops here: below the water it would paint over the river
COLOUR_BLUR = 0.12  # of a level's spacing
POND_RAISE = 0.02  # land beyond the near water's reach stays above the plane: nothing fills a pond



@dataclass
class MeshData:
    xyz: np.ndarray  # n x 3 float32, in the API's space
    uv: np.ndarray  # n x 2 float32
    color: np.ndarray  # n uint16
    idx: np.ndarray  # t x 3 uint16
    tex: np.ndarray  # t uint8
    flags: np.ndarray  # t uint8
    kind: int = MESH_LAND
    level: int = 0
    bias: float = 0.0


def children(key):
    """The finer level's chunks covering the same ground, inside the map."""
    level, ix, iz = key
    finer = LEVELS[level - 1]
    ratio = int(round(LEVELS[level].size / finer.size))
    count = chunks_per_side(level - 1)
    return [(level - 1, jx, jz)
            for jz in range(iz * ratio, (iz + 1) * ratio) if jz < count
            for jx in range(ix * ratio, (ix + 1) * ratio) if jx < count]


def chunks_per_side(level):
    return int(np.ceil(WORLD / LEVELS[level].size))


def chunk_rect(key):
    """x0, x1, z0, z1, cut at the map's edge."""
    level, ix, iz = key
    size = LEVELS[level].size
    return (X0 + ix * size, min(X0 + (ix + 1) * size, X0 + WORLD),
            Z0 + iz * size, min(Z0 + (iz + 1) * size, Z0 + WORLD))


def _grid_axis(lo, hi, g):
    return lo + g * np.arange(int(round((hi - lo) / g)) + 1)


def _flip_z(x, y, z):
    return np.column_stack((x, y, -np.asarray(z))).astype(np.float32)


def _shift_uv(uv):
    """Whole repeats off, per mesh: the same texels, with floats that stay precise."""
    return (uv - np.floor(uv.min(axis=0))).astype(np.float32)


class TerrainMeshes:
    """Builds chunk meshes from the terrain, and answers what the visibility pass asks of them."""

    def __init__(self, terrain):
        self.t = terrain
        # A coarse level's vertices see a slightly blurred map, so that a stray bright texel can't
        # colour a whole 32 m triangle. Not much more: the mountains' look is their contrast.
        self._colours = []
        for lvl in LEVELS:
            sigma = COLOUR_BLUR * lvl.spacing / CELL if lvl.spacing > LEVELS[0].spacing else 0.0
            self._colours.append(gaussian_filter(terrain.vertex_col, (sigma, sigma, 0)) if sigma else terrain.vertex_col)
        # Past what the near water covers, a low spot would be a hole in the land.
        half = WATER_LEVELS[0].half_width - 1.0
        self._shore_map = np.where(terrain.d > half, np.maximum(terrain.height, POND_RAISE), terrain.height)
        self.bounds = [self._level_bounds(k) for k in range(len(LEVELS))]
        self._has_surface = {}

    def _level_bounds(self, level):
        """Per chunk of a level, in key order (iz * per side + ix): x0, x1, y0, y1, z0, z1."""
        g = LEVELS[level].spacing
        count = chunks_per_side(level)
        cells = int(round(LEVELS[level].size / g))
        xs = _grid_axis(X0, X0 + WORLD, g)
        zs = _grid_axis(Z0, Z0 + WORLD, g)
        gx, gz = np.meshgrid(xs, zs)
        h = self.t.height_at(gx, gz)
        out = np.zeros((count * count, 6))
        for iz in range(count):
            for ix in range(count):
                i0, j0 = ix * cells, iz * cells
                block = h[j0:j0 + cells + 1, i0:i0 + cells + 1]
                x0, x1, z0, z1 = chunk_rect((level, ix, iz))
                out[iz * count + ix] = (x0, x1, block.min(), block.max(), z0, z1)
        return out

    def _land(self, level, x, z):
        """The land a level's mesh follows."""
        if level < SHORE_LEVELS:
            return sample(self._shore_map, x, z)
        return np.maximum(self.t.height_at(x, z), 0.0)

    def has_surface(self, key):
        """False when all of the chunk is under the water."""
        got = self._has_surface.get(key)
        if got is None:
            got = bool(self.bounds[key[0]][key[2] * chunks_per_side(key[0]) + key[1]][3] >= 0.0)
            if got:
                got = self.surface(key) is not None
            self._has_surface[key] = got
        return got

    def surface(self, key):
        """A chunk's surface, cut off at the water. A vertex carries one uv, and the materials are
        mapped three ways, so a vertex between two of them is two."""
        level = key[0]
        g = LEVELS[level].spacing
        x0, x1, z0, z1 = chunk_rect(key)
        xs, zs = _grid_axis(x0, x1, g), _grid_axis(z0, z1, g)
        gx, gz = np.meshgrid(xs, zs)
        nx, nz = len(xs) - 1, len(zs) - 1
        jj, ii = np.mgrid[0:nz, 0:nx]
        a = (jj * (nx + 1) + ii).ravel()
        b, c, d = a + 1, a + nx + 2, a + nx + 1
        # In order, these run counter-clockwise from above once z is negated.
        tris = np.vstack((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
        fx, fz = gx.ravel(), gz.ravel()
        if level < SHORE_LEVELS:
            tris, fx, fz, fh = _clip_at_water(tris, fx, fz, self._land(level, fx, fz))
        else:
            # Under the water and inside the far water's strip: left out. A dip outside it stays,
            # at the water's level, or it would be a hole.
            raw = self.t.height_at(fx, fz)
            over_bed = (raw[tris] < 0.0).all(axis=1) & (sample(self.t.d, fx, fz)[tris] < RIBBON_COVERS).all(axis=1)
            tris = tris[~over_bed]
            fh = np.maximum(raw, 0.0)
        if len(tris) == 0:
            return None
        material = self.t.material_at(fx[tris].mean(axis=1), fz[tris].mean(axis=1))
        uv_class = np.select([material == TEX_ROCK, (material == TEX_FOREST) | (material == TEX_SNOW)], [1, 2], 0)
        keys = tris * 3 + uv_class[:, None]
        unique, inverse = np.unique(keys, return_inverse=True)
        inverse = inverse.reshape(tris.shape)
        vid, vclass = unique // 3, unique % 3
        vx, vy, vz = fx[vid], fh[vid], fz[vid]
        uv = np.where(
            (vclass == 1)[:, None],
            np.column_stack(((vx + vz) / UV_REPEAT / 2, vy / UV_REPEAT / 2)),
            np.column_stack((vx, vz)) / UV_REPEAT / np.where(vclass == 2, 3.0, 1.0)[:, None],
        )
        col = np.stack([sample(self._colours[level][..., i], vx, vz) for i in range(3)], axis=-1)
        return MeshData(
            xyz=_flip_z(vx, vy, vz),
            uv=_shift_uv(uv),
            color=rgb565(col),
            idx=inverse.astype(np.uint16),
            tex=material.astype(np.uint8),
            flags=np.zeros(len(tris), dtype=np.uint8),
            kind=MESH_LAND,
            level=level,
        )

    def side_line(self, key, side):
        """Along a chunk's side: the positions of its vertices and the surface's height at each."""
        g = LEVELS[key[0]].spacing
        x0, x1, z0, z1 = chunk_rect(key)
        if side in ("x0", "x1"):
            s = _grid_axis(z0, z1, g)
            x = np.full_like(s, x0 if side == "x0" else x1)
            return s, self._land(key[0], x, s)
        s = _grid_axis(x0, x1, g)
        z = np.full_like(s, z0 if side == "z0" else z1)
        return s, self._land(key[0], s, z)

    def skirt(self, key, side, neighbours):
        """The skirt on one side of a chunk, hanging far enough to meet each neighbour it was
        ever drawn beside: at each vertex, below the lowest any of them comes in the spans either
        side of it, so that the straight line between two vertices stays below them all."""
        s, top = self.side_line(key, side)
        lowest = top - SKIRT_MIN_DEPTH
        for other in neighbours:
            os, oh = self.side_line(other, _facing(side))
            for i in range(len(s)):
                lo, hi = s[max(i - 1, 0)], s[min(i + 1, len(s) - 1)]
                if hi <= os[0] or lo >= os[-1]:
                    continue
                inner = oh[(os > lo) & (os < hi)]
                ends = np.interp([max(lo, os[0]), min(hi, os[-1])], os, oh)
                lowest[i] = min(lowest[i], inner.min(initial=np.inf), ends.min())
        top = np.maximum(top, WATER_FLOOR)
        bottom = np.minimum(np.maximum(lowest - SKIRT_MARGIN, WATER_FLOOR), top)

        x0, x1, z0, z1 = chunk_rect(key)
        if side in ("x0", "x1"):
            x, z = np.full_like(s, x0 if side == "x0" else x1), s
        else:
            x, z = s, np.full_like(s, z0 if side == "z0" else z1)
        count = len(s)
        vx = np.concatenate((x, x))
        vz = np.concatenate((z, z))
        vy = np.concatenate((top, bottom))
        spans = np.arange(count - 1)
        t0, t1, b0, b1 = spans, spans + 1, spans + count, spans + count + 1
        tris = np.vstack((np.column_stack((t0, t1, b1)), np.column_stack((t0, b1, b0))))
        # A span with its top at the water has no height left: no triangle.
        tris = tris[vy[tris].max(axis=1) >= 0.0]
        area = _area_normals(vx, vy, vz, tris)
        tris = tris[np.linalg.norm(area, axis=1) > 1e-6]
        if len(tris) == 0:
            return None
        # Facing out of the chunk. The side's outward direction, in the API's space (z negated).
        outward = {"x0": (-1, 0, 0), "x1": (1, 0, 0), "z0": (0, 0, 1), "z1": (0, 0, -1)}[side]
        area = _area_normals(vx, vy, vz, tris)
        flip = (area @ np.array(outward, dtype=float)) < 0
        tris[flip] = tris[flip][:, ::-1]
        used, inverse = np.unique(tris, return_inverse=True)
        inverse = inverse.reshape(tris.shape)
        vx, vy, vz = vx[used], vy[used], vz[used]
        col = np.stack([sample(self._colours[key[0]][..., i], vx, vz) for i in range(3)], axis=-1)
        cx = vx[inverse].mean(axis=1)
        cz = vz[inverse].mean(axis=1)
        return MeshData(
            xyz=_flip_z(vx, vy, vz),
            uv=_shift_uv(np.column_stack(((vx + vz) / UV_REPEAT / 2, vy / UV_REPEAT / 2))),
            color=rgb565(col),
            idx=inverse.astype(np.uint16),
            tex=self.t.material_at(cx, cz).astype(np.uint8),
            flags=np.zeros(len(tris), dtype=np.uint8),
            kind=MESH_SKIRT,
            level=key[0],
        )


def _clip_at_water(tris, x, z, h):
    """The triangles' parts above the water plane, and the vertices with the new ones added: the
    shoreline is then the land's own, where the mockup's depth buffer put it, with nothing below
    the plane to paint over the water or the reflection."""
    x, z, h = list(x), list(z), list(h)
    cuts = {}
    out = []

    def cut(p, q):
        edge = (min(p, q), max(p, q))
        if edge not in cuts:
            t = h[edge[0]] / (h[edge[0]] - h[edge[1]])
            cuts[edge] = len(x)
            x.append(x[edge[0]] + (x[edge[1]] - x[edge[0]]) * t)
            z.append(z[edge[0]] + (z[edge[1]] - z[edge[0]]) * t)
            h.append(0.0)
        return cuts[edge]

    for tri in tris.tolist():
        above = [h[v] >= 0.0 for v in tri]
        if all(above):
            out.append(tri)
        elif any(above):
            poly = []
            for k in range(3):
                p, q = tri[k], tri[(k + 1) % 3]
                if above[k]:
                    poly.append(p)
                if above[k] != above[(k + 1) % 3]:
                    poly.append(cut(p, q))
            out.extend([poly[0], poly[i], poly[i + 1]] for i in range(1, len(poly) - 1))
    return np.array(out, dtype=np.int64).reshape(-1, 3), np.array(x), np.array(z), np.array(h)


def _facing(side):
    return {"x0": "x1", "x1": "x0", "z0": "z1", "z1": "z0"}[side]


def _area_normals(vx, vy, vz, tris):
    """Each triangle's normal, unnormalised, in the API's space (z negated)."""
    p = np.column_stack((vx, vy, -vz)).astype(float)
    a, b, c = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
    return np.cross(b - a, c - a)


# ── Water ───────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class WaterLevel:
    length: float  # metres of river to a mesh
    row: float  # metres between its cross-sections
    half_width: float  # either side of the river's line
    split: float  # nearer than this it gives way to the next finer level (ribbons only)
    bias: float  # drawMesh's: see below


# Two sorts of water, as flat strips. Nothing standing above the water can be covered by water
# further from the eye, so water can be painted before everything else, and the "near" strip is:
# its bias files it behind the whole world, and it runs wide, for the land's own shoreline to cut.
# That is what land fine enough to have a shoreline draws over. Coarser land has none and would
# cover the river, so "ribbons" lie over it, sorted in with the land but a little nearer than they
# are, as wide as the river.
WATER_NEAR = 0
WATER_RIBBON_FIRST = 1
WATER_LEVELS = (
    WaterLevel(24.0, 8.0, 12.0, 0.0, 2000.0),
    WaterLevel(48.0, 8.0, 8.5, 0.0, -10.0),
    WaterLevel(96.0, 16.0, 9.0, 192.0, -30.0),
)
WATER_TOP = len(WATER_LEVELS) - 1
RIBBON_COVERS = 8.0  # metres from the river's line that a ribbon is sure to cover


def water_count(level):
    return int(np.ceil(WORLD / WATER_LEVELS[level].length))


def water_children(key):
    level, i = key
    ratio = int(round(WATER_LEVELS[level].length / WATER_LEVELS[level - 1].length))
    count = water_count(level - 1)
    return [(level - 1, j) for j in range(i * ratio, (i + 1) * ratio) if j < count]


def water_span(key):
    """z0, z1 of a water mesh, cut at the map's edge."""
    level, i = key
    length = WATER_LEVELS[level].length
    return Z0 + i * length, min(Z0 + (i + 1) * length, Z0 + WORLD)


def water_rows(key):
    z0, z1 = water_span(key)
    return _grid_axis(z0, z1, WATER_LEVELS[key[0]].row)


def water_bounds(key):
    """x0, x1, y0, y1, z0, z1."""
    z0, z1 = water_span(key)
    zs = water_rows(key)
    half = WATER_LEVELS[key[0]].half_width
    x = river_x(zs)
    return (float(x.min() - half), float(x.max() + half), 0.0, 0.0, z0, z1)


def water_mesh(key):
    level = WATER_LEVELS[key[0]]
    zs = water_rows(key)
    x = river_x(zs)
    vx = np.concatenate((x - level.half_width, x + level.half_width))
    vz = np.concatenate((zs, zs))
    rows = len(zs)
    span = np.arange(rows - 1)
    left, right, next_left, next_right = span, span + rows, span + 1, span + rows + 1
    tris = np.vstack((np.column_stack((left, right, next_right)), np.column_stack((left, next_right, next_left))))
    return MeshData(
        xyz=_flip_z(vx, np.zeros_like(vx), vz),
        uv=_shift_uv(np.column_stack((vx, vz)) / UV_REPEAT),
        color=np.full(len(vx), art.water_colour(), dtype=np.uint16),
        idx=tris.astype(np.uint16),
        tex=np.full(len(tris), TEX_WATER, dtype=np.uint8),
        flags=np.zeros(len(tris), dtype=np.uint8),
        kind=MESH_WATER,
        level=key[0],
        bias=level.bias,
    )


# ── Props ───────────────────────────────────────────────────────────────────
TREE, FLOWER, TUFT = range(3)
PROP_CELL = {TREE: 32.0, FLOWER: 8.0, TUFT: 8.0}  # metres. Short-range props, smaller bins
PROP_SIZE = {TREE: (13.0, 21.0), FLOWER: (0.30, 0.52), TUFT: (0.28, 0.5)}  # metres tall, uniform
# Kinds whose cells choose a sprite level by quarter (visibility.py): close to the camera a cell
# spans too wide a range of distances for one level.
QUARTERED = (FLOWER, TUFT)
# The storyboard never shows a prop nearer than this: it scatters none nearer and draws none
# whose depth is less. Here no prop comes on screen at a lesser depth in any frame, and the props
# that come within NEAR_RAMP of that thin out gradually, so the gap along the camera's line has
# no hard edge.
NEAREST_DEPTH = 1.6
NEAR_RAMP = 0.35
_NEAR_SEARCH = 3.0  # metres, plus a sprite's size, off the camera's line: none further is that near
_WEDGE = 0.72  # half the angle a flower bed covers, radians: a little wider than the view
_BED_MAX_DENSITY = 100.0  # a square metre, the most a bed gets


@dataclass
class Prop:
    x: np.ndarray
    z: np.ndarray
    size: np.ndarray
    slot: np.ndarray


def _path_distance(path):
    """Metres from each map cell to the nearest point of the camera's path."""
    mask = np.ones((N, N), dtype=bool)
    ci = np.clip(((path["x"] - X0) / CELL).astype(int), 0, N - 1)
    cj = np.clip(((path["z"] - Z0) / CELL).astype(int), 0, N - 1)
    mask[cj, ci] = False
    return distance_transform_edt(mask) * CELL


def _thrown(rng, count):
    return rng.uniform(X0, X0 + WORLD, count), rng.uniform(Z0, Z0 + WORLD, count)


def nearest_on_screen(path, ground, x, z, size, aspect):
    """Per sprite standing at (x, z) on `ground`: the least depth at which any frame shows any of
    its box, inf if it is never within _NEAR_SEARCH + its size of the eye. As the renderer places
    it: centred size / 2 above the ground, `size` high and `aspect` times that wide."""
    out = np.full(len(x), np.inf)
    eyes = np.column_stack((path["x"], path["y"], -path["z"]))
    right, up, back = camera_axes(path["yaw"], path["pitch"])
    centre = np.column_stack((x, ground + size / 2, -np.asarray(z)))
    for f0 in range(0, len(eyes), 120):
        f = slice(f0, f0 + 120)
        e = eyes[f]
        reach = _NEAR_SEARCH + size[None, :]
        near = (np.hypot(x[None, :] - e[:, None, 0], -z[None, :] - e[:, None, 2]) < reach).any(axis=0)
        if not near.any():
            continue
        d = centre[None, near, :] - e[:, None, :]
        depth = -np.einsum("fmk,fk->fm", d, back[f])
        k = FOCAL / np.maximum(depth, 1e-6)
        sx = 160.0 + np.einsum("fmk,fk->fm", d, right[f]) * k
        sy = 160.0 - np.einsum("fmk,fk->fm", d, up[f]) * k
        h = size[near] * k
        w = h * aspect[near]
        shown = (depth > 0) & (sx + w / 2 > 0) & (sx - w / 2 < 320) & (sy + h / 2 > 0) & (sy - h / 2 < 320)
        out[near] = np.minimum(out[near], np.where(shown, depth, np.inf).min(axis=0))
    return out


def _clear_of_camera(terrain, path, rng, p):
    """The props that never come too near the camera, with fewer kept as they come closer."""
    nearest = nearest_on_screen(path, terrain.ground(p.x, p.z), p.x, p.z, p.size, art.ASPECT[p.slot])
    keep = rng.random(len(p.x)) < np.clip((nearest - NEAREST_DEPTH) / NEAR_RAMP, 0.0, 1.0)
    return Prop(p.x[keep], p.z[keep], p.size[keep], p.slot[keep])


def _trees(t, dist, rng):
    # Dense where the camera passes, as the storyboard's stands are, sparse far off.
    full = 1 / 45.0
    px, pz = _thrown(rng, int(WORLD * WORLD * full))
    near = np.exp(-sample(dist, px, pz) / 110.0)
    density = (1 / 450.0 + (full - 1 / 450.0) * near) * (sample(t.forest, px, pz, 0) > 0.55)
    keep = rng.random(len(px)) < density / full
    size = rng.uniform(*PROP_SIZE[TREE], len(px))
    slot = image_slot(PINE_SLOTS, PINE_LEVELS, rng.integers(0, PINE_VARIANTS, len(px)))
    return Prop(px[keep], pz[keep], size[keep], slot[keep])


def _storyboard_law(count, near, spread):
    """The density, a square metre at range r, of the storyboard's scatter for a dense frame:
    `count` flowers at range near + spread * u ** 1.7 (u uniform) across +-0.62 rad of bearing."""
    power, half = 1.7, 0.62

    def law(r):
        u = (np.clip(r - near, 1e-6, spread) / spread) ** (1.0 / power)
        density = count / (power * spread) * u ** (1.0 - power) / (2.0 * half * r)
        return np.where((r > near) & (r < near + spread), density, 0.0)

    return law


def _bed(t, rng, eye, aim, law, reach):
    """A flower bed in the wedge a stop looks along: density law(range from its eye), the meadow
    only, fading out over the last 30% of `reach`. These stand in for the storyboard's dense
    frames, which scatter round each camera."""
    span = reach + 5.0
    full = _BED_MAX_DENSITY
    bx = eye[0] + rng.uniform(-span, span, int((2 * span) ** 2 * full))
    bz = eye[1] + rng.uniform(-span, span, len(bx))
    dx, dz = bx - eye[0], bz - eye[1]
    rng_t = np.maximum(np.hypot(dx, dz), 0.1)
    ahead = (dx * aim[0] + dz * aim[1]) / rng_t
    density = np.where(ahead > np.cos(_WEDGE), np.minimum(law(rng_t), full), 0.0)
    density = density * np.clip((reach - rng_t) / (0.3 * reach), 0, 1)
    keep = rng.random(len(bx)) < density / full
    keep &= sample(t.meadow_mask.astype(float), bx, bz, 0) > 0.5
    return bx[keep], bz[keep]


def _flowers(t, dist, path, rng):
    def stop(frame):
        eye = np.array((path["x"][frame], path["z"][frame]))
        aim = np.array((path["aim_x"][frame], path["aim_z"][frame])) - eye
        return eye, aim / np.linalg.norm(aim)

    # The ending's carpet and the meadow's, as the storyboard scatters them for s6 and s5
    # (mockup/board.sh: 1,100 from 1.6 m over 20 m; 800 from 4 m over 60 m).
    x6, z6 = _bed(t, rng, *stop(1700), _storyboard_law(1100, 1.6, 20.0), 24.0)
    x5, z5 = _bed(t, rng, *stop(1350), _storyboard_law(800, 4.0, 60.0), 70.0)

    # Thin drifts along the whole route, where the mockup's drifts are.
    drift_full = 0.6
    dx, dz = _thrown(rng, int(WORLD * WORLD * drift_full))
    density = drift_full * np.exp(-sample(dist, dx, dz) / 45.0) * (sample(t.n_patch, dx, dz, 0) > 0.05)
    keep = rng.random(len(dx)) < density / drift_full
    keep &= sample(t.meadow_mask.astype(float), dx, dz, 0) > 0.5

    px = np.concatenate((x6, x5, dx[keep]))
    pz = np.concatenate((z6, z5, dz[keep]))
    hue = np.clip((sample(t.n_hue, px, pz, 0) + 1.6) / 3.2 * FLOWER_KINDS, 0, FLOWER_KINDS - 1).astype(int)
    other = rng.integers(0, FLOWER_KINDS, len(px))
    hue = np.where(rng.random(len(px)) < 0.55, other, hue)
    size = rng.uniform(*PROP_SIZE[FLOWER], len(px))
    return Prop(px, pz, size, image_slot(FLOWER_SLOTS, FLOWER_LEVELS, hue))


def _tufts(t, dist, rng):
    full = 2.4
    px, pz = _thrown(rng, int(WORLD * WORLD * full))
    density = full * np.exp(-sample(dist, px, pz) / 14.0)
    keep = rng.random(len(px)) < density / full
    keep &= sample(t.meadow_mask.astype(float), px, pz, 0) > 0.5
    size = rng.uniform(*PROP_SIZE[TUFT], len(px))
    slot = image_slot(TUFT_SLOTS, TUFT_LEVELS, rng.integers(0, TUFT_VARIANTS, len(px)))
    return Prop(px[keep], pz[keep], size[keep], slot[keep])


def scatter_props(terrain, path, seed=77):
    """Trees, flowers and tufts over the map, by kind, none too near the camera. Seeded, and each
    kind has its own stream, so retuning one moves nothing of the others."""
    dist = _path_distance(path)
    made = {
        TREE: _trees(terrain, dist, np.random.default_rng(seed)),
        FLOWER: _flowers(terrain, dist, path, np.random.default_rng(seed + 1)),
        TUFT: _tufts(terrain, dist, np.random.default_rng(seed + 2)),
    }
    return {kind: _clear_of_camera(terrain, path, np.random.default_rng(seed + 10 + kind), p)
            for kind, p in made.items()}


def prop_batches(terrain, props, seed=91):
    """Each kind's props by cell: {(kind, cell index): sprite array in the API's space at the
    finest level, in a fixed random order, so that the first N are a stable thinning}; per batch
    its bounds (x0, x1, y0, y1, z0, z1), and for a QUARTERED kind each quarter's too, keyed
    (kind, cell, quarter); and for a QUARTERED kind's batch, which quarter each sprite stands in
    (0..3: x then z halves)."""
    batches, bounds, quarters = {}, {}, {}
    for kind in sorted(props):
        p = props[kind]
        size = PROP_CELL[kind]
        per_side = int(np.ceil(WORLD / size))
        ground = terrain.ground(p.x, p.z)
        ix = np.clip(((p.x - X0) // size).astype(int), 0, per_side - 1)
        iz = np.clip(((p.z - Z0) // size).astype(int), 0, per_side - 1)
        cell = iz * per_side + ix
        order = np.random.default_rng(seed + kind).permutation(len(p.x))
        for c in np.unique(cell):
            members = order[cell[order] == c]
            sprites = np.zeros(len(members), dtype=SPRITE_DT)
            sprites["x"] = p.x[members]
            sprites["y"] = ground[members] + p.size[members] / 2
            sprites["z"] = -p.z[members]
            sprites["size"] = p.size[members]
            sprites["slot"] = p.slot[members]
            key = (kind, int(c))
            batches[key] = sprites
            cz, cx = divmod(int(c), per_side)
            x0, z0 = X0 + cx * size, Z0 + cz * size
            bounds[key] = (x0, x0 + size,
                           float(ground[members].min()), float((ground[members] + p.size[members]).max()),
                           z0, z0 + size)
            if kind in QUARTERED:
                half = size / 2
                q = (p.x[members] >= x0 + half).astype(int) + 2 * (p.z[members] >= z0 + half).astype(int)
                quarters[key] = q.astype(np.uint8)
                y0, y1 = bounds[key][2:4]
                for k in range(4):
                    qx, qz = x0 + half * (k % 2), z0 + half * (k // 2)
                    bounds[key + (k,)] = (qx, qx + half, y0, y1, qz, qz + half)
    return batches, bounds, quarters


def level_batch(batches, quarters, key):
    """The sprites of a batch key (kind, cell, quarter, level): the cell's, or those of it in the
    quarter, in the cell's order, each at the level."""
    kind, cell, quarter, level = key
    s = batches[(kind, cell)]
    if quarter >= 0:
        s = s[quarters[(kind, cell)] == quarter]
    s = s.copy()
    s["slot"] += level
    return s


# ── Rocks ───────────────────────────────────────────────────────────────────
# Tripo3D's models, baked by tools/assets/mesh_bake.py into levels of detail (assets/rocks/*.npz,
# a model 1 m across at its widest, its base at y 0), placed along the river's banks and in its
# shallows. Each placed rock and level is a mesh of its own in world space: the app draws every
# mesh at the origin. Rocks are cut at the water's plane and at the ground under them, so nothing
# below either is drawn over the water or the land in front, as the land is cut at the waterline.
ROCK_COUNT = {"rock": 52, "boulder": 8}
ROCK_Z = (20.0, 380.0)  # along the valley: where the shot is low over the river (descent, river)
ROCK_WIDTH = {"rock": (0.7, 2.0), "boulder": (2.6, 4.0)}  # metres across, at the widest
ROCK_FROM_RIVER = {"rock": (5.5, 10.5), "boulder": (8.5, 15.0)}  # metres from the river's line
ROCK_CLEARANCE = 4.0  # metres from a rock's bounding sphere to the camera, at every frame
ROCK_SPACING = 1.5  # metres between two rocks' bounding circles on the ground
ROCK_SINK = 0.12  # of its height: a rock's base sits this far under the ground at its centre
ROCK_SLOPE_SINK = 0.3  # of its width, times the ground's slope: further down, so no side floats
ROCK_MAX_SLOPE = 0.6  # rise over run: no rock on a steeper part of the bank
ROCK_AFLOAT = 0.55  # of its height, at least, stands above the water: deeper, its base is not the bed
ROCK_BIAS = 0.5  # of its width: a rock sorts that much nearer, over the land it stands on
ROCK_TILT = 0.15  # radians, at most, off upright
ROCK_UV_REPEAT = 1.0  # metres of rock to a tile: the land's 4 m would be blocks this near
ROCK_ALBEDO_LUMA = 0.42  # a model's mean colour is scaled to this, the land's rock (terrain.py)
ROCK_GROUND_GRID = 5  # samples a side over a rock's footprint, for the ground's plane


@dataclass(frozen=True)
class Rock:
    model: str
    kind: str  # "rock" or "boulder"
    x: float  # mockup coordinates, as everything here until a mesh is made
    z: float
    width: float  # metres across at the widest
    yaw: float
    tilt: np.ndarray  # a small rotation off upright: 3 x 3
    base: float  # world y of the model's y 0
    ground: tuple  # the ground's plane under it: y = a + b x + c z (mockup x, z)
    height: float  # metres, as placed

    def bounds(self):
        """x0, x1, y0, y1, z0, z1: a box round its bounding circle, from the ground to its top."""
        r = self.width * 0.75
        lo = max(min(self.base + self.height * ROCK_SINK, self.base + self.height), 0.0)
        return (self.x - r, self.x + r, lo - 0.1, self.base + self.height, self.z - r, self.z + r)


def _rock_models():
    """{name: (kind, the levels as dicts of arrays)} for every rock in the manifest."""
    out = {}
    for entry in art.manifest()["rocks"]:
        with np.load(art.ROOT / entry["baked"]["file"]) as z:
            levels = [{k: z[f"{k}{i}"] for k in ("xyz", "normal", "albedo", "idx")} for i in range(int(z["lods"]))]
        out[entry["name"]] = (entry["kind"], levels)
    return out


ROCK_MODELS = _rock_models()


def _turn(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _ground_plane(terrain, x, z, r):
    """The plane y = a + b x + c z through the land under a footprint (the river's bed under the
    water), least squares, and its height at the footprint's centre."""
    u = np.linspace(-r, r, ROCK_GROUND_GRID)
    gx, gz = np.meshgrid(x + u, z + u)
    gx, gz = gx.ravel(), gz.ravel()
    gy = terrain.height_at(gx, gz)
    a, b, c = np.linalg.lstsq(np.column_stack((np.ones_like(gx), gx, gz)), gy, rcond=None)[0]
    return (float(a), float(b), float(c)), float(a + b * x + c * z)


def place_rocks(terrain, path, seed=93):
    """The rocks along the river, boulders first: each kind its count, at random along ROCK_Z, on
    either bank at its distance from the river's line, none nearer the camera's path than
    ROCK_CLEARANCE and none on another. Seeded: the same rocks every build."""
    rng = np.random.default_rng(seed)
    names = {kind: sorted(n for n, (k, _) in ROCK_MODELS.items() if k == kind) for kind in ROCK_COUNT}
    eyes = np.column_stack((path["x"], path["y"], path["z"]))
    placed = []
    for kind in ("boulder", "rock"):
        made, tries = 0, 0
        while made < ROCK_COUNT[kind]:
            tries += 1
            if tries > 200 * ROCK_COUNT[kind]:
                raise SystemExit(f"place_rocks: room for only {made} of {ROCK_COUNT[kind]} {kind}s")
            z = float(rng.uniform(*ROCK_Z))
            x = float(river_x(z) + rng.choice((-1.0, 1.0)) * rng.uniform(*ROCK_FROM_RIVER[kind]))
            width = float(rng.uniform(*ROCK_WIDTH[kind]))
            model = names[kind][int(rng.integers(0, len(names[kind])))]
            yaw = float(rng.uniform(0, 2 * np.pi))
            axis = rng.normal(size=3) * np.array([1.0, 0.0, 1.0])
            angle = float(rng.uniform(0, ROCK_TILT))
            levels = ROCK_MODELS[model][1]
            height = float(levels[0]["xyz"][:, 1].max()) * width
            r = width * 0.75
            if any(np.hypot(x - o.x, z - o.z) < r + o.width * 0.75 + ROCK_SPACING for o in placed):
                continue
            plane, centre_y = _ground_plane(terrain, x, z, width * 0.5)
            slope = float(np.hypot(plane[1], plane[2]))
            if slope > ROCK_MAX_SLOPE:
                continue
            base = max(centre_y - ROCK_SINK * height - ROCK_SLOPE_SINK * width * slope, -(1.0 - ROCK_AFLOAT) * height)
            centre = np.array([x, base + height / 2, z])
            if np.linalg.norm(eyes - centre, axis=1).min() < np.hypot(r, height / 2) + ROCK_CLEARANCE:
                continue
            n = np.linalg.norm(axis)
            k = axis / n if n > 0 else np.array([1.0, 0.0, 0.0])
            kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            tilt = np.eye(3) + np.sin(angle) * kx + (1 - np.cos(angle)) * kx @ kx
            placed.append(Rock(model, kind, x, z, width, yaw, tilt, base, plane, height))
            made += 1
    return placed


def _clip_above(xyz, attrs, idx, f):
    """The triangles' parts where f(xyz) >= 0, f linear; attrs (n x k) interpolated along the cut."""
    d = f(xyz)
    xyz, attrs = list(xyz), list(attrs)
    cuts, out = {}, []

    def cut(p, q):
        edge = (min(p, q), max(p, q))
        if edge not in cuts:
            t = d[edge[0]] / (d[edge[0]] - d[edge[1]])
            cuts[edge] = len(xyz)
            xyz.append(xyz[edge[0]] + (xyz[edge[1]] - xyz[edge[0]]) * t)
            attrs.append(attrs[edge[0]] + (attrs[edge[1]] - attrs[edge[0]]) * t)
        return cuts[edge]

    for tri in idx.tolist():
        above = [d[v] >= 0.0 for v in tri]
        if all(above):
            out.append(tri)
        elif any(above):
            poly = []
            for k in range(3):
                p, q = tri[k], tri[(k + 1) % 3]
                if above[k]:
                    poly.append(p)
                if above[k] != above[(k + 1) % 3]:
                    poly.append(cut(p, q))
            out.extend([poly[0], poly[i], poly[i + 1]] for i in range(1, len(poly) - 1))
    return np.array(xyz), np.array(attrs), np.array(out, dtype=np.int64).reshape(-1, 3)


def rock_mesh(terrain, rock, lod):
    """A placed rock at a level of detail, as a mesh in the API's space: the model scaled, tilted,
    turned and set on the ground, cut at the ground's plane and the water's, lit as the land is
    (the sun, its shadow at the rock, and the sky), and mapped with the rock tile three ways."""
    m = ROCK_MODELS[rock.model][1][lod]
    rot = _turn(rock.yaw) @ rock.tilt
    # The model's frame is right-handed with y up, as the API's: no flip, so its winding holds.
    p = (m["xyz"].astype(float) * rock.width) @ rot.T + np.array([rock.x, rock.base, -rock.z])
    nrm = m["normal"].astype(float) @ rot.T
    albedo = m["albedo"].astype(float)
    luma = (albedo @ np.array([0.30, 0.59, 0.11])).mean()
    albedo = albedo * (ROCK_ALBEDO_LUMA / max(luma, 1e-3))
    a, b, c = rock.ground
    attrs = np.column_stack((nrm, albedo))
    p, attrs, idx = _clip_above(p, attrs, m["idx"].astype(np.int64), lambda q: q[:, 1] - (a + b * q[:, 0] - c * q[:, 2]))
    if len(idx):
        p, attrs, idx = _clip_above(p, attrs, idx, lambda q: q[:, 1])
    if len(idx) == 0:
        return None
    p[:, 1] = np.maximum(p[:, 1], 0.0)  # a cut at the water is at 0 exactly, not a rounding below it
    nrm = attrs[:, :3] / np.maximum(np.linalg.norm(attrs[:, :3], axis=1, keepdims=True), 1e-9)
    albedo = attrs[:, 3:]
    # A vertex carries one uv: each triangle is mapped along its normal's largest axis, and a
    # vertex on triangles of two axes becomes two.
    tri_n = np.cross(p[idx[:, 1]] - p[idx[:, 0]], p[idx[:, 2]] - p[idx[:, 0]])
    axis = np.abs(tri_n).argmax(axis=1)
    keys = idx * 3 + axis[:, None]
    unique, inverse = np.unique(keys, return_inverse=True)
    vid, vaxis = unique // 3, unique % 3
    q = p[vid] / ROCK_UV_REPEAT
    uv = np.where((vaxis == 0)[:, None], q[:, [2, 1]], np.where((vaxis == 1)[:, None], q[:, [0, 2]], q[:, [0, 1]]))
    sun_api = SUN * np.array([1.0, 1.0, -1.0])
    n = nrm[vid]
    shade = float(sample(terrain.shadow, rock.x, rock.z))
    ndl = np.clip(n @ sun_api, 0, 1)[:, None]
    ao = (0.55 + 0.45 * np.clip(n[:, 1:2] * 0.5 + 0.5, 0, 1))
    col = albedo[vid] * (ndl * shade * SUN_COL + ao * SKY_COL)
    return MeshData(
        xyz=p[vid].astype(np.float32),
        uv=_shift_uv(uv),
        color=rgb565(col),
        idx=inverse.reshape(idx.shape).astype(np.uint16),
        tex=np.full(len(idx), TEX_ROCK, dtype=np.uint8),
        flags=np.zeros(len(idx), dtype=np.uint8),
        kind=MESH_ROCK,
        level=lod,
        bias=-ROCK_BIAS * rock.width,
    )
