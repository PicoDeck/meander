"""What each 15-frame segment draws: a function of the camera's frames and nothing else.

A segment's camera is every one of its frames. A chunk, a water mesh or a batch is listed if it
meets the frustum, widened by 15%, at any of them, and a chunk's level goes by its nearest distance
to the camera at any of them. Bounds here are in the mockup's coordinates; the frustum is worked
out in the C API's, whose z is negated."""
import math
from dataclasses import dataclass, field

import numpy as np

import chunks
from chunks import (FLOWER, LEVELS, SHORE_LEVELS, TOP_LEVEL, TREE, TUFT, WATER_LEVELS, WATER_NEAR,
                    WATER_RIBBON_FIRST, WATER_TOP)
from path import FOV_Y, FRAMES, SEGMENT_FRAMES, camera_axes

FRUSTUM_WIDEN = 1.15
ZNEAR = 0.5
ZFAR = 900.0


@dataclass(frozen=True)
class Thinning:
    """How thick a kind is drawn, by distance from the camera: up to `peak` a square metre within
    `reach` metres, falling as (reach / d) ** power past it, and none past `last`. A density, not a
    share of the batch, so the ending's thick carpet doesn't show as a thick band from far off."""

    peak: float
    reach: float
    power: float
    last: float

    def density(self, d):
        return self.peak * np.minimum(1.0, (self.reach / np.maximum(d, 0.01)) ** self.power)

    def counts(self, n, density, area, nearest, far=None):
        """How many of each batch to draw: n in it, `density` its cell's mean target, `area` the
        cell's, `nearest` its nearest distance. With `far`, everything fades out between 0.6 * far
        and far: how a kind over its cap gives way, furthest and smallest first, as the
        storyboard's frames scatter only so far."""
        if far is not None:
            density = density * np.clip((far - nearest) / (0.4 * far), 0.0, 1.0)
        return np.minimum(n, density * area + 0.5).astype(int)


def _mean_density(thin, bounds, cam, samples=4):
    """Each cell's target density averaged over a samples x samples grid on it, each point at its
    nearest to the camera at any frame: a cell spans a range of distances, and the density at its
    nearest corner alone would keep a far-off carpet thick."""
    b = np.asarray(bounds, dtype=float)
    u = (np.arange(samples) + 0.5) / samples
    xs = b[:, 0, None] + (b[:, 1] - b[:, 0])[:, None] * u
    zs = b[:, 4, None] + (b[:, 5] - b[:, 4])[:, None] * u
    px = np.repeat(xs, samples, axis=1)
    pz = np.tile(zs, samples)
    py = np.repeat(((b[:, 2] + b[:, 3]) / 2)[:, None], samples * samples, axis=1)
    points = np.stack((px, py, -pz), axis=-1)
    dist = np.full(px.shape, np.inf)
    for eye in cam.eye:
        dist = np.minimum(dist, np.linalg.norm(points - eye, axis=-1))
    return thin.density(dist).mean(axis=1)


THIN = {
    TREE: Thinning(0.03, 130.0, 1.5, 900.0),
    FLOWER: Thinning(28.0, 3.0, 1.9, 80.0),
    TUFT: Thinning(2.4, 5.0, 1.5, 70.0),
}
CAPS = {TREE: 320, FLOWER: 1100, TUFT: 420}


@dataclass
class Camera:
    eye: np.ndarray  # frames x 3, API space
    right: np.ndarray
    up: np.ndarray
    back: np.ndarray
    mock_x: np.ndarray
    mock_z: np.ndarray


@dataclass
class SegmentList:
    chunks: list = field(default_factory=list)  # chunk keys
    skirts: list = field(default_factory=list)  # (chunk key, side)
    water: list = field(default_factory=list)  # water keys
    sprites: list = field(default_factory=list)  # ((kind, cell), count)


def segment_cameras(path):
    cams = []
    for first in range(0, FRAMES, SEGMENT_FRAMES):
        f = np.arange(first, first + SEGMENT_FRAMES)
        right, up, back = camera_axes(path["yaw"][f], path["pitch"][f])
        cams.append(Camera(
            eye=np.column_stack((path["x"][f], path["y"][f], -path["z"][f])),
            right=right,
            up=up,
            back=back,
            mock_x=path["x"][f],
            mock_z=path["z"][f],
        ))
    return cams


def _in_view_and_nearest(bounds, cam):
    """For boxes (x0, x1, y0, y1, z0, z1): whether each meets the widened frustum at any frame,
    and its nearest distance to the camera at any frame."""
    b = np.asarray(bounds, dtype=float)
    tan_half = math.tan(FOV_Y / 2) * FRUSTUM_WIDEN
    lo = np.column_stack((b[:, 0], b[:, 2], -b[:, 5]))
    hi = np.column_stack((b[:, 1], b[:, 3], -b[:, 4]))
    corners = np.stack([
        np.column_stack((c[0], c[1], c[2]))
        for c in ((a, e, i) for a in (lo[:, 0], hi[:, 0]) for e in (lo[:, 1], hi[:, 1]) for i in (lo[:, 2], hi[:, 2]))
    ], axis=1)
    in_view = np.zeros(len(b), dtype=bool)
    nearest = np.full(len(b), np.inf)
    for f in range(len(cam.eye)):
        d = corners - cam.eye[f]
        xv = d @ cam.right[f]
        yv = d @ cam.up[f]
        depth = -(d @ cam.back[f])
        outside = ((xv > depth * tan_half).all(axis=1) | (-xv > depth * tan_half).all(axis=1)
                   | (yv > depth * tan_half).all(axis=1) | (-yv > depth * tan_half).all(axis=1)
                   | (depth < ZNEAR).all(axis=1) | (depth > ZFAR).all(axis=1))
        in_view |= ~outside
        gap = np.maximum(np.maximum(lo - cam.eye[f], cam.eye[f] - hi), 0.0)
        nearest = np.minimum(nearest, np.linalg.norm(gap, axis=1))
    return in_view, nearest


def _select_chunks(meshes, cam):
    """The tree's leaves for this camera: in view, and split where the camera is near."""
    views = [_in_view_and_nearest(b, cam) for b in meshes.bounds]
    leaves = []
    count = chunks.chunks_per_side(TOP_LEVEL)
    stack = [(TOP_LEVEL, ix, iz) for iz in range(count) for ix in range(count)]
    while stack:
        key = stack.pop()
        level, ix, iz = key
        i = iz * chunks.chunks_per_side(level) + ix
        in_view, nearest = views[level]
        if not in_view[i]:
            continue
        if level > 0 and nearest[i] < LEVELS[level].split:
            stack.extend(chunks.children(key))
        elif meshes.has_surface(key):
            leaves.append(key)
    return sorted(leaves)


def _base_cells(key):
    """The finest-level cells a chunk covers."""
    level, ix, iz = key
    ratio = int(round(LEVELS[level].size / LEVELS[0].size))
    return [(jx, jz) for jz in range(iz * ratio, (iz + 1) * ratio) for jx in range(ix * ratio, (ix + 1) * ratio)]


def _side_neighbours(leaves):
    """{(chunk, side): chunks of other levels along that side}, among this segment's leaves."""
    owner = {}
    for key in leaves:
        for cell in _base_cells(key):
            owner[cell] = key
    out = {}
    for key in leaves:
        level, ix, iz = key
        ratio = int(round(LEVELS[level].size / LEVELS[0].size))
        x0, x1 = ix * ratio, (ix + 1) * ratio
        z0, z1 = iz * ratio, (iz + 1) * ratio
        probes = (
            ("x0", [(x0 - 1, z) for z in range(z0, z1)]),
            ("x1", [(x1, z) for z in range(z0, z1)]),
            ("z0", [(x, z0 - 1) for x in range(x0, x1)]),
            ("z1", [(x, z1) for x in range(x0, x1)]),
        )
        for side, cells in probes:
            for cell in cells:
                other = owner.get(cell)
                if other is not None and other[0] != level:
                    out.setdefault((key, side), set()).add(other)
    return out


def _camera_sees_side(key, side, cam):
    """A skirt faces out of its chunk: it can only be seen from beyond that side's plane."""
    x0, x1, z0, z1 = chunks.chunk_rect(key)
    if side == "x0":
        return bool((cam.mock_x < x0).any())
    if side == "x1":
        return bool((cam.mock_x > x1).any())
    if side == "z0":
        return bool((cam.mock_z < z0).any())
    return bool((cam.mock_z > z1).any())


def _water_over(key, rects):
    """Whether a water mesh lies over any of these chunk rectangles."""
    if len(rects) == 0:
        return False
    x0, x1, _, _, z0, z1 = chunks.water_bounds(key)
    return bool(((rects[:, 0] < x1) & (rects[:, 1] > x0) & (rects[:, 2] < z1) & (rects[:, 3] > z0)).any())


def _select_water(cam, leaves):
    """The near strip over land with a shoreline, ribbons over land without, each only in view."""
    fine = np.array([chunks.chunk_rect(k) for k in leaves if k[0] < SHORE_LEVELS]).reshape(-1, 4)
    coarse = np.array([chunks.chunk_rect(k) for k in leaves if k[0] >= SHORE_LEVELS]).reshape(-1, 4)
    near_keys = [(WATER_NEAR, i) for i in range(chunks.water_count(WATER_NEAR))]
    in_view, _ = _in_view_and_nearest([chunks.water_bounds(k) for k in near_keys], cam)
    out = [k for k, seen in zip(near_keys, in_view) if seen and _water_over(k, fine)]
    stack = [(WATER_TOP, i) for i in range(chunks.water_count(WATER_TOP))]
    while stack:
        key = stack.pop()
        in_view, nearest = _in_view_and_nearest([chunks.water_bounds(key)], cam)
        if not in_view[0]:
            continue
        if key[0] > WATER_RIBBON_FIRST and nearest[0] < WATER_LEVELS[key[0]].split:
            stack.extend(chunks.water_children(key))
        elif _water_over(key, coarse):
            out.append(key)
    return sorted(out)


def _select_sprites(batches, bounds, cam):
    """Each listed batch's count, a kind over its cap fading out short of its `last`."""
    keys = sorted(batches)
    in_view, nearest = _in_view_and_nearest([bounds[k] for k in keys], cam)
    out = []
    for kind, thin in THIN.items():
        members = [i for i, k in enumerate(keys) if k[0] == kind and in_view[i] and nearest[i] <= thin.last]
        if not members:
            continue
        n = np.array([len(batches[keys[i]]) for i in members], dtype=float)
        d = nearest[members]
        density = _mean_density(thin, [bounds[keys[i]] for i in members], cam)
        area = chunks.PROP_CELL[kind] ** 2
        far = None
        if thin.counts(n, density, area, d).sum() > CAPS[kind]:
            lo, hi = 0.0, thin.last
            for _ in range(24):
                far = (lo + hi) / 2
                if thin.counts(n, density, area, d, far).sum() > CAPS[kind]:
                    hi = far
                else:
                    lo = far
            far = lo
        for i, count in zip(members, thin.counts(n, density, area, d, far)):
            if count > 0:
                out.append((keys[i], int(count)))
    return sorted(out)


def bake_segments(meshes, batches, bounds, path):
    """Each segment's lists, and for each skirt listed anywhere, the neighbours it must meet."""
    lists = []
    skirts_need = {}
    for cam in segment_cameras(path):
        seg = SegmentList()
        seg.chunks = _select_chunks(meshes, cam)
        for (key, side), others in sorted(_side_neighbours(seg.chunks).items()):
            if _camera_sees_side(key, side, cam):
                seg.skirts.append((key, side))
                skirts_need.setdefault((key, side), set()).update(others)
        seg.water = _select_water(cam, seg.chunks)
        seg.sprites = _select_sprites(batches, bounds, cam)
        lists.append(seg)
    return lists, skirts_need
