"""What each 15-frame segment draws: a function of the camera's frames and nothing else.

A segment's camera is every one of its frames. A chunk, a water mesh, a rock or a batch is listed if
it meets the frustum, widened by 15%, at any of them, and a chunk's, a rock's or a batch's level of
detail goes by its nearest distance to the camera at any of them. Bounds here are in the mockup's
coordinates; the frustum is worked out in the C API's, whose z is negated.

Reflection, per frame. Only the near strip of water reflects: it is painted behind everything over
land cut at the waterline, so in a reflecting frame nothing but the reflection lies under it, blended.
Ribbons sort among coarse land that lies at the water's level under them, so blended they would mix
with that land: they stay opaque, and are drawn only where the river is seen at a shallow angle
(RIBBON_STEEPEST). A frame reflects when some of the near strip it draws can be seen, on screen and
not behind the land; its water rows are every screen row that near strip touches, hidden or not, so
that blended water always lies over the reflection. A segment's mirror list is what of its draw list
stands tall (MIRROR_MIN_HEIGHT) and whose reflection can land in a reflecting frame's rows."""
import functools
import math
from dataclasses import dataclass, field

import numpy as np

import art
import chunks
from chunks import (FLOWER, LEVELS, PROP_SIZE, SHORE_LEVELS, TOP_LEVEL, TREE, TUFT, WATER_FLOOR, WATER_LEVELS,
                    WATER_NEAR, WATER_RIBBON_FIRST, WATER_TOP)
from path import FOCAL, FOV_Y, FRAMES, SCREEN, SEGMENT_FRAMES, camera_axes, frame_axes, pixel_rays, screen_extent

FRUSTUM_WIDEN = 1.15
ZNEAR = 0.5
ZFAR = 900.0

# The mirror pass draws only meshes with a point above this, in metres, and trees: the storyboard's
# 5 m, which keeps the reflection to the mountains and forest and saves the low land's work. The
# one place it is set. Raising it is one of the last cuts the plan allows (Task 14).
MIRROR_MIN_HEIGHT = 5.0
MIRROR_ROW_MARGIN = 24  # rows above and below a frame's water rows that the mirror list also covers
# Looking for water that can be seen: a ray through every VIS_STEP-th pixel of the water rows, and
# VIS_MARCH height-map samples along each to the water it meets.
VIS_STEP = 2
VIS_MARCH = 160
VIS_BATCH = 256  # rays marched at a time, so a frame that shows water stops at the first that does
# A frame between two that reflect, fewer than this many frames apart, reflects too if its near water
# is on screen: where the water shows as a sliver finer than the rays, the reflection doesn't flicker.
REFLECT_GAP = SEGMENT_FRAMES
# Radians below the eye: the steepest any of a ribbon may be seen at, in any frame of a segment that
# lists it. Water shows the sky as steeply above it as the eye sees the water below, so near water
# seen more steeply than this shows the sky's upper part (art.ZENITH at the top) and, blended, is
# darker than a ribbon's opaque water: the sky's gradient crosses the water's brightness at 19.3
# degrees (tests/test_world.py reckons it from the file). Where a ribbon would be seen more steeply,
# the land under it splits down to a level with a shoreline (_select_chunks) and the near strip lies
# there instead, reflecting. Lower down, the split distances do that already. From high up (the
# overlook, frames 0-164) it brings the near strip out to z 92, as far as it reaches at frame 165:
# from frame 0 to 284 the river meets the ribbons there, seen at 16.5 to 17.4 degrees, nearly the
# same colour either side, and no stretch on screen turns from ribbon to near strip. Before it the
# overlook's near strip lay under the camera only, read as a dark band beside the ribbons and popped
# in where a stretch turned, so the overlook did not reflect (Task 12; Task 14e). Any limit from
# about 17.5 to 23.5 degrees lists the same; under 17.4 the descent's and the meadow's lists change
# too, and over 24 the first segment's near strip stops at z 44.
RIBBON_STEEPEST = math.radians(19.0)
NO_ROWS = (1, 0)  # row0 > row1: the frame does not reflect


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


# Flowers and tufts stop at 40 m (Task 14c; they went to 80 and 70): past it one shows under 3 px,
# mostly behind the land, and each still cost its filing and its draw. Of the storyboard's stops
# only s3's far bank lost anything, four pixels.
THIN = {
    TREE: Thinning(0.03, 130.0, 1.5, 900.0),
    FLOWER: Thinning(28.0, 3.0, 1.9, 40.0),
    TUFT: Thinning(2.4, 5.0, 1.5, 40.0),
}
# A kind over its cap gives way furthest first (Thinning.counts). Tufts are capped at 300 (Task 14c;
# 420 before): grass on grass, the furthest of them hardly show, and each costs its filing and draw.
# Where the cap already stopped them near (frames 810-899, 6-9 m) the ones it drops there show.
CAPS = {TREE: 320, FLOWER: 1100, TUFT: 300}

# Sprite levels. Each kind's images come at several resolutions (art.py), and a batch is drawn at
# the finest level k whose image is at most LEVEL_MINIFY[kind][k] times as tall as a sprite of the
# kind's mean size shows at the batch's nearest distance: an image is minified at most that much
# where it is nearest. The last level, which has no entry, is drawn wherever none finer is. Flowers
# and tufts choose by quarter of their cell (chunks.QUARTERED): the same sprites the cell's count
# draws, split by where they stand, so the thinning is untouched.
# A level's every row read is a texel line or more, so a finer image costs where it is minified
# (Task 14c, on the device). Trees leave each level at 1.5x minified, not 2x: the next one there is
# magnified at most 1.33x, the same tree from a quarter of the texels.
# Flowers and tufts keep 2x: their half level is a mean of the finest, and drawn magnified across
# the ending's bed (frames 1470-1680) it read as a pale blur, not as pixel art.
# A batch is never drawn at the small levels after these (art.py): the app goes down to them
# sprite by sprite, from the batch's level (run.c).
LEVEL_MINIFY = {TREE: (1.5, 1.5), FLOWER: (2.0, 2.0), TUFT: (2.0,)}
# Rocks: listed where the land under them is fine enough to have a shoreline (SHORE_LEVELS), so
# that the near water lies round them and no ribbon sorts over them, and nearer than the last
# distance (metres, nearest point at any frame of the segment): at level 0 nearer than the first,
# 1 nearer than the second, else 2.
ROCK_LOD_RANGES = (8.0, 20.0, 50.0)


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
    sprites: list = field(default_factory=list)  # ((kind, cell, quarter or -1, level), count)
    rocks: list = field(default_factory=list)  # (rock index, level of detail)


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


def _steep_ribbons(cam):
    """The boxes (x0, x1, z0, z1) of the ribbons some of which a frame sees more steeply than
    RIBBON_STEEPEST below the eye."""
    keys = [(WATER_RIBBON_FIRST, i) for i in range(chunks.water_count(WATER_RIBBON_FIRST))]
    b = np.array([chunks.water_bounds(k) for k in keys])
    steep = np.zeros(len(b), dtype=bool)
    for f in range(len(cam.eye)):
        dx = np.maximum(np.maximum(b[:, 0] - cam.mock_x[f], cam.mock_x[f] - b[:, 1]), 0.0)
        dz = np.maximum(np.maximum(b[:, 4] - cam.mock_z[f], cam.mock_z[f] - b[:, 5]), 0.0)
        steep |= cam.eye[f][1] > np.hypot(dx, dz) * math.tan(RIBBON_STEEPEST)
    return b[steep][:, [0, 1, 4, 5]]


def _select_chunks(meshes, cam):
    """The tree's leaves for this camera: in view, and split where the camera is near, and down to
    land with a shoreline under a ribbon seen steeply (RIBBON_STEEPEST)."""
    views = [_in_view_and_nearest(b, cam) for b in meshes.bounds]
    steep = _steep_ribbons(cam)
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
        x0, x1, z0, z1 = chunks.chunk_rect(key)
        under_steep = level >= SHORE_LEVELS and bool(
            ((steep[:, 0] < x1) & (steep[:, 1] > x0) & (steep[:, 2] < z1) & (steep[:, 3] > z0)).any())
        if level > 0 and (nearest[i] < LEVELS[level].split or under_steep):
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


def bounds_of(bounds, key):
    """A batch key's box: its quarter's, or its cell's for a whole cell (quarter -1)."""
    return bounds[key[:3]] if key[2] >= 0 else bounds[key[:2]]


def sprite_level(kind, distance):
    """The level a kind's batch is drawn at, its nearest point `distance` metres off."""
    shows = sum(PROP_SIZE[kind]) / 2 * FOCAL / max(float(distance), 1e-3)
    heights = art.LEVEL_HEIGHTS[kind]
    for level, (h, most) in enumerate(zip(heights, LEVEL_MINIFY[kind])):
        if h <= most * shows:
            return level
    return len(heights) - 1


def _split_levels(picked, bounds, quarters, cam):
    """((kind, cell), count) to ((kind, cell, quarter, level), count): one entry at the cell's
    level, or, for a quartered kind whose quarters' levels differ, one per quarter holding some
    of the cell's first `count`."""
    split = [(key, n) for key, n in picked if key[0] in chunks.QUARTERED]
    boxes = [bounds[key + (q,)] for key, _ in split for q in range(4)]
    near_q = _in_view_and_nearest(boxes, cam)[1].reshape(-1, 4) if boxes else np.zeros((0, 4))
    whole = [key for key, n in picked if key[0] not in chunks.QUARTERED]
    near_w = dict(zip(whole, _in_view_and_nearest([bounds[k] for k in whole], cam)[1])) if whole else {}
    out = []
    qi = 0
    for key, n in picked:
        if key[0] not in chunks.QUARTERED:
            out.append(((*key, -1, sprite_level(key[0], near_w[key])), n))
            continue
        per = np.bincount(quarters[key][:n], minlength=4)
        levels = [sprite_level(key[0], d) for d in near_q[qi]]
        qi += 1
        used = [q for q in range(4) if per[q]]
        if len({levels[q] for q in used}) == 1:
            out.append(((*key, -1, levels[used[0]]), n))
        else:
            out.extend(((*key, q, levels[q]), int(per[q])) for q in used)
    return sorted(out)


def _select_sprites(batches, bounds, quarters, cam):
    """Each listed batch's count, a kind over its cap fading out short of its `last`, and the level
    of detail it is drawn at."""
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
    return _split_levels(out, bounds, quarters, cam)


def _select_rocks(rocks, cam, leaves):
    """(rock, level) for the rocks in view over this segment's fine land."""
    if not rocks:
        return []
    fine = np.array([chunks.chunk_rect(k) for k in leaves if k[0] < SHORE_LEVELS]).reshape(-1, 4)
    in_view, nearest = _in_view_and_nearest([r.bounds() for r in rocks], cam)
    out = []
    for i, r in enumerate(rocks):
        over = ((fine[:, 0] <= r.x) & (r.x < fine[:, 1]) & (fine[:, 2] <= r.z) & (r.z < fine[:, 3])).any()
        if in_view[i] and over and nearest[i] < ROCK_LOD_RANGES[-1]:
            out.append((i, int(np.searchsorted(ROCK_LOD_RANGES, nearest[i], side="right"))))
    return out


def bake_segments(meshes, batches, bounds, quarters, rocks, path):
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
        seg.sprites = _select_sprites(batches, bounds, quarters, cam)
        seg.rocks = _select_rocks(rocks, cam, seg.chunks)
        lists.append(seg)
    return lists, skirts_need


# ── Reflection ──────────────────────────────────────────────────────────────


def _near_water(lst):
    """The near strips a list draws: the water that reflects."""
    return [k for k in lst.water if k[0] == WATER_NEAR]


@functools.lru_cache(maxsize=None)
def _water_tris(key):
    """A water mesh's triangles, t x 3 x 3, in the API's space."""
    m = chunks.water_mesh(key)
    return m.xyz.astype(float)[m.idx.astype(int)]


def water_rows(frames, lists):
    """Per frame, the screen rows (first, last) that the near strip its segment draws touches, hidden
    or not: every row any of it reaches, so a row the renderer might fill is never left out. NO_ROWS
    when none is on screen. Worked out from the frame records as the app reads them (float32)."""
    rows = np.zeros((len(frames), 2), dtype=np.int16)
    for i, f in enumerate(frames):
        keys = _near_water(lists[int(f["segment"])])
        ext = screen_extent(f, np.concatenate([_water_tris(k) for k in keys]), ZNEAR) if keys else None
        if ext is None:
            rows[i] = NO_ROWS
        else:
            # A hundredth of a pixel each way: the device works in float32.
            rows[i] = (max(0, math.floor(ext[0] - 0.01)), min(SCREEN - 1, math.ceil(ext[1] + 0.01) - 1))
    return rows


def _inside_any(px, pz, keys):
    """Whether each point (x, mockup z) lies on one of the water meshes `keys`, seen from above."""
    out = np.zeros(len(px), dtype=bool)
    for key in keys:
        tri = _water_tris(key)[..., [0, 2]] * (1.0, -1.0)  # t x 3 x (x, mockup z)
        lo, hi = tri.min(axis=(0, 1)), tri.max(axis=(0, 1))
        near = np.nonzero(~out & (px >= lo[0]) & (px <= hi[0]) & (pz >= lo[1]) & (pz <= hi[1]))[0]
        if len(near) == 0:
            continue
        p = np.column_stack((px[near], pz[near]))[:, None, :]
        a, b, c = tri[:, 0][None], tri[:, 1][None], tri[:, 2][None]
        s1 = (b[..., 0] - a[..., 0]) * (p[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (p[..., 0] - a[..., 0])
        s2 = (c[..., 0] - b[..., 0]) * (p[..., 1] - b[..., 1]) - (c[..., 1] - b[..., 1]) * (p[..., 0] - b[..., 0])
        s3 = (a[..., 0] - c[..., 0]) * (p[..., 1] - c[..., 1]) - (a[..., 1] - c[..., 1]) * (p[..., 0] - c[..., 0])
        out[near] = (((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))).any(axis=1)
    return out


def _water_seen(frame, terrain, lst, row0, row1):
    """Whether some of the near strip the list draws shows in the frame's rows: a ray through a pixel
    meets the water's plane on it, over the river (land below the plane there), inside one of the
    list's fine chunks (coarse land lies at the water's level over it) and on none of the list's
    ribbons (which are painted over it), with no land in the way, by the height map. Sprites are not
    counted as cover, so this errs towards seeing it."""
    xs = np.arange(VIS_STEP / 2, SCREEN, VIS_STEP)
    ys = np.arange(row0 + 0.5, row1 + 1, VIS_STEP)
    gx, gy = np.meshgrid(xs, ys)
    d = pixel_rays(frame, gx.ravel(), gy.ravel())
    eye = np.asarray(frame["eye"], dtype=float)
    down = d[:, 1] < 0
    d, t = d[down], -eye[1] / d[down, 1]
    hit = eye + d * t[:, None]
    hx, hz = hit[:, 0], -hit[:, 2]
    fine = np.array([chunks.chunk_rect(k) for k in lst.chunks if k[0] < SHORE_LEVELS]).reshape(-1, 4)
    keep = ((hx[:, None] >= fine[:, 0]) & (hx[:, None] <= fine[:, 1])
            & (hz[:, None] >= fine[:, 2]) & (hz[:, None] <= fine[:, 3])).any(axis=1)
    keep[keep] = terrain.height_at(hx[keep], hz[keep]) < 0.0
    keep[keep] = _inside_any(hx[keep], hz[keep], _near_water(lst))
    keep[keep] = ~_inside_any(hx[keep], hz[keep], [k for k in lst.water if k[0] != WATER_NEAR])
    d, t = d[keep], t[keep]
    s = np.arange(1, VIS_MARCH) / VIS_MARCH
    for i in range(0, len(d), VIS_BATCH):
        q = eye + (d[i:i + VIS_BATCH] * t[i:i + VIS_BATCH, None])[:, None, :] * s[None, :, None]
        h = terrain.height_at(q[..., 0].ravel(), -q[..., 2].ravel()).reshape(q.shape[:2])
        if not (h > q[..., 1]).any(axis=1).all():
            return True
    return False


def reflecting_rows(frames, lists, terrain):
    """Per frame, the rows of water_rows when some of that near strip can be seen, or when the frame
    lies in a gap of fewer than REFLECT_GAP frames between two that reflect; else NO_ROWS."""
    rows = water_rows(frames, lists)
    on_screen = rows[:, 0] <= rows[:, 1]
    seen = np.array([bool(on) and _water_seen(f, terrain, lists[int(f["segment"])], int(r[0]), int(r[1]))
                     for f, r, on in zip(frames, rows, on_screen)])
    reflecting = np.nonzero(seen)[0]
    for a, b in zip(reflecting[:-1], reflecting[1:]):
        if 1 < b - a < REFLECT_GAP:
            seen[a + 1:b] = on_screen[a + 1:b]
    rows[~seen] = NO_ROWS
    return rows


def _reflection_in_rows(bounds, frames, rows):
    """For boxes (x0, x1, y0, y1, z0, z1): whether each one's reflection in the water's plane meets the
    view, its sides widened by FRUSTUM_WIDEN and its height limited to a frame's rows widened by
    MIRROR_ROW_MARGIN, at any of the frames that reflect."""
    b = np.asarray(bounds, dtype=float).reshape(-1, 6)
    lo = np.column_stack((b[:, 0], -b[:, 3], -b[:, 5]))  # the reflection: y -> -y
    hi = np.column_stack((b[:, 1], -b[:, 2], -b[:, 4]))
    corners = np.stack([np.column_stack(c) for c in
                        ((a, e, i) for a in (lo[:, 0], hi[:, 0]) for e in (lo[:, 1], hi[:, 1]) for i in (lo[:, 2], hi[:, 2]))],
                       axis=1)
    tan_side = math.tan(FOV_Y / 2) * FRUSTUM_WIDEN
    seen = np.zeros(len(b), dtype=bool)
    for f, (row0, row1) in zip(frames, rows):
        if row0 > row1:
            continue
        eye, right, up, back = frame_axes(f)
        d = corners - eye
        xv, yv, depth = d @ right, d @ up, -(d @ back)
        above = (SCREEN / 2 - (row0 - MIRROR_ROW_MARGIN)) / FOCAL  # yv / depth at the top row's top edge
        below = (SCREEN / 2 - (row1 + 1 + MIRROR_ROW_MARGIN)) / FOCAL
        outside = ((xv > depth * tan_side).all(axis=1) | (-xv > depth * tan_side).all(axis=1)
                   | (yv > depth * above).all(axis=1) | (yv < depth * below).all(axis=1)
                   | (depth < ZNEAR).all(axis=1) | (depth > ZFAR).all(axis=1))
        seen |= ~outside
    return seen


def _chunk_box(meshes, key, floor=None):
    """A chunk's bounds, reaching down to `floor` when given (a skirt hangs below its chunk)."""
    b = meshes.bounds[key[0]][key[2] * chunks.chunks_per_side(key[0]) + key[1]].copy()
    if floor is not None:
        b[2] = min(b[2], floor)
    return b


def bake_mirror(meshes, lists, batch_bounds, frames, rows, tall):
    """Each segment's mirror list, a SegmentList: the chunks and skirts of its draw list for which
    tall(("c", key)) or tall(("s", key, side)) holds, and its tree batches at the counts it draws them,
    whose reflection can land in the rows of a frame of the segment that reflects."""
    out = []
    for seg, lst in enumerate(lists):
        f = slice(seg * SEGMENT_FRAMES, (seg + 1) * SEGMENT_FRAMES)
        mirror = SegmentList()
        if (rows[f, 0] <= rows[f, 1]).any():
            cands = [k for k in lst.chunks if tall(("c", k))]
            if cands:
                seen = _reflection_in_rows([_chunk_box(meshes, k) for k in cands], frames[f], rows[f])
                mirror.chunks = [k for k, s in zip(cands, seen) if s]
            cands = [ks for ks in lst.skirts if tall(("s",) + ks)]
            if cands:
                seen = _reflection_in_rows([_chunk_box(meshes, k, WATER_FLOOR) for k, _ in cands], frames[f], rows[f])
                mirror.skirts = [ks for ks, s in zip(cands, seen) if s]
            cands = [(k, n) for k, n in lst.sprites if k[0] == TREE]
            if cands:
                seen = _reflection_in_rows([bounds_of(batch_bounds, k) for k, _ in cands], frames[f], rows[f])
                mirror.sprites = [kn for kn, s in zip(cands, seen) if s]
        out.append(mirror)
    return out
