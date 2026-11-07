"""Checks data/world.bin as the app will read it. Two builds run once per session, into a temp
directory; everything else parses the file, so a test here can't be satisfied by what the
builder believes it wrote."""
import math
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "world"))

import worldfile  # noqa: E402
from worldfile import (  # noqa: E402
    FLOWER_SLOTS, MESH_LAND, MESH_SKIRT, MESH_WATER, NONE, PINE_SLOTS, TEX_SKY, TEX_WATER, TUFT_SLOTS,
)

PC3D_TM_BLEND = 1
FOV_Y = math.radians(64.0)
FOCAL = 160.0 / math.tan(FOV_Y / 2)
MAX_TERRAIN_VERTS = 629  # under 630: the renderer's fast scratch fits 638
CHUNK_CELLS = 6
X0, Z0, WORLD = -400.0, -100.0, 800.0
MAX_VISIBLE_TRIS = 4000
NEAREST_SPRITE_DEPTH = 1.6  # the storyboard scatters no prop nearer and draws none at a lesser depth
MAX_HOLE_PIXELS = 0
MAX_TREES, MAX_TUFTS, MAX_FLOWERS = 320, 420, 1100
SECTIONS = [
    ("overlook", 0, 239), ("descent", 240, 509), ("river", 510, 929),
    ("pines", 930, 1199), ("meadow", 1200, 1499), ("flowers", 1500, 1799),
]
# frame, z, side offset, height, aim z, aim side offset, horizon row
STOPS = [
    (0, -60, 0, 46, 260, 0, 92),
    (360, 70, -6, 10, 330, 0, 118),
    (720, 205, -3, 3.2, 420, 0, 124),
    (1065, 395, -62, 7, 600, -20, 122),
    (1350, 455, -34, 3, 560, -30, 128),
    (1700, 462, -36, 0.95, 560, -30, 140),
]


def build(out, hash_seed):
    env = dict(os.environ, PYTHONHASHSEED=str(hash_seed))
    subprocess.run(
        [sys.executable, str(ROOT / "tools" / "world" / "build_world.py"), "--out", str(out), "--quiet"],
        check=True, env=env,
    )


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("world")
    a, b = d / "a.bin", d / "b.bin"
    build(a, 1)
    build(b, 2)
    return a, b


@pytest.fixture(scope="session")
def world(built):
    return worldfile.read_world(built[0])


@pytest.fixture(scope="session")
def terrain():
    import terrain as terrain_module

    return terrain_module.build_terrain()


def river_x(z):
    return 38 * math.sin(z * 0.011 + 0.4) + 16 * math.sin(z * 0.027 + 2.1) + 6 * math.sin(z * 0.07)


def camera_axes(yaw, pitch):
    """Right, up and back in the world: Ry(yaw) * Rx(pitch), from the header's definition."""
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    r = ry @ rx
    return r[:, 0], r[:, 1], r[:, 2]


def project(frame, points):
    """Screen x, y and depth of world points, as the C API's project does it."""
    right, up, back = camera_axes(float(frame["yaw"]), float(frame["pitch"]))
    d = np.asarray(points, dtype=float) - np.asarray(frame["eye"], dtype=float)
    depth = -(d @ back)
    return 160.0 + FOCAL * (d @ right) / depth, 160.0 - FOCAL * (d @ up) / depth, depth


def land_ids(world):
    return [i for i, m in enumerate(world.meshes) if m.kind == MESH_LAND]


def spacing_of(mesh):
    return 2.0 * 2 ** mesh.level


def chunk_rect(mesh):
    """A land mesh's chunk: x0, x1, z0, z1 in the file's space. The mesh's own bounds won't do, as
    the river takes bites out of it. Any triangle's centre is inside the chunk."""
    size = spacing_of(mesh) * CHUNK_CELLS
    centre = mesh.xyz[mesh.idx[0]].mean(axis=0)
    x0 = X0 + math.floor((centre[0] - X0) / size) * size
    z0 = Z0 + math.floor((-centre[2] - Z0) / size) * size
    x1, z1 = min(x0 + size, X0 + WORLD), min(z0 + size, Z0 + WORLD)
    return x0, x1, -z1, -z0


def side_profile(mesh, axis, coord):
    """Along the side where xyz[axis] == coord: positions, and the highest and lowest y at each.
    Where the river takes the land away there are no positions."""
    along = 2 - axis  # 0 <-> 2
    on = np.abs(mesh.xyz[:, axis] - coord) < 1e-3
    pos = np.round(mesh.xyz[on, along], 3)
    y = mesh.xyz[on, 1]
    knots = np.unique(pos)
    top = np.array([y[pos == k].max() for k in knots])
    bottom = np.array([y[pos == k].min() for k in knots])
    return knots, top, bottom


def eval_profile(knots, values, s, spacing):
    """values at s, or NaN off the end or in a gap (no surface there: it is under the water)."""
    i = np.searchsorted(knots, s, side="right") - 1
    if i < 0 or s > knots[-1] + 1e-6:
        return float("nan")
    if i == len(knots) - 1:
        return float(values[i])
    if knots[i + 1] - knots[i] > spacing + 1e-3:
        return float("nan")
    t = (s - knots[i]) / (knots[i + 1] - knots[i])
    return float(values[i] + (values[i + 1] - values[i]) * t)


def shared_side(ra, rb):
    """The side two chunk rectangles share: (axis, coord, lo, hi), or None."""
    ax0, ax1, az0, az1 = ra
    bx0, bx1, bz0, bz1 = rb
    lo, hi = max(az0, bz0), min(az1, bz1)
    if hi - lo > 1e-3:
        if abs(ax1 - bx0) < 1e-3:
            return 0, ax1, lo, hi
        if abs(ax0 - bx1) < 1e-3:
            return 0, ax0, lo, hi
    lo, hi = max(ax0, bx0), min(ax1, bx1)
    if hi - lo > 1e-3:
        if abs(az1 - bz0) < 1e-3:
            return 2, az1, lo, hi
        if abs(az0 - bz1) < 1e-3:
            return 2, az0, lo, hi
    return None


def skirt_profile(mesh):
    """A skirt mesh: (axis, coord, the way it faces along that axis, knots, tops, bottoms)."""
    a, b, c = (mesh.xyz[mesh.idx[:, k]].astype(float) for k in range(3))
    n = np.cross(b - a, c - a)
    axis = 0 if np.abs(n[:, 0]).max() > np.abs(n[:, 2]).max() else 2
    assert np.abs(n[:, 2 - axis]).max() < 1e-3 and np.abs(n[:, 1]).max() < 1e-3, "a skirt must be flat and vertical"
    facing = np.sign(n[:, axis])
    assert (facing == facing[0]).all(), "one skirt faces one way"
    coord = float(mesh.xyz[0, axis])
    knots, top, bottom = side_profile(mesh, axis, coord)
    return axis, coord, float(facing[0]), knots, top, bottom


def budget_rows(world):
    rows = []
    for name, first, last in SECTIONS:
        tris, spr = [], []
        for seg in range(first // world.segment_frames, last // world.segment_frames + 1):
            entries = world.segment_entries(seg)
            tris.append(sum(world.meshes[int(e["mesh"])].ntris for e in entries if e["mesh"] != NONE))
            spr.append(sum(int(e["count"]) for e in entries if e["batch"] != NONE))
        rows.append((name, max(tris), sum(tris) / len(tris), max(spr), sum(spr) / len(spr)))
    return rows


def sprite_counts(world, seg):
    trees = tufts = flowers = 0
    for e in world.segment_entries(seg):
        if e["batch"] == NONE or e["count"] == 0:
            continue
        slots = world.batch_sprites(int(e["batch"]), int(e["count"]))["slot"]
        trees += int(np.isin(slots, list(PINE_SLOTS)).sum())
        flowers += int(np.isin(slots, list(FLOWER_SLOTS)).sum())
        tufts += int(np.isin(slots, list(TUFT_SLOTS)).sum())
    return trees, tufts, flowers


# ── The brief's tests ──────────────────────────────────────────────────────


def test_deterministic(built):
    a, b = built
    assert a.read_bytes() == b.read_bytes()


def test_mesh_limits(world):
    assert world.meshes
    for m in world.meshes:
        assert 1 <= m.nverts <= 4096
        assert 1 <= m.ntris <= 8192
        assert int(m.idx.max()) < m.nverts
        assert np.isfinite(m.xyz).all() and np.isfinite(m.uv).all()
        assert m.nverts <= MAX_TERRAIN_VERTS, "over the fast SRAM scratch"


def test_file_size(world):
    assert world.size < 4_000_000


def test_every_frame_has_segment(world):
    assert world.frame_count == 1800
    assert len(world.frames) == 1800
    assert world.segment_frames == 15
    assert len(world.segments) == 120
    assert (world.frames["segment"] == np.arange(1800) // 15).all()
    for s in world.segments:
        assert s["draw_count"] > 0
        assert s["draw_first"] + s["draw_count"] <= len(world.drawlist)
        assert s["mirror_first"] + s["mirror_count"] <= len(world.mirrorlist)
    assert (world.drawlist["mesh"][world.drawlist["mesh"] != NONE] < len(world.meshes)).all()
    assert (world.drawlist["batch"][world.drawlist["batch"] != NONE] < len(world.batches)).all()
    for e in world.drawlist:
        if e["batch"] != NONE:
            assert e["count"] <= world.batches[int(e["batch"])]["count"]


def test_sections_cover_all_frames(world):
    got = [(s["name"].decode(), int(s["first_frame"]), int(s["last_frame"])) for s in world.sections]
    assert got == SECTIONS
    for i, (_, first, last) in enumerate(SECTIONS):
        assert (world.frames["section"][first:last + 1] == i).all()


def test_no_cracks_at_lod_boundary(world):
    """For every side two chunks of different levels share in a segment, wherever the surfaces
    differ above the water, a skirt the segment draws spans the step: it hangs from the higher
    surface to the lower, and faces the lower chunk's side. A skirt facing away from the camera is
    culled and hides nothing, so a step counts only for a camera on the lower chunk's side at some
    frame of the segment: from the other side the higher surface itself is in the way. Chunks of
    one level share their vertices exactly."""
    land = land_ids(world)
    rects = {i: chunk_rect(world.meshes[i]) for i in land}
    skirts = {i: skirt_profile(m) for i, m in enumerate(world.meshes) if m.kind == MESH_SKIRT}
    profiles = {}
    steps = same_level = 0

    def profile(i, axis, coord):
        key = (i, axis, coord)
        if key not in profiles:
            profiles[key] = side_profile(world.meshes[i], axis, coord)
        return profiles[key]

    checked_same = set()
    for seg in range(len(world.segments)):
        entries = world.segment_entries(seg)
        ids = sorted({int(e["mesh"]) for e in entries if e["mesh"] != NONE})
        listed_land = [i for i in ids if world.meshes[i].kind == MESH_LAND]
        listed_skirts = [skirts[i] for i in ids if world.meshes[i].kind == MESH_SKIRT]
        eyes = world.frames["eye"][seg * world.segment_frames:(seg + 1) * world.segment_frames].astype(float)
        for pi, a in enumerate(listed_land):
            for b in listed_land[pi + 1:]:
                shared = shared_side(rects[a], rects[b])
                if shared is None:
                    continue
                axis, coord, lo, hi = shared
                ga, gb = spacing_of(world.meshes[a]), spacing_of(world.meshes[b])
                ka, ta, _ = profile(a, axis, coord)
                kb, tb, _ = profile(b, axis, coord)
                if ga == gb:
                    if (a, b) in checked_same:
                        continue
                    checked_same.add((a, b))
                    same_level += 1
                    for s in np.intersect1d(ka, kb):
                        ha, hb = ta[np.searchsorted(ka, s)], tb[np.searchsorted(kb, s)]
                        assert ha == hb, f"same level, meshes {a} {b}, at {s}: {ha} != {hb}"
                    continue
                for s in np.union1d(ka, kb):
                    if not lo - 1e-3 <= s <= hi + 1e-3:
                        continue
                    ha, hb = eval_profile(ka, ta, s, ga), eval_profile(kb, tb, s, gb)
                    if math.isnan(ha) or math.isnan(hb):
                        continue  # one surface is under the water here: the water hides the step
                    hi_y, lo_y = max(ha, hb), max(min(ha, hb), 0.0)
                    if hi_y - lo_y < 0.02:
                        continue
                    higher, lower = (a, b) if ha >= hb else (b, a)
                    towards_lower = 1.0 if (rects[lower][0 if axis == 0 else 2] + rects[lower][1 if axis == 0 else 3]) / 2 > coord else -1.0
                    if not (towards_lower * (eyes[:, axis] - coord) > 0).any():
                        continue
                    steps += 1
                    ok = False
                    for sx, sc, facing, knots, top, bottom in listed_skirts:
                        if sx != axis or abs(sc - coord) > 1e-3 or facing != towards_lower:
                            continue
                        t = eval_profile(knots, top, s, spacing_of(world.meshes[higher]))
                        low = eval_profile(knots, bottom, s, spacing_of(world.meshes[higher]))
                        if not math.isnan(low) and t >= hi_y - 0.02 and low <= lo_y + 0.02:
                            ok = True
                            break
                    assert ok, (
                        f"segment {seg}: meshes {a} (g={ga}) and {b} (g={gb}), axis {axis} at {coord}, "
                        f"position {s}: surfaces {ha:.2f} and {hb:.2f}, no skirt listed spans the step"
                    )
    assert steps > 100 and same_level > 100, f"checked {steps} steps and {same_level} sides: too few to mean much"


def test_visible_triangles_budget(world, capsys):
    rows = budget_rows(world)
    with capsys.disabled():
        print("\nsection    tris max  tris mean  sprites max  sprites mean")
        for name, t_max, t_mean, s_max, s_mean in rows:
            print(f"{name:<10} {t_max:>8} {t_mean:>10.0f} {s_max:>12} {s_mean:>13.0f}")
    assert max(r[1] for r in rows) <= MAX_VISIBLE_TRIS


def test_camera_above_ground(world, terrain):
    x = world.frames["eye"][:, 0].astype(float)
    y = world.frames["eye"][:, 1].astype(float)
    z = -world.frames["eye"][:, 2].astype(float)
    clearance = y - terrain.ground(x, z)
    assert clearance.min() >= 0.6, f"frame {int(clearance.argmin())}: {clearance.min():.2f} m"


# ── What the dispatch's rulings and the C API add ──────────────────────────


def test_stops_are_where_the_storyboard_put_them(world, terrain):
    for frame, z, off, h, az, aoff, row in STOPS:
        f = world.frames[frame]
        x = river_x(z) + off
        assert float(f["eye"][0]) == pytest.approx(x, abs=0.01)
        assert float(f["eye"][2]) == pytest.approx(-z, abs=0.01)
        assert float(f["eye"][1]) == pytest.approx(float(terrain.ground(x, z)) + h, abs=0.02)
        assert float(f["pitch"]) == pytest.approx(math.atan((row - 160) / FOCAL), abs=1e-4)
        # The aim point lands in the middle column, whichever way yaw's sign runs.
        aim = (river_x(az) + aoff, float(f["eye"][1]), -az)
        sx, _, depth = project(f, [aim])
        assert depth[0] > 0
        assert sx[0] == pytest.approx(160.0, abs=0.5)
        # And the horizon is at its row.
        horizon = np.array(f["eye"], dtype=float) + 1e5 * np.array([
            aim[0] - float(f["eye"][0]), 0.0, aim[2] - float(f["eye"][2])])
        _, sy, _ = project(f, [horizon])
        assert sy[0] == pytest.approx(row, abs=0.5)


def test_camera_moves_smoothly_and_settles(world):
    eye = world.frames["eye"].astype(float)
    speed = np.linalg.norm(np.diff(eye, axis=0), axis=1)
    assert speed.max() < 1.5, f"{speed.max():.2f} m a frame"
    assert np.abs(np.diff(speed)).max() < 0.05, "the camera jerks"
    assert (np.diff(eye[:, 2]) <= 1e-4).all(), "the camera runs back along the valley"
    yaw_step = np.abs(np.diff(world.frames["yaw"].astype(float)))
    assert yaw_step.max() < 0.01, f"{yaw_step.max():.4f} rad a frame"
    assert speed[-1] < speed[1700 - 1] and speed[-1] < 1e-3, "does not ease to a stop"
    assert np.linalg.norm(eye[-1] - eye[1700]) < 3.0, "the last frames go too far past stop 6"
    assert np.linalg.norm(eye[-1] - eye[1700]) > 0.05, "the last frames don't move past stop 6"


def test_no_reflection_baked_yet(world):
    f = world.frames
    assert (f["water_row0"] > f["water_row1"]).all()
    assert len(world.mirrorlist) == 0
    assert (world.segments["mirror_count"] == 0).all()
    for m in world.meshes:
        assert not (m.flags & PC3D_TM_BLEND).any()


def test_no_terrain_under_water(world):
    for m in world.meshes:
        if m.kind == MESH_LAND:
            assert m.xyz[:, 1].min() >= 0.0
        elif m.kind == MESH_SKIRT:
            assert (m.xyz[m.idx, 1].max(axis=1) >= 0.0).all()


def test_triangles_face_the_way_the_api_needs(world):
    """Counter-clockwise from the front, in a right-handed world: land and water up. (Skirts: the
    crack test checks they face the neighbour.)"""
    for m in world.meshes:
        if m.kind == MESH_SKIRT:
            continue
        a, b, c = (m.xyz[m.idx[:, k]].astype(float) for k in range(3))
        ny = np.cross(b - a, c - a)[:, 1]
        assert (ny >= 0).all(), "a triangle facing down"
        assert (ny > 0).mean() > 0.99, "too many degenerate triangles"
        if m.kind == MESH_WATER:
            assert (m.xyz[:, 1] == 0).all()
            assert (m.tex == TEX_WATER).all()


def test_chunks_do_not_overlap(world):
    rects = {i: chunk_rect(world.meshes[i]) for i in land_ids(world)}
    for seg in range(len(world.segments)):
        ids = sorted({int(e["mesh"]) for e in world.segment_entries(seg)
                      if e["mesh"] != NONE and world.meshes[int(e["mesh"])].kind == MESH_LAND})
        for pi, a in enumerate(ids):
            ax0, ax1, az0, az1 = rects[a]
            for b in ids[pi + 1:]:
                bx0, bx1, bz0, bz1 = rects[b]
                overlap = min(ax1, bx1) - max(ax0, bx0) > 1e-3 and min(az1, bz1) - max(az0, bz0) > 1e-3
                assert not overlap, f"segment {seg}: meshes {a} and {b} cover the same ground"


def test_nothing_in_view_is_left_out(world, terrain):
    """Ground above the water inside the true frustum lies in a chunk the segment draws, at
    every frame of the segment, so a culling mistake can't open a hole in the valley."""
    xs, zs = np.meshgrid(np.arange(-396.0, 400.0, 8.0), np.arange(-96.0, 700.0, 8.0))
    gx, gz = xs.ravel(), zs.ravel()
    gy = terrain.height_at(gx, gz)
    keep = gy > 0.0
    points = np.column_stack((gx[keep], gy[keep], -gz[keep]))
    rects = {i: chunk_rect(world.meshes[i]) for i in land_ids(world)}
    for seg in range(len(world.segments)):
        ids = [int(e["mesh"]) for e in world.segment_entries(seg) if e["mesh"] != NONE and int(e["mesh"]) in rects]
        box = np.array([rects[i] for i in ids])
        for frame in (seg * 15, seg * 15 + 14):
            sx, sy, depth = project(world.frames[frame], points)
            on_screen = (depth > 1.0) & (depth < world.globals.zfar) & (sx >= 0) & (sx < 320) & (sy >= 0) & (sy < 320)
            p = points[on_screen]
            inside = ((p[:, 0, None] >= box[:, 0] - 1e-3) & (p[:, 0, None] <= box[:, 1] + 1e-3)
                      & (p[:, 2, None] >= box[:, 2] - 1e-3) & (p[:, 2, None] <= box[:, 3] + 1e-3)).any(axis=1)
            assert inside.all(), f"frame {frame}: {int((~inside).sum())} ground points in view, no chunk"


def test_finest_level_stays_near_the_path(world):
    """The finest chunks exist only where the camera passes, which bounds the file."""
    eyes = world.frames["eye"][:, [0, 2]].astype(float)
    for m in world.meshes:
        if m.kind == MESH_LAND and m.level == 0:
            centre = m.xyz[:, [0, 2]].mean(axis=0)
            assert np.hypot(*(eyes - centre).T).min() < 100.0


def test_rendered_frames_have_no_holes(world):
    """Draw frames along the whole shot with a magenta background and no sprites: below the land's
    outline nothing magenta may show. This is what a crack or a missing strip of water looks like."""
    import preview

    scene = preview.Scene(world)
    worst = {}
    for frame in range(0, 1800, 45):
        _, stats = preview.render(scene, frame, holes=True)
        worst[frame] = stats["holes"]
    assert max(worst.values()) <= MAX_HOLE_PIXELS, worst


def test_sprite_counts_within_the_storyboards(world):
    worst = np.array([sprite_counts(world, seg) for seg in range(len(world.segments))]).max(axis=0)
    assert worst[0] <= MAX_TREES and worst[1] <= MAX_TUFTS and worst[2] <= MAX_FLOWERS, worst
    flowers_end = sprite_counts(world, len(world.segments) - 1)[2]
    assert flowers_end > 600, f"the ending has only {flowers_end} flowers"


def test_no_sprite_on_screen_nearer_than_the_storyboard_allows(world):
    """In every frame, each sprite the frame draws whose box reaches the screen is at least 1.6 m
    deep, the storyboard's limit. Depth is never more than distance, so it is at least 1.6 m
    away too. Measured as the renderer places sprites: centred on (x, y, z), `size` high, as wide
    as its image's shape makes it."""
    aspect = np.array([im.w / im.h for im in world.images])
    worst = (np.inf, None)
    for seg in range(len(world.segments)):
        listed = [world.batch_sprites(int(e["batch"]), int(e["count"]))
                  for e in world.segment_entries(seg) if e["batch"] != NONE and e["count"] > 0]
        s = np.concatenate(listed)
        p = np.column_stack((s["x"], s["y"], s["z"])).astype(float)
        size = s["size"].astype(float)
        for frame in range(seg * world.segment_frames, (seg + 1) * world.segment_frames):
            right, up, back = camera_axes(float(world.frames[frame]["yaw"]), float(world.frames[frame]["pitch"]))
            d = p - np.array(world.frames[frame]["eye"], dtype=float)
            depth = -(d @ back)
            k = FOCAL / np.maximum(depth, 1e-6)
            sx, sy = 160.0 + (d @ right) * k, 160.0 - (d @ up) * k
            h = size * k
            w = h * aspect[s["slot"]]
            shown = (depth > 0) & (sx + w / 2 > 0) & (sx - w / 2 < 320) & (sy + h / 2 > 0) & (sy - h / 2 < 320)
            if shown.any() and depth[shown].min() < worst[0]:
                worst = (float(depth[shown].min()), frame)
    assert worst[0] >= NEAREST_SPRITE_DEPTH, f"frame {worst[1]}: a sprite on screen at {worst[0]:.2f} m"


def test_sprites_stand_on_the_ground(world, terrain):
    s = world.sprites
    base = s["y"].astype(float) - s["size"].astype(float) / 2
    ground = terrain.ground(s["x"].astype(float), -s["z"].astype(float))
    assert np.abs(base - ground).max() < 0.05
    assert (s["slot"] < len(world.images)).all()


def test_batches_cover_each_sprite_once(world):
    order = np.argsort(world.batches["first"])
    first = world.batches["first"][order].astype(np.int64)
    count = world.batches["count"][order].astype(np.int64)
    assert first[0] == 0
    assert (first[1:] == first[:-1] + count[:-1]).all()
    assert first[-1] + count[-1] == len(world.sprites)


def test_modulators_land_at_x1(world):
    """A texel at 31 (63 for green) times a vertex colour at its maximum is x1.5, so a tile whose
    mean is not 2/3 of the maximum shifts the whole world's brightness. Water too: its colour is in
    its vertices, which are what the fog reaches."""
    for m in world.meshes:
        if m.kind == MESH_WATER:
            assert (m.color == m.color[0]).all() and m.color[0] != 0xFFFF
    for slot in range(TEX_SKY):
        tex = world.textures[slot]
        assert tex.nmips == 5 and tex.lg_w == 6 and tex.lg_h == 6
        for mip in tex.mips:
            px = mip.astype(float)
            r = ((mip >> 11) & 31).astype(float) / 31 * 1.5
            g = ((mip >> 5) & 63).astype(float) / 63 * 1.5
            b = (mip & 31).astype(float) / 31 * 1.5
            for mean in (r.mean(), g.mean(), b.mean()):
                assert mean == pytest.approx(1.0, abs=0.02), (slot, px.shape, mean)


def test_sky_and_globals(world):
    g = world.globals
    assert g.sky_tex == TEX_SKY
    sky = world.textures[g.sky_tex]
    assert (sky.lg_w, sky.lg_h, sky.nmips) == (10, 7, 1)
    assert 0 < g.sky_horizon_row < 128
    assert 0 <= g.fog_near < g.fog_far
    assert g.fov_y == pytest.approx(FOV_Y)
    assert 0 < g.znear < g.zfar
    # The sky's top row repeats above the texture when the horizon is low on screen, so it must
    # not hold clouds, which would smear into columns.
    top = sky.mips[0][0]
    assert np.ptp((top >> 11) & 31) <= 1 and np.ptp((top >> 5) & 63) <= 2 and np.ptp(top & 31) <= 1


def test_every_image_is_keyed(world):
    """Each image has a key, and both keyed (hole) and opaque pixels."""
    assert len(world.images) == 10
    for im in world.images:
        assert im.key != 0
        hole = im.pixels == im.key
        assert hole.any() and not hole.all()


def test_sections_align_for_the_app(world):
    for name, off in world.offsets.items():
        assert off % 4 == 0, name
