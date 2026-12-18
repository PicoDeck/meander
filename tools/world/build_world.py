#!/usr/bin/env python3
"""Bakes the world into one file, data/world.bin; worldfile.py has its format. Seeded throughout,
so a build is byte-identical to the last. Usage: build_world.py [--out PATH] [--quiet]"""
import argparse
import os
import pathlib
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import art  # noqa: E402
import chunks  # noqa: E402
import path as camera_path  # noqa: E402
import rocks as rocks_module  # noqa: E402
import terrain as terrain_module  # noqa: E402
import visibility  # noqa: E402
import worldfile  # noqa: E402
from worldfile import NONE  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent

# Linear stand-in for the mockup's exponential fog (1 - exp(-d / 780)) over the valley's range.
FOG_NEAR, FOG_FAR = 0.0, 1100.0


def _pad4(b):
    return b + bytes(-len(b) % 4)


def _pack_mesh(m):
    n, t = len(m.xyz), len(m.idx)
    return _pad4(b"".join((
        struct.pack("<IIfBBH", n, t, m.bias, m.kind, m.level, 0),
        m.xyz.astype("<f4").tobytes(),
        m.uv.astype("<f4").tobytes(),
        m.color.astype("<u2").tobytes(),
        m.idx.astype("<u2").tobytes(),
        m.tex.astype("u1").tobytes(),
        m.flags.astype("u1").tobytes(),
    )))


def _pack_textures(tiles, sky):
    out = []
    for px in tiles:
        out.append(_pad4(struct.pack("<BBBB", 6, 6, 5, 0) + px.astype("<u2").tobytes()))
    out.append(_pad4(struct.pack("<BBBB", 10, 7, 1, 0) + sky.astype("<u2").tobytes()))
    return out


def _pack_images(images, coarser):
    out = []
    for px, n in zip(images, coarser, strict=True):
        h, w = px.shape
        out.append(_pad4(struct.pack("<HHHH", w, h, art.KEY, n) + px.astype("<u2").tobytes()))
    return out


def _fog_colour():
    return int(art.rgb565(art.FOG))


def _draw_order(cam, key_bounds):
    """Furthest first, so that what shares a depth bucket paints in a sensible order."""
    x0, x1, y0, y1, z0, z1 = key_bounds
    centre = np.array(((x0 + x1) / 2, (y0 + y1) / 2, -(z0 + z1) / 2))
    return -float(np.linalg.norm(centre - cam.eye[len(cam.eye) // 2]))


def bake(quiet=False):
    say = (lambda *a: None) if quiet else print
    t0 = time.time()
    terrain = terrain_module.build_terrain()
    path = camera_path.build_path(terrain)
    say(f"terrain and path: {time.time() - t0:.1f} s")

    meshes = chunks.TerrainMeshes(terrain)
    props = chunks.scatter_props(terrain, path)
    batches, batch_bounds, quarters = chunks.prop_batches(terrain, props)
    rocks = rocks_module.place_rocks(terrain, path)
    lists, skirts_need = visibility.bake_segments(meshes, batches, batch_bounds, quarters, rocks, path)
    say(f"visibility: {time.time() - t0:.1f} s")

    # Only what some segment draws goes in the file.
    mesh_data, mesh_ids = [], {}

    def add_mesh(tag, data):
        if data is None:
            mesh_ids[tag] = None
            return
        mesh_ids[tag] = len(mesh_data)
        mesh_data.append(data)

    for tag in sorted({("c", key) for seg in lists for key in seg.chunks}):
        add_mesh(tag, meshes.surface(tag[1]))
    for key, side in sorted(skirts_need):
        add_mesh(("s", key, side), meshes.skirt(key, side, sorted(skirts_need[(key, side)])))
    for tag in sorted({("w", key) for seg in lists for key in seg.water}):
        add_mesh(tag, chunks.water_mesh(tag[1]))
    for tag in sorted({("r", i, lod) for seg in lists for i, lod in seg.rocks}):
        add_mesh(tag, rocks_module.rock_mesh(terrain, rocks[tag[1]], tag[2]))

    batch_ids, batch_table, sprite_arrays, first = {}, [], [], 0
    for k in sorted({k for seg in lists for k, _ in seg.sprites}):
        sprites = chunks.level_batch(batches, quarters, k)
        batch_ids[k] = len(batch_table)
        batch_table.append((first, len(sprites)))
        sprite_arrays.append(sprites)
        first += len(sprites)

    frames = np.zeros(camera_path.FRAMES, dtype=worldfile.FRAME_DT)
    frames["eye"] = np.column_stack((path["x"], path["y"], -path["z"]))
    frames["yaw"] = path["yaw"]
    frames["pitch"] = path["pitch"]
    frames["segment"] = np.arange(camera_path.FRAMES) // camera_path.SEGMENT_FRAMES
    for i, (_, first_frame, last_frame) in enumerate(camera_path.SECTIONS):
        frames["section"][first_frame:last_frame + 1] = i
    rows = visibility.reflecting_rows(frames, lists, terrain)
    frames["water_row0"] = rows[:, 0]
    frames["water_row1"] = rows[:, 1]

    def tall(tag):
        mid = mesh_ids.get(tag)
        return mid is not None and float(mesh_data[mid].xyz[:, 1].max()) > visibility.MIRROR_MIN_HEIGHT

    mirror_lists = visibility.bake_mirror(meshes, lists, batch_bounds, frames, rows, tall)
    say(f"reflection: {time.time() - t0:.1f} s")

    def entries_of(seg, cam):
        """A list's draw entries, furthest first within each group: water, land, skirts and rocks,
        sprites."""
        entries = []
        for key in seg.water:
            entries.append((-1e9, _draw_order(cam, chunks.water_bounds(key)), mesh_ids[("w", key)], NONE, 0))
        for key in seg.chunks:
            bounds = meshes.bounds[key[0]][key[2] * chunks.chunks_per_side(key[0]) + key[1]]
            entries.append((0.0, _draw_order(cam, bounds), mesh_ids[("c", key)], NONE, 0))
        for key, side in seg.skirts:
            mid = mesh_ids[("s", key, side)]
            if mid is None:
                continue
            bounds = meshes.bounds[key[0]][key[2] * chunks.chunks_per_side(key[0]) + key[1]]
            entries.append((0.0, _draw_order(cam, bounds), mid, NONE, 0))
        for i, lod in seg.rocks:
            mid = mesh_ids[("r", i, lod)]
            if mid is not None:
                entries.append((0.0, _draw_order(cam, rocks[i].bounds()), mid, NONE, 0))
        for k, count in seg.sprites:
            entries.append((1.0, _draw_order(cam, visibility.bounds_of(batch_bounds, k)), NONE, batch_ids[k], count))
        entries.sort(key=lambda e: e[:3])
        return [e[2:] for e in entries]

    drawlist, mirrorlist, segments = [], [], []
    cams = visibility.segment_cameras(path)
    for seg, mirror, cam in zip(lists, mirror_lists, cams):
        draw, mirrored = entries_of(seg, cam), entries_of(mirror, cam)
        segments.append((len(drawlist), len(draw), len(mirrorlist), len(mirrored)))
        drawlist.extend(draw)
        mirrorlist.extend(mirrored)

    sections = np.zeros(len(camera_path.SECTIONS), dtype=worldfile.SECTION_DT)
    for i, (name, first_frame, last_frame) in enumerate(camera_path.SECTIONS):
        sections[i] = (name.encode(), first_frame, last_frame)

    say(f"meshes: {time.time() - t0:.1f} s")
    parts = {
        "frames": (len(frames), frames.tobytes()),
        "sections": (len(sections), sections.tobytes()),
        "segments": (len(segments), np.array(segments, dtype=worldfile.SEGMENT_DT).tobytes()),
        "drawlist": (len(drawlist), np.array(drawlist, dtype=worldfile.DRAW_DT).tobytes()),
        "mirrorlist": (len(mirrorlist), np.array(mirrorlist, dtype=worldfile.DRAW_DT).tobytes()),
        "meshes": (len(mesh_data), b"".join(_pack_mesh(m) for m in mesh_data)),
        "batches": (len(batch_table), np.array(batch_table, dtype=worldfile.BATCH_DT).tobytes()),
        "sprites": (first, b"".join(a.tobytes() for a in sprite_arrays)),
    }
    tiles = art.build_tiles()
    sky = art.build_sky(camera_path.FOCAL)
    textures = _pack_textures(tiles, sky)
    images = _pack_images(art.build_images(), art.coarser_levels())
    parts["textures"] = (len(textures), b"".join(textures))
    parts["images"] = (len(images), b"".join(images))
    parts["globals"] = (1, struct.pack(
        worldfile.GLOBALS_FMT, worldfile.TEX_SKY, art.SKY_HORIZON_ROW, FOG_NEAR, FOG_FAR, _fog_colour(), 0,
        camera_path.FOV_Y, visibility.ZNEAR, visibility.ZFAR,
    ))

    header = bytearray(worldfile.MAGIC + struct.pack(
        "<III", worldfile.VERSION, camera_path.FRAMES, camera_path.SEGMENT_FRAMES))
    body = bytearray()
    for name in worldfile.SECTION_NAMES:
        count, data = parts[name]
        body += bytes(-len(body) % 4)
        header += struct.pack("<II", count, worldfile.HEADER_SIZE + len(body))
        body += data
    return bytes(header) + bytes(body)


def budget_table(world):
    """The budget per section: triangles (rocks' included) and sprites a segment lists, its rocks,
    and its draw calls."""
    lines = ["| section | tris max | tris mean | rocks max | rock tris max | trees max | flowers max | tufts max | "
             "sprites max | sprites mean | meshes max |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in world.sections:
        first, last = int(row["first_frame"]), int(row["last_frame"])
        tris, sprites, trees, flowers, tufts, draws, rocks, rock_tris = [], [], [], [], [], [], [], []
        for seg in range(first // world.segment_frames, last // world.segment_frames + 1):
            entries = world.segment_entries(seg)
            ids = [int(e["mesh"]) for e in entries if e["mesh"] != NONE]
            tris.append(sum(world.meshes[i].ntris for i in ids))
            draws.append(len(ids))
            rocks.append(sum(world.meshes[i].kind == worldfile.MESH_ROCK for i in ids))
            rock_tris.append(sum(world.meshes[i].ntris for i in ids if world.meshes[i].kind == worldfile.MESH_ROCK))
            counts = [0, 0, 0]
            for e in entries:
                if e["batch"] != NONE:
                    slot = world.batch_sprites(int(e["batch"]), 1)["slot"][0]
                    counts[0 if slot in worldfile.PINE_SLOTS else 1 if slot in worldfile.FLOWER_SLOTS else 2] += int(e["count"])
            trees.append(counts[0])
            flowers.append(counts[1])
            tufts.append(counts[2])
            sprites.append(sum(counts))
        name = row["name"].decode()
        lines.append(f"| {name} | {max(tris)} | {sum(tris) / len(tris):.0f} | {max(rocks)} | {max(rock_tris)} | "
                     f"{max(trees)} | {max(flowers)} | {max(tufts)} | {max(sprites)} | {sum(sprites) / len(sprites):.0f} | "
                     f"{max(draws)} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "data" / "world.bin"))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    blob = bake(args.quiet)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)
    if not args.quiet:
        world = worldfile.read_world(out)
        kinds = [sum(m.kind == k for m in world.meshes)
                 for k in (worldfile.MESH_LAND, worldfile.MESH_SKIRT, worldfile.MESH_WATER, worldfile.MESH_ROCK)]
        near = sum(m.kind == worldfile.MESH_WATER and m.level == chunks.WATER_NEAR for m in world.meshes)
        reflecting = int((world.frames["water_row0"] <= world.frames["water_row1"]).sum())
        print(f"{out}: {len(blob)} bytes, {len(world.meshes)} meshes ({kinds[0]} land, {kinds[1]} skirts, "
              f"{kinds[2]} water, {near} of it near, {kinds[3]} rocks), largest {max(m.nverts for m in world.meshes)} vertices, "
              f"{len(world.batches)} batches, {len(world.sprites)} sprites, {len(world.drawlist)} draw entries, "
              f"{len(world.mirrorlist)} mirror entries, {reflecting} frames reflect, {time.time() - t0:.1f} s")
        print(budget_table(world))


if __name__ == "__main__":
    main()
