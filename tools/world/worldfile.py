"""Reads data/world.bin, for the tests and the preview. The file's format, version 1:

Little-endian. Every section starts on a 4-byte boundary, and so does every variable-size
record in one, so the app can point straight into a loaded file.

header, 104 B:
    char magic[4] "MNDR"; u32 version; u32 frames; u32 segment_frames (a segment is this many
    frames); then (u32 count, u32 byte offset) for each of the eleven sections below, in order.

frames[]     28 B  f32 eye[3], yaw, pitch; u16 segment; u8 section; u8 pad;
                   i16 water_row0, water_row1: the screen rows, inclusive, that the frame's near
                   water touches when the frame reflects; row0 > row1 (1, 0): it does not reflect
sections[]   24 B  char name[16], NUL padded; u32 first_frame, last_frame
segments[]   16 B  u32 draw_first, draw_count, mirror_first, mirror_count
drawlist[]    6 B  u16 mesh (0xFFFF none); u16 batch (0xFFFF none); u16 sprite_count, the first
                   N of the batch to draw
mirrorlist[]  6 B  as drawlist[]: what a reflecting frame of the segment draws reflected. Land and
                   skirt meshes of the draw list with a point above 5 m (visibility.MIRROR_MIN_HEIGHT),
                   and its tree batches at the same counts, whose reflection can reach the water rows
meshes[]      var  in id order: u32 nverts, ntris; f32 bias (drawMesh's, per mesh); u8 kind (0
                   land, 1 skirt, 2 water, 3 rock), u8 level (a chunk's or a rock's level of
                   detail; for water, 0 is the near strip and 1, 2 ribbons); u16 pad; then
                   pc3d_mesh_desc_t's arrays:
                   f32 xyz[3n], uv[2n]; u16 color[n], idx[3t]; u8 tex[t], flags[t]; pad to 4.
                   No mesh is flagged PC3D_TM_BLEND here: the loader makes near water's twin
batches[]     8 B  u32 first (index into sprites[]), u32 count
sprites[]    20 B  pc3d_sprite_t: f32 x, y, z, size; u32 slot
textures[]    var  in slot order: u8 lg_w, lg_h, nmips, pad; u16 pixels, mips tightly packed as
                   texAdd takes them; pad to 4
images[]      var  in slot order: u16 w, h, key, coarser; u16 pixels[w*h]; pad to 4. coarser: how
                   many smaller levels of the same variant follow this image, in the next slots
                   (0 for the last level, and in a file made before it was written, which then
                   gives the app no choice per sprite)
globals       32 B one record: i32 sky_tex, sky_horizon_row; f32 fog_near, fog_far;
                   u16 fog_colour, pad; f32 fov_y, znear, zfar

Drawing it with the C API (sdk/native/os.h), in this order:
  Once, at load:
    g = create(6000): the capacity is records (triangles and sprites) per scene, and the plan fixes
        6000. A scene here needs at most about 2,900 (tools/hostcheck prints the figure for each
        kind). A reflecting frame is two scenes, each with its own begin and its own records.
    setProjection(g, fov_y, znear, zfar). Without it the context keeps its 60 degree default.
    setFog(g, true, fog_near, fog_far, fog_colour); setSpriteFog(g, true).
    texAdd(g, lg_w, lg_h, nmips, pixels) for each texture in file order: the slot it returns is its
        index here, and meshes name textures by that slot.
    imageAdd(g, w, h, key, pixels) for each image in file order: the same for sprites' slots.
    setSkyImage(g, sky_tex, sky_horizon_row), only now: it refuses a slot texAdd has not given yet.
    meshNew(&desc) for each mesh, its id being its index here. meshNew copies the arrays, so the
        bytes it read from can go; the mesh itself must outlive every scene that draws it, so keep
        them all for the whole run. For near water (kind 2, level 0), meshNew a second time with
        every flag ORed with PC3D_TM_BLEND: its blended twin, drawn in its place when a frame
        reflects. Only near water is blended: it is painted behind everything (its bias) over land
        cut at the waterline, so in a reflecting frame only the reflection lies under it. Ribbons
        sort among coarse land that lies at the water's level under them, and stay opaque.
  Per frame:
    setCamera(g, eye, yaw, pitch, 0)
    texScroll(g, water's texture slot, 0, (frame % 250) * 0.004): the water moves 0.004 repeats
        along v a frame, a function of the frame number (texScroll takes an offset, not a step).
    If the frame reflects (water_row0 <= water_row1), first the reflection, in the water rows only:
        display setClipRect(0, water_row0, width, water_row1 - water_row0 + 1)
        setSkyRows(g, water_row0, water_row1); setMirror(g, true, 0): the water's plane is y 0
        begin(g, false, 0); the segment's mirrorlist, drawn as below; end(g)
        setMirror(g, false, 0); the clip rect back to the whole screen
        setSkyRows(g, 0, water_row0 - 1): the sky above the water only, so the reflection stays
    else setSkyRows(g, 0, 32767): the whole view.
    begin(g, false, 0): no clear, as the sky image (and the reflection) fills the whole view.
    for each entry of the frame's segment's drawlist, in order:
        mesh != 0xFFFF: drawMesh(g, mesh, NULL, origin, 1.0f, the mesh's bias), origin being a
            real float[3] of zeros (rot may be NULL, pos may not); near water's blended twin in
            its place when the frame reflects
        batch != 0xFFFF: drawSprites(g, &sprites[batch.first], sprite_count, 0)
    end(g)
  A frame reflects when some of its near water can be seen (visibility.py says which water is near
  and why). Its rows cover all of that near water on screen, hidden or not, so blended water always
  lies over the reflection; tools/hostcheck checks it through the renderer.

Coordinates are the C API's: right-handed, y up, the camera looks along -z at yaw 0. The river
valley runs towards -z; the design's "z" (a stop at z = 205) is world z = -205. Colours are
host-order RGB565. Texture slots: meadow, forest, rock, snow, sand, water, sky. Image slots: the
pines, then the flowers, then the tufts (PINE_SLOTS, FLOWER_SLOTS, TUFT_SLOTS below), each
variant at its levels, finest first, so a variant's level k is its first slot + k. A rock is a
mesh like the land's, placed and lit in the world (it is drawn at the origin like every mesh),
one mesh per rock and level of detail, kind 3; the app draws it as any other mesh.
"""
import struct
from dataclasses import dataclass

import numpy as np

MAGIC = b"MNDR"
VERSION = 1
NONE = 0xFFFF
SECTION_NAMES = (
    "frames", "sections", "segments", "drawlist", "mirrorlist", "meshes",
    "batches", "sprites", "textures", "images", "globals",
)
HEADER_SIZE = 16 + 8 * len(SECTION_NAMES)  # 104

FRAME_DT = np.dtype([
    ("eye", "<f4", 3), ("yaw", "<f4"), ("pitch", "<f4"), ("segment", "<u2"), ("section", "u1"),
    ("pad", "u1"), ("water_row0", "<i2"), ("water_row1", "<i2"),
])
SECTION_DT = np.dtype([("name", "S16"), ("first_frame", "<u4"), ("last_frame", "<u4")])
SEGMENT_DT = np.dtype([
    ("draw_first", "<u4"), ("draw_count", "<u4"), ("mirror_first", "<u4"), ("mirror_count", "<u4"),
])
DRAW_DT = np.dtype([("mesh", "<u2"), ("batch", "<u2"), ("count", "<u2")])
BATCH_DT = np.dtype([("first", "<u4"), ("count", "<u4")])
SPRITE_DT = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("size", "<f4"), ("slot", "<u4")])
GLOBALS_FMT = "<iiffHHfff"

# Texture slots, in file order; the first five are the land's materials.
TEX_MEADOW, TEX_FOREST, TEX_ROCK, TEX_SNOW, TEX_SAND, TEX_WATER, TEX_SKY = range(7)
MESH_LAND, MESH_SKIRT, MESH_WATER, MESH_ROCK = range(4)
# Image slots, in file order: each kind's variants, each at its levels, finest first.
PINE_VARIANTS, PINE_LEVELS = 3, 5
FLOWER_KINDS, FLOWER_LEVELS = 4, 5
TUFT_VARIANTS, TUFT_LEVELS = 3, 4
PINE_SLOTS = range(0, PINE_VARIANTS * PINE_LEVELS)
FLOWER_SLOTS = range(PINE_SLOTS.stop, PINE_SLOTS.stop + FLOWER_KINDS * FLOWER_LEVELS)
TUFT_SLOTS = range(FLOWER_SLOTS.stop, FLOWER_SLOTS.stop + TUFT_VARIANTS * TUFT_LEVELS)


def image_slot(slots, levels, variant, level=0):
    """The slot of a variant's level, in a kind's slots with `levels` levels to a variant."""
    return slots.start + variant * levels + level


@dataclass
class Mesh:
    nverts: int
    ntris: int
    bias: float
    kind: int
    level: int
    xyz: np.ndarray
    uv: np.ndarray
    color: np.ndarray
    idx: np.ndarray
    tex: np.ndarray
    flags: np.ndarray


@dataclass
class Texture:
    lg_w: int
    lg_h: int
    nmips: int
    mips: list  # one height x width array per level


@dataclass
class Image:
    w: int
    h: int
    key: int
    pixels: np.ndarray
    coarser: int = 0


@dataclass
class Globals:
    sky_tex: int
    sky_horizon_row: int
    fog_near: float
    fog_far: float
    fog_colour: int
    fov_y: float
    znear: float
    zfar: float


@dataclass
class World:
    size: int
    frame_count: int
    segment_frames: int
    offsets: dict
    frames: np.ndarray
    sections: np.ndarray
    segments: np.ndarray
    drawlist: np.ndarray
    mirrorlist: np.ndarray
    meshes: list
    batches: np.ndarray
    sprites: np.ndarray
    textures: list
    images: list
    globals: Globals

    def batch_sprites(self, batch, count=None):
        b = self.batches[batch]
        n = int(b["count"]) if count is None else int(count)
        return self.sprites[int(b["first"]):int(b["first"]) + n]

    def segment_entries(self, segment):
        s = self.segments[segment]
        return self.drawlist[int(s["draw_first"]):int(s["draw_first"]) + int(s["draw_count"])]


def _align4(n):
    return (n + 3) & ~3


def _read_meshes(buf, off, count):
    meshes = []
    for _ in range(count):
        n, t, bias, kind, level, _pad = struct.unpack_from("<IIfBBH", buf, off)
        off += 16
        xyz = np.frombuffer(buf, "<f4", 3 * n, off).reshape(n, 3)
        off += 12 * n
        uv = np.frombuffer(buf, "<f4", 2 * n, off).reshape(n, 2)
        off += 8 * n
        color = np.frombuffer(buf, "<u2", n, off)
        off += 2 * n
        idx = np.frombuffer(buf, "<u2", 3 * t, off).reshape(t, 3)
        off += 6 * t
        tex = np.frombuffer(buf, "u1", t, off)
        off += t
        flags = np.frombuffer(buf, "u1", t, off)
        off = _align4(off + t)
        meshes.append(Mesh(n, t, bias, kind, level, xyz, uv, color, idx, tex, flags))
    return meshes


def _read_textures(buf, off, count):
    textures = []
    for _ in range(count):
        lg_w, lg_h, nmips, _pad = struct.unpack_from("<BBBB", buf, off)
        off += 4
        mips = []
        for k in range(nmips):
            h, w = 1 << (lg_h - k), 1 << (lg_w - k)
            mips.append(np.frombuffer(buf, "<u2", w * h, off).reshape(h, w))
            off += 2 * w * h
        off = _align4(off)
        textures.append(Texture(lg_w, lg_h, nmips, mips))
    return textures


def _read_images(buf, off, count):
    images = []
    for _ in range(count):
        w, h, key, coarser = struct.unpack_from("<HHHH", buf, off)
        off += 8
        images.append(Image(w, h, key, np.frombuffer(buf, "<u2", w * h, off).reshape(h, w), coarser))
        off = _align4(off + 2 * w * h)
    return images


def read_world(path):
    with open(path, "rb") as f:
        buf = f.read()
    if buf[:4] != MAGIC:
        raise ValueError("not a world file")
    version, frame_count, segment_frames = struct.unpack_from("<III", buf, 4)
    if version != VERSION:
        raise ValueError(f"world version {version}")
    table = struct.unpack_from(f"<{2 * len(SECTION_NAMES)}I", buf, 16)
    counts = dict(zip(SECTION_NAMES, table[0::2]))
    offsets = dict(zip(SECTION_NAMES, table[1::2]))

    def array(name, dt):
        return np.frombuffer(buf, dt, counts[name], offsets[name])

    g = struct.unpack_from(GLOBALS_FMT, buf, offsets["globals"])
    return World(
        size=len(buf),
        frame_count=frame_count,
        segment_frames=segment_frames,
        offsets=offsets,
        frames=array("frames", FRAME_DT),
        sections=array("sections", SECTION_DT),
        segments=array("segments", SEGMENT_DT),
        drawlist=array("drawlist", DRAW_DT),
        mirrorlist=array("mirrorlist", DRAW_DT),
        meshes=_read_meshes(buf, offsets["meshes"], counts["meshes"]),
        batches=array("batches", BATCH_DT),
        sprites=array("sprites", SPRITE_DT),
        textures=_read_textures(buf, offsets["textures"], counts["textures"]),
        images=_read_images(buf, offsets["images"], counts["images"]),
        globals=Globals(g[0], g[1], g[2], g[3], g[4], g[6], g[7], g[8]),
    )
