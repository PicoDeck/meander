// The baked world, world.bin, loaded into the renderer. tools/world/worldfile.py documents
// the file byte by byte and the calls that draw it; this is its reader on the device.
//
// What every frame reads stays in two PSRAM blocks: the frames, sections, segments and
// draw lists, and the sprite batches with their sprites. Meshes, textures and images are
// copied by the renderer as they are added, so the bytes they came from are freed at once.
// The near water is made twice, as the file has it and blended, for the frames that reflect.
#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "os.h"

#define WORLD_FILE_VERSION 1
#define WORLD_NONE 0xFFFFu
#define WORLD_MESH_WATER 2u  // a mesh's kind in the file: 0 land, 1 skirt, 2 water
// The level of water that reflects: the near strip, painted behind everything over land cut at
// the waterline, so that only the reflection lies under it. The others (ribbons) sort among
// land that lies at the water's level under them, and stay opaque.
#define WORLD_NEAR_WATER_LEVEL 0u
// Records (triangles and sprites) per scene. A scene here needs at most about 2,900 (a
// reflection's about 1,000); a reflecting frame is two scenes, each with its own records
// (tools/hostcheck prints both).
#define WORLD_CAPACITY 6000
// The most sections a world may have: the results keep a line for each, and the results
// screen a bar.
#define WORLD_MAX_SECTIONS 8
// The most sprite images a world may have: the renderer's own limit.
#define WORLD_MAX_IMAGES 64

// The API this app needs: gfx3d and the sys entries that came with it. Checked before
// anything touches api->gfx3d, which older firmware does not have.
#define MEANDER_API_VERSION 11u
static inline bool api_supported(uint32_t version) { return version >= MEANDER_API_VERSION; }

typedef struct {
  float eye[3], yaw, pitch;
  uint16_t segment;
  uint8_t section, pad;
  int16_t water_row0, water_row1;  // row0 > row1: no reflection this frame
} world_frame_t;

typedef struct {
  char name[16];  // NUL padded; not terminated when 16 long
  uint32_t first_frame, last_frame;
} world_section_t;

typedef struct {
  uint32_t draw_first, draw_count, mirror_first, mirror_count;
} world_segment_t;

typedef struct {
  uint16_t mesh;   // WORLD_NONE: none
  uint16_t batch;  // WORLD_NONE: none
  uint16_t count;  // how many of the batch's sprites, from its first
} world_entry_t;

typedef struct {
  uint32_t first, count;  // into sprites[]
} world_batch_t;

typedef struct {
  int32_t sky_tex, sky_horizon_row;
  float fog_near, fog_far;
  uint16_t fog_colour, pad;
  float fov_y, znear, zfar;
} world_globals_t;

typedef enum {
  WORLD_OK = 0,
  WORLD_MISSING,    // no file at the path
  WORLD_WRONG_VERSION,  // a world file of another version
  WORLD_DAMAGED,    // not a world file, cut short, or its counts and offsets disagree
  WORLD_NO_MEMORY,  // a qmiAlloc failed
  WORLD_REFUSED,    // the renderer refused something in it: bad data, or out of memory
  WORLD_CANCELLED,  // the progress callback set cancel: the user left while it loaded
} world_err_t;

typedef struct {
  // Read every frame. Each pointer is into one of the two blocks below.
  const world_frame_t *frames;
  const world_section_t *sections;
  const world_segment_t *segments;
  const world_entry_t *drawlist;
  const world_entry_t *mirrorlist;
  const world_batch_t *batches;
  const pc3d_sprite_t *sprites;
  uint32_t nframes, nsections, nsegments, ndraw, nmirror, nbatches, nsprites;
  world_globals_t globals;

  // Mesh i's handle and its drawMesh bias, and for near water its blended twin (NULL for the
  // others): the same mesh with every triangle PC3D_TM_BLEND, drawn in place of it in a frame
  // that reflects. Texture and image slots are their indexes in the file, as texAdd and
  // imageAdd gave them.
  pc3dmesh_t *meshes;
  pc3dmesh_t *blend;
  float *bias;
  uint32_t nmeshes, ntextures, nimages;
  int water_tex;  // the water meshes' texture slot, which scrolls; -1 with no water
  // Per image slot, its height in texels, and how many smaller levels of the same variant
  // follow it in the next slots (the file's images[] record): what run.c chooses a sprite's
  // level by. All 0 coarser in a file made before they were written: no choice, as before.
  uint16_t img_h[WORLD_MAX_IMAGES];
  uint8_t img_coarser[WORLD_MAX_IMAGES];
  // Room for the largest batch's sprites, each at the level run.c chose for it this frame.
  pc3d_sprite_t *sprite_scratch;

  void *lists_block;    // frames, sections, segments, drawlist, mirrorlist
  void *sprites_block;  // batches, sprites
  void *mesh_table;     // meshes[], blend[] and bias[]
  uint32_t kept_bytes;  // the three blocks above, and sprite_scratch
  uint32_t mesh_bytes;  // what the renderer's copies of the meshes take, twins included: 22 B a
                        // vertex and 8 a triangle

  // Set by the progress callback to stop the load at its next step (world_load clears it as
  // it starts): it returns false with WORLD_CANCELLED, having freed what it made.
  bool cancel;

  world_err_t err;
  char why[64];  // on failure, what went wrong, for the screen
} world_t;

// Opens the file and checks it is a world file of this version, reading only its header.
// False with w->err and w->why set otherwise. It allocates nothing.
bool world_check(const PicoCalcAPI *api, const char *path, world_t *w);

// Loads the whole file into g: projection, fog, textures, images, the sky, then meshes, in
// worldfile.py's order, and validates every index a frame will follow, and that the sections
// cover the frames in order. progress (may be NULL) hears 0..100 as it goes, and may set
// w->cancel. False with w->err and w->why set on any failure, having freed whatever it
// allocated; textures and images already added stay with g.
bool world_load(const PicoCalcAPI *api, pc3d_t g, const char *path, world_t *w, void (*progress)(int pct));

// Frees the meshes and blocks. The context, and its textures and images, are the caller's.
void world_free(const PicoCalcAPI *api, world_t *w);

// The first line of the message for a failed check or load.
const char *world_err_title(world_err_t err);
