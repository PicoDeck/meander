// Host tests for what the app reads before the run, run by `make test-host`: dev.json's parser
// and the track's path (src/dev.c), and world_load (src/world.c), over a fake API. The fake holds one file in memory,
// takes PSRAM from malloc, and counts what is held: qmiAlloc blocks, open files and meshes, so
// every refused file can be checked to leave nothing behind. Its renderer only counts too.
//
// The world here is crafted in C, small enough to cut at every length. Given a path (make
// test-host passes data/world.bin when it is there), the real world is loaded and freed as well.
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dev.h"
#include "world.h"

static int s_checks, s_failed;

#define CHECK(cond)                                                    \
  do {                                                                 \
    s_checks++;                                                        \
    if (!(cond)) {                                                     \
      s_failed++;                                                      \
      printf("%s:%d: failed: %s\n", __FILE__, __LINE__, #cond);        \
    }                                                                  \
  } while (0)

#define CHECK_U(got, want)                                                                     \
  do {                                                                                         \
    const long long g_ = (long long)(got), w_ = (long long)(want);                             \
    s_checks++;                                                                                \
    if (g_ != w_) {                                                                            \
      s_failed++;                                                                              \
      printf("%s:%d: %s is %lld, want %lld\n", __FILE__, __LINE__, #got, g_, w_);              \
    }                                                                                          \
  } while (0)

#define CHECK_STR(got, want)                                                               \
  do {                                                                                     \
    const char *g_ = (got), *w_ = (want);                                                  \
    s_checks++;                                                                            \
    if (strcmp(g_, w_) != 0) {                                                             \
      s_failed++;                                                                          \
      printf("%s:%d: %s is \"%s\", want \"%s\"\n", __FILE__, __LINE__, #got, g_, w_);      \
    }                                                                                      \
  } while (0)

// --- The fake API -------------------------------------------------------------------------

#define WORLD_PATH "/apps/meander/world.bin"
#define DEV_PATH "/data/net.picodeck.meander/dev.json"

static struct {
  const uint8_t *data;  // the one file on the card, at path
  size_t size;
  const char *path;
  int live_blocks, allocs, fail_alloc_at;  // qmiAlloc: blocks held, calls, the call made to fail
  int live_files;
  int live_meshes, mesh_calls, fail_mesh_at;
  uint8_t mesh_flags[4];  // each meshNew call's first triangle's flags, in call order
  int textures, images;
  int progress_calls, cancel_at, last_pct;  // the progress callback
  world_t *loading;
  char log[512];
} F;

static void fake_reset(const void *data, size_t size, const char *path) {
  memset(&F, 0, sizeof F);
  F.data = data;
  F.size = size;
  F.path = path;
  F.last_pct = -1;
}

typedef struct {
  size_t pos;
} fake_file_t;

static pcfile_t fs_open(const char *path, const char *mode) {
  if (!F.data || strcmp(path, F.path) != 0 || mode[0] != 'r') return NULL;
  fake_file_t *f = calloc(1, sizeof *f);
  F.live_files++;
  return f;
}

static int fs_read(pcfile_t h, void *buf, int len) {
  fake_file_t *f = h;
  if (len < 0) return -1;
  size_t n = F.size - f->pos;
  if (n > (size_t)len) n = (size_t)len;
  memcpy(buf, F.data + f->pos, n);
  f->pos += n;
  return (int)n;
}

static void fs_close(pcfile_t h) {
  F.live_files--;
  free(h);
}

static bool fs_exists(const char *path) { return F.data && strcmp(path, F.path) == 0; }
static int fs_fsize(pcfile_t h) {
  (void)h;
  return (int)F.size;
}

static bool fs_seek(pcfile_t h, uint32_t off) {
  fake_file_t *f = h;
  if (off > F.size) return false;
  f->pos = off;
  return true;
}

static void *ps_alloc(uint32_t n) {
  F.allocs++;
  if (n == 0 || F.allocs == F.fail_alloc_at) return NULL;
  F.live_blocks++;
  return malloc(n);
}

static void ps_free(void *p) {
  if (!p) return;
  F.live_blocks--;
  free(p);
}

static bool g_projection(pc3d_t g, float fov_y, float znear, float zfar) {
  (void)g;
  return fov_y >= 0.01f && fov_y <= 3.0f && znear > 0.0f && znear < zfar;
}

static void g_fog(pc3d_t g, bool on, float fnear, float ffar, uint16_t color) {
  (void)g, (void)on, (void)fnear, (void)ffar, (void)color;
}

static void g_sprite_fog(pc3d_t g, bool on) { (void)g, (void)on; }

static int g_tex_add(pc3d_t g, int lg_w, int lg_h, int nmips, const uint16_t *pixels) {
  (void)g, (void)lg_w, (void)lg_h, (void)nmips, (void)pixels;
  return F.textures++;
}

static int g_image_add(pc3d_t g, int w, int h, uint16_t key, const uint16_t *pixels) {
  (void)g, (void)w, (void)h, (void)key, (void)pixels;
  return F.images++;
}

static bool g_sky(pc3d_t g, int slot, int row) {
  (void)g;
  return slot >= 0 && slot < F.textures && row >= 0 && row <= 320;
}

static pc3dmesh_t g_mesh_new(const pc3d_mesh_desc_t *d) {
  if (++F.mesh_calls == F.fail_mesh_at) return NULL;
  if (F.mesh_calls <= (int)sizeof F.mesh_flags) F.mesh_flags[F.mesh_calls - 1] = d->flags ? d->flags[0] : 0;
  for (int i = 0; i < 3 * d->ntris; i++)
    if (d->idx[i] >= d->nverts) return NULL;
  F.live_meshes++;
  return malloc(1);
}

static void g_mesh_free(pc3dmesh_t m) {
  if (!m) return;
  F.live_meshes--;
  free(m);
}

static void sys_log(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(F.log, sizeof F.log, fmt, ap);
  va_end(ap);
}

static const picocalc_fs_t k_fs = {
    .open = fs_open, .read = fs_read, .close = fs_close, .exists = fs_exists, .fsize = fs_fsize, .seek = fs_seek,
};
static const picocalc_psram_t k_psram = {.qmiAlloc = ps_alloc, .qmiFree = ps_free};
static const picocalc_sys_t k_sys = {.log = sys_log};
static const picocalc_gfx3d_t k_gfx3d = {
    .setProjection = g_projection, .setFog = g_fog, .setSpriteFog = g_sprite_fog, .texAdd = g_tex_add,
    .imageAdd = g_image_add, .setSkyImage = g_sky, .meshNew = g_mesh_new, .meshFree = g_mesh_free,
};
// Any entry the loaders were not meant to call is NULL here, and calling it crashes the test.
static const PicoCalcAPI k_api = {.fs = &k_fs, .sys = &k_sys, .psram = &k_psram, .version = 11, .gfx3d = &k_gfx3d};

#define NOTHING_HELD(what)                                                                          \
  do {                                                                                              \
    s_checks++;                                                                                     \
    if (F.live_blocks || F.live_files || F.live_meshes) {                                           \
      s_failed++;                                                                                   \
      printf("%s:%d: %s left %d blocks, %d files, %d meshes\n", __FILE__, __LINE__, what,           \
             F.live_blocks, F.live_files, F.live_meshes);                                           \
    }                                                                                               \
  } while (0)

// --- A crafted world ------------------------------------------------------------------------
// Four frames in two sections, one segment drawing one triangle and two sprites, two textures
// (the second the sky), one image: every section of the format, at its smallest.

typedef struct {
  uint8_t b[2048];
  size_t n;
  // Where the tests change it.
  size_t version, draw0_mesh, mesh0_nverts, mesh0_kind, section1_first, frame3_section, image0_coarser;
} world_file_t;

static void put(world_file_t *t, const void *p, size_t n) {
  memcpy(t->b + t->n, p, n);
  t->n += n;
}
static void u32(world_file_t *t, uint32_t v) { put(t, &v, 4); }
static void u16(world_file_t *t, uint16_t v) { put(t, &v, 2); }
static void u8(world_file_t *t, uint8_t v) { put(t, &v, 1); }
static void f32(world_file_t *t, float v) { put(t, &v, 4); }
static void pad4(world_file_t *t) {
  while (t->n % 4u) u8(t, 0);
}

static void make_world(world_file_t *t) {
  memset(t, 0, sizeof *t);
  enum { NFRAMES = 4, NSECT = 11 };
  const uint32_t count[NSECT] = {NFRAMES, 2, 1, 2, 0, 1, 1, 2, 2, 1, 1};
  uint32_t off[NSECT];

  put(t, "MNDR", 4);
  t->version = t->n;
  u32(t, WORLD_FILE_VERSION);
  u32(t, NFRAMES);
  u32(t, 15);  // segment_frames
  const size_t table = t->n;
  for (int i = 0; i < 2 * NSECT; i++) u32(t, 0);

  off[0] = (uint32_t)t->n;  // frames
  for (int i = 0; i < NFRAMES; i++) {
    f32(t, 0.0f), f32(t, 10.0f), f32(t, (float)-i);  // eye
    f32(t, 0.0f), f32(t, 0.0f);                       // yaw, pitch
    u16(t, 0);                                        // segment
    if (i == 3) t->frame3_section = t->n;
    u8(t, i < 2 ? 0 : 1), u8(t, 0);  // section, pad
    u16(t, 1), u16(t, 0);            // water rows: none
  }
  off[1] = (uint32_t)t->n;  // sections
  char name[16] = "one";
  put(t, name, 16), u32(t, 0), u32(t, 1);
  memset(name, 0, sizeof name);
  strcpy(name, "two");
  put(t, name, 16);
  t->section1_first = t->n;
  u32(t, 2), u32(t, 3);
  off[2] = (uint32_t)t->n;  // segments
  u32(t, 0), u32(t, 2), u32(t, 0), u32(t, 0);
  off[3] = (uint32_t)t->n;  // drawlist: mesh 0, then batch 0's two sprites
  t->draw0_mesh = t->n;
  u16(t, 0), u16(t, WORLD_NONE), u16(t, 0);
  u16(t, WORLD_NONE), u16(t, 0), u16(t, 2);
  pad4(t);
  off[4] = (uint32_t)t->n;  // mirrorlist: empty
  off[5] = (uint32_t)t->n;  // meshes: one triangle
  t->mesh0_nverts = t->n;
  t->mesh0_kind = t->n + 12;
  u32(t, 3), u32(t, 1), f32(t, 0.5f), u8(t, 0), u8(t, 0), u16(t, 0);
  const float xyz[9] = {0, 0, -5, 1, 0, -5, 0, 1, -5}, uv[6] = {0, 0, 1, 0, 0, 1};
  put(t, xyz, sizeof xyz);
  put(t, uv, sizeof uv);
  for (int i = 0; i < 3; i++) u16(t, 0xAD55);  // colours
  u16(t, 0), u16(t, 1), u16(t, 2);              // indexes
  u8(t, 0), u8(t, 0);                           // texture, flags
  pad4(t);
  off[6] = (uint32_t)t->n;  // batches
  u32(t, 0), u32(t, 2);
  off[7] = (uint32_t)t->n;  // sprites
  for (int i = 0; i < 2; i++) f32(t, (float)i), f32(t, 0.0f), f32(t, -10.0f), f32(t, 1.0f), u32(t, 0);
  off[8] = (uint32_t)t->n;  // textures: 2 x 2 with its 1 x 1 mip, then the sky's 1 x 1
  u8(t, 1), u8(t, 1), u8(t, 2), u8(t, 0);
  for (int i = 0; i < 5; i++) u16(t, 0x1234);
  pad4(t);
  u8(t, 0), u8(t, 0), u8(t, 1), u8(t, 0), u16(t, 0x5678);
  pad4(t);
  off[9] = (uint32_t)t->n;  // images: one 2 x 2
  t->image0_coarser = t->n + 6;
  u16(t, 2), u16(t, 2), u16(t, 0), u16(t, 0);
  for (int i = 0; i < 4; i++) u16(t, 0x0F0F);
  pad4(t);
  off[10] = (uint32_t)t->n;  // globals: the sky is texture 1
  u32(t, 1), u32(t, 100), f32(t, 10.0f), f32(t, 100.0f), u16(t, 0x8410), u16(t, 0);
  f32(t, 1.0f), f32(t, 0.5f), f32(t, 500.0f);

  for (int i = 0; i < NSECT; i++) {
    memcpy(t->b + table + 8 * i, &count[i], 4);
    memcpy(t->b + table + 8 * i + 4, &off[i], 4);
  }
}

static void poke32(world_file_t *t, size_t at, uint32_t v) { memcpy(t->b + at, &v, 4); }
static void poke16(world_file_t *t, size_t at, uint16_t v) { memcpy(t->b + at, &v, 2); }

static void on_progress(int pct) {
  F.progress_calls++;
  CHECK(pct > F.last_pct && pct <= 100);
  F.last_pct = pct;
  if (F.progress_calls == F.cancel_at) F.loading->cancel = true;  // as main.c's does on Exit
}

static bool load(const world_file_t *t, size_t size, world_t *w) {
  fake_reset(t->b, size, WORLD_PATH);
  F.loading = w;
  return world_load(&k_api, (pc3d_t)&F, WORLD_PATH, w, on_progress);
}

// Refused as `err` with `why`, if given, and nothing left held.
static void check_refused(const world_file_t *t, world_err_t err, const char *why, const char *what) {
  world_t w;
  CHECK(!load(t, t->n, &w));
  CHECK_U(w.err, err);
  if (why) CHECK_STR(w.why, why);
  NOTHING_HELD(what);
}

// --- world_load -------------------------------------------------------------------------------

static int s_full_allocs, s_full_progress;  // what a whole load of the crafted world takes

static void test_world_loads(void) {
  world_file_t t;
  make_world(&t);
  world_t w;
  fake_reset(t.b, t.n, WORLD_PATH);
  CHECK(world_check(&k_api, WORLD_PATH, &w));
  CHECK_U(F.allocs, 0);
  NOTHING_HELD("world_check");

  CHECK(load(&t, t.n, &w));
  CHECK_U(w.err, WORLD_OK);
  CHECK_U(w.nframes, 4);
  CHECK_U(w.nsections, 2);
  CHECK_U(w.nmeshes, 1);
  CHECK_U(w.ntextures, 2);
  CHECK_U(w.nimages, 1);
  CHECK_U(w.nsprites, 2);
  CHECK_STR(w.sections[1].name, "two");
  CHECK_U(w.frames[3].section, 1);
  CHECK_U(F.last_pct, 100);
  CHECK_U(F.live_meshes, 1);
  CHECK(w.blend[0] == NULL);  // land: no twin
  CHECK_U(w.water_tex, -1);
  CHECK_U(w.mesh_bytes, 22 * 3 + 8 * 1);
  CHECK_U(F.live_files, 0);
  CHECK_U(F.live_blocks, 4);  // the lists, the sprites, the mesh table, the sprites' levels
  CHECK_U(w.img_h[0], 2);
  CHECK_U(w.img_coarser[0], 0);  // one image: no smaller level
  s_full_allocs = F.allocs;
  s_full_progress = F.progress_calls;
  world_free(&k_api, &w);
  NOTHING_HELD("world_free");
}

static void test_world_missing(void) {
  world_t w;
  fake_reset(NULL, 0, WORLD_PATH);
  CHECK(!world_check(&k_api, WORLD_PATH, &w));
  CHECK_U(w.err, WORLD_MISSING);
  CHECK_STR(w.why, WORLD_PATH);
}

// Cut at every length: each is refused as damaged, with nothing held.
static void test_world_truncated(void) {
  world_file_t t;
  make_world(&t);
  for (size_t cut = 0; cut < t.n; cut++) {
    world_t w;
    const bool loaded = load(&t, cut, &w);
    if (loaded || w.err != WORLD_DAMAGED) {
      s_failed++;
      printf("%s:%d: cut to %zu of %zu bytes: loaded %d, err %d (%s)\n", __FILE__, __LINE__, cut, t.n,
             (int)loaded, (int)w.err, w.why);
    }
    s_checks++;
    NOTHING_HELD("a truncated world");
  }
}

static void test_world_wrong_version(void) {
  world_file_t t;
  make_world(&t);
  poke32(&t, t.version, 2);
  world_t w;
  fake_reset(t.b, t.n, WORLD_PATH);
  CHECK(!world_check(&k_api, WORLD_PATH, &w));
  CHECK_U(w.err, WORLD_WRONG_VERSION);
  CHECK_STR(w.why, "it is version 2; this Meander reads 1");
  check_refused(&t, WORLD_WRONG_VERSION, NULL, "a world of version 2");
  CHECK_U(F.allocs, 0);
}

static void test_world_bad_mesh_id(void) {
  world_file_t t;
  make_world(&t);
  poke16(&t, t.draw0_mesh, 1);  // there is only mesh 0
  check_refused(&t, WORLD_DAMAGED, "a draw list names what is not there", "a draw list naming mesh 1");
  poke16(&t, t.draw0_mesh, 0xFFFE);
  check_refused(&t, WORLD_DAMAGED, "a draw list names what is not there", "a draw list naming mesh 65534");
}

static void test_world_oversize_mesh(void) {
  world_file_t t;
  make_world(&t);
  poke32(&t, t.mesh0_nverts, 4097);  // meshNew takes at most 4096
  check_refused(&t, WORLD_DAMAGED, "mesh 0 is cut short or misshapen", "a mesh of 4097 vertices");
  poke32(&t, t.mesh0_nverts, 5000);
  check_refused(&t, WORLD_DAMAGED, "mesh 0 is cut short or misshapen", "a mesh of 5000 vertices");
  poke32(&t, t.mesh0_nverts + 4, 8193);  // and at most 8192 triangles
  check_refused(&t, WORLD_DAMAGED, "mesh 0 is cut short or misshapen", "a mesh of 8193 triangles");
}

// An image's smaller levels are the slots after it: a count that runs past the last image is damage.
static void test_world_image_levels_past_the_end(void) {
  world_file_t t;
  make_world(&t);
  poke16(&t, t.image0_coarser, 1);  // there is only image 0
  check_refused(&t, WORLD_DAMAGED, "image 0's levels do not follow", "an image with a level past the last");
}

// The results add frames up section by section, so the sections must cover the frames in order.
static void test_world_sections_in_order(void) {
  world_file_t t;
  make_world(&t);
  poke32(&t, t.section1_first, 3);  // frame 2 in no section
  check_refused(&t, WORLD_DAMAGED, "section 1 is out of order", "a gap between sections");
  make_world(&t);
  poke32(&t, t.section1_first + 4, 2);  // the last section ends before the last frame
  check_refused(&t, WORLD_DAMAGED, "the sections leave out frames", "a frame after the sections");
  make_world(&t);
  t.b[t.frame3_section] = 0;  // frame 3 claims the first section
  check_refused(&t, WORLD_DAMAGED, "frame 3 is outside its section", "a frame in the wrong section");
}

static void test_world_mesh_refused(void) {
  world_file_t t;
  make_world(&t);
  fake_reset(t.b, t.n, WORLD_PATH);
  world_t w;
  F.loading = &w;
  F.fail_mesh_at = 1;
  CHECK(!world_load(&k_api, (pc3d_t)&F, WORLD_PATH, &w, on_progress));
  CHECK_U(w.err, WORLD_REFUSED);
  CHECK_STR(w.why, "mesh 0");
  NOTHING_HELD("a refused mesh");
}

// Near water is made twice: as the file has it, then with every triangle blended, for the
// frames that reflect; its texture is the one that scrolls. Both go at world_free, and a
// refused twin leaves nothing. Other water (ribbons) is made once, and its texture scrolls too.
static void test_world_water_twin(void) {
  world_file_t t;
  make_world(&t);
  t.b[t.mesh0_kind] = WORLD_MESH_WATER;
  t.b[t.mesh0_kind + 1] = WORLD_NEAR_WATER_LEVEL + 1;  // a ribbon
  world_t w;
  CHECK(load(&t, t.n, &w));
  CHECK_U(F.mesh_calls, 1);
  CHECK(w.blend[0] == NULL);
  CHECK_U(w.water_tex, 0);
  world_free(&k_api, &w);
  NOTHING_HELD("world_free of a world with a ribbon");

  t.b[t.mesh0_kind + 1] = WORLD_NEAR_WATER_LEVEL;
  CHECK(load(&t, t.n, &w));
  CHECK_U(F.mesh_calls, 2);
  CHECK_U(F.live_meshes, 2);
  CHECK(w.meshes[0] != NULL && w.blend[0] != NULL && w.blend[0] != w.meshes[0]);
  CHECK_U(F.mesh_flags[0], 0);              // as the file has it
  CHECK_U(F.mesh_flags[1], PC3D_TM_BLEND);  // the twin
  CHECK_U(w.water_tex, 0);
  CHECK_U(w.mesh_bytes, 2 * (22 * 3 + 8 * 1));
  world_free(&k_api, &w);
  NOTHING_HELD("world_free of a world with water");

  fake_reset(t.b, t.n, WORLD_PATH);
  F.loading = &w;
  F.fail_mesh_at = 2;
  CHECK(!world_load(&k_api, (pc3d_t)&F, WORLD_PATH, &w, on_progress));
  CHECK_U(w.err, WORLD_REFUSED);
  CHECK_STR(w.why, "mesh 0, blended");
  NOTHING_HELD("a refused twin");
}

// Each qmiAlloc failing in turn: refused for memory, nothing held.
static void test_world_out_of_memory(void) {
  world_file_t t;
  make_world(&t);
  CHECK(s_full_allocs > 0);
  for (int k = 1; k <= s_full_allocs; k++) {
    fake_reset(t.b, t.n, WORLD_PATH);
    world_t w;
    F.loading = &w;
    F.fail_alloc_at = k;
    CHECK(!world_load(&k_api, (pc3d_t)&F, WORLD_PATH, &w, on_progress));
    CHECK_U(w.err, WORLD_NO_MEMORY);
    NOTHING_HELD("a failed qmiAlloc");
  }
}

// Exit while loading: the callback sets cancel, and the load stops before the next progress
// report, at every point it can be asked to, freeing what it made.
static void test_world_cancelled(void) {
  world_file_t t;
  make_world(&t);
  CHECK(s_full_progress > 2);
  for (int k = 1; k <= s_full_progress; k++) {
    fake_reset(t.b, t.n, WORLD_PATH);
    world_t w;
    F.loading = &w;
    F.cancel_at = k;
    CHECK(!world_load(&k_api, (pc3d_t)&F, WORLD_PATH, &w, on_progress));
    CHECK_U(w.err, WORLD_CANCELLED);
    CHECK_U(F.progress_calls, k);
    NOTHING_HELD("a cancelled load");
  }
  CHECK_STR(world_err_title(WORLD_CANCELLED), "Loading stopped");
}

static void test_real_world(const char *path) {
  FILE *fp = fopen(path, "rb");
  if (!fp) {
    printf("test_load: no %s, the real world not loaded\n", path);
    return;
  }
  fseek(fp, 0, SEEK_END);
  const long size = ftell(fp);
  fseek(fp, 0, SEEK_SET);
  uint8_t *data = malloc((size_t)size);
  CHECK(fread(data, 1, (size_t)size, fp) == (size_t)size);
  fclose(fp);
  fake_reset(data, (size_t)size, WORLD_PATH);
  world_t w;
  F.loading = &w;
  CHECK(world_load(&k_api, (pc3d_t)&F, WORLD_PATH, &w, on_progress));
  uint32_t twins = 0;
  for (uint32_t i = 0; i < w.nmeshes; i++) twins += w.blend[i] != NULL;
  CHECK(twins > 0);  // the near water's
  CHECK(w.water_tex >= 0);
  CHECK_U(F.live_meshes, w.nmeshes + twins);
  CHECK_U(F.last_pct, 100);
  CHECK(w.nsections >= 1 && w.nsections <= WORLD_MAX_SECTIONS);
  world_free(&k_api, &w);
  NOTHING_HELD("the real world");
  free(data);
}

// --- dev.json --------------------------------------------------------------------------------

// Parsed from a buffer exactly as long as the text, so a read past its end is a sanitizer error.
static dev_opts_t parsed(const char *text) {
  const size_t n = strlen(text) + 1;
  char *copy = malloc(n);
  memcpy(copy, text, n);
  dev_opts_t d;
  memset(&d, 0, sizeof d);
  dev_parse(copy, &d);
  free(copy);
  return d;
}

static bool all_defaults(const dev_opts_t *d) {
  return !d->present && d->first_frame == 0 && d->frames_limit == 0 && !d->fail_write && !d->hold &&
         d->music[0] == '\0';
}

static void test_dev_fields(void) {
  dev_opts_t d = parsed(
      "{\"first_frame\": 230, \"frames_limit\": 20, \"fail_write\": true, \"hold\": true, \"music\": \"/m.qoa\"}");
  CHECK_U(d.first_frame, 230);
  CHECK_U(d.frames_limit, 20);
  CHECK(d.fail_write);
  CHECK(d.hold);
  CHECK_STR(d.music, "/m.qoa");
  CHECK(!d.present);  // the file's presence is dev_load's to say

  d = parsed("{\"first_frame\":999999999,\"fail_write\":false,\"hold\":false}");  // nine digits: the most
  CHECK_U(d.first_frame, 999999999);
  CHECK(!d.fail_write);
  CHECK(!d.hold);

  char text[200], music[128];
  memset(music, 'm', 127);
  music[127] = '\0';
  snprintf(text, sizeof text, "{\"music\": \"%s\"}", music);  // 127 chars: the most that fits
  d = parsed(text);
  CHECK_STR(d.music, music);
}

static void test_dev_malformed(void) {
  static const char *const cases[] = {
      "",
      "{",
      "}",
      "junk",
      "\x01\x02\xff\xfe",
      "\"first_frame\"",
      "{\"first_frame\":",
      "{\"first_frame\": }",
      "{\"first_frame\" 5}",
      "{first_frame: 5}",
      "{\"FIRST_FRAME\": 5}",
      "{\"first_frame\": 1234567890}",
      "{\"first_frame\": 99999999999999999999999999}",
      "{\"first_frame\": -5}",
      "{\"frames_limit\": 0}",
      "{\"frames_limit\": -3}",
      "{\"frames_limit\": \"3\"}",
      "{\"frames_limit\": 3.5}",
      "{\"frames_limit\": 1e3}",
      "{\"frames_limit\": true}",
      "{\"fail_write\": 1}",
      "{\"fail_write\": \"true\"}",
      "{\"fail_write\": tru",
      "{\"hold\": 1}",
      "{\"hold\": \"true\"}",
      "{\"HOLD\": true}",
      "{\"music\": \"abc",
      "{\"music\": abc}",
      "{\"music\": \"a\\\"b\"}",
      "{\"music\": 5}",
      "{\"music\": \"",
      "{\"music\":",
  };
  for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
    const dev_opts_t d = parsed(cases[i]);
    s_checks++;
    if (!all_defaults(&d)) {
      s_failed++;
      printf("%s:%d: case %zu changed a field: first %d limit %d fail %d hold %d music \"%s\"\n", __FILE__,
             __LINE__, i, d.first_frame, d.frames_limit, (int)d.fail_write, (int)d.hold, d.music);
    }
  }

  char text[300], music[129];
  memset(music, 'm', 128);
  music[128] = '\0';
  snprintf(text, sizeof text, "{\"music\": \"%s\"}", music);  // 128 chars: one too many
  dev_opts_t d = parsed(text);
  CHECK(all_defaults(&d));

  // A bad field leaves the good ones.
  d = parsed("{\"first_frame\": -1, \"frames_limit\": 7, \"music\": \"x\\\\y\"}");
  CHECK_U(d.first_frame, 0);
  CHECK_U(d.frames_limit, 7);
  CHECK_STR(d.music, "");
}

static void dev_from_file(const char *text, dev_opts_t *d) {
  fake_reset(text, text ? strlen(text) : 0, DEV_PATH);
  dev_load(&k_api, "net.picodeck.meander", d);
  NOTHING_HELD("dev_load");
}

static void test_dev_load(void) {
  dev_opts_t d;
  dev_from_file(NULL, &d);
  CHECK(all_defaults(&d));

  // Any dev.json at all makes it a dev run, its fields or none.
  dev_from_file("\x01junk", &d);
  CHECK(d.present);
  CHECK_U(d.first_frame, 0);
  CHECK_U(d.frames_limit, 0);

  dev_from_file("{\"frames_limit\": 120}", &d);
  CHECK(d.present);
  CHECK_U(d.frames_limit, 120);
  CHECK(strncmp(F.log, "MEANDER dev.json: ", 18) == 0);

  // Only the first 1 KB is read.
  static char big[1200];
  memset(big, ' ', sizeof big - 1);
  strcpy(big + 1100, "{\"frames_limit\": 5}");
  dev_from_file(big, &d);
  CHECK(d.present);
  CHECK_U(d.frames_limit, 0);
}

// The track's path: dev.json's music, or the app's own music.qoa. Up to the limit it is the path
// as given; one character over, it is refused (out empty), never cut short to another file's.
static void test_music_path(void) {
  dev_opts_t d;
  memset(&d, 0, sizeof d);
  char out[DEV_MUSIC_PATH_MAX];
  CHECK(dev_music_path(&d, "/apps/meander", out));
  CHECK_STR(out, "/apps/meander/music.qoa");

  snprintf(d.music, sizeof d.music, "/data/net.picodeck.meander/tone.qoa");
  CHECK(dev_music_path(&d, "/apps/meander", out));
  CHECK_STR(out, "/data/net.picodeck.meander/tone.qoa");

  memset(d.music, 'm', sizeof d.music - 1);  // the longest dev_parse keeps: 127 chars
  d.music[sizeof d.music - 1] = '\0';
  CHECK(dev_music_path(&d, "/apps/meander", out));
  CHECK_STR(out, d.music);

  // At the limit: a 149-char app directory makes the longest path that fits, 159 chars.
  memset(&d, 0, sizeof d);
  char dir[200], want[sizeof dir + 16];
  memset(dir, 'a', sizeof dir);
  dir[0] = '/';
  dir[149] = '\0';
  snprintf(want, sizeof want, "%s/music.qoa", dir);
  CHECK_U(strlen(want), DEV_MUSIC_PATH_MAX - 1);
  CHECK(dev_music_path(&d, dir, out));
  CHECK_STR(out, want);

  // One over: refused, with nothing in out.
  dir[149] = 'a';
  dir[150] = '\0';
  memset(out, 'x', sizeof out);
  CHECK(!dev_music_path(&d, dir, out));
  CHECK_STR(out, "");
}

int main(int argc, char **argv) {
  test_world_loads();
  test_world_missing();
  test_world_truncated();
  test_world_wrong_version();
  test_world_bad_mesh_id();
  test_world_oversize_mesh();
  test_world_image_levels_past_the_end();
  test_world_sections_in_order();
  test_world_mesh_refused();
  test_world_water_twin();
  test_world_out_of_memory();
  test_world_cancelled();
  if (argc > 1) test_real_world(argv[1]);
  test_dev_fields();
  test_dev_malformed();
  test_dev_load();
  test_music_path();
  printf("test_load: %d checks, %d failed\n", s_checks, s_failed);
  return s_failed ? 1 : 0;
}
