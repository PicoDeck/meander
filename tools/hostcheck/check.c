// world.bin through PicoDeck's real renderer (src/os/gfx3d.c, built for the host), loaded and
// drawn by the app's own code: src/world.c's world_load and src/run.c's run_frame, over a shim of
// the API that hands each call to the renderer as the firmware's table does (src/os/gfx3d_api.c).
// So this follows the app's calls, the two scenes of a reflecting frame included, by
// construction. Counts, never timing.
//
// Pass 1 draws every frame as run_frame does: the mirror scene when the frame reflects, then the
// main scene. It fails on any record dropped for capacity, and prints per section the triangles,
// sprites and pixels of both scenes together (as results.json counts them), what the reflection
// alone draws, and the most records any one scene needs.
// Pass 2 draws each frame's main scene again (the draw list, blended water in a reflecting frame)
// with a magenta clear over the whole view, no sky and no sprites, and fails on any magenta pixel
// with land above it in its column (a hole or crack, as the land is a height field), and in a
// reflecting frame on any magenta pixel in or below the water's first row: the main scene leaves
// those rows' background alone, so the reflection would show there in place of land.
// Pass 3 draws the same without the near water, the water that reflects (the meshes the app makes
// a blended twin of): the pixels that change are the near water that shows. It fails when a
// reflecting frame shows near water outside its rows (that water would blend over the sky, not the
// reflection), and reports frames that show it without reflecting (opaque there, as without
// reflection), and frames that reflect showing none (a mirror scene nobody sees).
//
// Usage: check WORLD [-o DIR FRAME...]  (-o writes those frames of pass 1 as DIR/frameNNNN.ppm)
#include "gfx3d.h"

#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "os.h"
#include "run.h"
#include "world.h"

#define W 320
#define H 320
#define HOLE 0xF81Fu

static uint16_t s_fb[W * H], s_bare[W * H];

// --- The shim: the API calls world_load and run_frame make ------------------------------

static struct {
  int clip_x0, clip_y0, clip_x1, clip_y1;  // display->setClipRect's, as the driver clamps it
  uint16_t *fb;                            // where end draws
  bool mirror;                             // setMirror's state at the scene's begin
  bool scene_mirror;
  int scenes;                    // scenes ended since the frame began (reset by the caller)
  gfx3d_stats_t scene[2];        // their stats, in order
  bool scene_was_mirror[2];
} S = {0, 0, W - 1, H - 1, s_fb, false, false, 0, {{0}}, {false}};

static pcfile_t fs_open(const char *path, const char *mode) { return fopen(path, mode); }
static int fs_read(pcfile_t f, void *buf, int len) { return (int)fread(buf, 1, (size_t)len, f); }
static void fs_close(pcfile_t f) { fclose(f); }
static bool fs_seek(pcfile_t f, uint32_t off) { return fseek(f, (long)off, SEEK_SET) == 0; }
static int fs_fsize(pcfile_t f) {
  const long at = ftell(f);
  fseek(f, 0, SEEK_END);
  const long n = ftell(f);
  fseek(f, at, SEEK_SET);
  return (int)n;
}
static bool fs_exists(const char *path) {
  FILE *f = fopen(path, "rb");
  if (f) fclose(f);
  return f != NULL;
}
static void *ps_alloc(uint32_t n) { return malloc(n); }
static void ps_free(void *p) { free(p); }
static void sys_log(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vfprintf(stderr, fmt, ap);
  va_end(ap);
  fputc('\n', stderr);
}
static uint64_t sys_time_us(void) { return 0; }

static void d_set_clip(int x, int y, int w, int h) {  // display_set_clip_rect's clamp
  int x1 = x + w - 1, y1 = y + h - 1;
  if (x < 0) x = 0;
  if (y < 0) y = 0;
  if (x1 > W - 1) x1 = W - 1;
  if (y1 > H - 1) y1 = H - 1;
  if (x1 < x || y1 < y) x = y = 0, x1 = y1 = -1;
  S.clip_x0 = x, S.clip_y0 = y, S.clip_x1 = x1, S.clip_y1 = y1;
}
static void d_clear_clip(void) { d_set_clip(0, 0, W, H); }
static int d_width(void) { return W; }
static int d_height(void) { return H; }

static bool g_projection(pc3d_t g, float fov_y, float zn, float zf) { return gfx3d_set_projection(g, fov_y, zn, zf); }
static void g_camera(pc3d_t g, const float p[3], float yaw, float pitch, float roll) {
  gfx3d_set_camera(g, p, yaw, pitch, roll);
}
static void g_fog(pc3d_t g, bool on, float n, float f, uint16_t c) { gfx3d_set_fog(g, on, n, f, c); }
static int g_tex_add(pc3d_t g, int lw, int lh, int nm, const uint16_t *px) { return gfx3d_tex_add(g, lw, lh, nm, px); }
static void g_tex_scroll(pc3d_t g, int slot, float du, float dv) { gfx3d_tex_scroll(g, slot, du, dv); }
static int g_image_add(pc3d_t g, int w, int h, uint16_t key, const uint16_t *px) {
  return gfx3d_image_add(g, w, h, key, px);
}
static bool g_sky_image(pc3d_t g, int slot, int row) { return gfx3d_set_sky_image(g, slot, row); }
static void g_sky_rows(pc3d_t g, int y0, int y1) { gfx3d_set_sky_rows(g, y0, y1); }
static void g_sprite_fog(pc3d_t g, bool on) { gfx3d_set_sprite_fog(g, on); }
static void g_mirror(pc3d_t g, bool on, float plane_y) {
  gfx3d_set_mirror(g, on, plane_y);
  S.mirror = on;
}
static pc3dmesh_t g_mesh_new(const pc3d_mesh_desc_t *d) { return gfx3d_tmesh_new((const gfx3d_tmesh_desc_t *)d); }
static void g_mesh_free(pc3dmesh_t m) { gfx3d_tmesh_free(m); }
static void g_begin(pc3d_t g, bool clear, uint16_t c) {
  gfx3d_begin(g, clear, c);
  S.scene_mirror = S.mirror;
}
static void g_draw_mesh(pc3d_t g, pc3dmesh_t m, const float rot[9], const float pos[3], float scale, float bias) {
  gfx3d_draw_tmesh(g, m, rot, pos, scale, bias);
}
static int g_draw_sprites(pc3d_t g, const pc3d_sprite_t *s, int n, float bias) {
  return gfx3d_draw_sprites(g, (const gfx3d_sprite_t *)s, n, bias);
}
static void g_end(pc3d_t g) {
  const gfx3d_target_t t = {S.fb, W, S.clip_x0, S.clip_y0, S.clip_x1, S.clip_y1, false, gfx3d_image_resolve, g};
  gfx3d_end(g, &t);
  if (S.scenes < 2) {
    S.scene[S.scenes] = *gfx3d_get_stats(g);
    S.scene_was_mirror[S.scenes] = S.scene_mirror;
  }
  S.scenes++;
}
static void g_stats(pc3d_t g, pc3d_stats_t *out) { memcpy(out, gfx3d_get_stats(g), sizeof *out); }

_Static_assert(sizeof(pc3d_mesh_desc_t) == sizeof(gfx3d_tmesh_desc_t), "mesh description");
_Static_assert(sizeof(pc3d_sprite_t) == sizeof(gfx3d_sprite_t), "sprite record");
_Static_assert(sizeof(pc3d_stats_t) == sizeof(gfx3d_stats_t), "stats");
_Static_assert(PC3D_TM_BLEND == GFX3D_TM_BLEND, "blend flag");

static const picocalc_fs_t k_fs = {
    .open = fs_open, .read = fs_read, .close = fs_close, .exists = fs_exists, .fsize = fs_fsize, .seek = fs_seek,
};
static const picocalc_psram_t k_psram = {.qmiAlloc = ps_alloc, .qmiFree = ps_free};
static const picocalc_sys_t k_sys = {.log = sys_log, .getTimeUs = sys_time_us};
static const picocalc_display_t k_display = {
    .setClipRect = d_set_clip, .clearClipRect = d_clear_clip, .getWidth = d_width, .getHeight = d_height,
};
static const picocalc_gfx3d_t k_gfx3d = {
    .setProjection = g_projection, .setCamera = g_camera, .setFog = g_fog, .texAdd = g_tex_add,
    .texScroll = g_tex_scroll, .imageAdd = g_image_add, .setSkyImage = g_sky_image, .setSkyRows = g_sky_rows,
    .setSpriteFog = g_sprite_fog, .setMirror = g_mirror, .meshNew = g_mesh_new, .meshFree = g_mesh_free,
    .begin = g_begin, .drawMesh = g_draw_mesh, .drawSprites = g_draw_sprites, .end = g_end, .getStats = g_stats,
};
// Any entry the app's code was not meant to call is NULL here, and calling it crashes the check.
static const PicoCalcAPI k_api = {
    .display = &k_display, .fs = &k_fs, .sys = &k_sys, .psram = &k_psram, .version = 11, .gfx3d = &k_gfx3d,
};

// --- Passes 2 and 3 ------------------------------------------------------------------------

static bool reflects(const world_frame_t *f) { return f->water_row0 <= f->water_row1; }

// The frame's main scene into fb with a magenta clear over the whole view and no sky or sprites:
// its draw list as run_frame draws it, blended near water in a reflecting frame, or without the
// near water.
static void draw_bare(pc3d_t g, const world_t *w, uint32_t frame, bool with_water, uint16_t *fb) {
  static const float origin[3] = {0.0f, 0.0f, 0.0f};
  const world_frame_t *f = &w->frames[frame];
  const world_segment_t *s = &w->segments[f->segment];
  gfx3d_set_camera(g, f->eye, f->yaw, f->pitch, 0.0f);
  gfx3d_set_sky_rows(g, 0, H - 1);
  gfx3d_begin(g, true, HOLE);
  for (uint32_t i = 0; i < s->draw_count; i++) {
    const world_entry_t *e = &w->drawlist[s->draw_first + i];
    if (e->mesh == WORLD_NONE) continue;
    if (w->blend[e->mesh] && !with_water) continue;
    const pc3dmesh_t m = reflects(f) && w->blend[e->mesh] ? w->blend[e->mesh] : w->meshes[e->mesh];
    gfx3d_draw_tmesh(g, m, NULL, origin, 1.0f, w->bias[e->mesh]);
  }
  const gfx3d_target_t t = {fb, W, 0, 0, W - 1, H - 1, false, gfx3d_image_resolve, g};
  gfx3d_end(g, &t);
}

// Magenta pixels with land above them in their column; and, from row `from` down, any at all.
static void holes(int from, int *under_land, int *uncovered) {
  *under_land = *uncovered = 0;
  for (int x = 0; x < W; x++) {
    bool land = false;
    for (int y = 0; y < H; y++) {
      if (s_fb[y * W + x] != HOLE)
        land = true;
      else if (land)
        (*under_land)++;
      else if (y >= from)
        (*uncovered)++;
    }
  }
}

static void write_ppm(const char *dir, uint32_t frame) {
  char name[1024];
  snprintf(name, sizeof name, "%s/frame%04u.ppm", dir, frame);
  FILE *o = fopen(name, "wb");
  if (!o) return;
  fprintf(o, "P6\n%d %d\n255\n", W, H);
  for (int i = 0; i < W * H; i++) {
    const unsigned c = s_fb[i];
    const uint8_t rgb[3] = {(uint8_t)(((c >> 11) & 31u) * 255u / 31u), (uint8_t)(((c >> 5) & 63u) * 255u / 63u),
                            (uint8_t)((c & 31u) * 255u / 31u)};
    fwrite(rgb, 1, 3, o);
  }
  fclose(o);
}

typedef struct {
  uint32_t drawn_max, sprites_max, pixels_max;
  double drawn_sum, sprites_sum, pixels_sum;
  uint32_t frames;
  // The mirror scene alone, over the frames that reflect.
  uint32_t reflecting, m_drawn_max, m_sprites_max;
  double rows_sum, m_drawn_sum, m_sprites_sum, m_pixels_sum;
} acc_t;

typedef struct {
  uint32_t most, frame;
} worst_t;

static void note(worst_t *w, uint32_t n, uint32_t frame) {
  if (n > w->most) w->most = n, w->frame = frame;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s WORLD [-o DIR FRAME...]\n", argv[0]);
    return 2;
  }
  const char *out_dir = argc > 3 && strcmp(argv[2], "-o") == 0 ? argv[3] : NULL;
  pc3d_t g = gfx3d_new_ex(W, H, WORLD_CAPACITY);
  if (!g) {
    fprintf(stderr, "%s: no renderer context at capacity %d\n", argv[0], WORLD_CAPACITY);
    return 1;
  }
  world_t w;
  if (!world_load(&k_api, g, argv[1], &w, NULL)) {
    fprintf(stderr, "%s: could not load it the way the app does: %s: %s\n", argv[1], world_err_title(w.err), w.why);
    gfx3d_free(g);
    return 1;
  }

  acc_t *acc = calloc(w.nsections, sizeof *acc);
  worst_t overflow = {0, 0}, main_records = {0, 0}, mirror_records = {0, 0}, frame_records = {0, 0};
  uint32_t clipped = 0;
  run_t r = {.api = &k_api, .g = g, .world = &w};
  for (uint32_t i = 0; i < w.nframes; i++) {
    S.scenes = 0;
    run_frame(&r, (int)i);
    const world_frame_t *f = &w.frames[i];
    const bool mirrored = reflects(f);
    // S.scene_was_mirror holds the first two scenes only: what a third or later one was isn't kept.
    const int kept = S.scenes < 2 ? S.scenes : 2;
    const bool first_mirror = kept > 0 && S.scene_was_mirror[0];
    const bool last_mirror = kept > 0 && S.scene_was_mirror[kept - 1];
    if (S.scenes != (mirrored ? 2 : 1) || first_mirror != mirrored || last_mirror || S.mirror || S.clip_x0 != 0 ||
        S.clip_x1 != W - 1 || S.clip_y0 != 0 || S.clip_y1 != H - 1) {
      printf("FAIL: frame %u: run_frame drew %d scenes", i, S.scenes);
      if (kept) printf(", %smirror %d then %d", S.scenes > 2 ? "the first two " : "", (int)first_mirror, (int)last_mirror);
      printf(", leaving the mirror %s and the clip at columns %d-%d, rows %d-%d\n", S.mirror ? "on" : "off", S.clip_x0,
             S.clip_x1, S.clip_y0, S.clip_y1);
      return 1;
    }
    const pc3d_stats_t *st = &r.stats;
    note(&overflow, st->overflow, i);
    note(&frame_records, st->drawn + st->sprites, i);
    const gfx3d_stats_t *last = &S.scene[S.scenes - 1];
    note(&main_records, last->drawn + last->sprites, i);
    for (int k = 0; k < S.scenes; k++)
      if (S.scene[k].clipped > clipped) clipped = S.scene[k].clipped;
    acc_t *a = &acc[f->section];
    if (st->drawn > a->drawn_max) a->drawn_max = st->drawn;
    if (st->sprites > a->sprites_max) a->sprites_max = st->sprites;
    if (st->pixels > a->pixels_max) a->pixels_max = st->pixels;
    a->drawn_sum += st->drawn;
    a->sprites_sum += st->sprites;
    a->pixels_sum += st->pixels;
    a->frames++;
    if (mirrored) {
      const gfx3d_stats_t *m = &S.scene[0];
      note(&mirror_records, m->drawn + m->sprites, i);
      a->reflecting++;
      a->rows_sum += f->water_row1 - f->water_row0 + 1;
      if (m->drawn > a->m_drawn_max) a->m_drawn_max = m->drawn;
      if (m->sprites > a->m_sprites_max) a->m_sprites_max = m->sprites;
      a->m_drawn_sum += m->drawn;
      a->m_sprites_sum += m->sprites;
      a->m_pixels_sum += m->pixels;
    }
    for (int k = 4; out_dir && k < argc; k++)
      if ((uint32_t)atoi(argv[k]) == i) write_ppm(out_dir, i);
  }

  // Passes 2 and 3, with the sky image off so that the clear shows.
  gfx3d_set_sky_image(g, -1, 0);
  long hole_total = 0, uncovered_total = 0, outside_total = 0;
  worst_t hole_worst = {0, 0}, uncovered_worst = {0, 0}, outside_worst = {0, 0}, unreflected = {0, 0};
  uint32_t unreflected_frames = 0, dry_reflecting = 0, unreflected_list[8], dry_list[8];
  for (uint32_t i = 0; i < w.nframes; i++) {
    const world_frame_t *f = &w.frames[i];
    draw_bare(g, &w, i, true, s_fb);
    int under_land, uncovered;
    holes(reflects(f) ? f->water_row0 : H, &under_land, &uncovered);
    hole_total += under_land;
    uncovered_total += uncovered;
    note(&hole_worst, (uint32_t)under_land, i);
    note(&uncovered_worst, (uint32_t)uncovered, i);

    draw_bare(g, &w, i, false, s_bare);
    uint32_t shown = 0, outside = 0;
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++)
        if (s_fb[y * W + x] != s_bare[y * W + x]) {
          shown++;
          if (reflects(f) && (y < f->water_row0 || y > f->water_row1)) outside++;
        }
    outside_total += outside;
    note(&outside_worst, outside, i);
    if (!reflects(f) && shown) {
      if (unreflected_frames < 8) unreflected_list[unreflected_frames] = i;
      unreflected_frames++;
      note(&unreflected, shown, i);
    }
    if (reflects(f) && !shown) {
      if (dry_reflecting < 8) dry_list[dry_reflecting] = i;
      dry_reflecting++;
    }
  }

  printf("%u frames through gfx3d.c at capacity %d, loaded and drawn by the app's world_load and run_frame\n",
         w.nframes, WORLD_CAPACITY);
  printf("Both scenes of a frame together, as results.json counts them:\n");
  printf("| section | tris drawn max | tris drawn mean | sprites drawn max | sprites drawn mean | pixels max | "
         "pixels mean |\n|---|---|---|---|---|---|---|\n");
  for (uint32_t s = 0; s < w.nsections; s++) {
    const acc_t *a = &acc[s];
    const double n = a->frames ? a->frames : 1;
    printf("| %.16s | %u | %.0f | %u | %.0f | %u | %.0f |\n", w.sections[s].name, a->drawn_max, a->drawn_sum / n,
           a->sprites_max, a->sprites_sum / n, a->pixels_max, a->pixels_sum / n);
  }
  printf("The reflection alone (the mirror scene), over the frames that reflect:\n");
  printf("| section | frames reflecting | water rows mean | tris drawn max | tris drawn mean | sprites drawn max | "
         "sprites drawn mean | pixels mean |\n|---|---|---|---|---|---|---|---|\n");
  for (uint32_t s = 0; s < w.nsections; s++) {
    const acc_t *a = &acc[s];
    const double n = a->reflecting ? a->reflecting : 1;
    printf("| %.16s | %u of %u | %.0f | %u | %.0f | %u | %.0f | %.0f |\n", w.sections[s].name, a->reflecting, a->frames,
           a->rows_sum / n, a->m_drawn_max, a->m_drawn_sum / n, a->m_sprites_max, a->m_sprites_sum / n,
           a->m_pixels_sum / n);
  }
  printf("records: at most %u in a main scene (frame %u), %u in a mirror scene (frame %u), %u in a frame's two "
         "(frame %u); near-clipped pieces at most %u\n",
         main_records.most, main_records.frame, mirror_records.most, mirror_records.frame, frame_records.most,
         frame_records.frame, clipped);
  printf("overflow: %u%s\n", overflow.most, overflow.most ? "" : " in every frame");
  printf("holes under the land: %ld", hole_total);
  if (hole_total) printf(", worst %u at frame %u", hole_worst.most, hole_worst.frame);
  printf("\nuncovered in or below a reflecting frame's water rows: %ld", uncovered_total);
  if (uncovered_total) printf(", worst %u at frame %u", uncovered_worst.most, uncovered_worst.frame);
  printf("\nnear water showing outside a reflecting frame's rows: %ld pixels", outside_total);
  if (outside_total) printf(", worst %u at frame %u", outside_worst.most, outside_worst.frame);
  printf("\nnear water showing in frames that do not reflect (drawn opaque there): %u frames", unreflected_frames);
  if (unreflected_frames) printf(", at most %u pixels (frame %u)", unreflected.most, unreflected.frame);
  for (uint32_t k = 0; k < unreflected_frames && k < 8; k++) printf("%s%u", k ? " " : "; frames ", unreflected_list[k]);
  printf("\nframes that reflect with no near water showing: %u", dry_reflecting);
  for (uint32_t k = 0; k < dry_reflecting && k < 8; k++) printf("%s%u", k ? " " : "; frames ", dry_list[k]);
  printf("\n");
  if (overflow.most) printf("FAIL: frame %u dropped %u records\n", overflow.frame, overflow.most);
  if (hole_total) printf("FAIL: the land has holes\n");
  if (uncovered_total) printf("FAIL: the reflection would show where the land should be\n");
  if (outside_total) printf("FAIL: water blends over the sky outside its rows\n");
  const bool ok = !overflow.most && !hole_total && !uncovered_total && !outside_total;
  if (ok) printf("OK\n");
  world_free(&k_api, &w);
  gfx3d_free(g);
  free(acc);
  return ok ? 0 : 1;
}
