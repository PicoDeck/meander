// world.bin through PicoDeck's real renderer (src/os/gfx3d.c, built for the host), with the calls
// the app makes (tools/world/worldfile.py has the sequence). Counts, never timing.
//
// Pass 1 draws every frame as the app will: sky, meshes, sprites. It fails on any record
// dropped for capacity, and prints per section the triangles and sprites drawn and the pixels
// the renderer counts (textured triangles' pixels plus each sprite's clipped box).
// Pass 2 draws every frame again with a magenta clear, no sky and no sprites, and fails on any
// magenta pixel with land above it in its column: a hole or crack, as the land is a height field.
//
// Usage: check WORLD [-o DIR FRAME...]  (-o writes those frames of pass 1 as DIR/frameNNNN.ppm)
#include "gfx3d.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define W 320
#define H 320
#define CAPACITY 6000  // the app's create(6000)
#define HOLE 0xF81Fu
#define NONE 0xFFFFu

enum { FRAMES, SECTIONS, SEGMENTS, DRAWLIST, MIRRORLIST, MESHES, BATCHES, SPRITES, TEXTURES, IMAGES, GLOBALS,
       NSECT };

typedef struct {
  float eye[3], yaw, pitch;
  uint16_t segment;
  uint8_t section, pad;
  int16_t water_row0, water_row1;
} frame_t;
typedef struct {
  char name[16];
  uint32_t first, last;
} section_t;
typedef struct {
  uint32_t draw_first, draw_count, mirror_first, mirror_count;
} segment_t;
typedef struct {
  uint16_t mesh, batch, count;
} entry_t;
typedef struct {
  uint32_t first, count;
} batch_t;
typedef struct {
  int32_t sky_tex, sky_row;
  float fog_near, fog_far;
  uint16_t fog_colour, pad;
  float fov_y, znear, zfar;
} globals_t;
_Static_assert(sizeof(frame_t) == 28, "frame record");
_Static_assert(sizeof(section_t) == 24, "section record");
_Static_assert(sizeof(entry_t) == 6, "drawlist entry");
_Static_assert(sizeof(globals_t) == 32, "globals");
_Static_assert(sizeof(gfx3d_sprite_t) == 20, "sprite record");

typedef struct {
  const frame_t *frames;
  const section_t *sections;
  const segment_t *segments;
  const entry_t *drawlist;
  const batch_t *batches;
  const gfx3d_sprite_t *sprites;
  const globals_t *globals;
  uint32_t nframes, nsections;
  gfx3d_tmesh_t **meshes;
  float *bias;
} world_t;

static uint16_t s_fb[W * H];

static uint8_t *read_file(const char *path, long *size) {
  FILE *f = fopen(path, "rb");
  if (!f) return NULL;
  fseek(f, 0, SEEK_END);
  *size = ftell(f);
  fseek(f, 0, SEEK_SET);
  uint8_t *b = malloc((size_t)*size);
  if (b && fread(b, 1, (size_t)*size, f) != (size_t)*size) {
    free(b);
    b = NULL;
  }
  fclose(f);
  return b;
}

static size_t align4(size_t n) { return (n + 3u) & ~(size_t)3u; }

// Everything the app does at load: textures, images, sky, meshes. False on any refusal.
static bool load(gfx3d_t *g, uint8_t *b, world_t *w) {
  if (memcmp(b, "MNDR", 4) != 0) return false;
  const uint32_t *table = (const uint32_t *)(b + 16);
  uint32_t count[NSECT], off[NSECT];
  for (int i = 0; i < NSECT; i++) {
    count[i] = table[2 * i];
    off[i] = table[2 * i + 1];
  }
  w->frames = (const frame_t *)(b + off[FRAMES]);
  w->nframes = count[FRAMES];
  w->sections = (const section_t *)(b + off[SECTIONS]);
  w->nsections = count[SECTIONS];
  w->segments = (const segment_t *)(b + off[SEGMENTS]);
  w->drawlist = (const entry_t *)(b + off[DRAWLIST]);
  w->batches = (const batch_t *)(b + off[BATCHES]);
  w->sprites = (const gfx3d_sprite_t *)(b + off[SPRITES]);
  w->globals = (const globals_t *)(b + off[GLOBALS]);
  const globals_t *gl = w->globals;

  if (!gfx3d_set_projection(g, gl->fov_y, gl->znear, gl->zfar)) return false;
  gfx3d_set_fog(g, true, gl->fog_near, gl->fog_far, gl->fog_colour);
  gfx3d_set_sprite_fog(g, true);
  const uint8_t *p = b + off[TEXTURES];
  for (uint32_t i = 0; i < count[TEXTURES]; i++) {
    const int lw = p[0], lh = p[1], nm = p[2];
    size_t px = 0;
    for (int k = 0; k < nm; k++) px += (size_t)1u << (lw - k + lh - k);
    if (gfx3d_tex_add(g, lw, lh, nm, (const uint16_t *)(p + 4)) != (int)i) return false;
    p += align4(4 + 2 * px);
  }
  p = b + off[IMAGES];
  for (uint32_t i = 0; i < count[IMAGES]; i++) {
    const uint16_t *h = (const uint16_t *)p;
    if (gfx3d_image_add(g, h[0], h[1], h[2], h + 4) != (int)i) return false;
    p += align4(8 + 2 * (size_t)h[0] * h[1]);
  }
  if (!gfx3d_set_sky_image(g, gl->sky_tex, gl->sky_row)) return false;
  w->meshes = calloc(count[MESHES], sizeof *w->meshes);
  w->bias = calloc(count[MESHES], sizeof *w->bias);
  p = b + off[MESHES];
  for (uint32_t i = 0; i < count[MESHES]; i++) {
    const uint32_t nv = ((const uint32_t *)p)[0], nt = ((const uint32_t *)p)[1];
    w->bias[i] = ((const float *)p)[2];
    const uint8_t *q = p + 16;
    gfx3d_tmesh_desc_t d = {(int)nv, (int)nt, NULL, NULL, NULL, NULL, NULL, NULL};
    d.xyz = (const float *)q;
    q += 12 * nv;
    d.uv = (const float *)q;
    q += 8 * nv;
    d.color = (const uint16_t *)q;
    q += 2 * nv;
    d.idx = (const uint16_t *)q;
    q += 6 * nt;
    d.tex = q;
    q += nt;
    d.flags = q;
    q += nt;
    w->meshes[i] = gfx3d_tmesh_new(&d);
    if (!w->meshes[i]) {
      fprintf(stderr, "meshNew refused mesh %u\n", i);
      return false;
    }
    p = b + off[MESHES] + align4((size_t)(q - (b + off[MESHES])));
  }
  return true;
}

static void draw(gfx3d_t *g, const world_t *w, uint32_t frame, bool sprites) {
  static const float origin[3] = {0.0f, 0.0f, 0.0f};
  const frame_t *f = &w->frames[frame];
  gfx3d_set_camera(g, f->eye, f->yaw, f->pitch, 0.0f);
  gfx3d_begin(g, !sprites, HOLE);  // pass 2's clear; pass 1's sky covers everything
  const segment_t *s = &w->segments[f->segment];
  for (uint32_t i = 0; i < s->draw_count; i++) {
    const entry_t *e = &w->drawlist[s->draw_first + i];
    if (e->mesh != NONE) gfx3d_draw_tmesh(g, w->meshes[e->mesh], NULL, origin, 1.0f, w->bias[e->mesh]);
    if (e->batch != NONE && sprites) gfx3d_draw_sprites(g, &w->sprites[w->batches[e->batch].first], e->count, 0.0f);
  }
  const gfx3d_target_t t = {s_fb, W, 0, 0, W - 1, H - 1, false, gfx3d_image_resolve, g};
  gfx3d_end(g, &t);
}

static int holes(void) {
  int n = 0;
  for (int x = 0; x < W; x++) {
    bool land = false;
    for (int y = 0; y < H; y++) {
      if (s_fb[y * W + x] != HOLE)
        land = true;
      else if (land)
        n++;
    }
  }
  return n;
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
} acc_t;

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s WORLD [-o DIR FRAME...]\n", argv[0]);
    return 2;
  }
  const char *out_dir = argc > 3 && strcmp(argv[2], "-o") == 0 ? argv[3] : NULL;
  long size = 0;
  uint8_t *b = read_file(argv[1], &size);
  gfx3d_t *g = gfx3d_new_ex(W, H, CAPACITY);
  world_t w;
  if (!b || !g || !load(g, b, &w)) {
    fprintf(stderr, "%s: could not load it the way the app does\n", argv[1]);
    return 1;
  }

  acc_t *acc = calloc(w.nsections, sizeof *acc);
  uint32_t overflow = 0, overflow_frame = 0, records = 0, records_frame = 0, clipped = 0;
  for (uint32_t i = 0; i < w.nframes; i++) {
    draw(g, &w, i, true);
    const gfx3d_stats_t *st = gfx3d_get_stats(g);
    if (st->overflow > overflow) {
      overflow = st->overflow;
      overflow_frame = i;
    }
    if (st->drawn + st->sprites > records) {
      records = st->drawn + st->sprites;
      records_frame = i;
    }
    if (st->clipped > clipped) clipped = st->clipped;
    acc_t *a = &acc[w.frames[i].section];
    if (st->drawn > a->drawn_max) a->drawn_max = st->drawn;
    if (st->sprites > a->sprites_max) a->sprites_max = st->sprites;
    if (st->pixels > a->pixels_max) a->pixels_max = st->pixels;
    a->drawn_sum += st->drawn;
    a->sprites_sum += st->sprites;
    a->pixels_sum += st->pixels;
    a->frames++;
    for (int k = 4; out_dir && k < argc; k++)
      if ((uint32_t)atoi(argv[k]) == i) write_ppm(out_dir, i);
  }

  gfx3d_set_sky_image(g, -1, 0);
  long hole_total = 0;
  int hole_worst = 0;
  uint32_t hole_frame = 0;
  for (uint32_t i = 0; i < w.nframes; i++) {
    draw(g, &w, i, false);
    const int n = holes();
    hole_total += n;
    if (n > hole_worst) {
      hole_worst = n;
      hole_frame = i;
    }
  }

  printf("%u frames through gfx3d.c at capacity %d\n", w.nframes, CAPACITY);
  printf("| section | tris drawn max | tris drawn mean | sprites drawn max | sprites drawn mean | pixels max | "
         "pixels mean |\n|---|---|---|---|---|---|---|\n");
  for (uint32_t s = 0; s < w.nsections; s++) {
    const acc_t *a = &acc[s];
    const double n = a->frames ? a->frames : 1;
    printf("| %.16s | %u | %.0f | %u | %.0f | %u | %.0f |\n", w.sections[s].name, a->drawn_max, a->drawn_sum / n,
           a->sprites_max, a->sprites_sum / n, a->pixels_max, a->pixels_sum / n);
  }
  printf("records: at most %u (frame %u); near-clipped pieces at most %u\n", records, records_frame, clipped);
  printf("overflow: %u%s\n", overflow, overflow ? "" : " in every frame");
  printf("holes under the land: %ld", hole_total);
  if (hole_total) printf(", worst %d at frame %u", hole_worst, hole_frame);
  printf("\n");
  if (overflow) printf("FAIL: frame %u dropped %u records\n", overflow_frame, overflow);
  if (hole_total) printf("FAIL: the land has holes\n");
  if (!overflow && !hole_total) printf("OK\n");
  return overflow || hole_total ? 1 : 0;
}
