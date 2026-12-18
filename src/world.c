// world.bin into the renderer: tools/world/worldfile.py has the format and the call order,
// tools/hostcheck/check.c the same load on the host.
#include "world.h"

#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

enum { S_FRAMES, S_SECTIONS, S_SEGMENTS, S_DRAWLIST, S_MIRRORLIST, S_MESHES, S_BATCHES, S_SPRITES,
       S_TEXTURES, S_IMAGES, S_GLOBALS, NSECT };

#define HEADER_SIZE (16 + 8 * NSECT)
#define READ_CHUNK (64u * 1024u)  // a read between progress reports
#define MAX_MESH_VERTS 4096u      // meshNew's limits
#define MAX_MESH_TRIS 8192u
#define MAX_TEX_LG 10
#define MAX_IMAGE_SIDE 1024u

_Static_assert(sizeof(world_frame_t) == 28, "frame record");
_Static_assert(sizeof(world_section_t) == 24, "section record");
_Static_assert(sizeof(world_segment_t) == 16, "segment record");
_Static_assert(sizeof(world_entry_t) == 6, "drawlist entry");
_Static_assert(sizeof(world_batch_t) == 8, "batch record");
_Static_assert(sizeof(pc3d_sprite_t) == 20, "sprite record");
_Static_assert(sizeof(world_globals_t) == 32, "globals");

// Each section's record size; 0 for the variable-size ones.
static const uint32_t k_record[NSECT] = {
    sizeof(world_frame_t), sizeof(world_section_t), sizeof(world_segment_t), sizeof(world_entry_t),
    sizeof(world_entry_t), 0, sizeof(world_batch_t), sizeof(pc3d_sprite_t), 0, 0, sizeof(world_globals_t),
};

typedef struct {
  uint32_t version, frames, size;
  uint32_t count[NSECT], off[NSECT];
} header_t;

typedef struct {
  void (*fn)(int pct);
  world_t *w;  // whose cancel fn may set
  uint32_t done, total;
  int last;
} progress_t;

static void fail(world_t *w, world_err_t err, const char *fmt, ...) {
  w->err = err;
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(w->why, sizeof w->why, fmt, ap);
  va_end(ap);
}

static uint32_t align4(uint32_t n) { return (n + 3u) & ~3u; }

static uint32_t rd32(const uint8_t *p) {
  uint32_t v;
  memcpy(&v, p, sizeof v);
  return v;
}

static uint16_t rd16(const uint8_t *p) {
  uint16_t v;
  memcpy(&v, p, sizeof v);
  return v;
}

// n more bytes done, and fn told when the percentage moves. False, with the error set, once
// fn has asked the load to stop: each step of the load checks it, so the load stops before
// its next report.
static bool advance(progress_t *p, uint32_t n) {
  p->done += n;
  if (p->fn) {
    int pct = p->total ? (int)((uint64_t)p->done * 100u / p->total) : 100;
    if (pct > 100) pct = 100;
    if (pct != p->last) {
      p->last = pct;
      p->fn(pct);
    }
  }
  if (p->w->cancel) {
    fail(p->w, WORLD_CANCELLED, "stopped");
    return false;
  }
  return true;
}

static bool cut_short(world_t *w) {
  fail(w, WORLD_DAMAGED, "it is cut short");
  return false;
}

static bool read_all(const PicoCalcAPI *api, pcfile_t f, void *dst, uint32_t len) {
  uint8_t *d = dst;
  while (len) {
    const int n = api->fs->read(f, d, len > READ_CHUNK ? (int)READ_CHUNK : (int)len);
    if (n <= 0) return false;
    d += n;
    len -= (uint32_t)n;
  }
  return true;
}

// len bytes from off into dst, reporting progress a chunk at a time. False, with the error
// set, when the file is short or the load was cancelled.
static bool read_span(const PicoCalcAPI *api, pcfile_t f, uint32_t off, uint32_t len, uint8_t *dst,
                      progress_t *p) {
  if (!api->fs->seek(f, off)) return cut_short(p->w);
  while (len) {
    const uint32_t n = len > READ_CHUNK ? READ_CHUNK : len;
    if (!read_all(api, f, dst, n)) return cut_short(p->w);
    dst += n;
    len -= n;
    if (!advance(p, n)) return false;
  }
  return true;
}

// The header: magic and version. The rest of the table is checked by check_table.
static bool read_header(const PicoCalcAPI *api, pcfile_t f, header_t *h, world_t *w) {
  uint8_t b[HEADER_SIZE];
  const int size = api->fs->fsize(f);
  if (size < HEADER_SIZE || !read_all(api, f, b, HEADER_SIZE) || memcmp(b, "MNDR", 4) != 0) {
    fail(w, WORLD_DAMAGED, "not a world file");
    return false;
  }
  h->size = (uint32_t)size;
  h->version = rd32(b + 4);
  h->frames = rd32(b + 8);
  for (int i = 0; i < NSECT; i++) {
    h->count[i] = rd32(b + 16 + 8 * i);
    h->off[i] = rd32(b + 20 + 8 * i);
  }
  if (h->version != WORLD_FILE_VERSION) {
    fail(w, WORLD_WRONG_VERSION, "it is version %u; this Meander reads %u", (unsigned)h->version,
         (unsigned)WORLD_FILE_VERSION);
    return false;
  }
  return true;
}

// Sections in order, inside the file, and big enough for their counts.
static bool check_table(const header_t *h, world_t *w) {
  for (int i = 0; i < NSECT; i++) {
    const uint32_t end = i + 1 < NSECT ? h->off[i + 1] : h->size;
    if (end > h->size) return cut_short(w);
    if (h->off[i] % 4u || h->off[i] < HEADER_SIZE || h->off[i] > end ||
        (k_record[i] && h->count[i] > (end - h->off[i]) / k_record[i])) {
      fail(w, WORLD_DAMAGED, "section %d is out of place", i);
      return false;
    }
  }
  if (h->count[S_FRAMES] == 0 || h->count[S_FRAMES] != h->frames || h->count[S_SECTIONS] == 0 ||
      h->count[S_SECTIONS] > WORLD_MAX_SECTIONS || h->count[S_SEGMENTS] == 0 || h->count[S_GLOBALS] != 1 ||
      h->count[S_MESHES] > 0xFFFFu) {
    fail(w, WORLD_DAMAGED, "its counts disagree");
    return false;
  }
  return true;
}

static bool entries_ok(const world_t *w, const world_entry_t *e, uint32_t n) {
  for (uint32_t i = 0; i < n; i++, e++) {
    if (e->mesh != WORLD_NONE && e->mesh >= w->nmeshes) return false;
    if (e->batch != WORLD_NONE && (e->batch >= w->nbatches || e->count > w->batches[e->batch].count)) return false;
  }
  return true;
}

// Every index a frame follows, so that no frame can read outside what was loaded; and the
// sections covering the frames in order, each frame in its own, as the results add them up.
static bool check_refs(world_t *w) {
  uint32_t next = 0;  // the first frame the next section must start at
  for (uint32_t i = 0; i < w->nsections; i++) {
    const world_section_t *s = &w->sections[i];
    if (s->first_frame != next || s->last_frame < s->first_frame || s->last_frame >= w->nframes) {
      fail(w, WORLD_DAMAGED, "section %u is out of order", (unsigned)i);
      return false;
    }
    next = s->last_frame + 1u;
  }
  if (next != w->nframes) {
    fail(w, WORLD_DAMAGED, "the sections leave out frames");
    return false;
  }
  for (uint32_t i = 0; i < w->nframes; i++) {
    const world_frame_t *f = &w->frames[i];
    if (f->segment >= w->nsegments || f->section >= w->nsections) {
      fail(w, WORLD_DAMAGED, "frame %u points nowhere", (unsigned)i);
      return false;
    }
    if (i < w->sections[f->section].first_frame || i > w->sections[f->section].last_frame) {
      fail(w, WORLD_DAMAGED, "frame %u is outside its section", (unsigned)i);
      return false;
    }
  }
  for (uint32_t i = 0; i < w->nsegments; i++) {
    const world_segment_t *s = &w->segments[i];
    if (s->draw_first > w->ndraw || s->draw_count > w->ndraw - s->draw_first || s->mirror_first > w->nmirror ||
        s->mirror_count > w->nmirror - s->mirror_first) {
      fail(w, WORLD_DAMAGED, "segment %u lists past its list", (unsigned)i);
      return false;
    }
  }
  for (uint32_t i = 0; i < w->nbatches; i++) {
    const world_batch_t *b = &w->batches[i];
    if (b->first > w->nsprites || b->count > w->nsprites - b->first) {
      fail(w, WORLD_DAMAGED, "batch %u runs past the sprites", (unsigned)i);
      return false;
    }
  }
  if (!entries_ok(w, w->drawlist, w->ndraw) || !entries_ok(w, w->mirrorlist, w->nmirror)) {
    fail(w, WORLD_DAMAGED, "a draw list names what is not there");
    return false;
  }
  return true;
}

static void *alloc(const PicoCalcAPI *api, uint32_t n, world_t *w, const char *what) {
  void *p = api->psram->qmiAlloc(n ? n : 4u);
  if (!p) fail(w, WORLD_NO_MEMORY, "%u KB for %s", (unsigned)((n + 1023u) / 1024u), what);
  return p;
}

// texAdd for each texture in [p, end), in file order, so each slot is its index.
static bool add_textures(const PicoCalcAPI *api, pc3d_t g, const uint8_t *p, const uint8_t *end, uint32_t n,
                         world_t *w) {
  for (uint32_t i = 0; i < n; i++) {
    const int lw = end - p >= 4 ? p[0] : -1, lh = end - p >= 4 ? p[1] : -1, nm = end - p >= 4 ? p[2] : 0;
    const bool shaped = lw >= 0 && lh >= 0 && lw <= MAX_TEX_LG && lh <= MAX_TEX_LG && nm >= 1 &&
                        nm <= (lw < lh ? lw : lh) + 1;
    uint32_t px = 0;
    for (int k = 0; shaped && k < nm; k++) px += 1u << (lw - k + lh - k);
    const uint32_t rec = align4(4u + 2u * px);
    if (!shaped || rec > (uint32_t)(end - p)) {
      fail(w, WORLD_DAMAGED, "texture %u is cut short or misshapen", (unsigned)i);
      return false;
    }
    if (api->gfx3d->texAdd(g, lw, lh, nm, (const uint16_t *)(p + 4)) != (int)i) {
      fail(w, WORLD_REFUSED, "texture %u", (unsigned)i);
      return false;
    }
    w->ntextures = i + 1;
    p += rec;
  }
  return true;
}

// imageAdd for each sprite image in [p, end), in file order, so each slot is its index.
static bool add_images(const PicoCalcAPI *api, pc3d_t g, const uint8_t *p, const uint8_t *end, uint32_t n,
                       world_t *w) {
  if (n > WORLD_MAX_IMAGES) {
    fail(w, WORLD_DAMAGED, "%u images, over %u", (unsigned)n, (unsigned)WORLD_MAX_IMAGES);
    return false;
  }
  for (uint32_t i = 0; i < n; i++) {
    const uint32_t iw = end - p >= 8 ? rd16(p) : 0, ih = end - p >= 8 ? rd16(p + 2) : 0;
    if (iw < 1 || ih < 1 || iw > MAX_IMAGE_SIDE || ih > MAX_IMAGE_SIDE ||
        align4(8u + 2u * iw * ih) > (uint32_t)(end - p)) {
      fail(w, WORLD_DAMAGED, "image %u is cut short or misshapen", (unsigned)i);
      return false;
    }
    // A variant's smaller levels are the next slots, each shorter than the one before.
    const uint32_t coarser = rd16(p + 6);
    if (coarser > n - 1u - i || (i > 0 && w->img_coarser[i - 1] > 0 &&
                                 (coarser != w->img_coarser[i - 1] - 1u || ih >= w->img_h[i - 1]))) {
      fail(w, WORLD_DAMAGED, "image %u's levels do not follow", (unsigned)i);
      return false;
    }
    if (api->gfx3d->imageAdd(g, (int)iw, (int)ih, rd16(p + 4), (const uint16_t *)(p + 8)) != (int)i) {
      fail(w, WORLD_REFUSED, "image %u", (unsigned)i);
      return false;
    }
    w->img_h[i] = (uint16_t)ih;
    w->img_coarser[i] = (uint8_t)coarser;
    w->nimages = i + 1;
    p += align4(8u + 2u * iw * ih);
  }
  return true;
}

// meshNew for each mesh in [p, end), its handle and bias kept at its index; and for near water,
// its blended twin, made from the same bytes with the flags turned to blend (meshNew has copied
// them by then, and the bytes are scratch). Any water mesh's texture is the one that scrolls.
static bool add_meshes(const PicoCalcAPI *api, uint8_t *p, const uint8_t *end, world_t *w, progress_t *prog) {
  for (uint32_t i = 0; i < w->nmeshes; i++) {
    const uint32_t nv = end - p >= 16 ? rd32(p) : 0, nt = end - p >= 16 ? rd32(p + 4) : 0;
    const uint32_t body = 22u * nv + 8u * nt;
    if (nv < 1 || nt < 1 || nv > MAX_MESH_VERTS || nt > MAX_MESH_TRIS || align4(16u + body) > (uint32_t)(end - p)) {
      fail(w, WORLD_DAMAGED, "mesh %u is cut short or misshapen", (unsigned)i);
      return false;
    }
    uint8_t *q = p + 16, *flags = q + 22u * nv + 7u * nt;
    const pc3d_mesh_desc_t d = {
        .nverts = (int)nv,
        .ntris = (int)nt,
        .xyz = (const float *)q,
        .uv = (const float *)(q + 12u * nv),
        .color = (const uint16_t *)(q + 20u * nv),
        .idx = (const uint16_t *)(q + 22u * nv),
        .tex = q + 22u * nv + 6u * nt,
        .flags = flags,
    };
    w->meshes[i] = api->gfx3d->meshNew(&d);
    if (!w->meshes[i]) {
      fail(w, WORLD_REFUSED, "mesh %u", (unsigned)i);
      return false;
    }
    if (p[12] == WORLD_MESH_WATER && w->water_tex < 0) w->water_tex = d.tex[0];
    if (p[12] == WORLD_MESH_WATER && p[13] == WORLD_NEAR_WATER_LEVEL) {
      for (uint32_t k = 0; k < nt; k++) flags[k] |= PC3D_TM_BLEND;
      w->blend[i] = api->gfx3d->meshNew(&d);
      if (!w->blend[i]) {
        fail(w, WORLD_REFUSED, "mesh %u, blended", (unsigned)i);
        return false;
      }
      w->mesh_bytes += body;
    }
    memcpy(&w->bias[i], p + 8, sizeof(float));
    w->mesh_bytes += body;
    p += align4(16u + body);
    if (!advance(prog, align4(16u + body))) return false;
  }
  return true;
}

static bool open_checked(const PicoCalcAPI *api, const char *path, pcfile_t *f, header_t *h, world_t *w) {
  memset(w, 0, sizeof *w);
  w->water_tex = -1;
  *f = api->fs->open(path, "rb");
  if (!*f) {
    fail(w, WORLD_MISSING, "%s", path);
    return false;
  }
  if (!read_header(api, *f, h, w)) {
    api->fs->close(*f);
    *f = NULL;
    return false;
  }
  return true;
}

bool world_check(const PicoCalcAPI *api, const char *path, world_t *w) {
  pcfile_t f;
  header_t h;
  if (!open_checked(api, path, &f, &h, w)) return false;
  api->fs->close(f);
  return true;
}

bool world_load(const PicoCalcAPI *api, pc3d_t g, const char *path, world_t *w, void (*progress)(int pct)) {
  const picocalc_gfx3d_t *g3 = api->gfx3d;
  pcfile_t f;
  header_t h;
  if (!open_checked(api, path, &f, &h, w)) return false;
  uint8_t *scratch = NULL;
  bool ok = false;
  if (!check_table(&h, w)) goto done;

  const uint32_t *o = h.off;
  const uint32_t lists_len = o[S_MESHES] - o[S_FRAMES], meshes_len = o[S_BATCHES] - o[S_MESHES],
                 sprites_len = o[S_TEXTURES] - o[S_BATCHES], art_len = o[S_GLOBALS] - o[S_TEXTURES];
  // Every byte read, and the mesh bytes again as they are made into meshes.
  progress_t prog = {progress, w, 0, lists_len + sprites_len + art_len + 2u * meshes_len, -1};
  if (!advance(&prog, 0)) goto done;

  if (!api->fs->seek(f, o[S_GLOBALS]) || !read_all(api, f, &w->globals, sizeof w->globals)) {
    cut_short(w);
    goto done;
  }
  const world_globals_t *gl = &w->globals;
  if (!g3->setProjection(g, gl->fov_y, gl->znear, gl->zfar)) {
    fail(w, WORLD_REFUSED, "the projection");
    goto done;
  }
  g3->setFog(g, true, gl->fog_near, gl->fog_far, gl->fog_colour);
  g3->setSpriteFog(g, true);

  // Textures and images: the renderer copies them, so their bytes go once added.
  scratch = alloc(api, art_len, w, "the textures");
  if (!scratch || !read_span(api, f, o[S_TEXTURES], art_len, scratch, &prog)) goto done;
  const uint8_t *images = scratch + (o[S_IMAGES] - o[S_TEXTURES]);
  if (!add_textures(api, g, scratch, images, h.count[S_TEXTURES], w) ||
      !add_images(api, g, images, scratch + art_len, h.count[S_IMAGES], w))
    goto done;
  // Only now: setSkyImage refuses a slot texAdd has not given.
  if (!g3->setSkyImage(g, gl->sky_tex, gl->sky_horizon_row)) {
    fail(w, WORLD_REFUSED, "the sky, texture %d", (int)gl->sky_tex);
    goto done;
  }
  api->psram->qmiFree(scratch);
  scratch = NULL;

  // Meshes: meshNew copies the arrays, so the bytes it read from go too.
  w->nmeshes = h.count[S_MESHES];
  const uint32_t table_len = w->nmeshes * (uint32_t)(2u * sizeof(pc3dmesh_t) + sizeof(float));
  w->mesh_table = alloc(api, table_len, w, "the mesh table");
  if (!w->mesh_table) goto done;
  memset(w->mesh_table, 0, table_len);
  w->meshes = w->mesh_table;
  w->blend = w->meshes + w->nmeshes;
  w->bias = (float *)(w->blend + w->nmeshes);
  scratch = alloc(api, meshes_len, w, "the meshes");
  if (!scratch || !read_span(api, f, o[S_MESHES], meshes_len, scratch, &prog)) goto done;
  if (!add_meshes(api, scratch, scratch + meshes_len, w, &prog)) goto done;
  api->psram->qmiFree(scratch);
  scratch = NULL;

  // What every frame reads, kept for the run. Allocated last, so that they can take the
  // hole the meshes' bytes leave below the meshes.
  w->lists_block = alloc(api, lists_len, w, "the draw lists");
  w->sprites_block = alloc(api, sprites_len, w, "the sprites");
  if (!w->lists_block || !w->sprites_block) goto done;
  w->kept_bytes = lists_len + sprites_len + table_len;
  if (!read_span(api, f, o[S_FRAMES], lists_len, w->lists_block, &prog) ||
      !read_span(api, f, o[S_BATCHES], sprites_len, w->sprites_block, &prog))
    goto done;
  const uint8_t *lists = w->lists_block, *sprites = w->sprites_block;
  w->frames = (const world_frame_t *)(lists + o[S_FRAMES] - o[S_FRAMES]);
  w->sections = (const world_section_t *)(lists + o[S_SECTIONS] - o[S_FRAMES]);
  w->segments = (const world_segment_t *)(lists + o[S_SEGMENTS] - o[S_FRAMES]);
  w->drawlist = (const world_entry_t *)(lists + o[S_DRAWLIST] - o[S_FRAMES]);
  w->mirrorlist = (const world_entry_t *)(lists + o[S_MIRRORLIST] - o[S_FRAMES]);
  w->batches = (const world_batch_t *)(sprites + o[S_BATCHES] - o[S_BATCHES]);
  w->sprites = (const pc3d_sprite_t *)(sprites + o[S_SPRITES] - o[S_BATCHES]);
  w->nframes = h.count[S_FRAMES];
  w->nsections = h.count[S_SECTIONS];
  w->nsegments = h.count[S_SEGMENTS];
  w->ndraw = h.count[S_DRAWLIST];
  w->nmirror = h.count[S_MIRRORLIST];
  w->nbatches = h.count[S_BATCHES];
  w->nsprites = h.count[S_SPRITES];
  ok = check_refs(w);
  if (ok) {  // last, after everything that every frame reads
    uint32_t most = 1;
    for (uint32_t i = 0; i < w->nbatches; i++)
      if (w->batches[i].count > most) most = w->batches[i].count;
    w->sprite_scratch = alloc(api, most * (uint32_t)sizeof *w->sprite_scratch, w, "the sprites' levels");
    ok = w->sprite_scratch != NULL;
    if (ok) w->kept_bytes += most * (uint32_t)sizeof *w->sprite_scratch;
  }

done:
  if (scratch) api->psram->qmiFree(scratch);
  api->fs->close(f);
  if (!ok) world_free(api, w);
  return ok;
}

void world_free(const PicoCalcAPI *api, world_t *w) {
  for (uint32_t i = 0; w->meshes && i < w->nmeshes; i++) {
    if (w->meshes[i]) api->gfx3d->meshFree(w->meshes[i]);
    if (w->blend[i]) api->gfx3d->meshFree(w->blend[i]);
  }
  api->psram->qmiFree(w->mesh_table);
  api->psram->qmiFree(w->lists_block);
  api->psram->qmiFree(w->sprites_block);
  api->psram->qmiFree(w->sprite_scratch);
  const world_err_t err = w->err;
  char why[sizeof w->why];
  memcpy(why, w->why, sizeof why);
  memset(w, 0, sizeof *w);
  w->err = err;
  memcpy(w->why, why, sizeof why);
}

const char *world_err_title(world_err_t err) {
  switch (err) {
    case WORLD_OK: return "";
    case WORLD_MISSING: return "Meander cannot find its world.bin";
    case WORLD_WRONG_VERSION: return "world.bin is the wrong version";
    case WORLD_DAMAGED: return "world.bin is damaged";
    case WORLD_NO_MEMORY: return "Not enough memory for world.bin";
    case WORLD_REFUSED: return "The renderer refused world.bin";
    case WORLD_CANCELLED: return "Loading stopped";
  }
  return "world.bin did not load";
}
