#include "run.h"

#include <stddef.h>

#include "stats.h"

#define WATER_PLANE_Y 0.0f  // the water meshes lie at y 0 (worldfile.py)
#define ALL_ROWS_LAST 0x7FFF  // sky rows from 0 to this hold the view: the whole of it

static uint64_t now_us(const run_t *r) { return r->api->sys->getTimeUs(); }

// A list's entries: its meshes, each swapped for its blended twin when `blend` and it has one,
// and its sprite batches.
static void draw_entries(const run_t *r, const world_entry_t *e, uint32_t n, bool blend) {
  static const float origin[3] = {0.0f, 0.0f, 0.0f};  // drawMesh's pos may not be NULL
  const picocalc_gfx3d_t *g3 = r->api->gfx3d;
  const world_t *w = r->world;
  for (uint32_t i = 0; i < n; i++, e++) {
    if (e->mesh != WORLD_NONE) {
      const pc3dmesh_t m = blend && w->blend[e->mesh] ? w->blend[e->mesh] : w->meshes[e->mesh];
      g3->drawMesh(r->g, m, NULL, origin, 1.0f, w->bias[e->mesh]);
    }
    if (e->batch != WORLD_NONE) g3->drawSprites(r->g, &w->sprites[w->batches[e->batch].first], e->count, 0.0f);
  }
}

// end, timed, and the scene's records added to the frame's. t0 is when its draw calls began.
static void end_scene(run_t *r, uint64_t t0) {
  const uint64_t t1 = now_us(r);
  r->api->gfx3d->end(r->g);
  r->geometry_us += (uint32_t)(t1 - t0);
  r->raster_us += (uint32_t)(now_us(r) - t1);
  pc3d_stats_t st;
  r->api->gfx3d->getStats(r->g, &st);
  r->stats.tris_in += st.tris_in;
  r->stats.culled += st.culled;
  r->stats.clipped += st.clipped;
  r->stats.drawn += st.drawn;
  r->stats.sprites += st.sprites;
  r->stats.overflow += st.overflow;
  r->stats.pixels += st.pixels;
}

void run_frame(run_t *r, int frame) {
  const picocalc_gfx3d_t *g3 = r->api->gfx3d;
  const picocalc_display_t *d = r->api->display;
  const world_t *w = r->world;
  const world_frame_t *f = &w->frames[frame];
  const world_segment_t *s = &w->segments[f->segment];
  const bool reflect = f->water_row0 <= f->water_row1;
  r->stats = (pc3d_stats_t){0};
  r->geometry_us = r->raster_us = 0;

  uint64_t t0 = now_us(r);
  g3->setCamera(r->g, f->eye, f->yaw, f->pitch, 0.0f);
  if (w->water_tex >= 0)
    g3->texScroll(r->g, w->water_tex, 0.0f, (float)(frame % RUN_WATER_PERIOD) * RUN_WATER_V_PER_FRAME);
  if (reflect) {
    // The reflection, in the water's rows only: the reflected sky, then what stands tall.
    d->setClipRect(0, f->water_row0, d->getWidth(), f->water_row1 - f->water_row0 + 1);
    g3->setSkyRows(r->g, f->water_row0, f->water_row1);
    g3->setMirror(r->g, true, WATER_PLANE_Y);
    g3->begin(r->g, false, 0);
    draw_entries(r, &w->mirrorlist[s->mirror_first], s->mirror_count, false);
    end_scene(r, t0);
    g3->setMirror(r->g, false, WATER_PLANE_Y);
    d->clearClipRect();
    g3->setSkyRows(r->g, 0, f->water_row0 - 1);  // the sky above the water: the reflection stays
    t0 = now_us(r);
  } else {
    g3->setSkyRows(r->g, 0, ALL_ROWS_LAST);
  }
  g3->begin(r->g, false, 0);  // no clear: the sky image fills the view
  draw_entries(r, &w->drawlist[s->draw_first], s->draw_count, reflect);
  end_scene(r, t0);
}

// This forces the renderer's scene block, not its vertex scratch. A textured mesh too large
// for the lent SRAM goes in a kept PSRAM block that grows to the largest such mesh drawn so far,
// so a later frame drawing a bigger one still allocates once, inside a timed frame; and if
// that allocation fails, the mesh's triangles count as overflow.
uint32_t run_warm_up(run_t *r, int frame) {
  run_frame(r, frame);
  return r->stats.overflow;
}

// Each section's share of frames first .. last.
static void plan_sections(run_t *r, uint32_t first, uint32_t last) {
  for (uint32_t i = 0; i < r->world->nsections; i++) {
    const world_section_t *s = &r->world->sections[i];
    run_section_t *rs = &r->sections[i];
    *rs = (run_section_t){0};
    rs->first = s->first_frame > first ? s->first_frame : first;
    rs->last = s->last_frame < last ? s->last_frame : last;
  }
}

bool run_play(run_t *r, int first, int count) {
  const picocalc_sys_t *sys = r->api->sys;
  plan_sections(r, (uint32_t)first, (uint32_t)(first + count - 1));

  uint64_t start = now_us(r);
  for (int i = 0; i < count; i++) {
    const uint32_t frame = (uint32_t)(first + i);
    run_frame(r, (int)frame);

    const pc3d_stats_t *st = &r->stats;
    run_section_t *s = &r->sections[r->world->frames[frame].section];
    s->tris += st->drawn;
    s->sprites += st->sprites;
    s->pixels += st->pixels;
    r->overflow += st->overflow;
    r->geometry_sum += r->geometry_us;
    r->raster_sum += r->raster_us;

    // The fingerprint, before the present so that no OS overlay is in it, and off the clock.
    uint32_t paused_us = 0;
    if (frame == s->first || frame == s->last) {
      const uint64_t c0 = now_us(r);
      const uint32_t crc = crc32_fb(r->api->display->getBackBuffer());
      if (frame == s->first) s->crc_first = crc;
      if (frame == s->last) s->crc_last = crc;
      paused_us = (uint32_t)(now_us(r) - c0);
    }

    sys->resetIdleTimer();  // nobody touches a key for minutes: keep the screen lit
    uint64_t t = now_us(r);
    r->api->display->flush();
    r->present_us = (uint32_t)(now_us(r) - t);
    t = now_us(r);
    sys->poll();
    const uint64_t next = now_us(r);
    r->poll_us = (uint32_t)(next - t);
    r->present_sum += r->present_us;
    r->poll_sum += r->poll_us;

    const uint32_t us = (uint32_t)(next - start) - paused_us;
    r->times_us[i] = us;
    if (us > RUN_FRAME_SLOW_US || r->poll_us > RUN_POLL_SLOW_US) r->interrupted = true;
    start = next;
    if (sys->shouldExit()) return false;
  }
  return true;
}
