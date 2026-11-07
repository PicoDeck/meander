#include "run.h"

#include <stddef.h>

#include "stats.h"

static uint64_t now_us(const run_t *r) { return r->api->sys->getTimeUs(); }

void run_frame(run_t *r, int frame) {
  static const float origin[3] = {0.0f, 0.0f, 0.0f};  // drawMesh's pos may not be NULL
  const picocalc_gfx3d_t *g3 = r->api->gfx3d;
  const world_t *w = r->world;
  const world_frame_t *f = &w->frames[frame];

  const uint64_t t0 = now_us(r);
  g3->setCamera(r->g, f->eye, f->yaw, f->pitch, 0.0f);
  g3->begin(r->g, false, 0);  // no clear: the sky image fills the view
  const world_segment_t *s = &w->segments[f->segment];
  const world_entry_t *e = &w->drawlist[s->draw_first];
  for (uint32_t i = 0; i < s->draw_count; i++, e++) {
    if (e->mesh != WORLD_NONE) g3->drawMesh(r->g, w->meshes[e->mesh], NULL, origin, 1.0f, w->bias[e->mesh]);
    if (e->batch != WORLD_NONE) g3->drawSprites(r->g, &w->sprites[w->batches[e->batch].first], e->count, 0.0f);
  }
  const uint64_t t1 = now_us(r);
  g3->end(r->g);
  r->geometry_us = (uint32_t)(t1 - t0);
  r->raster_us = (uint32_t)(now_us(r) - t1);
}

// This forces the renderer's scene block, not its vertex scratch. A textured mesh too large
// for the lent SRAM goes in a kept PSRAM block that grows to the largest such mesh drawn so far,
// so a later frame drawing a bigger one still allocates once, inside a timed frame; and if
// that allocation fails, the mesh's triangles count as overflow.
uint32_t run_warm_up(run_t *r, int frame) {
  run_frame(r, frame);
  pc3d_stats_t st;
  r->api->gfx3d->getStats(r->g, &st);
  return st.overflow;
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
  const picocalc_gfx3d_t *g3 = r->api->gfx3d;
  plan_sections(r, (uint32_t)first, (uint32_t)(first + count - 1));

  uint64_t start = now_us(r);
  for (int i = 0; i < count; i++) {
    const uint32_t frame = (uint32_t)(first + i);
    run_frame(r, (int)frame);

    pc3d_stats_t st;
    g3->getStats(r->g, &st);
    run_section_t *s = &r->sections[r->world->frames[frame].section];
    s->tris += st.drawn;
    s->sprites += st.sprites;
    s->pixels += st.pixels;
    r->overflow += st.overflow;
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
