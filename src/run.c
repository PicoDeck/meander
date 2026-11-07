#include "run.h"

#include <stddef.h>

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

bool run_play(run_t *r, int first, int count) {
  const picocalc_sys_t *sys = r->api->sys;
  for (int i = 0; i < count; i++) {
    run_frame(r, first + i);
    sys->resetIdleTimer();  // nobody touches a key for minutes: keep the screen lit
    uint64_t t = now_us(r);
    r->api->display->flush();
    r->present_us = (uint32_t)(now_us(r) - t);
    t = now_us(r);
    sys->poll();
    r->poll_us = (uint32_t)(now_us(r) - t);
    if (sys->shouldExit()) return false;
  }
  return true;
}
