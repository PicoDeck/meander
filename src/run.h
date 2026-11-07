// The run: fixed frames, each a function of its number alone, timed by stage.
#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "os.h"
#include "world.h"

typedef struct {
  const PicoCalcAPI *api;
  pc3d_t g;
  const world_t *world;
  // The current frame's stages, in microseconds (sys->getTimeUs).
  uint32_t geometry_us;  // the camera and every draw call: transform, cull, fog, file
  uint32_t raster_us;    // end: the sky, then the scene painted far to near
  uint32_t present_us;   // display->flush
  uint32_t poll_us;      // sys->poll, the system menu included when it opens there
} run_t;

// Draws frame `frame` into the back buffer, and nothing else: the camera from the frame
// record, its segment's draw list, the sprite batches. (A reflecting frame's mirror pass
// comes first; no frame reflects yet.)
void run_frame(run_t *r, int frame);

// Plays frames first .. first + count - 1: each drawn, the idle timer reset, presented and
// the OS polled. True when all were played; false when the user left (sys->shouldExit),
// which ends the run at once.
bool run_play(run_t *r, int first, int count);
