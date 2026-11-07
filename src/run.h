// The run: fixed frames, each a function of its number alone, timed.
//
// A frame's time runs from its start to the next frame's start, so it holds the draw, the
// present and sys->poll(). The fingerprint's CRCs, at the first and last frame of each
// section, are taken after end and before the present, with the clock stopped around them.
// Nothing touches the card from the first timed frame to the last.
#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "os.h"
#include "world.h"

// A frame over this, or a poll over RUN_POLL_SLOW_US, marks the run interrupted: the system
// menu opens inside poll, and the device may stall.
#define RUN_FRAME_SLOW_US 2000000u
#define RUN_POLL_SLOW_US 500000u

typedef struct {
  uint32_t first, last;          // the run's frames in this section; first > last: none
  uint64_t tris, sprites, pixels;  // getStats' drawn, sprites and pixels over those frames
  uint32_t crc_first, crc_last;  // crc32_fb of the back buffer at first and at last
} run_section_t;

typedef struct {
  const PicoCalcAPI *api;
  pc3d_t g;
  const world_t *world;
  uint32_t *times_us;  // the caller's, room for count: times_us[i] is frame first + i

  // The current frame's stages, in microseconds (sys->getTimeUs).
  uint32_t geometry_us;  // the camera and every draw call: transform, cull, fog, file
  uint32_t raster_us;    // end: the sky, then the scene painted far to near
  uint32_t present_us;   // the time display->flush blocks: about 0 on the device, where the
                         // panel transfer (about 16 ms: 100 MHz SPI at 300 MHz) runs in the
                         // background
  uint32_t poll_us;      // sys->poll, the system menu included when it opens there

  // The run's.
  uint64_t geometry_sum, raster_sum, present_sum, poll_sum;
  uint32_t overflow;  // records dropped for capacity, every frame's
  bool interrupted;   // a frame over RUN_FRAME_SLOW_US or a poll over RUN_POLL_SLOW_US
  run_section_t sections[WORLD_MAX_SECTIONS];
} run_t;

// Draws frame `frame` into the back buffer, and nothing else: the camera from the frame
// record, its segment's draw list, the sprite batches. (A reflecting frame's mirror pass
// comes first; no frame reflects yet.)
void run_frame(run_t *r, int frame);

// Draws frame `frame` untimed and unpresented, before the run, so that the renderer makes
// its scene block for textured draws then and not inside the timed frames. Returns the
// records it dropped (getStats' overflow): more than none means the block could not be made.
uint32_t run_warm_up(run_t *r, int frame);

// Plays frames first .. first + count - 1, timing each into times_us: drawn, the
// fingerprint's CRC when due, the idle timer reset, presented and the OS polled. True when
// all were played; false when the user left (sys->shouldExit), which ends the run at once.
bool run_play(run_t *r, int first, int count);
