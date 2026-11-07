// What a complete run came to, and its two files in the app's data folder:
//   results.json  the design's section 7 format (fields may be added, never renamed)
//   frames.csv    "frame,us", then a line per frame run
// Written only after the last frame, and only for a run that reached it.
#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "os.h"
#include "run.h"
#include "stats.h"
#include "world.h"

// The app's version, defined only here: results.json's app_version, and the version `make
// stage` writes into the staged app.json.
#define MEANDER_APP_VERSION "1.0.0"
#define RESULTS_FORMAT 1

typedef struct {
  char name[17];
  uint32_t first_frame, last_frame;  // the frames run in it
  stats_t time;
  uint32_t tris_avg, sprites_avg, pixels_avg;  // getStats' drawn, sprites and pixels a frame
  uint32_t fingerprint;                        // crc32_pair of its first and last frame's CRC
} results_section_t;

typedef struct {
  // "firmware"
  uint32_t api_version;
  char build[40];  // sys->getFirmwareId
  uint32_t clock_khz;  // sys->getClockKhz
  uint32_t frames;     // frames timed: the frames_limit or first_frame ones on a dev run
  uint32_t load_ms;    // picodeck_main to the end of world_load
  uint32_t run_ms;     // the frame times added up
  int battery_pct;     // sys->getBatteryPercent after the last frame; -1 (written null) unread
  stats_t overall;
  // "stages_avg_ms": the run's own timers around its calls, as getStats has no times.
  uint32_t geometry_us, raster_us, present_us, poll_us;
  int nsections;  // those with frames run, in order
  results_section_t sections[WORLD_MAX_SECTIONS];
  uint32_t overflow;  // records dropped for capacity, over the whole run
  bool interrupted, music, dev, low_power;

  // For the files, not in them.
  const char *app_id;        // they go in /data/<app_id>/
  uint32_t first_frame;      // frames.csv: times_us[i] is frame first_frame + i
  const uint32_t *times_us;  // frames entries
  bool fail_write;           // dev.json's test hook: fail as a full card would, at results.json
} results_t;

// Fills the run's figures into r: frames, run_ms, overall, stages, overflow, interrupted and
// the sections with frames run. scratch holds count entries, for sorting copies of the times.
void results_from_run(results_t *r, const run_t *run, int first, int count, uint32_t *scratch);

// Deletes both files, so that a launch that does not finish its run leaves none. The first
// thing picodeck_main does.
void results_delete(const PicoCalcAPI *api, const char *app_id);

// Writes frames.csv, then results.json. False on any failure, having deleted both again, so
// that a results.json on the card always has its frames.csv.
bool results_write(const PicoCalcAPI *api, const results_t *r);
