// Meander: one continuous camera shot along a river through a valley, ending among flowers.
// The same frames every run, so two firmware builds can be compared.
//
// Launch: the checks (firmware, world.bin, memory), the loading screen, the timed frames,
// then the results: written to the card and shown until a key. The music (music.qoa beside
// main.elf, or dev.json's) loops from just before the first frame and fades out on the results
// screen; without it the run goes on silent. The system menu's Exit leaves at once, during the
// load or the run, and an unfinished run writes nothing. The last run's files are deleted as
// the app starts, before anything that can stop it.
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "app_abi.h"
#include "dev.h"
#include "os.h"
#include "results.h"
#include "run.h"
#include "screen.h"
#include "world.h"

// A battery reading under this marks the results low_power.
#define LOW_BATTERY_PCT 15

static const PicoCalcAPI *s_api;
static world_t *s_world;     // the world loading, whose cancel on_progress sets
static uint32_t s_drawn_ms;  // when the loading screen was last drawn

// --- Loading ------------------------------------------------------------------------

static void on_progress(int pct) {
  const uint32_t now = s_api->sys->getTimeMs();
  if (now - s_drawn_ms >= 100u) {  // a draw and flush cost: a few a second is plenty
    screen_loading(s_api, pct);
    s_drawn_ms = now;
  }
  s_api->sys->poll();  // the watchdog, the system menu and dev commands, while loading
  if (s_api->sys->shouldExit()) s_world->cancel = true;  // world_load stops at its next step
}

// The largest block qmiAlloc can give now, in KB, found by halving.
static uint32_t largest_free_kb(const picocalc_psram_t *ps) {
  uint32_t lo = 0, hi = 8u * 1024u;
  while (lo < hi) {
    const uint32_t mid = (lo + hi + 1u) / 2u;
    void *p = ps->qmiAlloc(mid * 1024u);
    if (p) {
      ps->qmiFree(p);
      lo = mid;
    } else {
      hi = mid - 1u;
    }
  }
  return lo;
}

// --- The music ----------------------------------------------------------------------

// The track at path, loaded and playing, looping until stopped; or NULL without a player. A
// file that is missing or does not load leaves a player that is not playing, and the run goes
// on without music.
static pcfileplayer_t music_start(const PicoCalcAPI *api, const char *path) {
  const picocalc_soundplayer_t *sp = api->soundplayer;
  pcfileplayer_t fp = sp->filePlayerNew();
  if (fp) {
    sp->filePlayerLoad(fp, path);
    sp->filePlayerPlay(fp, 0);
  }
  api->sys->log("MEANDER music: %s, %s", path, fp && sp->filePlayerIsPlaying(fp) ? "playing" : "not playing");
  return fp;
}

static bool music_playing(const PicoCalcAPI *api, pcfileplayer_t fp) {
  return fp && api->soundplayer->filePlayerIsPlaying(fp);
}

static void music_end(const PicoCalcAPI *api, pcfileplayer_t fp) {
  if (!fp) return;
  api->soundplayer->filePlayerStop(fp);
  api->soundplayer->filePlayerFree(fp);
}

// --- The run ------------------------------------------------------------------------

static void play(const PicoCalcAPI *api, pc3d_t g, const world_t *w, const dev_opts_t *dev, const char *app_dir,
                 const char *app_id, uint32_t load_ms) {
  const int first = dev->first_frame < (int)w->nframes ? dev->first_frame : 0;
  int count = (int)w->nframes - first;
  if (dev->frames_limit > 0 && dev->frames_limit < count) count = dev->frames_limit;

  // The frame times, and room to sort copies of them: both now, so that nothing after the
  // last frame can run short of memory.
  uint32_t *times = api->psram->qmiAlloc(2u * (uint32_t)count * sizeof *times);
  if (!times) {
    screen_message(api, "Not enough memory", "for the frame times");
    return;
  }

  run_t r = {.api = api, .g = g, .world = w, .times_us = times};
  const uint32_t dropped = run_warm_up(&r, first);
  if (dropped) {  // the renderer could not make its scene block, or the frame does not fit
    char why[48];
    snprintf(why, sizeof why, "for the scene: %u records dropped", (unsigned)dropped);
    screen_message(api, "Not enough memory", why);
    api->psram->qmiFree(times);
    return;
  }

  const uint32_t free_kb = largest_free_kb(api->psram);
  api->sys->log("MEANDER loaded in %u ms on %s at %u kHz: largest free PSRAM block %u KB, world %u KB, meshes %u KB",
                (unsigned)load_ms, api->sys->getFirmwareId(), (unsigned)api->sys->getClockKhz(), (unsigned)free_kb,
                (unsigned)(w->kept_bytes / 1024u), (unsigned)(w->mesh_bytes / 1024u));

  // The music, last before the clock starts, and nothing touches it until the results: the
  // app's own track, or dev.json's in its place. A music run is one whose track played from
  // before the first frame to after the last. A path too long to hold is not played at all.
  char track[DEV_MUSIC_PATH_MAX];
  pcfileplayer_t music = NULL;
  if (dev_music_path(dev, app_dir, track))
    music = music_start(api, track);
  else
    api->sys->log("MEANDER music: its path is over %u characters, not playing", (unsigned)(DEV_MUSIC_PATH_MAX - 1));
  const bool music_first = music_playing(api, music);

  const uint32_t start_ms = api->sys->getTimeMs();
  if (!run_play(&r, first, count)) {  // Exit from the system menu: straight out
    music_end(api, music);
    api->psram->qmiFree(times);
    return;
  }
  const bool music_last = music_playing(api, music);
  api->sys->log("MEANDER end: %d frames from %d in %u ms", count, first,
                (unsigned)(api->sys->getTimeMs() - start_ms));
  if (dev->hold) {  // dev only: the last frame, presented, stays up to be looked at; the timing is over
    api->sys->log("MEANDER hold: frame %d, until a key", first + count - 1);
    screen_wait_key(api);
  }

  results_t res;
  memset(&res, 0, sizeof res);
  results_from_run(&res, &r, first, count, times + count);
  res.api_version = api->version;
  snprintf(res.build, sizeof res.build, "%s", api->sys->getFirmwareId());
  res.clock_khz = api->sys->getClockKhz();
  res.load_ms = load_ms;
  res.battery_pct = api->sys->getBatteryPercent();
  res.low_power = res.battery_pct >= 0 && res.battery_pct < LOW_BATTERY_PCT;
  res.music = music_first && music_last;
  res.dev = dev->present;
  res.app_id = app_id;
  res.fail_write = dev->fail_write;
  const bool saved = results_write(api, &res);
  api->sys->log("%s", saved ? "MEANDER done" : "MEANDER write failed");  // once, and only here
  screen_results(api, &res, saved, music_playing(api, music) ? music : NULL);  // fades it out
  music_end(api, music);  // however the screen was left: faded, a key mid-fade, or Exit
  api->psram->qmiFree(times);
}

void picodeck_main(const PicoCalcAPI *api, const char *app_dir, const char *app_id, const char *app_name) {
  (void)app_name;
  // First of all, so that every launch that does not complete, at whatever step it stops,
  // leaves no results: a script never takes the last run's files for this one's. (Before the
  // clock starts, so load_ms leaves the card's deletes out.)
  results_delete(api, app_id);
  const uint32_t launch_ms = api->sys->getTimeMs();
  if (!api_supported(api->version)) {
    char why[48];
    snprintf(why, sizeof why, "It needs API %u; this firmware has %u", (unsigned)MEANDER_API_VERSION,
             (unsigned)api->version);
    screen_message(api, "Meander needs newer firmware", why);
    return;
  }
  s_api = api;
  s_drawn_ms = 0;

  dev_opts_t dev;
  dev_load(api, app_id, &dev);
  char path[160];
  snprintf(path, sizeof path, "%s/world.bin", app_dir);
  world_t w;
  s_world = &w;
  if (!world_check(api, path, &w)) {
    screen_message(api, world_err_title(w.err), w.why);
    return;
  }
  pc3d_t g = api->gfx3d->create(WORLD_CAPACITY);
  if (!g) {
    screen_message(api, "Not enough memory", "for the scene's records");
    return;
  }
  if (!world_load(api, g, path, &w, on_progress)) {
    api->gfx3d->destroy(g);
    if (w.err != WORLD_CANCELLED) screen_message(api, world_err_title(w.err), w.why);
    return;  // Exit while loading: straight out
  }
  const uint32_t load_ms = api->sys->getTimeMs() - launch_ms;  // before the run's own setup
  play(api, g, &w, &dev, app_dir, app_id, load_ms);
  world_free(api, &w);
  api->gfx3d->destroy(g);
}
