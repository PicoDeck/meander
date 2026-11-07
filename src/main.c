// Meander: one continuous camera shot along a river through a valley, ending among flowers.
// The same frames every run, so two firmware builds can be compared.
//
// Launch: the checks (firmware, world.bin, memory), the loading screen, then the frames.
// The last frame stays up until a key; the system menu's Exit leaves at once.
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "app_abi.h"
#include "os.h"
#include "run.h"
#include "screen.h"
#include "world.h"

// dev.json in the app's data folder, for tests and reviews; without it the run is the full,
// normal one. Only these four fields are read, each ignored unless it is the right type.
typedef struct {
  bool present;      // there was a dev.json: this is a dev run
  int first_frame;   // where the run starts
  int frames_limit;  // how many frames it plays; 0 for all to the end
  bool fail_write;   // test hook: the results are not saved
  char music[128];   // a music file in place of the app's own
} dev_opts_t;

static const PicoCalcAPI *s_api;
static uint32_t s_drawn_ms;  // when the loading screen was last drawn
static bool s_quit;          // Exit was chosen while loading

// --- dev.json ------------------------------------------------------------------------
// Not a JSON parser: enough for one flat object of numbers, booleans and plain strings.

static bool is_space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

// Where the value of "key" starts, or NULL.
static const char *json_value(const char *json, const char *key) {
  const size_t n = strlen(key);
  for (const char *p = strchr(json, '"'); p; p = strchr(p + 1, '"')) {
    if (strncmp(p + 1, key, n) != 0 || p[n + 1] != '"') continue;
    const char *v = p + n + 2;
    while (is_space(*v)) v++;
    if (*v != ':') continue;
    v++;
    while (is_space(*v)) v++;
    return v;
  }
  return NULL;
}

static bool json_int(const char *json, const char *key, int *out) {
  const char *v = json_value(json, key);
  if (!v) return false;
  const bool negative = *v == '-';
  if (negative) v++;
  if (*v < '0' || *v > '9') return false;
  int n = 0;
  for (int digits = 0; *v >= '0' && *v <= '9'; v++) {
    if (++digits > 9) return false;
    n = n * 10 + (*v - '0');
  }
  if (*v == '.' || *v == 'e' || *v == 'E') return false;
  *out = negative ? -n : n;
  return true;
}

static void json_bool(const char *json, const char *key, bool *out) {
  const char *v = json_value(json, key);
  if (v && strncmp(v, "true", 4) == 0) *out = true;
  if (v && strncmp(v, "false", 5) == 0) *out = false;
}

// A string without escapes that fits; anything else leaves out as it was.
static void json_string(const char *json, const char *key, char *out, size_t size) {
  const char *v = json_value(json, key);
  if (!v || *v != '"') return;
  const char *end = strchr(v + 1, '"');
  if (!end) return;
  const size_t n = (size_t)(end - v - 1);
  if (n >= size || memchr(v + 1, '\\', n)) return;
  memcpy(out, v + 1, n);
  out[n] = '\0';
}

static void dev_load(const PicoCalcAPI *api, const char *app_id, dev_opts_t *dev) {
  char path[128], json[1024];
  memset(dev, 0, sizeof *dev);
  snprintf(path, sizeof path, "/data/%s/dev.json", app_id);
  if (!api->fs->exists(path)) return;
  pcfile_t f = api->fs->open(path, "r");
  if (!f) return;
  const int n = api->fs->read(f, json, (int)sizeof json - 1);  // past 1 KB is ignored
  api->fs->close(f);
  json[n > 0 ? n : 0] = '\0';
  dev->present = true;
  int v;
  if (json_int(json, "first_frame", &v) && v >= 0) dev->first_frame = v;
  if (json_int(json, "frames_limit", &v) && v > 0) dev->frames_limit = v;
  json_bool(json, "fail_write", &dev->fail_write);
  json_string(json, "music", dev->music, sizeof dev->music);
  api->sys->log("MEANDER dev.json: first_frame=%d frames_limit=%d fail_write=%d music=%s", dev->first_frame,
                dev->frames_limit, (int)dev->fail_write, dev->music);
}

// --- Loading ------------------------------------------------------------------------

static void on_progress(int pct) {
  const uint32_t now = s_api->sys->getTimeMs();
  if (now - s_drawn_ms >= 100u) {  // a draw and flush cost: a few a second is plenty
    screen_loading(s_api, pct);
    s_drawn_ms = now;
  }
  s_api->sys->poll();  // the watchdog, the system menu and dev commands, while loading
  if (s_api->sys->shouldExit()) s_quit = true;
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

// --- The run ------------------------------------------------------------------------

static void play(const PicoCalcAPI *api, pc3d_t g, const world_t *w, const dev_opts_t *dev, uint32_t launch_ms) {
  const int first = dev->first_frame < (int)w->nframes ? dev->first_frame : 0;
  int count = (int)w->nframes - first;
  if (dev->frames_limit > 0 && dev->frames_limit < count) count = dev->frames_limit;

  const uint32_t free_kb = largest_free_kb(api->psram);
  const uint32_t load_ms = api->sys->getTimeMs() - launch_ms;
  api->sys->log("MEANDER loaded in %u ms on %s at %u kHz: largest free PSRAM block %u KB, world %u KB, meshes %u KB",
                (unsigned)load_ms, api->sys->getFirmwareId(), (unsigned)api->sys->getClockKhz(), (unsigned)free_kb,
                (unsigned)(w->kept_bytes / 1024u), (unsigned)(w->mesh_bytes / 1024u));

  run_t r = {.api = api, .g = g, .world = w};
  const uint32_t start_ms = api->sys->getTimeMs();
  if (!run_play(&r, first, count)) return;  // Exit from the system menu: straight out
  api->sys->log("MEANDER end: %d frames from %d in %u ms", count, first,
                (unsigned)(api->sys->getTimeMs() - start_ms));
  screen_wait_key(api);  // the last frame stays up
}

void picodeck_main(const PicoCalcAPI *api, const char *app_dir, const char *app_id, const char *app_name) {
  (void)app_name;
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
  s_quit = false;

  dev_opts_t dev;
  dev_load(api, app_id, &dev);
  char path[160];
  snprintf(path, sizeof path, "%s/world.bin", app_dir);
  world_t w;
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
    screen_message(api, world_err_title(w.err), w.why);
    return;
  }
  if (!s_quit) play(api, g, &w, &dev, launch_ms);
  world_free(api, &w);
  api->gfx3d->destroy(g);
}
