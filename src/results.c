#include "results.h"

#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

// --- The figures --------------------------------------------------------------------------

static uint32_t avg_of(uint64_t sum, uint32_t n) { return n ? (uint32_t)((sum + n / 2u) / n) : 0u; }

void results_from_run(results_t *r, const run_t *run, int first, int count, uint32_t *scratch) {
  const world_t *w = run->world;
  const uint32_t n = (uint32_t)count;
  uint64_t total = 0;
  for (uint32_t i = 0; i < n; i++) total += run->times_us[i];
  r->frames = n;
  r->first_frame = (uint32_t)first;
  r->times_us = run->times_us;
  r->run_ms = (uint32_t)((total + 500u) / 1000u);
  memcpy(scratch, run->times_us, n * sizeof *scratch);
  stats_compute(scratch, count, &r->overall);
  r->geometry_us = avg_of(run->geometry_sum, n);
  r->raster_us = avg_of(run->raster_sum, n);
  r->present_us = avg_of(run->present_sum, n);
  r->poll_us = avg_of(run->poll_sum, n);
  r->overflow = run->overflow;
  r->interrupted = run->interrupted;

  r->nsections = 0;
  for (uint32_t i = 0; i < w->nsections; i++) {
    const run_section_t *s = &run->sections[i];
    if (s->first > s->last) continue;  // no frame of it was run
    results_section_t *o = &r->sections[r->nsections++];
    memcpy(o->name, w->sections[i].name, sizeof w->sections[i].name);
    o->name[sizeof o->name - 1] = '\0';
    o->first_frame = s->first;
    o->last_frame = s->last;
    const uint32_t k = s->last - s->first + 1u;
    memcpy(scratch, run->times_us + (s->first - (uint32_t)first), k * sizeof *scratch);
    stats_compute(scratch, (int)k, &o->time);
    o->tris_avg = avg_of(s->tris, k);
    o->sprites_avg = avg_of(s->sprites, k);
    o->pixels_avg = avg_of(s->pixels, k);
    o->fingerprint = crc32_pair(s->crc_first, s->crc_last);
  }
}

// --- Writing ------------------------------------------------------------------------------

// A file written through a buffer; ok turns false at the first failed write and stays so.
typedef struct {
  const PicoCalcAPI *api;
  pcfile_t f;
  bool ok;
  int n;
  char buf[1024];
} out_t;

static void out_flush(out_t *o) {
  if (o->ok && o->n > 0 && o->api->fs->write(o->f, o->buf, o->n) != o->n) o->ok = false;
  o->n = 0;
}

static void out_put(out_t *o, const char *fmt, ...) {
  char line[256];
  va_list ap;
  va_start(ap, fmt);
  const int k = vsnprintf(line, sizeof line, fmt, ap);
  va_end(ap);
  if (k < 0 || k >= (int)sizeof line) {
    o->ok = false;
    return;
  }
  if (o->n + k > (int)sizeof o->buf) out_flush(o);
  memcpy(o->buf + o->n, line, (size_t)k);
  o->n += k;
}

static bool out_open(out_t *o, const PicoCalcAPI *api, const char *path) {
  o->api = api;
  o->n = 0;
  o->f = api->fs->open(path, "w");
  o->ok = o->f != NULL;
  return o->ok;
}

static bool out_close(out_t *o) {
  out_flush(o);
  o->api->fs->close(o->f);
  return o->ok;
}

// s as a JSON string with its quotes, cut short rather than overrun out.
static const char *json_str(char *out, size_t size, const char *s) {
  size_t n = 0;
  out[n++] = '"';
  for (; *s && n + 8 < size; s++) {
    const unsigned char c = (unsigned char)*s;
    if (c == '"' || c == '\\') {
      out[n++] = '\\';
      out[n++] = (char)c;
    } else if (c < 0x20) {
      n += (size_t)snprintf(out + n, size - n, "\\u%04x", c);
    } else {
      out[n++] = (char)c;
    }
  }
  out[n++] = '"';
  out[n] = '\0';
  return out;
}

static const char *tf(bool b) { return b ? "true" : "false"; }

static void path_of(char *out, size_t size, const char *app_id, const char *name) {
  snprintf(out, size, "/data/%s/%s", app_id, name);
}

static bool write_csv(const PicoCalcAPI *api, const char *path, const results_t *r) {
  out_t o;
  if (!out_open(&o, api, path)) return false;
  out_put(&o, "frame,us\n");
  for (uint32_t i = 0; i < r->frames && o.ok; i++)
    out_put(&o, "%u,%u\n", (unsigned)(r->first_frame + i), (unsigned)r->times_us[i]);
  return out_close(&o);
}

static bool write_json(const PicoCalcAPI *api, const char *path, const results_t *r) {
  if (r->fail_write) return false;  // dev.json's test hook: as if the card were full
  out_t o;
  if (!out_open(&o, api, path)) return false;
  char a[STATS_NUM_LEN], b[STATS_NUM_LEN], c[STATS_NUM_LEN], d[STATS_NUM_LEN], s[112];
  const stats_t *t = &r->overall;

  out_put(&o, "{\n  \"format\": %d,\n", RESULTS_FORMAT);
  out_put(&o, "  \"app_version\": %s,\n", json_str(s, sizeof s, MEANDER_APP_VERSION));
  out_put(&o, "  \"firmware\": {\"api_version\": %u, \"build\": %s, \"clock_khz\": %u},\n",
          (unsigned)r->api_version, json_str(s, sizeof s, r->build), (unsigned)r->clock_khz);
  out_put(&o, "  \"frames\": %u,\n  \"load_ms\": %u,\n  \"run_ms\": %u,\n", (unsigned)r->frames,
          (unsigned)r->load_ms, (unsigned)r->run_ms);
  if (r->battery_pct < 0)
    out_put(&o, "  \"battery_pct\": null,\n");
  else
    out_put(&o, "  \"battery_pct\": %d,\n", r->battery_pct);
  out_put(&o, "  \"low_power\": %s,\n  \"music\": %s,\n  \"dev\": %s,\n  \"interrupted\": %s,\n", tf(r->low_power),
          tf(r->music), tf(r->dev), tf(r->interrupted));
  out_put(&o, "  \"overflow\": %u,\n", (unsigned)r->overflow);
  out_put(&o, "  \"overall\": {\"avg_fps\": %s, \"low98_fps\": %s, \"high_fps\": %s,\n",
          fmt_tenths(a, fps_tenths(t->avg_us)), fmt_tenths(b, fps_tenths(t->p98_us)),
          fmt_tenths(c, fps_tenths(t->min_us)));
  out_put(&o, "              \"avg_ms\": %s, \"p98_ms\": %s, \"min_ms\": %s, \"max_ms\": %s},\n",
          fmt_tenths(a, ms_tenths(t->avg_us)), fmt_tenths(b, ms_tenths(t->p98_us)),
          fmt_tenths(c, ms_tenths(t->min_us)), fmt_tenths(d, ms_tenths(t->max_us)));
  out_put(&o, "  \"stages_avg_ms\": {\"geometry\": %s, \"raster\": %s, \"present\": %s, \"poll\": %s},\n",
          fmt_tenths(a, ms_tenths(r->geometry_us)), fmt_tenths(b, ms_tenths(r->raster_us)),
          fmt_tenths(c, ms_tenths(r->present_us)), fmt_tenths(d, ms_tenths(r->poll_us)));
  out_put(&o, "  \"sections\": [\n");
  for (int i = 0; i < r->nsections; i++) {
    const results_section_t *e = &r->sections[i];
    out_put(&o, "    {\"name\": %s, \"first_frame\": %u, \"last_frame\": %u,\n", json_str(s, sizeof s, e->name),
            (unsigned)e->first_frame, (unsigned)e->last_frame);
    out_put(&o, "     \"avg_fps\": %s, \"low98_fps\": %s, \"high_fps\": %s,\n",
            fmt_tenths(a, fps_tenths(e->time.avg_us)), fmt_tenths(b, fps_tenths(e->time.p98_us)),
            fmt_tenths(c, fps_tenths(e->time.min_us)));
    out_put(&o, "     \"tris_avg\": %u, \"sprites_avg\": %u, \"pixels_avg\": %u,\n", (unsigned)e->tris_avg,
            (unsigned)e->sprites_avg, (unsigned)e->pixels_avg);
    out_put(&o, "     \"fingerprint\": \"%08x\"}%s\n", (unsigned)e->fingerprint, i + 1 < r->nsections ? "," : "");
  }
  out_put(&o, "  ]\n}\n");
  return out_close(&o);
}

void results_delete(const PicoCalcAPI *api, const char *app_id) {
  char path[128];
  path_of(path, sizeof path, app_id, "results.json");
  api->fs->deleteFile(path);
  path_of(path, sizeof path, app_id, "frames.csv");
  api->fs->deleteFile(path);
}

bool results_write(const PicoCalcAPI *api, const results_t *r) {
  char dir[96], csv[128], json[128];
  snprintf(dir, sizeof dir, "/data/%s", r->app_id);
  path_of(csv, sizeof csv, r->app_id, "frames.csv");
  path_of(json, sizeof json, r->app_id, "results.json");
  // A native app's data folder is not made for it.
  if (api->fs->mkdir(dir) && write_csv(api, csv, r) && write_json(api, json, r)) return true;
  results_delete(api, r->app_id);
  return false;
}
