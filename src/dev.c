#include "dev.h"

#include <stddef.h>
#include <stdio.h>
#include <string.h>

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

void dev_parse(const char *json, dev_opts_t *dev) {
  int v;
  if (json_int(json, "first_frame", &v) && v >= 0) dev->first_frame = v;
  if (json_int(json, "frames_limit", &v) && v > 0) dev->frames_limit = v;
  json_bool(json, "fail_write", &dev->fail_write);
  json_bool(json, "hold", &dev->hold);
  json_string(json, "music", dev->music, sizeof dev->music);
}

bool dev_music_path(const dev_opts_t *dev, const char *app_dir, char out[DEV_MUSIC_PATH_MAX]) {
  const int n = dev->music[0] ? snprintf(out, DEV_MUSIC_PATH_MAX, "%s", dev->music)
                              : snprintf(out, DEV_MUSIC_PATH_MAX, "%s/music.qoa", app_dir);
  if (n >= 0 && n < DEV_MUSIC_PATH_MAX) return true;
  out[0] = '\0';
  return false;
}

void dev_load(const PicoCalcAPI *api, const char *app_id, dev_opts_t *dev) {
  char path[128], json[1024];
  memset(dev, 0, sizeof *dev);
  snprintf(path, sizeof path, "/data/%s/dev.json", app_id);
  if (!api->fs->exists(path)) return;
  pcfile_t f = api->fs->open(path, "r");
  if (!f) return;
  const int n = api->fs->read(f, json, (int)sizeof json - 1);  // past 1 KB is ignored
  api->fs->close(f);
  json[n > 0 ? n : 0] = '\0';
  // Any dev.json at all makes this a dev run (results.json's "dev": true), even one with no
  // field the parser takes: a run with a file there is not a clean run to compare.
  dev->present = true;
  dev_parse(json, dev);
  api->sys->log("MEANDER dev.json: first_frame=%d frames_limit=%d fail_write=%d hold=%d music=%s", dev->first_frame,
                dev->frames_limit, (int)dev->fail_write, (int)dev->hold, dev->music);
}
