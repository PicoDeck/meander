// dev.json, in the app's data folder, for tests and reviews. Without it the run is the full,
// normal one. Only these fields are read, each ignored unless it is there with its type.
#pragma once

#include <stdbool.h>

#include "os.h"

typedef struct {
  bool present;      // there was a dev.json: this is a dev run
  int first_frame;   // where the run starts
  int frames_limit;  // how many frames it plays; 0 for all to the end
  bool fail_write;   // test hook: results_write fails as a full card would
  bool hold;         // the last frame stays on screen until a key, before the results
  char music[128];   // a music file in place of the app's own
} dev_opts_t;

// The fields of json (NUL-terminated) over what dev holds: first_frame a non-negative integer
// of up to 9 digits, frames_limit a positive one, fail_write and hold true or false, music a
// string with no escapes that fits. Anything else leaves its field as it was, and present is
// not touched. Not a JSON parser: enough for one flat object of those.
void dev_parse(const char *json, dev_opts_t *dev);

// The defaults, then /data/<app_id>/dev.json's first 1 KB through dev_parse when the file is
// there, logged as "MEANDER dev.json: ...".
void dev_load(const PicoCalcAPI *api, const char *app_id, dev_opts_t *dev);

// The longest path of the track the run plays, its NUL included.
#define DEV_MUSIC_PATH_MAX 160

// The track the run plays, into out: dev.json's music when it names one, else music.qoa in
// app_dir. False, with out empty, when that path does not fit: cut short, it could name another
// file. (On PicoDeck it always fits: app directories are at most 127 characters, and so is
// dev.json's music.)
bool dev_music_path(const dev_opts_t *dev, const char *app_dir, char out[DEV_MUSIC_PATH_MAX]);
