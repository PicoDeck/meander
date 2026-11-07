#include "screen.h"

#include <stdio.h>
#include <string.h>

#define BG PC_RGB565(20, 28, 40)
#define TEXT PC_COLOR_WHITE
#define TEXT_DIM PC_RGB565(200, 208, 216)
#define TEXT_FAINT PC_RGB565(120, 130, 140)
#define BAR PC_RGB565(120, 176, 120)
#define TRACK PC_RGB565(44, 54, 68)
#define SAVED PC_RGB565(120, 200, 120)
#define WARN PC_RGB565(232, 168, 72)

// The results' section bars: full length at BAR_FULL_FPS, a tick at BAR_GATE_FPS, the frame
// rate each section is meant to average.
#define BAR_FULL_FPS 20u
#define BAR_GATE_FPS 10u
#define BAR_X 92
#define BAR_W 160

static void begin_screen(const PicoCalcAPI *api) {
  api->display->clear(BG);
  if (api->version >= 6) api->display->setFont(PC_FONT_8X12);
}

static void centred(const PicoCalcAPI *api, int y, const char *text, uint16_t colour) {
  const picocalc_display_t *d = api->display;
  const int w = api->version >= 6 ? d->textWidth(text) : 6 * (int)strlen(text);
  d->drawText((d->getWidth() - w) / 2, y, text, colour, BG);
}

void screen_message(const PicoCalcAPI *api, const char *line1, const char *line2) {
  api->sys->log("MEANDER message: %s: %s", line1, line2);
  begin_screen(api);
  centred(api, 132, line1, TEXT);
  centred(api, 152, line2, TEXT_DIM);
  centred(api, 196, "Press any key", TEXT_FAINT);
  api->display->flush();
  screen_wait_key(api);
}

void screen_loading(const PicoCalcAPI *api, int pct) {
  const picocalc_display_t *d = api->display;
  char text[24];
  begin_screen(api);
  centred(api, 124, "Meander", TEXT);
  d->drawRect(60, 150, 200, 10, TEXT_FAINT);
  d->fillRect(62, 152, 196 * pct / 100, 6, BAR);
  snprintf(text, sizeof text, "Loading %d%%", pct);
  centred(api, 172, text, TEXT_DIM);
  d->flush();
}

// The results screen's fade: the music's volume from 100 to 0 in FADE_STEPS even steps over
// FADE_MS, then stopped.
#define FADE_STEPS 10u
#define FADE_MS 3000u

// Polls until a key or Exit; meanwhile steps `music` (when not NULL) down to silence and stops it.
static void wait_key_fading(const PicoCalcAPI *api, pcfileplayer_t music) {
  const uint32_t t0 = api->sys->getTimeMs();
  uint32_t step = 0;  // the next fade step: 0 is full volume, FADE_STEPS silence
  for (;;) {
    if (music && step <= FADE_STEPS && api->sys->getTimeMs() - t0 >= step * FADE_MS / FADE_STEPS) {
      api->soundplayer->filePlayerSetVolume(music, (uint8_t)(100u - 100u * step / FADE_STEPS));
      if (step == FADE_STEPS) {
        api->soundplayer->filePlayerStop(music);
        api->sys->log("MEANDER music: faded out");
      }
      step++;
    }
    api->sys->poll();
    if (api->sys->shouldExit()) return;
    // A key pressed now, or a char typed: the dev keypress gives some keys only as chars.
    if (api->input->getButtonsPressed() || api->input->getChar()) return;
  }
}

void screen_wait_key(const PicoCalcAPI *api) { wait_key_fading(api, NULL); }

void screen_results(const PicoCalcAPI *api, const results_t *r, bool saved, pcfileplayer_t music) {
  const picocalc_display_t *d = api->display;
  char a[STATS_NUM_LEN], b[STATS_NUM_LEN], line[64];
  begin_screen(api);
  centred(api, 12, "Meander", TEXT);
  snprintf(line, sizeof line, "%s fps average", fmt_tenths(a, fps_tenths(r->overall.avg_us)));
  centred(api, 38, line, TEXT);
  snprintf(line, sizeof line, "98%% low %s   high %s", fmt_tenths(a, fps_tenths(r->overall.p98_us)),
           fmt_tenths(b, fps_tenths(r->overall.min_us)));
  centred(api, 56, line, TEXT_DIM);

  const int row = r->nsections > 6 ? 132 / r->nsections : 22;
  for (int i = 0; i < r->nsections; i++) {
    const results_section_t *s = &r->sections[i];
    const int y = 86 + i * row;
    const uint32_t tenths = fps_tenths(s->time.avg_us), full = 10u * BAR_FULL_FPS;
    snprintf(line, sizeof line, "%.9s", s->name);
    d->drawText(16, y, line, TEXT_DIM, BG);
    d->fillRect(BAR_X, y + 2, BAR_W, 8, TRACK);
    d->fillRect(BAR_X, y + 2, (int)((uint32_t)BAR_W * (tenths < full ? tenths : full) / full), 8, BAR);
    d->fillRect(BAR_X + BAR_W * (int)BAR_GATE_FPS / (int)BAR_FULL_FPS, y, 1, 12, TEXT_FAINT);
    d->drawText(262, y, fmt_tenths(a, tenths), TEXT, BG);
  }

  if (r->clock_khz % 1000u == 0)
    snprintf(line, sizeof line, "%s at %u MHz", r->build, (unsigned)(r->clock_khz / 1000u));
  else
    snprintf(line, sizeof line, "%s at %u kHz", r->build, (unsigned)r->clock_khz);
  centred(api, 228, line, TEXT_DIM);
  if (r->dev || r->interrupted) {
    const char *what = r->dev && r->interrupted ? "Dev run, interrupted" : r->dev ? "Dev run" : "Interrupted";
    centred(api, 248, what, r->interrupted ? WARN : TEXT_FAINT);
  }
  centred(api, 270, saved ? "Saved" : "Not saved: writing to the card failed", saved ? SAVED : WARN);
  centred(api, 296, "Press any key", TEXT_FAINT);
  d->flush();
  wait_key_fading(api, music);
}
