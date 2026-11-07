#include "screen.h"

#include <stdio.h>
#include <string.h>

#define BG PC_RGB565(20, 28, 40)
#define TEXT PC_COLOR_WHITE
#define TEXT_DIM PC_RGB565(200, 208, 216)
#define TEXT_FAINT PC_RGB565(120, 130, 140)
#define BAR PC_RGB565(120, 176, 120)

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

void screen_wait_key(const PicoCalcAPI *api) {
  for (;;) {
    api->sys->poll();
    if (api->sys->shouldExit()) return;
    // A key pressed now, or a char typed: the dev keypress gives some keys only as chars.
    if (api->input->getButtonsPressed() || api->input->getChar()) return;
  }
}
