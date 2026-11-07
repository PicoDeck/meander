// The app's own screens: messages, the loading bar and the results. The first two use only
// what API version 1 has (fonts from version 6 when there), since a message may say the
// firmware is too old.
#pragma once

#include <stdbool.h>

#include "os.h"
#include "results.h"

// Two centred lines and "Press any key", logged as "MEANDER message: line1: line2"; returns
// on a key or the system menu's Exit.
void screen_message(const PicoCalcAPI *api, const char *line1, const char *line2);

// The loading screen at pct (0..100), presented.
void screen_loading(const PicoCalcAPI *api, int pct);

// Polls until a key is pressed or the system menu's Exit is chosen.
void screen_wait_key(const PicoCalcAPI *api);

// The results: overall average, 98% low and high; a bar and figure for each section's average;
// the firmware and clock; whether the run was a dev run or interrupted; then "Saved", or that
// it was not. Waits as screen_wait_key does, without keeping the screen lit, so the OS dims it.
// Meanwhile `music`, when not NULL, fades from full volume to silence over 3 s and is stopped
// (logged as "MEANDER music: faded out"); a key or Exit before then leaves it to the caller,
// still playing, to stop and free.
void screen_results(const PicoCalcAPI *api, const results_t *r, bool saved, pcfileplayer_t music);
