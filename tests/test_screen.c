// Host tests for the results screen's music fade (src/screen.c), run by `make test-host`: what it
// does to the player, step by step, over a fake API whose clock moves only when the screen polls.
// The simulator can say only that the music stopped (tests/test_results.py); the volume's steps
// are checked here.
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "screen.h"

static int s_checks, s_failed;

#define CHECK(cond)                                                    \
  do {                                                                 \
    s_checks++;                                                        \
    if (!(cond)) {                                                     \
      s_failed++;                                                      \
      printf("%s:%d: failed: %s\n", __FILE__, __LINE__, #cond);        \
    }                                                                  \
  } while (0)

#define CHECK_U(got, want)                                                                     \
  do {                                                                                         \
    const long long g_ = (long long)(got), w_ = (long long)(want);                             \
    s_checks++;                                                                                \
    if (g_ != w_) {                                                                            \
      s_failed++;                                                                              \
      printf("%s:%d: %s is %lld, want %lld\n", __FILE__, __LINE__, #got, g_, w_);              \
    }                                                                                          \
  } while (0)

// --- The fake API ---------------------------------------------------------------------------

#define MAX_CALLS 64
#define T0 5000u  // the clock when the screen starts: any time will do

// What the player was told, in order: a volume (0..100) or STOP, and the clock then.
#define STOP (-1)

static struct {
  uint32_t now_ms;
  uint32_t poll_ms;  // each poll moves the clock this far
  uint32_t key_at;   // a key is pressed at the first poll at or after this (0: never)
  uint32_t exit_at;  // the system menu's Exit, likewise (0: never)
  int polls_left;    // a guard: the screen gives up waiting after this many polls
  int ncalls;
  int what[MAX_CALLS];
  uint32_t when[MAX_CALLS];
  int other_player_calls;  // calls naming another player than the one handed to the screen
  int faded_logs;
} F;

static int s_player;  // the music handed to the screen: its address is its handle

static void fake_reset(uint32_t poll_ms, uint32_t key_after, uint32_t exit_after) {
  memset(&F, 0, sizeof F);
  F.now_ms = T0;
  F.poll_ms = poll_ms;
  F.key_at = key_after ? T0 + key_after : 0;
  F.exit_at = exit_after ? T0 + exit_after : 0;
  F.polls_left = 100000;
}

static void record(pcfileplayer_t fp, int what) {
  if (fp != (pcfileplayer_t)&s_player) {
    F.other_player_calls++;
    return;
  }
  if (F.ncalls < MAX_CALLS) {
    F.what[F.ncalls] = what;
    F.when[F.ncalls] = F.now_ms;
  }
  F.ncalls++;
}

static void fp_set_volume(pcfileplayer_t fp, uint8_t vol) { record(fp, vol); }
static void fp_stop(pcfileplayer_t fp) { record(fp, STOP); }

static uint32_t sys_time_ms(void) { return F.now_ms; }
static void sys_poll(void) {
  F.now_ms += F.poll_ms;
  if (--F.polls_left == 0) F.key_at = F.now_ms;  // never hang the test
}
static bool sys_should_exit(void) { return F.exit_at && F.now_ms >= F.exit_at; }
static void sys_log(const char *fmt, ...) {
  char line[160];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(line, sizeof line, fmt, ap);
  va_end(ap);
  if (strcmp(line, "MEANDER music: faded out") == 0) F.faded_logs++;
}

static uint32_t in_pressed(void) { return F.key_at && F.now_ms >= F.key_at ? BTN_ENTER : 0u; }
static char in_char(void) { return 0; }

static void d_clear(uint16_t c) { (void)c; }
static void d_rect(int x, int y, int w, int h, uint16_t c) { (void)x, (void)y, (void)w, (void)h, (void)c; }
static int d_text(int x, int y, const char *t, uint16_t fg, uint16_t bg) {
  (void)x, (void)y, (void)fg, (void)bg;
  return 8 * (int)strlen(t);
}
static void d_flush(void) {}
static int d_width(void) { return 320; }
static void d_set_font(int id) { (void)id; }
static int d_text_width(const char *t) { return 8 * (int)strlen(t); }

static const picocalc_display_t k_display = {.clear = d_clear, .fillRect = d_rect, .drawRect = d_rect,
                                             .drawText = d_text, .flush = d_flush, .getWidth = d_width,
                                             .setFont = d_set_font, .textWidth = d_text_width};
static const picocalc_sys_t k_sys = {.getTimeMs = sys_time_ms, .poll = sys_poll, .shouldExit = sys_should_exit,
                                     .log = sys_log};
static const picocalc_input_t k_input = {.getButtonsPressed = in_pressed, .getChar = in_char};
static const picocalc_soundplayer_t k_sound = {.filePlayerSetVolume = fp_set_volume, .filePlayerStop = fp_stop};
static const PicoCalcAPI k_api = {.version = 11, .display = &k_display, .sys = &k_sys, .input = &k_input,
                                  .soundplayer = &k_sound};

// A results screen to show: one section, figures that format.
static void show(pcfileplayer_t music) {
  static results_t r;
  memset(&r, 0, sizeof r);
  r.overall = (stats_t){.avg_us = 100000, .p98_us = 120000, .min_us = 80000, .max_us = 130000};
  r.nsections = 1;
  snprintf(r.sections[0].name, sizeof r.sections[0].name, "overlook");
  r.sections[0].time = r.overall;
  snprintf(r.build, sizeof r.build, "8136a98");
  r.clock_khz = 300000;
  screen_results(&k_api, &r, true, music);
}

// --- The tests ------------------------------------------------------------------------------

// Left alone, the volume goes from 100 to 0 in ten even steps, one every 300 ms, and the player
// is stopped at the last, once: after its volume reached 0, and then left alone.
static void test_fade_reaches_silence_then_stops(void) {
  fake_reset(50, 6000, 0);
  show((pcfileplayer_t)&s_player);
  CHECK_U(F.other_player_calls, 0);
  CHECK_U(F.ncalls, 12);
  for (int i = 0; i <= 10 && i < F.ncalls; i++) {
    CHECK_U(F.what[i], 100 - 10 * i);
    CHECK_U(F.when[i] - T0, 300u * (uint32_t)i);
  }
  CHECK_U(F.what[11], STOP);
  CHECK_U(F.when[11] - T0, 3000);
  CHECK_U(F.faded_logs, 1);
}

// The steps follow the clock, not the polls: a screen that polls seldom still reaches 0 and
// stops, a step at a time, never skipping one.
static void test_fade_with_slow_polls(void) {
  fake_reset(700, 20000, 0);
  show((pcfileplayer_t)&s_player);
  CHECK_U(F.ncalls, 12);
  for (int i = 0; i <= 10 && i < F.ncalls; i++) CHECK_U(F.what[i], 100 - 10 * i);
  CHECK_U(F.what[11], STOP);
  CHECK_U(F.faded_logs, 1);
}

// A key before the fade ends leaves at once: the music is left playing, at the volume it had
// reached, for the caller to stop and free.
static void test_key_mid_fade(void) {
  fake_reset(50, 1000, 0);
  show((pcfileplayer_t)&s_player);
  CHECK_U(F.ncalls, 4);  // 100 at 0, 90 at 300, 80 at 600, 70 at 900
  for (int i = 0; i < 4 && i < F.ncalls; i++) CHECK_U(F.what[i], 100 - 10 * i);
  for (int i = 0; i < F.ncalls && i < MAX_CALLS; i++) CHECK(F.what[i] != STOP);
  CHECK_U(F.faded_logs, 0);
}

// So does the system menu's Exit.
static void test_exit_mid_fade(void) {
  fake_reset(50, 0, 1500);
  show((pcfileplayer_t)&s_player);
  CHECK_U(F.ncalls, 5);  // 100 down to 60, at 1200 ms: the Exit is seen at 1500, before the next step
  for (int i = 0; i < F.ncalls && i < MAX_CALLS; i++) CHECK(F.what[i] != STOP);
  CHECK_U(F.faded_logs, 0);
}

// Without music the screen touches no player.
static void test_no_music(void) {
  fake_reset(50, 4000, 0);
  show(NULL);
  CHECK_U(F.ncalls, 0);
  CHECK_U(F.other_player_calls, 0);
  CHECK_U(F.faded_logs, 0);
}

int main(void) {
  test_fade_reaches_silence_then_stops();
  test_fade_with_slow_polls();
  test_key_mid_fade();
  test_exit_mid_fade();
  test_no_music();
  printf("test_screen: %d checks, %d failed\n", s_checks, s_failed);
  return s_failed ? 1 : 0;
}
