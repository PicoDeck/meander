// Host tests for src/stats.c and the API check in src/world.h, run by `make test-host`.
// The expected CRCs are zlib's (Python's zlib.crc32), so the device's fingerprints can be
// checked off the device.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "stats.h"
#include "world.h"

static int s_checks, s_failed;

#define CHECK(cond)                                                    \
  do {                                                                 \
    s_checks++;                                                        \
    if (!(cond)) {                                                     \
      s_failed++;                                                      \
      printf("%s:%d: failed: %s\n", __FILE__, __LINE__, #cond);        \
    }                                                                  \
  } while (0)

#define CHECK_U(got, want)                                                                      \
  do {                                                                                          \
    const unsigned long long g_ = (got), w_ = (want);                                           \
    s_checks++;                                                                                 \
    if (g_ != w_) {                                                                             \
      s_failed++;                                                                               \
      printf("%s:%d: %s is %llu (0x%llx), want %llu (0x%llx)\n", __FILE__, __LINE__, #got, g_, \
             g_, w_, w_);                                                                       \
    }                                                                                           \
  } while (0)

#define CHECK_STR(got, want)                                                                \
  do {                                                                                      \
    const char *g_ = (got), *w_ = (want);                                                   \
    s_checks++;                                                                             \
    if (strcmp(g_, w_) != 0) {                                                              \
      s_failed++;                                                                           \
      printf("%s:%d: %s is \"%s\", want \"%s\"\n", __FILE__, __LINE__, #got, g_, w_);       \
    }                                                                                       \
  } while (0)

// p98 is the sorted element at floor(n * 0.98), clamped to the last.
static void test_stats_small_runs(void) {
  stats_t s;

  uint32_t one[] = {5000};
  stats_compute(one, 1, &s);
  CHECK_U(s.avg_us, 5000);
  CHECK_U(s.p98_us, 5000);  // floor(0.98) = 0
  CHECK_U(s.min_us, 5000);
  CHECK_U(s.max_us, 5000);

  uint32_t two[] = {300, 100};
  stats_compute(two, 2, &s);
  CHECK_U(s.avg_us, 200);
  CHECK_U(s.p98_us, 300);  // floor(1.96) = 1: the slower
  CHECK_U(s.min_us, 100);
  CHECK_U(s.max_us, 300);
  CHECK(two[0] == 100 && two[1] == 300);  // sorted in place

  // 50000, 51000, ... 109000, shuffled: 37 and 60 share no factor.
  uint32_t sixty[60];
  for (int i = 0; i < 60; i++) sixty[i] = 50000u + 1000u * (uint32_t)((i * 37) % 60);
  stats_compute(sixty, 60, &s);
  CHECK_U(s.p98_us, 108000);  // floor(58.8) = 58: the second slowest
  CHECK_U(s.min_us, 50000);
  CHECK_U(s.max_us, 109000);
  CHECK_U(s.avg_us, 79500);
  for (int i = 1; i < 60; i++) CHECK(sixty[i - 1] < sixty[i]);

  // The average rounds half up: 1.5 is 2.
  uint32_t half[] = {2, 1};
  stats_compute(half, 2, &s);
  CHECK_U(s.avg_us, 2);

  // 1800 frames, the whole run: floor(1764.0) = 1764.
  static uint32_t run[1800];
  for (int i = 0; i < 1800; i++) run[i] = 1800u - (uint32_t)i;
  stats_compute(run, 1800, &s);
  CHECK_U(s.p98_us, 1765);
  CHECK_U(s.max_us, 1800);
}

// fps tenths are (10000000 + us / 2) / us; ms tenths (us + 50) / 100; one format for both.
static void test_fps_formatting(void) {
  char b[STATS_NUM_LEN];
  CHECK_U(fps_tenths(105849), 94);
  CHECK_STR(fmt_tenths(b, fps_tenths(105849)), "9.4");
  CHECK_STR(fmt_tenths(b, fps_tenths(100000)), "10.0");
  CHECK_STR(fmt_tenths(b, fps_tenths(66667)), "15.0");
  CHECK_U(fps_tenths(0), 0);
  CHECK_STR(fmt_tenths(b, ms_tenths(83333)), "83.3");
  CHECK_STR(fmt_tenths(b, ms_tenths(104249)), "104.2");
  CHECK_STR(fmt_tenths(b, ms_tenths(150)), "0.2");
  CHECK_STR(fmt_tenths(b, ms_tenths(0)), "0.0");
  CHECK_U(ms_tenths(UINT32_MAX), 42949673u);  // no wrap near the top
  CHECK_STR(fmt_tenths(b, UINT32_MAX), "429496729.5");
}

static void test_api_version_check(void) {
  CHECK(!api_supported(10));
  CHECK(api_supported(11));
  CHECK(api_supported(12));
  CHECK(!api_supported(0));
}

static void test_crc_known(void) {
  CHECK_U(crc32_update(0, "123456789", 9), 0xCBF43926u);  // the standard check value
  CHECK_U(crc32_update(crc32_update(0, "1234", 4), "56789", 5), 0xCBF43926u);
  CHECK_U(crc32_update(0, "", 0), 0);

  static uint16_t fb[FB_W * FB_H];
  CHECK_U(crc32_fb(fb), 0xD5374F3Fu);  // all zeros
  for (uint32_t i = 0; i < FB_W * FB_H; i++) fb[i] = (uint16_t)((i * 2654435761u) >> 16);
  CHECK_U(crc32_fb(fb), 0x1E44DFAEu);  // the bytes as stored, little-endian on host and device

  // A section's fingerprint: the CRC of its first frame's CRC, then its last's, each little-endian.
  CHECK_U(crc32_pair(0x12345678u, 0x9ABCDEF0u), 0x86829DEBu);
}

int main(void) {
  test_stats_small_runs();
  test_fps_formatting();
  test_api_version_check();
  test_crc_known();
  printf("test_stats: %d checks, %d failed\n", s_checks, s_failed);
  return s_failed ? 1 : 0;
}
