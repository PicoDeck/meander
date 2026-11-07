// Frame-time figures, the frame fingerprint, and the one number format the results use, so
// the screen and the files never disagree. Pure C with no API calls: the host tests build it.
#pragma once

#include <stddef.h>
#include <stdint.h>

#define FB_W 320
#define FB_H 320

typedef struct {
  uint32_t avg_us;  // rounded half up
  uint32_t p98_us;  // the 98th-percentile frame: the sorted element at floor(n * 0.98)
  uint32_t min_us, max_us;
} stats_t;

// The figures of n >= 1 frame times. Sorts times_us in place. n < 1 gives zeros.
void stats_compute(uint32_t *times_us, int n, stats_t *out);

// CRC-32 as zlib computes it, carried on from crc: start from 0.
uint32_t crc32_update(uint32_t crc, const void *data, size_t len);
// The CRC-32 of a 320 x 320 back buffer's bytes as stored (byte-swapped RGB565).
uint32_t crc32_fb(const uint16_t *fb);
// A section's fingerprint: the CRC-32 of its first frame's CRC followed by its last frame's,
// each as 4 little-endian bytes.
uint32_t crc32_pair(uint32_t first, uint32_t last);

// Tenths of a frame rate, (10000000 + us / 2) / us, and of a millisecond, (us + 50) / 100,
// in integers. A frame rate of 0 us is 0.
uint32_t fps_tenths(uint32_t us);
uint32_t ms_tenths(uint32_t us);

// Tenths as a decimal with one place, "12.3", into buf (STATS_NUM_LEN bytes). Returns buf.
// newlib-nano has no %f: every fps and ms the app shows or writes goes through here.
#define STATS_NUM_LEN 12
const char *fmt_tenths(char *buf, uint32_t tenths);
