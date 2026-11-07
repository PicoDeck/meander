#include "stats.h"

#include <stdio.h>
#include <stdlib.h>

static int cmp_u32(const void *a, const void *b) {
  const uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
  return (x > y) - (x < y);
}

void stats_compute(uint32_t *times_us, int n, stats_t *out) {
  *out = (stats_t){0};
  if (n < 1) return;
  qsort(times_us, (size_t)n, sizeof *times_us, cmp_u32);
  uint64_t sum = 0;
  for (int i = 0; i < n; i++) sum += times_us[i];
  int p98 = (int)((int64_t)n * 98 / 100);
  if (p98 > n - 1) p98 = n - 1;
  out->avg_us = (uint32_t)((sum + (uint64_t)n / 2u) / (uint64_t)n);
  out->p98_us = times_us[p98];
  out->min_us = times_us[0];
  out->max_us = times_us[n - 1];
}

// Four bits at a time: a 64-byte table, and no state to set up.
static const uint32_t k_crc_nibble[16] = {
    0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu, 0x76DC4190u, 0x6B6B51F4u, 0x4DB26158u, 0x5005713Cu,
    0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu, 0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu,
};

uint32_t crc32_update(uint32_t crc, const void *data, size_t len) {
  const uint8_t *p = data;
  crc = ~crc;
  while (len--) {
    crc ^= *p++;
    crc = (crc >> 4) ^ k_crc_nibble[crc & 15u];
    crc = (crc >> 4) ^ k_crc_nibble[crc & 15u];
  }
  return ~crc;
}

uint32_t crc32_fb(const uint16_t *fb) { return crc32_update(0, fb, sizeof(uint16_t) * FB_W * FB_H); }

uint32_t crc32_pair(uint32_t first, uint32_t last) {
  uint8_t b[8];
  for (int i = 0; i < 4; i++) {
    b[i] = (uint8_t)(first >> (8 * i));
    b[4 + i] = (uint8_t)(last >> (8 * i));
  }
  return crc32_update(0, b, sizeof b);
}

uint32_t fps_tenths(uint32_t us) { return us ? (10000000u + us / 2u) / us : 0u; }

uint32_t ms_tenths(uint32_t us) { return (uint32_t)(((uint64_t)us + 50u) / 100u); }

const char *fmt_tenths(char *buf, uint32_t tenths) {
  snprintf(buf, STATS_NUM_LEN, "%u.%u", (unsigned)(tenths / 10u), (unsigned)(tenths % 10u));
  return buf;
}
