/* Estimate initial CUDA pool capacity. These limits apply to preallocation
 * only. libavcodec still parses and validates the original encoder options. */
#pragma once

#include <errno.h>
#include <stdlib.h>

static inline int nvenc_pool_option(const char *value, int fallback)
{
    if (!value || !*value) return fallback;
    char *end;
    errno = 0;
    long n = strtol(value, &end, 10);
    if (end == value || *end || n < 0) return fallback;
    return errno == ERANGE || n > 64 ? 64 : (int)n;
}

static inline int nvenc_pool_frames(const char *lookahead, const char *bframes,
                                     const char *surfaces)
{
    /* FFmpeg 8.1 nvenc_recalc_surfaces: four surfaces per P interval,
     * or more for lookahead. The preset's actual interval isn't known until
     * avcodec_open2. Keep our previous 12 + 4 default for 8K jobs without
     * explicit B frames. CUDA's AVBufferPool grows on demand. */
    const int la = nvenc_pool_option(lookahead, 0);
    const int interval = nvenc_pool_option(bframes, 2) + 1;
    const int requested = nvenc_pool_option(surfaces, 0);
    int n = 4 * interval;
    if (la > 0 && la + interval + 5 > n) n = la + interval + 5;
    if (requested > n) n = requested;
    return (n > 64 ? 64 : n) + 4;
}
