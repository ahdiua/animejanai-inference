#include "encode_nvenc_pool.h"

#include <stdio.h>

int main(void)
{
    static const struct {
        const char *lookahead, *bframes, *surfaces;
        int expected;
    } cases[] = {
        {NULL, NULL, NULL, 16}, {NULL, "0", NULL, 8},
        {NULL, "4", NULL, 24}, {"1", "4", NULL, 24},
        {"32", "4", NULL, 46}, {"32", "4", "50", 54},
        {"0", "7", "1", 36}, {NULL, NULL, "64", 68},
        {"2147483647", NULL, NULL, 68},
        {"999999999999999999999999999", "4", "0", 68},
        {NULL, "2147483647", NULL, 68},
        {"-1", "-1", "-1000", 16}, {"32x", "auto", "", 16},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        int n = nvenc_pool_frames(cases[i].lookahead, cases[i].bframes, cases[i].surfaces);
        if (n != cases[i].expected) {
            fprintf(stderr, "case %zu: expected %d, got %d\n", i, cases[i].expected, n);
            return 1;
        }
    }
    return 0;
}
