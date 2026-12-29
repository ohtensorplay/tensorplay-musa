#pragma once

// Arch-safe FP8 & warp-size compatibility shim staged by `tools/musify`.
// Never rewritten by token translation (`tp_musa_compat/` is excluded).

#include <cstdint>

#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ < 310)
#define TP_MUSA_WARP_SIZE 128
#define TP_MUSA_HAS_NATIVE_FP8 0
#else
#define TP_MUSA_WARP_SIZE 32
#define TP_MUSA_HAS_NATIVE_FP8 1
#endif

#if __has_include(<musa_fp8.h>)
#include <musa_fp8.h>
#else
struct __musa_fp8_e4m3 {
    uint8_t __x;
};
struct __musa_fp8_e5m2 {
    uint8_t __x;
};
#endif
