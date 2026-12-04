// C entry points the Python package calls through ctypes.

#include <cstdint>

#include "CpuFallback.h"
#include "MusaAllocator.h"
#include "MusaRuntime.h"

using namespace tensorplay;

extern "C" {

// Called once after the library is loaded: every operator that still has no
// kernel for the device runs through the host.
int tp_musa_init() {
    try {
        cpu_fallback::register_host_fallbacks(DispatchKey::PrivateUse1);
        return 0;
    } catch (...) {
        return 1;
    }
}

int tp_musa_device_count() { return musa::device_count(); }

const char* tp_musa_last_error() { return musaGetErrorName(musaGetLastError()); }

// allocated, reserved, peak allocated, peak reserved (bytes).
void tp_musa_memory_stats(int index, int64_t* out) {
    const musa::MemoryStats stats = musa::memory_stats(index);
    out[0] = stats.allocated;
    out[1] = stats.reserved;
    out[2] = stats.peak_allocated;
    out[3] = stats.peak_reserved;
}

void tp_musa_reset_peak_memory_stats(int index) { musa::reset_peak_memory_stats(index); }

void tp_musa_empty_cache() { musa::empty_cache(); }

} // extern "C"