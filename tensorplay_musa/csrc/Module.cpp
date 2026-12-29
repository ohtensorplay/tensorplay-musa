// Clean StableABI v1.0 C entry points exported by _C_musa.so.

#include <cstdint>
#include <cstring>
#include <exception>
#include <string>

#include "MusaAllocator.h"
#include "MusaFallbackAudit.h"
#include "MusaRuntime.h"
#include "tensorplay/stable/c_api.h"

using namespace tensorplay;

namespace {
thread_local std::string g_snapshot_buf;
thread_local std::string g_fallback_report_buf;
thread_local std::string g_runtime_error;
} // namespace

extern "C" {

// Called once after the library is loaded: validates StableABI v1.0 and
// registers fallback routing for any operator without a native MUSA kernel.
int tp_musa_init() {
    uint32_t major = 0, minor = 0;
    if (tp_stable_abi_version(&major, &minor) != TP_OK ||
        major != TP_STABLE_ABI_VERSION_MAJOR) {
        g_runtime_error = "TensorPlay StableABI major version mismatch";
        return 1;
    }
    int32_t count = 0;
    if (tp_stable_register_host_fallbacks(TP_DISPATCH_PRIVATEUSE1, &count) != TP_OK) {
        g_runtime_error = tp_stable_last_error();
        return 1;
    }
    return 0;
}

int tp_musa_device_count() { return musa::device_count(); }

const char* tp_musa_last_error() {
    if (!g_runtime_error.empty()) return g_runtime_error.c_str();
    return musaGetErrorName(musaGetLastError());
}

// Device properties: name into caller buffer, numeric fields into int64_t[12].
int tp_musa_device_properties(int index, char* name_buf, int name_len, int64_t* out) {
    try {
        const auto& p = musa::device_properties(index);
        if (name_buf != nullptr && name_len > 0) {
            std::strncpy(name_buf, p.name.c_str(), static_cast<size_t>(name_len - 1));
            name_buf[name_len - 1] = '\0';
        }
        if (out != nullptr) {
            out[0] = p.major;
            out[1] = p.minor;
            out[2] = p.total_memory;
            out[3] = p.multi_processor_count;
            out[4] = p.warp_size;
            out[5] = p.max_threads_per_multi_processor;
            out[6] = p.max_threads_per_block;
            out[7] = p.shared_mem_per_block;
            out[8] = p.l2_cache_size;
            out[9] = p.clock_rate;
            out[10] = p.memory_clock_rate;
            out[11] = p.memory_bus_width;
        }
        return 0;
    } catch (const std::exception& e) {
        g_runtime_error = e.what();
        return -1;
    }
}

// Arch capability traits into int64_t[8]:
// [arch_code, warp_size, has_bf16, has_tf32, has_fp8, has_tme, has_sqmma, has_vmm]
int tp_musa_arch_caps(int index, int64_t* out) {
    try {
        const auto& c = musa::arch_caps(index);
        if (out != nullptr) {
            out[0] = c.arch_code;
            out[1] = c.warp_size;
            out[2] = c.has_bf16 ? 1 : 0;
            out[3] = c.has_tf32 ? 1 : 0;
            out[4] = c.has_fp8 ? 1 : 0;
            out[5] = c.has_tme ? 1 : 0;
            out[6] = c.has_sqmma ? 1 : 0;
            out[7] = c.has_vmm ? 1 : 0;
        }
        return 0;
    } catch (const std::exception& e) {
        g_runtime_error = e.what();
        return -1;
    }
}

int tp_musa_can_device_access_peer(int device, int peer) {
    try {
        return musa::can_device_access_peer(device, peer) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

int tp_musa_enable_peer_access(int device, int peer) {
    try {
        musa::enable_peer_access(device, peer);
        return 0;
    } catch (const std::exception& e) {
        g_runtime_error = e.what();
        return -1;
    }
}

// TF32 & SDPA backend toggles.
int tp_musa_allow_tf32_blas() { return musa::allow_tf32_blas() ? 1 : 0; }
void tp_musa_set_allow_tf32_blas(int on) { musa::set_allow_tf32_blas(on != 0); }
int tp_musa_allow_tf32_dnn() { return musa::allow_tf32_dnn() ? 1 : 0; }
void tp_musa_set_allow_tf32_dnn(int on) { musa::set_allow_tf32_dnn(on != 0); }

int tp_musa_flash_sdp_enabled() { return musa::flash_sdp_enabled() ? 1 : 0; }
void tp_musa_set_flash_sdp_enabled(int on) { musa::set_flash_sdp_enabled(on != 0); }
int tp_musa_mem_efficient_sdp_enabled() { return musa::mem_efficient_sdp_enabled() ? 1 : 0; }
void tp_musa_set_mem_efficient_sdp_enabled(int on) { musa::set_mem_efficient_sdp_enabled(on != 0); }
int tp_musa_math_sdp_enabled() { return musa::math_sdp_enabled() ? 1 : 0; }
void tp_musa_set_math_sdp_enabled(int on) { musa::set_math_sdp_enabled(on != 0); }

// Host-fallback auditor.
void tp_musa_set_host_fallback_counting(int enabled) {
    musa::set_host_fallback_counting(enabled != 0);
}
int64_t tp_musa_get_host_fallback_count() { return musa::host_fallback_count(); }
void tp_musa_reset_host_fallback_count() { musa::reset_host_fallback_count(); }
const char* tp_musa_get_host_fallback_report_json() {
    try {
        g_fallback_report_buf = musa::host_fallback_report_json();
        return g_fallback_report_buf.c_str();
    } catch (...) {
        return "{\"total\":0,\"ops\":{}}";
    }
}
void tp_musa_set_forbid_host_fallback(int forbid) {
    musa::set_forbid_host_fallback(forbid != 0);
}
int tp_musa_get_forbid_host_fallback() { return musa::forbid_host_fallback() ? 1 : 0; }

// Streams & Events.
void* tp_musa_default_stream(int index) {
    return static_cast<void*>(musa::default_stream(index));
}
void* tp_musa_current_stream(int index) {
    return static_cast<void*>(musa::current_stream(index));
}
void* tp_musa_set_current_stream(int index, void* s) {
    return static_cast<void*>(
        musa::set_current_stream(index, static_cast<musaStream_t>(s)));
}
void* tp_musa_stream_create(int index, int priority) {
    try {
        return static_cast<void*>(musa::create_stream(index, priority));
    } catch (const std::exception& e) {
        g_runtime_error = e.what();
        return nullptr;
    }
}
void tp_musa_stream_destroy(void* s, int index) {
    musa::destroy_stream(static_cast<musaStream_t>(s), index);
}
int tp_musa_stream_query(void* s) {
    try {
        return musa::stream_query(static_cast<musaStream_t>(s)) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}
int tp_musa_stream_synchronize(void* s, int index) {
    try {
        musa::stream_synchronize(static_cast<musaStream_t>(s), index);
        return 0;
    } catch (const std::exception& e) {
        g_runtime_error = e.what();
        return -1;
    }
}
int tp_musa_stream_wait_event(void* s, void* e, int index) {
    try {
        musa::stream_wait_event(static_cast<musaStream_t>(s),
                                static_cast<musaEvent_t>(e), index);
        return 0;
    } catch (const std::exception& e) {
        g_runtime_error = e.what();
        return -1;
    }
}

void* tp_musa_event_create(int index, int enable_timing, int blocking, int interprocess) {
    try {
        return static_cast<void*>(musa::create_event(
            index, enable_timing != 0, blocking != 0, interprocess != 0));
    } catch (const std::exception& e) {
        g_runtime_error = e.what();
        return nullptr;
    }
}
void tp_musa_event_destroy(void* e) { musa::destroy_event(static_cast<musaEvent_t>(e)); }
int tp_musa_event_record(void* e, void* s, int index) {
    try {
        musa::event_record(static_cast<musaEvent_t>(e), static_cast<musaStream_t>(s),
                           index);
        return 0;
    } catch (const std::exception& e) {
        g_runtime_error = e.what();
        return -1;
    }
}
int tp_musa_event_synchronize(void* e) {
    try {
        musa::event_synchronize(static_cast<musaEvent_t>(e));
        return 0;
    } catch (const std::exception& e) {
        g_runtime_error = e.what();
        return -1;
    }
}
int tp_musa_event_query(void* e) {
    try {
        return musa::event_query(static_cast<musaEvent_t>(e)) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}
float tp_musa_event_elapsed(void* start, void* end) {
    try {
        return musa::event_elapsed_time(static_cast<musaEvent_t>(start),
                                        static_cast<musaEvent_t>(end));
    } catch (const std::exception& e) {
        g_runtime_error = e.what();
        return -1.0f;
    }
}

// Memory stats (10 slots).
void tp_musa_memory_stats_ext(int index, int64_t* out) {
    const musa::MemoryStats stats = musa::memory_stats(index);
    out[0] = stats.allocated;
    out[1] = stats.reserved;
    out[2] = stats.peak_allocated;
    out[3] = stats.peak_reserved;
    out[4] = stats.active_bytes;
    out[5] = stats.inactive_split_bytes;
    out[6] = stats.num_alloc_retries;
    out[7] = stats.num_ooms;
    out[8] = stats.segment_count;
    out[9] = stats.block_count;
}

void tp_musa_reset_peak_memory_stats(int index) { musa::reset_peak_memory_stats(index); }

void tp_musa_empty_cache() {
    try {
        musa::empty_cache();
    } catch (const std::exception& e) {
        g_runtime_error = e.what();
    }
}

void tp_musa_empty_host_cache() { musa::empty_host_cache(); }

int tp_musa_set_memory_fraction(int index, double fraction) {
    try {
        musa::set_memory_fraction(index, fraction);
        return 0;
    } catch (const std::exception& e) {
        g_runtime_error = e.what();
        return -1;
    }
}

double tp_musa_get_memory_fraction(int index) { return musa::get_memory_fraction(index); }

const char* tp_musa_memory_snapshot(int index) {
    try {
        g_snapshot_buf = musa::memory_snapshot_json(index);
        return g_snapshot_buf.c_str();
    } catch (const std::exception& e) {
        g_runtime_error = e.what();
        return "{}";
    }
}

void tp_musa_record_stream(uintptr_t ptr, void* s) {
    musa::record_stream(reinterpret_cast<const void*>(ptr), static_cast<musaStream_t>(s));
}

int tp_musa_is_pinned_ptr(uintptr_t ptr) {
    return musa::is_pinned_host_ptr(reinterpret_cast<const void*>(ptr)) ? 1 : 0;
}

void tp_musa_set_expandable_segments(int enabled) {
    musa::set_expandable_segments(enabled != 0);
}

int tp_musa_get_expandable_segments() { return musa::get_expandable_segments() ? 1 : 0; }

int tp_musa_is_vmm_supported(int index) { return musa::is_vmm_supported(index) ? 1 : 0; }

// Raw RTLD_GLOBAL allocator & launch flush hooks for Triton / custom kernels.
void* tp_musa_raw_alloc(size_t nbytes, int device) {
    try {
        return musa::raw_alloc(nbytes, device);
    } catch (const std::exception& e) {
        g_runtime_error = e.what();
        return nullptr;
    }
}

void tp_musa_raw_delete(void* ptr) {
    try {
        musa::raw_delete(ptr);
    } catch (...) {
    }
}

void tp_musa_flush_launches(int device) {
    try {
        musa::flush_launches(device);
    } catch (...) {
    }
}

void tp_musa_fft_shutdown();
void tp_musa_activity_shutdown();

void tp_musa_shutdown() {
    try {
        tp_musa_fft_shutdown();
    } catch (...) {
    }
    try {
        tp_musa_activity_shutdown();
    } catch (...) {
    }
}

} // extern "C"
