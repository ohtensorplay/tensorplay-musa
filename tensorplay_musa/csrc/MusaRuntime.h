#pragma once

// MUSA runtime glue: error checking, multi-stream & event management, device
// properties, peer access, precision controls, and RAII device/stream guards.

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include <musa_runtime.h>

#include "Device.h"
#include "Exception.h"
#include "MusaFallbackAudit.h"

namespace tensorplay {
namespace musa {

#define TP_MUSA_CHECK(expr)                                                        \
    do {                                                                           \
        const musaError_t tp_musa_status = (expr);                                 \
        TP_CHECK(tp_musa_status == musaSuccess, "MUSA runtime error: ",            \
                 musaGetErrorName(tp_musa_status), " (", #expr, ")");              \
    } while (0)

struct DeviceProperties {
    std::string name;
    int major = 0;
    int minor = 0;
    int64_t total_memory = 0;
    int multi_processor_count = 0;
    int warp_size = 32;
    int max_threads_per_multi_processor = 0;
    int max_threads_per_block = 0;
    int64_t shared_mem_per_block = 0;
    int l2_cache_size = 0;
    int clock_rate = 0;
    int memory_clock_rate = 0;
    int memory_bus_width = 0;
};

// Number of visible MUSA devices (0 when the driver is absent).
int device_count() noexcept;

int current_device();
void set_device(int index);

// Compute capability of a device, as (major, minor).
std::pair<int, int> capability(int index);

// Full cached device properties for ``index``.
const DeviceProperties& device_properties(int index);

// Runtime architecture capability traits for ``index`` (mp_22 vs mp_31/mp_32).
const ArchCaps& arch_caps(int index);

// Device index a tensor on this backend lives on (a negative index means the
// current device).
int index_of(const Device& device);

// Peer-to-peer access queries and enablement.
bool can_device_access_peer(int device, int peer);
void enable_peer_access(int device, int peer);

// Global TF32 precision controls for muBLAS and muDNN.
bool allow_tf32_blas() noexcept;
void set_allow_tf32_blas(bool enabled) noexcept;
bool allow_tf32_dnn() noexcept;
void set_allow_tf32_dnn(bool enabled) noexcept;

// Global Scaled Dot-Product Attention (SDPA) backend toggles.
bool flash_sdp_enabled() noexcept;
void set_flash_sdp_enabled(bool enabled) noexcept;
bool mem_efficient_sdp_enabled() noexcept;
void set_mem_efficient_sdp_enabled(bool enabled) noexcept;
bool math_sdp_enabled() noexcept;
void set_math_sdp_enabled(bool enabled) noexcept;

// Flush any queued host-side launches on ``index`` (no-op for direct launches).
void flush_launches(int index);

// Make ``index`` the current device for the guard's lifetime.
class DeviceGuard {
public:
    explicit DeviceGuard(int index);
    explicit DeviceGuard(const Device& device) : DeviceGuard(index_of(device)) {}
    ~DeviceGuard();
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

private:
    int previous_;
    int current_;
};

// Default non-blocking stream for ``index`` (one per device, lazily created).
musaStream_t default_stream(int index);

// Current thread's active stream for ``index`` (defaults to ``default_stream``).
musaStream_t stream(int index);
inline musaStream_t current_stream(int index) { return stream(index); }

// Switch the current thread's active stream for ``index``. Passing nullptr
// restores the default stream. Returns the previous stream.
musaStream_t set_current_stream(int index, musaStream_t s);

// RAII guard switching the active stream on ``index``.
class StreamGuard {
public:
    StreamGuard(int index, musaStream_t s);
    ~StreamGuard();
    StreamGuard(const StreamGuard&) = delete;
    StreamGuard& operator=(const StreamGuard&) = delete;

    musaStream_t original_stream() const noexcept { return previous_; }
    musaStream_t current_stream() const noexcept { return current_; }

private:
    int index_;
    musaStream_t previous_;
    musaStream_t current_;
};

// User-created streams and events.
musaStream_t create_stream(int index, int priority = 0);
void destroy_stream(musaStream_t s, int index);
bool stream_query(musaStream_t s);
void stream_synchronize(musaStream_t s, int index);
void stream_wait_event(musaStream_t s, musaEvent_t e, int index);

musaEvent_t create_event(int index, bool enable_timing, bool blocking, bool interprocess);
void destroy_event(musaEvent_t e);
void event_record(musaEvent_t e, musaStream_t s, int index);
void event_synchronize(musaEvent_t e);
bool event_query(musaEvent_t e);
float event_elapsed_time(musaEvent_t start, musaEvent_t end);

// Block until all work issued on ``index`` (across all streams) has finished.
void synchronize(int index);
// Block until all work on the current stream of ``index`` has finished.
void synchronize_current_stream(int index);

// Byte copies between the host and a device, ordered on the active stream.
// When ``non_blocking`` is true and the host pointer is pinned, the copy
// returns asynchronously without synchronizing the stream.
void copy_to_device(void* device_dst, const void* host_src, size_t nbytes, int index,
                    bool non_blocking = false);
void copy_to_host(void* host_dst, const void* device_src, size_t nbytes, int index,
                  bool non_blocking = false);
void copy_on_device(void* dst, const void* src, size_t nbytes, int index);
void copy_peer_to_peer(void* dst, int dst_index, const void* src, int src_index, size_t nbytes);

} // namespace musa
} // namespace tensorplay
