#include "MusaRuntime.h"
#include "MusaAllocator.h"
#include "MusaBlas.h"
#include "Mudnn.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <mutex>

namespace tensorplay {
namespace musa {

namespace {

constexpr int kMaxDevices = 64;

std::array<std::atomic<musaStream_t>, kMaxDevices> g_default_streams{};
std::mutex g_stream_lock;

std::array<std::unique_ptr<DeviceProperties>, kMaxDevices> g_props{};
std::array<std::once_flag, kMaxDevices> g_props_once{};
std::array<std::unique_ptr<ArchCaps>, kMaxDevices> g_caps{};
std::array<std::once_flag, kMaxDevices> g_caps_once{};

std::atomic<bool> g_allow_tf32_blas{true};
std::atomic<bool> g_allow_tf32_dnn{true};
std::atomic<bool> g_flash_sdp{true};
std::atomic<bool> g_mem_efficient_sdp{true};
std::atomic<bool> g_math_sdp{true};

struct ThreadStreams {
    std::array<musaStream_t, kMaxDevices> current{};
};

ThreadStreams& thread_streams() {
    thread_local ThreadStreams ts;
    return ts;
}

// Thread-local active MUSA device cache: avoids a musaGetDevice() driver call
// on every kernel launch / DeviceGuard when staying on the same device.
int& tl_current_device() {
    thread_local int dev = -1;
    return dev;
}

void check_index(int index) {
    const int count = device_count();
    TP_CHECK(index >= 0 && index < count, "invalid MUSA device index ", index, " (", count,
             " device(s) visible)");
}

} // namespace

int device_count() noexcept {
    static const int count = [] {
        int n = 0;
        if (musaGetDeviceCount(&n) != musaSuccess) return 0;
        return n < kMaxDevices ? n : kMaxDevices;
    }();
    return count;
}

int current_device() {
    int& cached = tl_current_device();
    if (cached >= 0) return cached;
    int index = 0;
    TP_MUSA_CHECK(musaGetDevice(&index));
    cached = index;
    return index;
}

void set_device(int index) {
    int& cached = tl_current_device();
    if (cached == index) return;
    check_index(index);
    TP_MUSA_CHECK(musaSetDevice(index));
    cached = index;
}

const DeviceProperties& device_properties(int index) {
    check_index(index);
    std::call_once(g_props_once[index], [index] {
        musaDeviceProp raw{};
        DeviceGuard guard(index);
        TP_MUSA_CHECK(musaGetDeviceProperties(&raw, index));
        auto props = std::make_unique<DeviceProperties>();
        props->name = raw.name;
        props->major = raw.major;
        props->minor = raw.minor;
        props->total_memory = static_cast<int64_t>(raw.totalGlobalMem);
        props->multi_processor_count = raw.multiProcessorCount;
        props->warp_size = raw.warpSize;
        props->max_threads_per_multi_processor = raw.maxThreadsPerMultiProcessor;
        props->max_threads_per_block = raw.maxThreadsPerBlock;
        props->shared_mem_per_block = static_cast<int64_t>(raw.sharedMemPerBlock);
        props->l2_cache_size = raw.l2CacheSize;
        props->clock_rate = raw.clockRate;
        props->memory_clock_rate = raw.memoryClockRate;
        props->memory_bus_width = raw.memoryBusWidth;
        g_props[index] = std::move(props);
    });
    return *g_props[index];
}

std::pair<int, int> capability(int index) {
    const auto& p = device_properties(index);
    return {p.major, p.minor};
}

const ArchCaps& arch_caps(int index) {
    check_index(index);
    std::call_once(g_caps_once[index], [index] {
        const auto& p = device_properties(index);
        auto caps = std::make_unique<ArchCaps>();
        const int64_t code = static_cast<int64_t>(p.major) * 10 + static_cast<int64_t>(p.minor);
        caps->arch_code = code;
        // MTT S4000 (mp_22) uses 128-lane warps; S5000/PH1 (mp_31+) uses 32-lane warps
        // with native TME, SQMMA, and FP8 Tensor Cores.
        caps->warp_size = p.warp_size > 0 ? p.warp_size : (code >= 31 ? 32 : 128);
        caps->has_bf16 = code >= 22;
        caps->has_tf32 = code >= 22;
        caps->has_fp8 = code >= 31;
        caps->has_tme = code >= 31;
        caps->has_sqmma = code >= 31;
        caps->has_vmm = is_vmm_supported(index);
        g_caps[index] = std::move(caps);
    });
    return *g_caps[index];
}

int index_of(const Device& device) {
    return device.index() < 0 ? current_device() : static_cast<int>(device.index());
}

bool can_device_access_peer(int device, int peer) {
    check_index(device);
    check_index(peer);
    if (device == peer) return true;
    int can = 0;
    if (musaDeviceCanAccessPeer(&can, device, peer) != musaSuccess) return false;
    return can != 0;
}

void enable_peer_access(int device, int peer) {
    check_index(device);
    check_index(peer);
    if (device == peer) return;
    DeviceGuard guard(device);
    musaError_t st = musaDeviceEnablePeerAccess(peer, 0);
    if (st == musaErrorPeerAccessAlreadyEnabled) {
        (void)musaGetLastError();
        return;
    }
    TP_MUSA_CHECK(st);
}

bool allow_tf32_blas() noexcept { return g_allow_tf32_blas.load(std::memory_order_relaxed); }
void set_allow_tf32_blas(bool enabled) noexcept {
    g_allow_tf32_blas.store(enabled, std::memory_order_relaxed);
}
bool allow_tf32_dnn() noexcept { return g_allow_tf32_dnn.load(std::memory_order_relaxed); }
void set_allow_tf32_dnn(bool enabled) noexcept {
    g_allow_tf32_dnn.store(enabled, std::memory_order_relaxed);
}
bool flash_sdp_enabled() noexcept { return g_flash_sdp.load(std::memory_order_relaxed); }
void set_flash_sdp_enabled(bool enabled) noexcept {
    g_flash_sdp.store(enabled, std::memory_order_relaxed);
}
bool mem_efficient_sdp_enabled() noexcept {
    return g_mem_efficient_sdp.load(std::memory_order_relaxed);
}
void set_mem_efficient_sdp_enabled(bool enabled) noexcept {
    g_mem_efficient_sdp.store(enabled, std::memory_order_relaxed);
}
bool math_sdp_enabled() noexcept { return g_math_sdp.load(std::memory_order_relaxed); }
void set_math_sdp_enabled(bool enabled) noexcept {
    g_math_sdp.store(enabled, std::memory_order_relaxed);
}

void flush_launches(int index) {
    if (index >= 0 && index < device_count()) {
        // Direct MUSA launches are already enqueued on the active stream.
        (void)stream(index);
    }
}

DeviceGuard::DeviceGuard(int index) : previous_(current_device()), current_(index) {
    if (current_ != previous_) set_device(current_);
}

DeviceGuard::~DeviceGuard() {
    if (current_ != previous_) {
        if (musaSetDevice(previous_) == musaSuccess) {
            tl_current_device() = previous_;
        }
    }
}

musaStream_t default_stream(int index) {
    if (index >= 0 && index < kMaxDevices) {
        musaStream_t s = g_default_streams[index].load(std::memory_order_acquire);
        if (s != nullptr) return s;
    }
    check_index(index);
    std::lock_guard<std::mutex> lock(g_stream_lock);
    musaStream_t s = g_default_streams[index].load(std::memory_order_relaxed);
    if (s == nullptr) {
        DeviceGuard guard(index);
        TP_MUSA_CHECK(musaStreamCreateWithFlags(&s, musaStreamNonBlocking));
        g_default_streams[index].store(s, std::memory_order_release);
    }
    return s;
}

musaStream_t stream(int index) {
    if (index >= 0 && index < kMaxDevices) {
        if (musaStream_t cur = thread_streams().current[index]; cur != nullptr) return cur;
        if (musaStream_t def = g_default_streams[index].load(std::memory_order_acquire);
            def != nullptr) {
            return def;
        }
    }
    check_index(index);
    return default_stream(index);
}

musaStream_t set_current_stream(int index, musaStream_t s) {
    check_index(index);
    auto& slot = thread_streams().current[index];
    musaStream_t prev = slot != nullptr ? slot : default_stream(index);
    slot = (s == default_stream(index)) ? nullptr : s;
    return prev;
}

StreamGuard::StreamGuard(int index, musaStream_t s)
    : index_(index), previous_(set_current_stream(index, s)), current_(stream(index)) {}

StreamGuard::~StreamGuard() { set_current_stream(index_, previous_); }

musaStream_t create_stream(int index, int priority) {
    check_index(index);
    DeviceGuard guard(index);
    musaStream_t s = nullptr;
    if (priority != 0) {
        int least = 0, greatest = 0;
        if (musaDeviceGetStreamPriorityRange(&least, &greatest) == musaSuccess) {
            int clamped = std::max(greatest, std::min(least, priority));
            TP_MUSA_CHECK(
                musaStreamCreateWithPriority(&s, musaStreamNonBlocking, clamped));
            return s;
        }
    }
    TP_MUSA_CHECK(musaStreamCreateWithFlags(&s, musaStreamNonBlocking));
    return s;
}

void destroy_stream(musaStream_t s, int index) {
    if (s == nullptr) return;
    check_index(index);
    if (s == g_default_streams[index].load(std::memory_order_acquire)) return;
    auto& slot = thread_streams().current[index];
    if (slot == s) slot = nullptr;
    release_stream(index, s);
    blas_unbind_stream(index, s);
    mudnn_unbind_stream(index, s);
    DeviceGuard guard(index);
    musaStreamDestroy(s);
}

bool stream_query(musaStream_t s) {
    musaError_t st = musaStreamQuery(s);
    if (st == musaSuccess) return true;
    if (st == musaErrorNotReady) {
        (void)musaGetLastError();
        return false;
    }
    TP_MUSA_CHECK(st);
    return false;
}

void stream_synchronize(musaStream_t s, int index) {
    DeviceGuard guard(index);
    TP_MUSA_CHECK(musaStreamSynchronize(s));
}

void stream_wait_event(musaStream_t s, musaEvent_t e, int index) {
    DeviceGuard guard(index);
    TP_MUSA_CHECK(musaStreamWaitEvent(s, e, 0));
}

musaEvent_t create_event(int index, bool enable_timing, bool blocking, bool interprocess) {
    check_index(index);
    DeviceGuard guard(index);
    unsigned int flags = 0;
    if (!enable_timing) flags |= musaEventDisableTiming;
    if (blocking) flags |= musaEventBlockingSync;
    if (interprocess) flags |= musaEventInterprocess;
    musaEvent_t e = nullptr;
    TP_MUSA_CHECK(musaEventCreateWithFlags(&e, flags));
    return e;
}

void destroy_event(musaEvent_t e) {
    if (e != nullptr) musaEventDestroy(e);
}

void event_record(musaEvent_t e, musaStream_t s, int index) {
    DeviceGuard guard(index);
    TP_MUSA_CHECK(musaEventRecord(e, s != nullptr ? s : stream(index)));
}

void event_synchronize(musaEvent_t e) { TP_MUSA_CHECK(musaEventSynchronize(e)); }

bool event_query(musaEvent_t e) {
    musaError_t st = musaEventQuery(e);
    if (st == musaSuccess) return true;
    if (st == musaErrorNotReady) {
        (void)musaGetLastError();
        return false;
    }
    TP_MUSA_CHECK(st);
    return false;
}

float event_elapsed_time(musaEvent_t start, musaEvent_t end) {
    float ms = 0.0f;
    TP_MUSA_CHECK(musaEventElapsedTime(&ms, start, end));
    return ms;
}

void synchronize(int index) {
    check_index(index);
    DeviceGuard guard(index);
    TP_MUSA_CHECK(musaDeviceSynchronize());
}

void synchronize_current_stream(int index) {
    check_index(index);
    DeviceGuard guard(index);
    TP_MUSA_CHECK(musaStreamSynchronize(stream(index)));
}

void copy_to_device(void* device_dst, const void* host_src, size_t nbytes, int index,
                    bool non_blocking) {
    if (nbytes == 0) return;
    DeviceGuard guard(index);
    musaStream_t s = stream(index);
    TP_MUSA_CHECK(musaMemcpyAsync(device_dst, host_src, nbytes, musaMemcpyHostToDevice, s));
    if (!(non_blocking && is_pinned_host_ptr(host_src))) {
        TP_MUSA_CHECK(musaStreamSynchronize(s));
    }
}

void copy_to_host(void* host_dst, const void* device_src, size_t nbytes, int index,
                  bool non_blocking) {
    if (nbytes == 0) return;
    DeviceGuard guard(index);
    musaStream_t s = stream(index);
    TP_MUSA_CHECK(musaMemcpyAsync(host_dst, device_src, nbytes, musaMemcpyDeviceToHost, s));
    if (!(non_blocking && is_pinned_host_ptr(host_dst))) {
        TP_MUSA_CHECK(musaStreamSynchronize(s));
    }
}

void copy_on_device(void* dst, const void* src, size_t nbytes, int index) {
    if (nbytes == 0) return;
    DeviceGuard guard(index);
    TP_MUSA_CHECK(
        musaMemcpyAsync(dst, src, nbytes, musaMemcpyDeviceToDevice, stream(index)));
}

void copy_peer_to_peer(void* dst, int dst_index, const void* src, int src_index,
                       size_t nbytes) {
    if (nbytes == 0) return;
    if (dst_index == src_index) {
        copy_on_device(dst, src, nbytes, dst_index);
        return;
    }
    DeviceGuard guard(dst_index);
    musaStream_t s = stream(dst_index);
    // Keep peer-to-peer DMA asynchronous on the destination stream; order
    // against source work via a lightweight non-timing event when streams differ.
    musaStream_t src_stream = stream(src_index);
    musaEvent_t ev = nullptr;
    {
        DeviceGuard src_guard(src_index);
        if (musaEventCreateWithFlags(&ev, musaEventDisableTiming) == musaSuccess) {
            if (musaEventRecord(ev, src_stream) == musaSuccess) {
                (void)musaStreamWaitEvent(s, ev, 0);
            }
            musaEventDestroy(ev);
        }
    }
    musaError_t st = musaMemcpyPeerAsync(dst, dst_index, src, src_index, nbytes, s);
    if (st == musaSuccess) {
        return;
    }
    (void)musaGetLastError();
    std::unique_ptr<char[]> bounce(new char[nbytes]);
    copy_to_host(bounce.get(), src, nbytes, src_index, false);
    copy_to_device(dst, bounce.get(), nbytes, dst_index, false);
}

} // namespace musa
} // namespace tensorplay
