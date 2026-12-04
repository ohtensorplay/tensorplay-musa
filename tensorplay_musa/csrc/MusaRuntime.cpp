#include "MusaRuntime.h"

#include <array>
#include <atomic>
#include <mutex>

namespace tensorplay {
namespace musa {

namespace {

constexpr int kMaxDevices = 64;

std::array<std::atomic<musaStream_t>, kMaxDevices> g_streams{};
std::mutex g_stream_lock;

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
    int index = 0;
    TP_MUSA_CHECK(musaGetDevice(&index));
    return index;
}

void set_device(int index) {
    check_index(index);
    TP_MUSA_CHECK(musaSetDevice(index));
}

std::pair<int, int> capability(int index) {
    static std::array<std::atomic<int>, kMaxDevices> cached{};
    check_index(index);
    int packed = cached[index].load(std::memory_order_acquire);
    if (packed == 0) {
        int major = 0, minor = 0;
        DeviceGuard guard(index);
        TP_MUSA_CHECK(
            musaDeviceGetAttribute(&major, musaDevAttrComputeCapabilityMajor, index));
        TP_MUSA_CHECK(
            musaDeviceGetAttribute(&minor, musaDevAttrComputeCapabilityMinor, index));
        packed = (major << 16) | (minor & 0xffff);
        cached[index].store(packed, std::memory_order_release);
    }
    return {packed >> 16, packed & 0xffff};
}

int index_of(const Device& device) {
    return device.index() < 0 ? current_device() : static_cast<int>(device.index());
}

DeviceGuard::DeviceGuard(int index) : previous_(current_device()), current_(index) {
    if (current_ != previous_) set_device(current_);
}

DeviceGuard::~DeviceGuard() {
    if (current_ != previous_) musaSetDevice(previous_);
}

musaStream_t stream(int index) {
    check_index(index);
    musaStream_t s = g_streams[index].load(std::memory_order_acquire);
    if (s != nullptr) return s;
    std::lock_guard<std::mutex> lock(g_stream_lock);
    s = g_streams[index].load(std::memory_order_relaxed);
    if (s == nullptr) {
        DeviceGuard guard(index);
        TP_MUSA_CHECK(musaStreamCreateWithFlags(&s, musaStreamNonBlocking));
        g_streams[index].store(s, std::memory_order_release);
    }
    return s;
}

void synchronize(int index) {
    DeviceGuard guard(index);
    TP_MUSA_CHECK(musaStreamSynchronize(stream(index)));
}

void copy_to_device(void* device_dst, const void* host_src, size_t nbytes, int index) {
    if (nbytes == 0) return;
    DeviceGuard guard(index);
    musaStream_t s = stream(index);
    TP_MUSA_CHECK(
        musaMemcpyAsync(device_dst, host_src, nbytes, musaMemcpyHostToDevice, s));
    // The source is pageable host memory the caller may free on return.
    TP_MUSA_CHECK(musaStreamSynchronize(s));
}

void copy_to_host(void* host_dst, const void* device_src, size_t nbytes, int index) {
    if (nbytes == 0) return;
    DeviceGuard guard(index);
    musaStream_t s = stream(index);
    TP_MUSA_CHECK(
        musaMemcpyAsync(host_dst, device_src, nbytes, musaMemcpyDeviceToHost, s));
    TP_MUSA_CHECK(musaStreamSynchronize(s));
}

void copy_on_device(void* dst, const void* src, size_t nbytes, int index) {
    if (nbytes == 0) return;
    DeviceGuard guard(index);
    TP_MUSA_CHECK(musaMemcpyAsync(dst, src, nbytes, musaMemcpyDeviceToDevice, stream(index)));
}

} // namespace musa
} // namespace tensorplay