#pragma once

// MUSA runtime glue: error checking, the per-device stream every kernel of
// this backend is ordered on, and a guard that makes a device current for the
// length of a call.

#include <cstddef>
#include <cstdint>
#include <utility>

#include <musa_runtime.h>

#include "Device.h"
#include "Exception.h"

namespace tensorplay {
namespace musa {

// The MUSA headers alias the runtime functions through a per-target macro
// table, so the error text names the public spelling.
#define TP_MUSA_CHECK(expr)                                                        \
    do {                                                                           \
        const musaError_t tp_musa_status = (expr);                                 \
        TP_CHECK(tp_musa_status == musaSuccess, "MUSA runtime error: ",            \
                 musaGetErrorName(tp_musa_status), " (", #expr, ")");              \
    } while (0)

// Number of visible MUSA devices (0 when the driver is absent).
int device_count() noexcept;

int current_device();
void set_device(int index);

// Compute capability of a device, as (major, minor).  Which data types the
// kernels implement depends on it.
std::pair<int, int> capability(int index);

// Device index a tensor on this backend lives on (a negative index means the
// current device).
int index_of(const Device& device);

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

// The stream all work on ``index`` is issued to.  One per device keeps
// kernels, copies and allocator reuse in program order.
musaStream_t stream(int index);

// Block until all work issued to the device's stream has finished.
void synchronize(int index);

// Byte copies between the host and a device, ordered on the device's stream;
// they return once the bytes have landed.
void copy_to_device(void* device_dst, const void* host_src, size_t nbytes, int index);
void copy_to_host(void* host_dst, const void* device_src, size_t nbytes, int index);
void copy_on_device(void* dst, const void* src, size_t nbytes, int index);

} // namespace musa
} // namespace tensorplay