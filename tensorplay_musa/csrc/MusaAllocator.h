#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include <musa_runtime.h>

#include "Allocator.h"
#include "Tensor.h"
#include "tensorplay/stable/c_api.h"

namespace tensorplay {
namespace musa {

struct MemoryStats {
    int64_t allocated = 0;            // bytes held by live tensors
    int64_t reserved = 0;             // bytes obtained from the driver (live + cached)
    int64_t peak_allocated = 0;
    int64_t peak_reserved = 0;
    int64_t active_bytes = 0;         // live + event-pending bytes
    int64_t inactive_split_bytes = 0; // cached split-block bytes inside segments
    int64_t num_alloc_retries = 0;
    int64_t num_ooms = 0;
    int64_t segment_count = 0;
    int64_t block_count = 0;
};

// The backend's device allocator (also registered for DeviceType::PrivateUse1
// via StableABI v1.0).
Allocator* allocator();
const TP_AllocatorVTable* stable_device_allocator_vtable();
const TP_AllocatorVTable* stable_pinned_allocator_vtable();

// Raw RTLD_GLOBAL allocator helpers (allocate/free from the caching allocator
// & active graph MemPool so Triton / custom kernels share memory cleanly).
void* raw_alloc(size_t nbytes, int device);
void raw_delete(void* ptr);

// Pinned host memory allocator (musaHostAlloc-backed caching pool).
Allocator* pinned_host_allocator();
void* pinned_host_alloc(size_t nbytes);
void pinned_host_free(void* ptr);
bool is_pinned_host_ptr(const void* ptr) noexcept;
void empty_host_cache();
Tensor pin_memory_tensor(const Tensor& src);

// Device memory stats and controls.
MemoryStats memory_stats(int index);
void reset_peak_memory_stats(int index);
void empty_cache();
void set_memory_fraction(int index, double fraction);
double get_memory_fraction(int index);
std::string memory_snapshot_json(int index);

// VMM expandable_segments controls (also initialized from TP_MUSA_ALLOC_CONF).
void set_expandable_segments(bool enabled);
bool get_expandable_segments();
bool is_vmm_supported(int index);

// Record that a device pointer was used on ``s`` so its block is not reused
// on another stream until ``s`` finishes all queued work.
void record_stream(const void* ptr, musaStream_t s);

// Synchronize and detach a stream from all allocator pools/events before
// destroying the underlying musaStream_t handle.
void release_stream(int index, musaStream_t s);

// Per-graph private memory pools.
uint64_t next_graph_pool_id();
void begin_allocate_to_pool(int index, musaStream_t s, uint64_t pool_id);
void end_allocate_to_pool(int index, musaStream_t s, uint64_t pool_id);
void release_pool(int index, uint64_t pool_id);
int64_t pool_use_count(int index, uint64_t pool_id);
std::pair<int64_t, int64_t> pool_capture_stats(int index, uint64_t pool_id);

} // namespace musa
} // namespace tensorplay
