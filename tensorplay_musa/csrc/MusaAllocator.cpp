// Production split-and-coalesce, stream-ordered caching allocator for MUSA
// device memory, plus a caching pinned-host allocator for fast async transfers.
//
// Design highlights:
//   * Two pools per (device, pool_id): a small pool (requests <= 1 MiB carved
//     from 2 MiB slabs, 512 B aligned) and a large pool (segments >= 20 MiB,
//     2 MiB rounded).  Blocks split on allocate and coalesce with adjacent free
//     neighbors on return, eliminating fragmentation under dynamic shapes.
//   * Stream-ordered reuse: blocks stay associated with their originating
//     stream; ``record_stream`` attaches cross-stream uses and defers reuse
//     behind pooled ``musaEvent_t`` markers polled before each allocation.
//   * Private graph pools: each MUSA Graph capture binds a stream to a private
//     ``pool_id`` so multiple graphs can live concurrently or share a pool via
//     ``graph_pool_handle()``.
//   * Pinned host allocator: power-of-2 bucket cache backed by ``musaHostAlloc``
//     with an address-range map so ``is_pinned_host_ptr`` resolves interior
//     pointers in O(log N).

#include "MusaAllocator.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <musa.h>

#include "MusaRuntime.h"

namespace tensorplay {
namespace musa {

namespace {

constexpr int kMaxDevices = 64;
constexpr size_t kMinBlockSize = 512;
constexpr size_t kSmallSize = size_t(1) << 20;           // 1 MiB
constexpr size_t kSmallBuffer = size_t(2) << 20;         // 2 MiB slab
constexpr size_t kLargeBuffer = size_t(20) << 20;        // 20 MiB segment
constexpr size_t kMinLargeAlloc = size_t(10) << 20;      // 10 MiB threshold
constexpr size_t kRoundLarge = size_t(2) << 20;          // 2 MiB granularity

size_t round_size(size_t nbytes) {
    if (nbytes < kMinBlockSize) return kMinBlockSize;
    return (nbytes + kMinBlockSize - 1) / kMinBlockSize * kMinBlockSize;
}

size_t segment_alloc_size(size_t size, bool is_small) {
    if (is_small) return kSmallBuffer;
    if (size < kMinLargeAlloc) return kLargeBuffer;
    return (size + kRoundLarge - 1) / kRoundLarge * kRoundLarge;
}

// ---------------------------------------------------------------------------
// MUSA VMM Expandable Segment (muMemAddressReserve / muMemCreate / muMemMap)
// ---------------------------------------------------------------------------

constexpr size_t kExpandableVaWindow = size_t(2) << 30; // 2 GiB VA window per segment

// Temporarily switches the calling thread into Relaxed stream-capture mode so
// allocator driver calls (musaMalloc/musaFree/musaHostAlloc/VMM/event create)
// succeed safely while a MUSA Graph capture is active in thread_local or global
// error mode, then restores the previous capture mode on scope exit.
class StreamCaptureRelaxedGuard {
public:
    StreamCaptureRelaxedGuard() {
        musaStreamCaptureMode mode = musaStreamCaptureModeRelaxed;
        if (musaThreadExchangeStreamCaptureMode(&mode) == musaSuccess) {
            prev_ = mode;
            active_ = true;
        } else {
            (void)musaGetLastError();
        }
    }
    ~StreamCaptureRelaxedGuard() {
        if (active_) {
            musaStreamCaptureMode prev = prev_;
            if (musaThreadExchangeStreamCaptureMode(&prev) != musaSuccess) {
                (void)musaGetLastError();
            }
        }
    }
    StreamCaptureRelaxedGuard(const StreamCaptureRelaxedGuard&) = delete;
    StreamCaptureRelaxedGuard& operator=(const StreamCaptureRelaxedGuard&) = delete;

private:
    musaStreamCaptureMode prev_ = musaStreamCaptureModeGlobal;
    bool active_ = false;
};

bool probe_vmm_device(int index, size_t* out_granularity) {
    DeviceGuard guard(index);
    (void)musaFree(nullptr); // ensure primary MUSA context exists
    MUdevice dev = 0;
    if (muDeviceGet(&dev, index) != MUSA_SUCCESS) return false;
    int supported = 0;
    if (muDeviceGetAttribute(&supported,
                             MU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                             dev) != MUSA_SUCCESS ||
        supported == 0) {
        return false;
    }
    MUmemAllocationProp prop{};
    prop.type = MU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = index;
    size_t gran = 0;
    if (muMemGetAllocationGranularity(&gran, &prop, MU_MEM_ALLOC_GRANULARITY_MINIMUM) !=
            MUSA_SUCCESS ||
        gran == 0) {
        return false;
    }
    if (out_granularity) *out_granularity = gran;
    return true;
}

struct ExpandableSegment {
    int device = 0;
    size_t granularity = 0;
    size_t max_va_size = 0;
    MUdeviceptr va_base = 0;
    size_t mapped_bytes = 0;
    std::vector<std::pair<MUmemGenericAllocationHandle, size_t>> chunks;

    static ExpandableSegment* create(int index, size_t initial_bytes) {
        size_t gran = 0;
        if (!probe_vmm_device(index, &gran)) return nullptr;
        // Align granularity to at least 2 MiB to keep page table & chunk count compact.
        const size_t min_chunk = kRoundLarge;
        if (gran < min_chunk) {
            gran = ((min_chunk + gran - 1) / gran) * gran;
        }
        const size_t init_aligned = ((initial_bytes + gran - 1) / gran) * gran;
        const size_t va_size =
            std::max(kExpandableVaWindow, ((init_aligned + gran - 1) / gran) * gran);
        MUdeviceptr va = 0;
        if (muMemAddressReserve(&va, va_size, gran, 0, 0) != MUSA_SUCCESS) {
            return nullptr;
        }
        auto* seg = new ExpandableSegment();
        seg->device = index;
        seg->granularity = gran;
        seg->max_va_size = va_size;
        seg->va_base = va;
        if (!seg->map_additional(init_aligned)) {
            seg->unmap_all();
            delete seg;
            return nullptr;
        }
        return seg;
    }

    size_t remaining_va() const noexcept { return max_va_size - mapped_bytes; }

    size_t align_up(size_t n) const noexcept {
        return ((n + granularity - 1) / granularity) * granularity;
    }

    bool map_additional(size_t extra_bytes, size_t* actual_mapped = nullptr) {
        const size_t chunk_sz = align_up(extra_bytes);
        if (chunk_sz == 0 || mapped_bytes + chunk_sz > max_va_size) return false;
        MUmemAllocationProp prop{};
        prop.type = MU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device;
        MUmemGenericAllocationHandle handle{};
        if (muMemCreate(&handle, chunk_sz, &prop, 0) != MUSA_SUCCESS) return false;
        const MUdeviceptr map_addr = va_base + mapped_bytes;
        if (muMemMap(map_addr, chunk_sz, 0, handle, 0) != MUSA_SUCCESS) {
            muMemRelease(handle);
            return false;
        }
        MUmemAccessDesc access{};
        access.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = device;
        access.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (muMemSetAccess(map_addr, chunk_sz, &access, 1) != MUSA_SUCCESS) {
            muMemUnmap(map_addr, chunk_sz);
            muMemRelease(handle);
            return false;
        }
        chunks.emplace_back(handle, chunk_sz);
        mapped_bytes += chunk_sz;
        if (actual_mapped) *actual_mapped = chunk_sz;
        return true;
    }

    void unmap_all() {
        if (va_base == 0) return;
        if (mapped_bytes > 0) {
            size_t off = 0;
            for (auto& [handle, sz] : chunks) {
                muMemUnmap(va_base + off, sz);
                muMemRelease(handle);
                off += sz;
            }
            chunks.clear();
            mapped_bytes = 0;
        }
        muMemAddressFree(va_base, max_va_size);
        va_base = 0;
    }
};

bool env_expandable_segments_default() {
    const char* conf = std::getenv("TP_MUSA_ALLOC_CONF");
    if (!conf) return false;
    std::string s(conf);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s.find("expandable_segments:true") != std::string::npos ||
           s.find("expandable_segments=true") != std::string::npos ||
           s.find("expandable_segments:1") != std::string::npos;
}

struct Block {
    void* ptr = nullptr;
    size_t size = 0;
    int device = 0;
    musaStream_t stream = nullptr;
    uint64_t pool_id = 0;
    bool is_small = false;
    bool allocated = false;
    int event_count = 0;
    Block* prev = nullptr;
    Block* next = nullptr;
    ExpandableSegment* expandable_seg = nullptr;
    std::unordered_set<musaStream_t> stream_uses;

    bool is_split() const noexcept { return prev != nullptr || next != nullptr; }
};

struct BlockComparator {
    bool operator()(const Block* a, const Block* b) const noexcept {
        if (a->stream != b->stream) return a->stream < b->stream;
        if (a->size != b->size) return a->size < b->size;
        return a->ptr < b->ptr;
    }
};

struct BlockPool {
    std::set<Block*, BlockComparator> blocks;
    bool is_small = false;
    uint64_t pool_id = 0;
    bool released = false;
    int64_t total_allocations = 0;
};

struct DeferredEvent {
    musaEvent_t event = nullptr;
    Block* block = nullptr;
};

struct DeviceAllocatorState {
    BlockPool small_pool{ {}, true, 0, false, 0 };
    BlockPool large_pool{ {}, false, 0, false, 0 };
    std::unordered_map<uint64_t, BlockPool> private_small_pools;
    std::unordered_map<uint64_t, BlockPool> private_large_pools;
    std::unordered_map<musaStream_t, uint64_t> active_capture_pools;
    std::unordered_map<musaStream_t, std::deque<DeferredEvent>> deferred_events;
    std::vector<musaEvent_t> event_pool;
    // Active allocated blocks indexed by base pointer for O(log N) record_stream.
    std::map<uintptr_t, Block*> active_blocks;
    // All segments (head blocks where prev == nullptr) for snapshot / accounting.
    std::unordered_set<Block*> segments;
    MemoryStats stats;
    double memory_fraction = 1.0;
    size_t allowed_memory_maximum = 0;
};

class CachingAllocator final : public Allocator {
public:
    DataPtr allocate(size_t nbytes) const override {
        return allocate(nbytes, Device(DeviceType::PrivateUse1, current_device()));
    }

    DataPtr allocate(size_t nbytes, const Device& device) const override {
        const int index = index_of(device);
        const Device placed(DeviceType::PrivateUse1, index);
        if (nbytes == 0) return DataPtr(nullptr, nullptr, &release, placed);
        Block* block = alloc_block(index, round_size(nbytes), musa::stream(index));
        return DataPtr(block->ptr, block, &release, placed);
    }

    void* alloc_raw_device(size_t nbytes, int index) const {
        if (nbytes == 0) return nullptr;
        const int dev = index < 0 ? current_device() : index;
        Block* block = alloc_block(dev, round_size(nbytes), musa::stream(dev));
        {
            std::lock_guard<std::mutex> lock(raw_mutex_);
            raw_blocks_[block->ptr] = block;
        }
        return block->ptr;
    }

    void free_raw_device(void* ptr) {
        if (ptr == nullptr) return;
        Block* block = nullptr;
        {
            std::lock_guard<std::mutex> lock(raw_mutex_);
            auto it = raw_blocks_.find(ptr);
            if (it == raw_blocks_.end()) return;
            block = it->second;
            raw_blocks_.erase(it);
        }
        free_block(block);
    }

    TP_Status allocate_stable(size_t nbytes, TP_Device device, void** out_ptr, void** out_ctx,
                              TP_DeleterFn* out_deleter) const {
        try {
            const int index = device.index < 0 ? current_device() : static_cast<int>(device.index);
            if (nbytes == 0) {
                *out_ptr = nullptr;
                *out_ctx = nullptr;
                *out_deleter = nullptr;
                return TP_OK;
            }
            Block* block = alloc_block(index, round_size(nbytes), musa::stream(index));
            *out_ptr = block->ptr;
            *out_ctx = block;
            *out_deleter = &release;
            return TP_OK;
        } catch (const std::exception& e) {
            tp_stable_set_error(TP_ERR_OUT_OF_MEMORY, e.what());
            return TP_ERR_OUT_OF_MEMORY;
        } catch (...) {
            tp_stable_set_error(TP_ERR_UNKNOWN, "unknown error in musa::CachingAllocator");
            return TP_ERR_UNKNOWN;
        }
    }

    MemoryStats stats(int index) {
        std::lock_guard<std::mutex> lock(mutex_);
        process_events_locked(index);
        return states_.at(index).stats;
    }

    void reset_peak(int index) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& st = states_.at(index).stats;
        st.peak_allocated = st.allocated;
        st.peak_reserved = st.reserved;
    }

    void empty_cache() {
        std::lock_guard<std::mutex> lock(mutex_);
        for (int index = 0; index < device_count(); ++index) {
            process_events_locked(index);
            release_cached_segments_locked(index, /*sync_first=*/true);
        }
    }

    void set_memory_fraction(int index, double fraction) {
        TP_CHECK(fraction >= 0.0 && fraction <= 1.0,
                 "memory fraction must be in [0.0, 1.0], got ", fraction);
        std::lock_guard<std::mutex> lock(mutex_);
        auto& state = states_.at(index);
        state.memory_fraction = fraction;
        const auto& props = device_properties(index);
        state.allowed_memory_maximum =
            static_cast<size_t>(fraction * static_cast<double>(props.total_memory));
    }

    double get_memory_fraction(int index) {
        std::lock_guard<std::mutex> lock(mutex_);
        return states_.at(index).memory_fraction;
    }

    void record_stream(const void* ptr, musaStream_t s) {
        if (ptr == nullptr || s == nullptr) return;
        std::lock_guard<std::mutex> lock(mutex_);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        for (int index = 0; index < device_count(); ++index) {
            auto& active = states_.at(index).active_blocks;
            auto it = active.upper_bound(addr);
            if (it == active.begin()) continue;
            --it;
            Block* block = it->second;
            if (addr >= it->first && addr < it->first + block->size) {
                if (s != block->stream) {
                    block->stream_uses.insert(s);
                }
                return;
            }
        }
    }

    void release_stream(int index, musaStream_t s) {
        if (s == nullptr || index < 0 || index >= static_cast<int>(states_.size())) return;
        {
            DeviceGuard guard(index);
            if (musaStreamSynchronize(s) != musaSuccess) {
                (void)musaGetLastError();
            }
        }
        musaStream_t def = default_stream(index);
        std::lock_guard<std::mutex> lock(mutex_);
        auto& state = states_.at(index);
        state.active_capture_pools.erase(s);

        // Drain deferred events recorded on this stream (already synchronized).
        auto dit = state.deferred_events.find(s);
        if (dit != state.deferred_events.end()) {
            auto& q = dit->second;
            while (!q.empty()) {
                DeferredEvent item = q.front();
                q.pop_front();
                state.event_pool.push_back(item.event);
                Block* blk = item.block;
                blk->event_count--;
                if (blk->event_count == 0) {
                    if (blk->stream == s) blk->stream = def;
                    free_block_immediately_locked(state, blk);
                }
            }
            state.deferred_events.erase(dit);
        }

        // Detach stream from all active blocks.
        for (auto& kv : state.active_blocks) {
            Block* blk = kv.second;
            blk->stream_uses.erase(s);
            if (blk->stream == s) blk->stream = def;
        }

        // Rebind any free blocks in pools from destroyed stream to default stream.
        auto rebind_pool = [&](BlockPool& pool) {
            std::vector<Block*> to_rebind;
            for (Block* blk : pool.blocks) {
                if (blk->stream == s) to_rebind.push_back(blk);
            }
            for (Block* blk : to_rebind) {
                pool.blocks.erase(blk);
                blk->stream = def;
                pool.blocks.insert(blk);
            }
        };
        rebind_pool(state.small_pool);
        rebind_pool(state.large_pool);
        for (auto& kv : state.private_small_pools) rebind_pool(kv.second);
        for (auto& kv : state.private_large_pools) rebind_pool(kv.second);
    }

    uint64_t next_pool_id() {
        return next_pool_id_.fetch_add(1, std::memory_order_relaxed);
    }

    void begin_allocate_to_pool(int index, musaStream_t s, uint64_t pool_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& state = states_.at(index);
        state.active_capture_pools[s] = pool_id;
        auto& sp = state.private_small_pools[pool_id];
        sp.is_small = true;
        sp.pool_id = pool_id;
        sp.released = false;
        auto& lp = state.private_large_pools[pool_id];
        lp.is_small = false;
        lp.pool_id = pool_id;
        lp.released = false;
    }

    void end_allocate_to_pool(int index, musaStream_t s, uint64_t pool_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& state = states_.at(index);
        auto it = state.active_capture_pools.find(s);
        if (it != state.active_capture_pools.end() && it->second == pool_id) {
            state.active_capture_pools.erase(it);
        }
    }

    void release_pool(int index, uint64_t pool_id) {
        if (pool_id == 0) return;
        std::lock_guard<std::mutex> lock(mutex_);
        auto& state = states_.at(index);
        {
            StreamCaptureRelaxedGuard cap_guard;
            if (index >= 0 && index < device_count()) {
                DeviceGuard dev_guard(index);
                if (musaDeviceSynchronize() != musaSuccess) {
                    (void)musaGetLastError();
                }
            }
        }
        process_events_locked(index);
        auto release_one = [&](std::unordered_map<uint64_t, BlockPool>& map) {
            auto it = map.find(pool_id);
            if (it == map.end()) return;
            it->second.released = true;
            release_pool_segments_locked(index, it->second);
            // If no active blocks remain in this pool, erase metadata.
            bool any_live = false;
            for (auto& [addr, blk] : state.active_blocks) {
                if (blk->pool_id == pool_id && blk->is_small == it->second.is_small) {
                    any_live = true;
                    break;
                }
            }
            if (!any_live && it->second.blocks.empty()) {
                map.erase(it);
            }
        };
        release_one(state.private_small_pools);
        release_one(state.private_large_pools);
    }

    int64_t pool_use_count(int index, uint64_t pool_id) {
        if (pool_id == 0) return 0;
        std::lock_guard<std::mutex> lock(mutex_);
        const auto& state = states_.at(index);
        int64_t live = 0;
        for (const auto& [addr, blk] : state.active_blocks) {
            if (blk->pool_id == pool_id) ++live;
        }
        return live;
    }

    std::pair<int64_t, int64_t> pool_capture_stats(int index, uint64_t pool_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& state = states_.at(index);
        int64_t allocs = 0;
        int64_t blocks = 0;
        if (auto it = state.private_small_pools.find(pool_id);
            it != state.private_small_pools.end()) {
            allocs += it->second.total_allocations;
            blocks += static_cast<int64_t>(it->second.blocks.size());
        }
        if (auto it = state.private_large_pools.find(pool_id);
            it != state.private_large_pools.end()) {
            allocs += it->second.total_allocations;
            blocks += static_cast<int64_t>(it->second.blocks.size());
        }
        for (const auto& [addr, blk] : state.active_blocks) {
            if (blk->pool_id == pool_id) ++blocks;
        }
        return {allocs, blocks};
    }

    std::string memory_snapshot_json(int index) {
        std::lock_guard<std::mutex> lock(mutex_);
        process_events_locked(index);
        const auto& state = states_.at(index);
        std::ostringstream os;
        os << "{\"device\":" << index << ",\"allocated_bytes\":" << state.stats.allocated
           << ",\"reserved_bytes\":" << state.stats.reserved
           << ",\"active_bytes\":" << state.stats.active_bytes
           << ",\"inactive_split_bytes\":" << state.stats.inactive_split_bytes
           << ",\"expandable_segments\":" << (expandable_segments_.load() ? "true" : "false")
           << ",\"segments\":[";
        bool first_seg = true;
        for (Block* head : state.segments) {
            if (!first_seg) os << ",";
            first_seg = false;
            size_t total = 0;
            size_t active = 0;
            os << "{\"address\":" << reinterpret_cast<uintptr_t>(head->ptr)
               << ",\"pool_id\":" << head->pool_id
               << ",\"is_small\":" << (head->is_small ? "true" : "false")
               << ",\"is_expandable\":" << (head->expandable_seg != nullptr ? "true" : "false")
               << ",\"blocks\":[";
            bool first_blk = true;
            for (Block* b = head; b != nullptr; b = b->next) {
                if (!first_blk) os << ",";
                first_blk = false;
                total += b->size;
                if (b->allocated) active += b->size;
                os << "{\"size\":" << b->size
                   << ",\"state\":\"" << (b->allocated ? "active_allocated" : "inactive")
                   << "\"}";
            }
            os << "],\"total_size\":" << total << ",\"active_size\":" << active << "}";
        }
        os << "]}";
        return os.str();
    }

    void set_expandable_segments(bool enabled) {
        expandable_segments_.store(enabled, std::memory_order_relaxed);
    }

    bool get_expandable_segments() const {
        return expandable_segments_.load(std::memory_order_relaxed);
    }

    static CachingAllocator& instance() {
        static auto* alloc = new CachingAllocator();
        return *alloc;
    }

private:
    CachingAllocator() : expandable_segments_(env_expandable_segments_default()) {}

    static void free_segment_memory(Block* head) {
        StreamCaptureRelaxedGuard cap_guard;
        if (head->expandable_seg != nullptr) {
            head->expandable_seg->unmap_all();
            delete head->expandable_seg;
            head->expandable_seg = nullptr;
        } else {
            if (musaFree(head->ptr) != musaSuccess) {
                (void)musaGetLastError();
            }
        }
    }
    static void release(void* ctx) {
        if (ctx == nullptr) return;
        instance().free_block(static_cast<Block*>(ctx));
    }

    BlockPool& get_pool_locked(DeviceAllocatorState& state, bool is_small, uint64_t pool_id) const {
        if (pool_id == 0) return is_small ? state.small_pool : state.large_pool;
        auto& map = is_small ? state.private_small_pools : state.private_large_pools;
        auto& pool = map[pool_id];
        pool.is_small = is_small;
        pool.pool_id = pool_id;
        return pool;
    }

    static bool should_split(const Block* block, size_t size) {
        const size_t remaining = block->size - size;
        if (block->is_small) return remaining >= kMinBlockSize;
        return remaining >= kSmallSize;
    }

    musaEvent_t take_event_locked(DeviceAllocatorState& state, int index) const {
        if (!state.event_pool.empty()) {
            musaEvent_t e = state.event_pool.back();
            state.event_pool.pop_back();
            return e;
        }
        StreamCaptureRelaxedGuard cap_guard;
        DeviceGuard guard(index);
        musaEvent_t e = nullptr;
        TP_MUSA_CHECK(musaEventCreateWithFlags(&e, musaEventDisableTiming));
        return e;
    }

    void process_events_locked(int index) const {
        auto& state = states_.at(index);
        for (auto it = state.deferred_events.begin(); it != state.deferred_events.end();) {
            auto& q = it->second;
            while (!q.empty()) {
                DeferredEvent& item = q.front();
                musaError_t st = musaEventQuery(item.event);
                if (st == musaErrorNotReady) {
                    (void)musaGetLastError();
                    break;
                }
                if (st != musaSuccess) {
                    (void)musaGetLastError();
                    break;
                }
                state.event_pool.push_back(item.event);
                Block* blk = item.block;
                q.pop_front();
                blk->event_count--;
                if (blk->event_count == 0) {
                    free_block_immediately_locked(state, blk);
                }
            }
            if (q.empty()) {
                it = state.deferred_events.erase(it);
            } else {
                ++it;
            }
        }
    }

    Block* find_free_block_locked(BlockPool& pool, musaStream_t req_stream, size_t size,
                                  bool allow_cross_stream) const {
        Block key;
        key.stream = req_stream;
        key.size = size;
        key.ptr = nullptr;
        auto it = pool.blocks.lower_bound(&key);
        if (it != pool.blocks.end() && (*it)->stream == req_stream) {
            Block* found = *it;
            pool.blocks.erase(it);
            return found;
        }
        if (!allow_cross_stream) return nullptr;
        // Check if any block from an idle stream fits without blocking.
        for (auto scan = pool.blocks.begin(); scan != pool.blocks.end(); ++scan) {
            Block* cand = *scan;
            if (cand->size >= size && cand->stream != req_stream) {
                musaError_t st = musaStreamQuery(cand->stream);
                if (st == musaSuccess) {
                    pool.blocks.erase(scan);
                    cand->stream = req_stream;
                    return cand;
                }
                (void)musaGetLastError();
            }
        }
        return nullptr;
    }

    Block* alloc_block(int index, size_t size, musaStream_t req_stream) const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& state = states_.at(index);

        uint64_t pool_id = 0;
        if (auto it = state.active_capture_pools.find(req_stream);
            it != state.active_capture_pools.end()) {
            pool_id = it->second;
        }
        if (pool_id == 0) {
            process_events_locked(index);
        }
        const bool is_small = size <= kSmallSize;
        BlockPool& pool = get_pool_locked(state, is_small, pool_id);

        Block* block = find_free_block_locked(pool, req_stream, size,
                                              /*allow_cross_stream=*/(pool_id == 0));
        if (block != nullptr) {
            if (block->is_split()) {
                state.stats.inactive_split_bytes -= static_cast<int64_t>(block->size);
            }
        } else {
            const bool use_expandable =
                expandable_segments_.load(std::memory_order_relaxed) && pool_id == 0;

            // Fast VMM path 1: grow an existing expandable segment in-place at its free tail!
            if (use_expandable) {
                for (auto it = pool.blocks.begin(); it != pool.blocks.end(); ++it) {
                    Block* cand = *it;
                    if (cand->next == nullptr && cand->expandable_seg != nullptr &&
                        cand->stream == req_stream && size > cand->size) {
                        const size_t delta_need = size - cand->size;
                        const size_t delta_aligned = cand->expandable_seg->align_up(delta_need);
                        const bool within_frac =
                            (state.allowed_memory_maximum == 0 ||
                             static_cast<size_t>(state.stats.reserved) + delta_aligned <=
                                 state.allowed_memory_maximum);
                        if (within_frac && delta_aligned <= cand->expandable_seg->remaining_va()) {
                            size_t mapped = 0;
                            StreamCaptureRelaxedGuard cap_guard;
                            if (cand->expandable_seg->map_additional(delta_aligned, &mapped)) {
                                pool.blocks.erase(it);
                                if (cand->is_split()) {
                                    state.stats.inactive_split_bytes -=
                                        static_cast<int64_t>(cand->size);
                                }
                                cand->size += mapped;
                                state.stats.reserved += static_cast<int64_t>(mapped);
                                state.stats.peak_reserved =
                                    std::max(state.stats.peak_reserved, state.stats.reserved);
                                block = cand;
                                break;
                            }
                        }
                    }
                }
            }

            if (block == nullptr) {
                const size_t alloc_size = segment_alloc_size(size, is_small);
                void* ptr = nullptr;
                ExpandableSegment* exp_seg = nullptr;
                size_t actual_size = alloc_size;

                auto try_alloc = [&]() -> musaError_t {
                    StreamCaptureRelaxedGuard cap_guard;
                    if (use_expandable) {
                        if (state.allowed_memory_maximum > 0 &&
                            static_cast<size_t>(state.stats.reserved) + alloc_size >
                                state.allowed_memory_maximum) {
                            return musaErrorMemoryAllocation;
                        }
                        exp_seg = ExpandableSegment::create(index, alloc_size);
                        if (exp_seg != nullptr) {
                            ptr = reinterpret_cast<void*>(exp_seg->va_base);
                            actual_size = exp_seg->mapped_bytes;
                            return musaSuccess;
                        }
                    }
                    if (state.allowed_memory_maximum > 0 &&
                        static_cast<size_t>(state.stats.reserved) + alloc_size >
                            state.allowed_memory_maximum) {
                        return musaErrorMemoryAllocation;
                    }
                    DeviceGuard guard(index);
                    actual_size = alloc_size;
                    return musaMalloc(&ptr, alloc_size);
                };

                musaError_t status = try_alloc();
                if (status != musaSuccess) {
                    (void)musaGetLastError();
                    state.stats.num_alloc_retries++;
                    if (pool_id == 0) {
                        release_cached_segments_locked(index, /*sync_first=*/true);
                        status = try_alloc();
                    }
                    if (status != musaSuccess) {
                        state.stats.num_ooms++;
                        TP_THROW(RuntimeError, "MUSA out of memory allocating ", size,
                                 " bytes on device ", index, " (allocated=", state.stats.allocated,
                                 " bytes, reserved=", state.stats.reserved,
                                 " bytes): ", musaGetErrorName(status));
                    }
                }
                block = new Block();
                block->ptr = ptr;
                block->size = actual_size;
                block->device = index;
                block->stream = req_stream;
                block->pool_id = pool_id;
                block->is_small = is_small;
                block->expandable_seg = exp_seg;
                state.segments.insert(block);
                state.stats.segment_count++;
                state.stats.block_count++;
                state.stats.reserved += static_cast<int64_t>(actual_size);
                state.stats.peak_reserved =
                    std::max(state.stats.peak_reserved, state.stats.reserved);
            }
        }

        if (should_split(block, size)) {
            Block* remaining = new Block();
            remaining->ptr = static_cast<char*>(block->ptr) + size;
            remaining->size = block->size - size;
            remaining->device = index;
            remaining->stream = req_stream;
            remaining->pool_id = pool_id;
            remaining->is_small = is_small;
            remaining->allocated = false;
            remaining->prev = block;
            remaining->next = block->next;
            remaining->expandable_seg = block->expandable_seg;
            if (remaining->next != nullptr) remaining->next->prev = remaining;
            block->next = remaining;
            block->size = size;
            pool.blocks.insert(remaining);
            state.stats.block_count++;
            state.stats.inactive_split_bytes += static_cast<int64_t>(remaining->size);
        }

        block->allocated = true;
        block->stream = req_stream;
        block->stream_uses.clear();
        state.active_blocks[reinterpret_cast<uintptr_t>(block->ptr)] = block;
        state.stats.allocated += static_cast<int64_t>(block->size);
        state.stats.active_bytes += static_cast<int64_t>(block->size);
        state.stats.peak_allocated =
            std::max(state.stats.peak_allocated, state.stats.allocated);
        pool.total_allocations++;
        return block;
    }

    void free_block(Block* block) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& state = states_.at(block->device);
        state.active_blocks.erase(reinterpret_cast<uintptr_t>(block->ptr));
        state.stats.allocated -= static_cast<int64_t>(block->size);

        if (!block->stream_uses.empty()) {
            // Defer reuse until every recorded stream reaches this point.
            DeviceGuard guard(block->device);
            for (musaStream_t s : block->stream_uses) {
                musaEvent_t e = take_event_locked(state, block->device);
                if (musaEventRecord(e, s) == musaSuccess) {
                    block->event_count++;
                    state.deferred_events[s].push_back({e, block});
                } else {
                    (void)musaGetLastError();
                    state.event_pool.push_back(e);
                }
            }
            block->stream_uses.clear();
            if (block->event_count > 0) {
                return;
            }
        }
        free_block_immediately_locked(state, block);
    }

    void free_block_immediately_locked(DeviceAllocatorState& state, Block* block) const {
        block->allocated = false;
        state.stats.active_bytes -= static_cast<int64_t>(block->size);
        BlockPool& pool = get_pool_locked(state, block->is_small, block->pool_id);

        // Coalesce with previous free neighbor in the same segment & stream.
        if (block->prev != nullptr && !block->prev->allocated &&
            block->prev->event_count == 0 && block->prev->stream == block->stream &&
            block->prev->pool_id == block->pool_id) {
            Block* prev = block->prev;
            pool.blocks.erase(prev);
            if (prev->is_split()) {
                state.stats.inactive_split_bytes -= static_cast<int64_t>(prev->size);
            }
            prev->size += block->size;
            prev->next = block->next;
            if (prev->next != nullptr) prev->next->prev = prev;
            delete block;
            state.stats.block_count--;
            block = prev;
        }

        // Coalesce with next free neighbor in the same segment & stream.
        if (block->next != nullptr && !block->next->allocated &&
            block->next->event_count == 0 && block->next->stream == block->stream &&
            block->next->pool_id == block->pool_id) {
            Block* next = block->next;
            pool.blocks.erase(next);
            if (next->is_split()) {
                state.stats.inactive_split_bytes -= static_cast<int64_t>(next->size);
            }
            block->size += next->size;
            block->next = next->next;
            if (block->next != nullptr) block->next->prev = block;
            delete next;
            state.stats.block_count--;
        }

        if (pool.released && !block->is_split()) {
            // Whole segment of an already-released graph pool: free directly.
            DeviceGuard guard(block->device);
            free_segment_memory(block);
            state.segments.erase(block);
            state.stats.segment_count--;
            state.stats.block_count--;
            state.stats.reserved -= static_cast<int64_t>(block->size);
            delete block;
            return;
        }

        if (block->is_split()) {
            state.stats.inactive_split_bytes += static_cast<int64_t>(block->size);
        }
        pool.blocks.insert(block);
    }

    void release_pool_segments_locked(int index, BlockPool& pool) const {
        auto& state = states_.at(index);
        DeviceGuard guard(index);
        for (auto it = pool.blocks.begin(); it != pool.blocks.end();) {
            Block* block = *it;
            if (!block->is_split()) {
                it = pool.blocks.erase(it);
                free_segment_memory(block);
                state.segments.erase(block);
                state.stats.segment_count--;
                state.stats.block_count--;
                state.stats.reserved -= static_cast<int64_t>(block->size);
                delete block;
            } else {
                ++it;
            }
        }
    }

    void release_cached_segments_locked(int index, bool sync_first) const {
        auto& state = states_.at(index);
        if (state.small_pool.blocks.empty() && state.large_pool.blocks.empty() &&
            state.deferred_events.empty()) {
            return;
        }
        if (sync_first) {
            synchronize(index);
            process_events_locked(index);
        }
        release_pool_segments_locked(index, state.small_pool);
        release_pool_segments_locked(index, state.large_pool);
    }

    mutable std::mutex mutex_;
    mutable std::array<DeviceAllocatorState, kMaxDevices> states_;
    mutable std::mutex raw_mutex_;
    mutable std::unordered_map<void*, Block*> raw_blocks_;
    std::atomic<uint64_t> next_pool_id_{1};
    std::atomic<bool> expandable_segments_{false};
};

// ---------------------------------------------------------------------------
// Pinned Host Memory Allocator (musaHostAlloc + power-of-2 bucket cache)
// ---------------------------------------------------------------------------

class CachingHostAllocator final : public Allocator {
public:
    DataPtr allocate(size_t nbytes) const override {
        return allocate(nbytes, Device(DeviceType::CPU));
    }

    DataPtr allocate(size_t nbytes, const Device&) const override {
        if (nbytes == 0) return DataPtr(nullptr, nullptr, &release, Device(DeviceType::CPU));
        void* ptr = alloc_raw(nbytes);
        return DataPtr(ptr, ptr, &release, Device(DeviceType::CPU));
    }

    TP_Status allocate_stable(size_t nbytes, TP_Device, void** out_ptr, void** out_ctx,
                              TP_DeleterFn* out_deleter) const {
        try {
            if (nbytes == 0) {
                *out_ptr = nullptr;
                *out_ctx = nullptr;
                *out_deleter = nullptr;
                return TP_OK;
            }
            void* ptr = alloc_raw(nbytes);
            *out_ptr = ptr;
            *out_ctx = ptr;
            *out_deleter = &release;
            return TP_OK;
        } catch (const std::exception& e) {
            tp_stable_set_error(TP_ERR_OUT_OF_MEMORY, e.what());
            return TP_ERR_OUT_OF_MEMORY;
        } catch (...) {
            tp_stable_set_error(TP_ERR_UNKNOWN, "unknown error in musa::CachingHostAllocator");
            return TP_ERR_UNKNOWN;
        }
    }

    void* alloc_raw(size_t nbytes) const {
        if (nbytes == 0) return nullptr;
        const size_t bucket = round_host_size(nbytes);
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = free_buckets_.find(bucket);
        if (it != free_buckets_.end() && !it->second.empty()) {
            void* ptr = it->second.back();
            it->second.pop_back();
            return ptr;
        }
        void* ptr = nullptr;
        StreamCaptureRelaxedGuard cap_guard;
        musaError_t st = musaHostAlloc(&ptr, bucket, musaHostAllocDefault);
        if (st != musaSuccess) {
            (void)musaGetLastError();
            empty_cache_locked();
            TP_MUSA_CHECK(musaHostAlloc(&ptr, bucket, musaHostAllocDefault));
        }
        ranges_[reinterpret_cast<uintptr_t>(ptr)] = bucket;
        return ptr;
    }

    void free_raw(void* ptr) const {
        if (ptr == nullptr) return;
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = ranges_.find(reinterpret_cast<uintptr_t>(ptr));
        if (it == ranges_.end()) return;
        free_buckets_[it->second].push_back(ptr);
    }

    bool is_pinned(const void* ptr) const noexcept {
        if (ptr == nullptr) return false;
        std::lock_guard<std::mutex> lock(mutex_);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        auto it = ranges_.upper_bound(addr);
        if (it == ranges_.begin()) return false;
        --it;
        return addr >= it->first && addr < it->first + it->second;
    }

    void empty_cache() const {
        std::lock_guard<std::mutex> lock(mutex_);
        empty_cache_locked();
    }

    static CachingHostAllocator& instance() {
        static auto* alloc = new CachingHostAllocator();
        return *alloc;
    }

private:
    static void release(void* ctx) {
        if (ctx != nullptr) instance().free_raw(ctx);
    }

    static size_t round_host_size(size_t nbytes) {
        size_t s = 4096;
        while (s < nbytes && s < (size_t(1) << 30)) s <<= 1;
        if (s < nbytes) s = (nbytes + 4095) & ~size_t(4095);
        return s;
    }

    void empty_cache_locked() const {
        for (auto& [size, vec] : free_buckets_) {
            for (void* ptr : vec) {
                musaFreeHost(ptr);
                ranges_.erase(reinterpret_cast<uintptr_t>(ptr));
            }
            vec.clear();
        }
        free_buckets_.clear();
    }

    mutable std::mutex mutex_;
    mutable std::map<uintptr_t, size_t> ranges_;
    mutable std::unordered_map<size_t, std::vector<void*>> free_buckets_;
};

TP_Status stable_dev_alloc(void*, size_t nbytes, TP_Device device, void** out_ptr, void** out_ctx,
                           TP_DeleterFn* out_deleter) {
    return CachingAllocator::instance().allocate_stable(nbytes, device, out_ptr, out_ctx,
                                                        out_deleter);
}

TP_Status stable_pin_alloc(void*, size_t nbytes, TP_Device device, void** out_ptr, void** out_ctx,
                           TP_DeleterFn* out_deleter) {
    return CachingHostAllocator::instance().allocate_stable(nbytes, device, out_ptr, out_ctx,
                                                            out_deleter);
}

const TP_AllocatorVTable g_stable_device_allocator = {
    sizeof(TP_AllocatorVTable),
    nullptr,
    &stable_dev_alloc,
};

const TP_AllocatorVTable g_stable_pinned_allocator = {
    sizeof(TP_AllocatorVTable),
    nullptr,
    &stable_pin_alloc,
};

struct StableAllocatorRegistrar {
    StableAllocatorRegistrar() {
        (void)tp_stable_set_allocator(TP_DEVICE_PRIVATEUSE1, &g_stable_device_allocator, 1);
    }
};

[[maybe_unused]] StableAllocatorRegistrar g_register_allocator;

} // namespace

Allocator* allocator() { return &CachingAllocator::instance(); }

const TP_AllocatorVTable* stable_device_allocator_vtable() { return &g_stable_device_allocator; }

const TP_AllocatorVTable* stable_pinned_allocator_vtable() { return &g_stable_pinned_allocator; }

void* raw_alloc(size_t nbytes, int device) {
    return CachingAllocator::instance().alloc_raw_device(nbytes, device);
}

void raw_delete(void* ptr) { CachingAllocator::instance().free_raw_device(ptr); }

Allocator* pinned_host_allocator() { return &CachingHostAllocator::instance(); }

void* pinned_host_alloc(size_t nbytes) { return CachingHostAllocator::instance().alloc_raw(nbytes); }

void pinned_host_free(void* ptr) { CachingHostAllocator::instance().free_raw(ptr); }

bool is_pinned_host_ptr(const void* ptr) noexcept {
    return CachingHostAllocator::instance().is_pinned(ptr);
}

void empty_host_cache() { CachingHostAllocator::instance().empty_cache(); }

Tensor pin_memory_tensor(const Tensor& src) {
    TP_CHECK(src.device().is_cpu(), "pin_memory expects a CPU tensor, got ",
             src.device().toString());
    if (is_pinned_host_ptr(src.data_ptr())) return src;
    Tensor dense = src.contiguous();
    const size_t nbytes = static_cast<size_t>(dense.numel()) * elementSize(dense.dtype());
    Storage storage(nbytes, pinned_host_allocator(), Device(DeviceType::CPU));
    Tensor out(storage, dense.sizes().vec(), dense.dtype());
    if (nbytes > 0) std::memcpy(out.data_ptr(), dense.data_ptr(), nbytes);
    return out;
}

MemoryStats memory_stats(int index) { return CachingAllocator::instance().stats(index); }

void reset_peak_memory_stats(int index) { CachingAllocator::instance().reset_peak(index); }

void clear_sdpa_lse_cache();

void empty_cache() {
    clear_sdpa_lse_cache();
    CachingAllocator::instance().empty_cache();
}

void set_memory_fraction(int index, double fraction) {
    CachingAllocator::instance().set_memory_fraction(index, fraction);
}

double get_memory_fraction(int index) {
    return CachingAllocator::instance().get_memory_fraction(index);
}

std::string memory_snapshot_json(int index) {
    return CachingAllocator::instance().memory_snapshot_json(index);
}

void set_expandable_segments(bool enabled) {
    CachingAllocator::instance().set_expandable_segments(enabled);
}

bool get_expandable_segments() {
    return CachingAllocator::instance().get_expandable_segments();
}

bool is_vmm_supported(int index) { return probe_vmm_device(index, nullptr); }

void record_stream(const void* ptr, musaStream_t s) {
    CachingAllocator::instance().record_stream(ptr, s);
}

void release_stream(int index, musaStream_t s) {
    CachingAllocator::instance().release_stream(index, s);
}

uint64_t next_graph_pool_id() { return CachingAllocator::instance().next_pool_id(); }

void begin_allocate_to_pool(int index, musaStream_t s, uint64_t pool_id) {
    CachingAllocator::instance().begin_allocate_to_pool(index, s, pool_id);
}

void end_allocate_to_pool(int index, musaStream_t s, uint64_t pool_id) {
    CachingAllocator::instance().end_allocate_to_pool(index, s, pool_id);
}

void release_pool(int index, uint64_t pool_id) {
    CachingAllocator::instance().release_pool(index, pool_id);
}

int64_t pool_use_count(int index, uint64_t pool_id) {
    return CachingAllocator::instance().pool_use_count(index, pool_id);
}

std::pair<int64_t, int64_t> pool_capture_stats(int index, uint64_t pool_id) {
    return CachingAllocator::instance().pool_capture_stats(index, pool_id);
}

} // namespace musa
} // namespace tensorplay
