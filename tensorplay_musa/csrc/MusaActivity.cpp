// Kernel-level device tracing for the profiler through MUPTI (see
// DeviceActivityHooks in Profiler.h): the kernels, copies and fills MUSA ran
// during a session, each joined to the operation that launched it.
//
// libmupti is opened at the first traced session, so the backend loads and
// runs without it; a session then reports per-operation device time only.
//
// Join: every operation dispatched to the device pushes its record slot as a
// CUSTOM0 external correlation id.  MUPTI emits an external-correlation record
// pairing that id with the driver correlation id of each API call made
// meanwhile, and the kernel/copy/fill records carry the same driver
// correlation id.

#include <dlfcn.h>

#include <chrono>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <mupti_activity.h>

#include "MusaRuntime.h"
#include "Profiler.h"

namespace tensorplay {
namespace musa {

namespace {

constexpr size_t kBufferBytes = size_t(8) << 20;
constexpr size_t kBufferAlign = 64;

struct Api {
    decltype(&muptiActivityEnable) enable = nullptr;
    decltype(&muptiActivityDisable) disable = nullptr;
    decltype(&muptiActivityRegisterCallbacks) register_callbacks = nullptr;
    decltype(&muptiActivityGetNextRecord) next_record = nullptr;
    decltype(&muptiActivityFlushAll) flush_all = nullptr;
    decltype(&muptiActivityPushExternalCorrelationId) push = nullptr;
    decltype(&muptiActivityPopExternalCorrelationId) pop = nullptr;
    decltype(&muptiGetTimestamp) timestamp = nullptr;
    decltype(&muptiGetResultString) result_string = nullptr;
    decltype(&muptiFinalize) finalize = nullptr;
};

// Buffers MUPTI filled, with their valid sizes.
std::mutex buffers_mutex;
std::vector<std::pair<uint8_t*, size_t>> completed;

void buffer_requested(uint8_t** buffer, size_t* size, size_t* max_records) {
    *buffer = static_cast<uint8_t*>(std::aligned_alloc(kBufferAlign, kBufferBytes));
    *size = *buffer ? kBufferBytes : 0;
    *max_records = 0;
}

void buffer_completed(MUcontext, uint32_t, uint8_t* buffer, size_t, size_t valid) {
    std::lock_guard<std::mutex> lock(buffers_mutex);
    completed.emplace_back(buffer, valid);
}

uint64_t steady_ns() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count());
}

const MUpti_ActivityKind kKinds[] = {
    MUPTI_ACTIVITY_KIND_KERNEL, MUPTI_ACTIVITY_KIND_MEMCPY, MUPTI_ACTIVITY_KIND_MEMSET,
    // Driver calls are what external-correlation records are made for.
    MUPTI_ACTIVITY_KIND_DRIVER, MUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION};

const char* copy_name(uint8_t kind) {
    switch (kind) {
        case MUPTI_ACTIVITY_MEMCPY_KIND_HTOD: return "Memcpy HtoD";
        case MUPTI_ACTIVITY_MEMCPY_KIND_DTOH: return "Memcpy DtoH";
        case MUPTI_ACTIVITY_MEMCPY_KIND_DTOD: return "Memcpy DtoD";
        default: return "Memcpy";
    }
}

class MuptiCollector final : public prof::DeviceActivityHooks {
public:
    bool start() override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!load()) return false;
        names_.clear();
        {
            std::lock_guard<std::mutex> b(buffers_mutex);
            for (auto& entry : completed) std::free(entry.first);
            completed.clear();
        }
        // Map the collector's clock onto the steady clock op events use.
        const uint64_t before = steady_ns();
        uint64_t device_now = 0;
        if (api_.timestamp(&device_now) != MUPTI_SUCCESS) {
            error_ = "reading the MUPTI timestamp";
            return false;
        }
        const uint64_t after = steady_ns();
        offset_ = static_cast<int64_t>(before + (after - before) / 2) -
                  static_cast<int64_t>(device_now);
        for (MUpti_ActivityKind kind : kKinds) {
            const MUptiResult r = api_.enable(kind);
            if (r != MUPTI_SUCCESS) {
                error_ = std::string("enabling activity kind ") + std::to_string(kind) + ": " +
                         describe(r);
                for (MUpti_ActivityKind k : kKinds) api_.disable(k);
                return false;
            }
        }
        return true;
    }

    void stop_and_collect(std::vector<prof::GpuActivity>& out) override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!loaded_) return;
        // A kernel's record is only complete once the device has run it, and
        // the session stops as soon as the last launch returned.  Drain the
        // queue first, then ask for the records still in flight: only the
        // forced flush hands those over.
        for (int device = 0; device < device_count(); ++device) {
            try {
                synchronize(device);
            } catch (...) {
            }
        }
        api_.flush_all(MUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
        for (MUpti_ActivityKind kind : kKinds) api_.disable(kind);
        std::vector<std::pair<uint8_t*, size_t>> buffers;
        {
            std::lock_guard<std::mutex> b(buffers_mutex);
            buffers.swap(completed);
        }
        std::unordered_map<uint64_t, uint64_t> external;  // correlation -> slot
        const size_t first = out.size();
        std::vector<uint64_t> correlations;
        for (const auto& [buffer, valid] : buffers) {
            MUpti_Activity* record = nullptr;
            while (api_.next_record(buffer, valid, &record) == MUPTI_SUCCESS) {
                switch (record->kind) {
                    case MUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION: {
                        auto* r = reinterpret_cast<MUpti_ActivityExternalCorrelation*>(record);
                        if (r->externalKind == MUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0) {
                            // The record is packed, so its fields cannot be
                            // bound to references; copy them out first.
                            const uint32_t correlation = r->correlationId;
                            const uint64_t external_id = r->externalId;
                            external.emplace(correlation, external_id);
                        }
                        break;
                    }
                    case MUPTI_ACTIVITY_KIND_KERNEL:
                    case MUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
                        // The driver reports a kernel launched on a stream as a
                        // concurrent-kernel record even when kernel activity
                        // was the kind enabled; both spellings carry the same
                        // record layout.
                        auto* r = reinterpret_cast<MUpti_ActivityKernel6*>(record);
                        names_.emplace_back(r->name ? r->name : "kernel");
                        const uint64_t correlation = r->correlationId;
                        out.push_back(make(names_.back().c_str(), 'k', r->start, r->end,
                                           r->deviceId, r->streamId, 0));
                        correlations.push_back(correlation);
                        break;
                    }
                    case MUPTI_ACTIVITY_KIND_MEMCPY: {
                        auto* r = reinterpret_cast<MUpti_ActivityMemcpy*>(record);
                        const uint64_t correlation = r->correlationId;
                        const uint8_t copy_kind = r->copyKind;
                        out.push_back(make(copy_name(copy_kind), 'm', r->start, r->end,
                                           r->deviceId, r->streamId, r->bytes));
                        out.back().copy_kind = copy_kind;
                        correlations.push_back(correlation);
                        break;
                    }
                    case MUPTI_ACTIVITY_KIND_MEMSET: {
                        auto* r = reinterpret_cast<MUpti_ActivityMemset*>(record);
                        const uint64_t correlation = r->correlationId;
                        out.push_back(make("Memset", 's', r->start, r->end, r->deviceId,
                                           r->streamId, r->bytes));
                        correlations.push_back(correlation);
                        break;
                    }
                    default:
                        break;
                }
            }
            std::free(buffer);
        }
        for (size_t i = first; i < out.size(); ++i) {
            const uint64_t correlation = correlations[i - first];
            out[i].correlation = static_cast<uint32_t>(correlation);
            auto it = external.find(correlation);
            if (it != external.end()) out[i].external_id = it->second;
        }
    }

    void push_external_id(uint64_t id) override {
        if (loaded_) api_.push(MUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, id);
    }

    void pop_external_id() override {
        uint64_t last = 0;
        if (loaded_) api_.pop(MUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, &last);
    }

    std::string last_error() const override { return error_; }

    void shutdown() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (loaded_ && api_.finalize != nullptr) {
            api_.finalize();
            loaded_ = false;
        }
    }

private:
    bool load() {
        if (loaded_) return true;
        if (!error_.empty()) return false;
        void* lib = dlopen("libmupti.so", RTLD_NOW | RTLD_LOCAL);
        if (lib == nullptr) {
            const char* e = dlerror();
            error_ = std::string("libmupti.so not loadable: ") + (e ? e : "unknown");
            return false;
        }
        bool ok = true;
        auto bind = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib, name));
            if (fn == nullptr) {
                ok = false;
                error_ = std::string("libmupti.so lacks ") + name;
            }
        };
        bind(api_.enable, "muptiActivityEnable");
        bind(api_.disable, "muptiActivityDisable");
        bind(api_.register_callbacks, "muptiActivityRegisterCallbacks");
        bind(api_.next_record, "muptiActivityGetNextRecord");
        bind(api_.flush_all, "muptiActivityFlushAll");
        bind(api_.push, "muptiActivityPushExternalCorrelationId");
        bind(api_.pop, "muptiActivityPopExternalCorrelationId");
        bind(api_.timestamp, "muptiGetTimestamp");
        bind(api_.result_string, "muptiGetResultString");
        api_.finalize =
            reinterpret_cast<decltype(&muptiFinalize)>(dlsym(lib, "muptiFinalize"));
        if (!ok) return false;
        const MUptiResult r = api_.register_callbacks(buffer_requested, buffer_completed);
        if (r != MUPTI_SUCCESS) {
            error_ = "registering MUPTI callbacks: " + describe(r);
            return false;
        }
        loaded_ = true;
        return true;
    }

    std::string describe(MUptiResult r) const {
        const char* text = nullptr;
        if (api_.result_string) api_.result_string(r, &text);
        return text ? text : std::to_string(static_cast<int>(r));
    }

    prof::GpuActivity make(const char* name, char kind, uint64_t start, uint64_t end,
                           uint64_t device, uint64_t queue, uint64_t bytes) const {
        prof::GpuActivity a{};
        a.name = name;
        a.kind = kind;
        a.start_ns = static_cast<uint64_t>(static_cast<int64_t>(start) + offset_);
        a.end_ns = static_cast<uint64_t>(static_cast<int64_t>(end) + offset_);
        a.external_id = prof::GpuActivity::kNoExt;
        a.device = static_cast<int32_t>(device);
        a.stream = static_cast<int32_t>(queue);
        a.bytes = bytes;
        return a;
    }

    std::mutex mutex_;
    Api api_;
    bool loaded_ = false;
    std::string error_;
    int64_t offset_ = 0;
    std::deque<std::string> names_;  // kernel names, valid until the next start
};

MuptiCollector* collector_instance() {
    static auto* c = new MuptiCollector;
    return c;
}

[[maybe_unused]] const bool registered = [] {
    prof::register_privateuse1_activity_hooks(collector_instance());
    return true;
}();

} // namespace

} // namespace musa
} // namespace tensorplay

extern "C" void tp_musa_activity_shutdown() {
    tensorplay::musa::collector_instance()->shutdown();
}