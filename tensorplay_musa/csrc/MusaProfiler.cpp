// Device timer hooks for the profiler via StableABI v1.0
// (tp_stable_register_privateuse1_timer_hooks).
// Events are pooled so per-op timing avoids driver event create/destroy churn.

#include <mutex>
#include <vector>

#include "MusaRuntime.h"
#include "tensorplay/stable/c_api.h"

namespace tensorplay {
namespace musa {
namespace {

struct EventTimerPool {
    std::mutex mutex;
    std::vector<musaEvent_t> pool;

    musaEvent_t take() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!pool.empty()) {
                musaEvent_t event = pool.back();
                pool.pop_back();
                return event;
            }
        }
        musaEvent_t event = nullptr;
        return musaEventCreate(&event) == musaSuccess ? event : nullptr;
    }

    void give_back(musaEvent_t event) {
        if (event == nullptr) return;
        std::lock_guard<std::mutex> lock(mutex);
        pool.push_back(event);
    }
};

EventTimerPool& timer_pool() {
    // Leaked on purpose: destroying events during interpreter/driver teardown
    // can race the MUSA runtime shutdown.
    static auto* pool = new EventTimerPool();
    return *pool;
}

int32_t timer_current_device(void*) {
    int index = 0;
    return musaGetDevice(&index) == musaSuccess ? index : 0;
}

void* timer_record(void*, int32_t device) {
    if (device < 0 || device >= device_count()) return nullptr;
    try {
        DeviceGuard guard(device);
        musaEvent_t event = timer_pool().take();
        if (event == nullptr) return nullptr;
        if (musaEventRecord(event, stream(device)) == musaSuccess) return event;
        timer_pool().give_back(event);
    } catch (...) {
    }
    return nullptr;
}

int32_t timer_elapsed_ms(void*, void* start, void* end, float* out_ms) {
    if (start == nullptr || end == nullptr || out_ms == nullptr) return 0;
    auto s = static_cast<musaEvent_t>(start);
    auto e = static_cast<musaEvent_t>(end);
    if (musaEventSynchronize(e) != musaSuccess) return 0;
    return musaEventElapsedTime(out_ms, s, e) == musaSuccess ? 1 : 0;
}

void timer_release(void*, void* event) {
    if (event != nullptr) timer_pool().give_back(static_cast<musaEvent_t>(event));
}

struct MusaStableTimerRegistrar {
    MusaStableTimerRegistrar() {
        static const TP_DeviceTimerVTable vtable = {
            sizeof(TP_DeviceTimerVTable),
            nullptr,
            &timer_current_device,
            &timer_record,
            &timer_elapsed_ms,
            &timer_release,
        };
        (void)tp_stable_register_privateuse1_timer_hooks(&vtable);
    }
};

[[maybe_unused]] MusaStableTimerRegistrar g_timer_registrar;

} // namespace
} // namespace musa
} // namespace tensorplay
