// Device time for the profiler: an event recorded on the device's stream
// before and after each operation (see DeviceTimerHooks in Profiler.h).
// tensorplay.profiler.profile(activities=[ProfilerActivity.PrivateUse1]) or
// profile(use_device="musa") then reports per-operation MUSA time.
//
// Events are pooled: a session records two per operation, and creating one is
// a driver call the dispatch path should not pay for each time.

#include <mutex>
#include <vector>

#include "MusaRuntime.h"
#include "Profiler.h"

namespace tensorplay {
namespace musa {

namespace {

class EventTimer final : public prof::DeviceTimerHooks {
public:
    int current_device() const override {
        int index = 0;
        return musaGetDevice(&index) == musaSuccess ? index : 0;
    }

    void* record(int device) const override {
        if (device < 0 || device >= device_count()) return nullptr;
        DeviceGuard guard(device);
        musaEvent_t event = take();
        if (event == nullptr) return nullptr;
        if (musaEventRecord(event, stream(device)) == musaSuccess) return event;
        give_back(event);
        return nullptr;
    }

    bool elapsed_ms(void* start, void* end, float* ms) const override {
        auto s = static_cast<musaEvent_t>(start);
        auto e = static_cast<musaEvent_t>(end);
        if (musaEventSynchronize(e) != musaSuccess) return false;
        return musaEventElapsedTime(ms, s, e) == musaSuccess;
    }

    void release(void* event) const override {
        if (event != nullptr) give_back(static_cast<musaEvent_t>(event));
    }

private:
    musaEvent_t take() const {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!pool_.empty()) {
                musaEvent_t event = pool_.back();
                pool_.pop_back();
                return event;
            }
        }
        musaEvent_t event = nullptr;
        return musaEventCreate(&event) == musaSuccess ? event : nullptr;
    }

    void give_back(musaEvent_t event) const {
        std::lock_guard<std::mutex> lock(mutex_);
        pool_.push_back(event);
    }

    mutable std::mutex mutex_;
    mutable std::vector<musaEvent_t> pool_;
};

// Leaked with the pool: an event must not be destroyed while the driver is
// tearing down at exit.
[[maybe_unused]] const EventTimer* const timer = [] {
    auto* t = new EventTimer;
    prof::register_privateuse1_timer_hooks(t);
    return t;
}();

} // namespace

} // namespace musa
} // namespace tensorplay