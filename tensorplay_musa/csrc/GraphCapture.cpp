// Multi-graph MUSA Graph capture and replay with per-graph or shared private
// allocator memory pools.

#include <cstdint>
#include <exception>
#include <mutex>
#include <string>

#include "MusaAllocator.h"
#include "MusaRuntime.h"

namespace tensorplay {
namespace musa {
namespace {

struct GraphInstance {
    std::mutex lock;
    musaGraph_t graph = nullptr;
    musaGraphExec_t exec = nullptr;
    int device = 0;
    musaStream_t capture_stream = nullptr;
    uint64_t pool_id = 0;
    bool owns_pool = false;
    bool capturing = false;
};

thread_local std::string g_message;

template <typename Body>
int guarded(const Body& body) {
    try {
        body();
        return 0;
    } catch (const std::exception& error) {
        g_message = error.what();
        return -1;
    }
}

GraphInstance& legacy_instance() {
    static auto* inst = new GraphInstance();
    return *inst;
}

void reset_instance(GraphInstance* g) {
    std::lock_guard<std::mutex> lock(g->lock);
    if (g->capturing && g->capture_stream != nullptr) {
        DeviceGuard guard(g->device);
        musaGraph_t discarded = nullptr;
        musaStreamEndCapture(g->capture_stream, &discarded);
        if (discarded != nullptr) musaGraphDestroy(discarded);
        end_allocate_to_pool(g->device, g->capture_stream, g->pool_id);
        g->capturing = false;
    }
    if (g->exec != nullptr) {
        musaGraphExecDestroy(g->exec);
        g->exec = nullptr;
    }
    if (g->graph != nullptr) {
        musaGraphDestroy(g->graph);
        g->graph = nullptr;
    }
    if (g->owns_pool && g->pool_id != 0) {
        release_pool(g->device, g->pool_id);
    }
    g->pool_id = 0;
    g->owns_pool = false;
    g->capture_stream = nullptr;
}

} // namespace
} // namespace musa
} // namespace tensorplay

using namespace tensorplay::musa;

extern "C" {

const char* tp_musa_capture_last_error() { return g_message.c_str(); }

uint64_t tp_musa_graph_pool_handle() { return next_graph_pool_id(); }

void* tp_musa_graph_create() { return new GraphInstance(); }

void tp_musa_graph_destroy(void* handle) {
    if (handle == nullptr) return;
    auto* g = static_cast<GraphInstance*>(handle);
    reset_instance(g);
    delete g;
}

int tp_musa_graph_ready(void* handle) {
    if (handle == nullptr) return 0;
    auto* g = static_cast<GraphInstance*>(handle);
    std::lock_guard<std::mutex> lock(g->lock);
    return g->exec != nullptr ? 1 : 0;
}

uint64_t tp_musa_graph_pool(void* handle) {
    if (handle == nullptr) return 0;
    auto* g = static_cast<GraphInstance*>(handle);
    std::lock_guard<std::mutex> lock(g->lock);
    return g->pool_id;
}

void tp_musa_graph_stats(void* handle, int64_t* out) {
    out[0] = 0;
    out[1] = 0;
    if (handle == nullptr) return;
    auto* g = static_cast<GraphInstance*>(handle);
    std::lock_guard<std::mutex> lock(g->lock);
    if (g->pool_id == 0) return;
    auto [allocs, blocks] = pool_capture_stats(g->device, g->pool_id);
    out[0] = allocs;
    out[1] = blocks;
}

int tp_musa_graph_capture_begin(void* handle, int index, void* raw_stream, uint64_t pool_id,
                                int mode) {
    return guarded([&] {
        TP_CHECK(handle != nullptr, "null MUSA graph handle");
        auto* g = static_cast<GraphInstance*>(handle);
        std::lock_guard<std::mutex> lock(g->lock);
        TP_CHECK(g->exec == nullptr && g->graph == nullptr && !g->capturing,
                 "this MUSA graph already holds a recording; call reset() first");
        musaStream_t s =
            raw_stream != nullptr ? static_cast<musaStream_t>(raw_stream) : stream(index);
        uint64_t effective_pool = pool_id != 0 ? pool_id : next_graph_pool_id();
        bool owns = (pool_id == 0);
        musaStreamCaptureMode cap_mode = musaStreamCaptureModeRelaxed;
        if (mode == 0) cap_mode = musaStreamCaptureModeGlobal;
        else if (mode == 1) cap_mode = musaStreamCaptureModeThreadLocal;

        DeviceGuard guard(index);
        begin_allocate_to_pool(index, s, effective_pool);
        musaError_t st = musaStreamBeginCapture(s, cap_mode);
        if (st != musaSuccess) {
            end_allocate_to_pool(index, s, effective_pool);
            if (owns) release_pool(index, effective_pool);
            TP_MUSA_CHECK(st);
        }
        g->device = index;
        g->capture_stream = s;
        g->pool_id = effective_pool;
        g->owns_pool = owns;
        g->capturing = true;
    });
}

int tp_musa_graph_capture_end(void* handle) {
    return guarded([&] {
        TP_CHECK(handle != nullptr, "null MUSA graph handle");
        auto* g = static_cast<GraphInstance*>(handle);
        std::lock_guard<std::mutex> lock(g->lock);
        TP_CHECK(g->capturing, "this MUSA graph is not currently capturing");
        musaGraph_t graph = nullptr;
        {
            DeviceGuard guard(g->device);
            const musaError_t st = musaStreamEndCapture(g->capture_stream, &graph);
            end_allocate_to_pool(g->device, g->capture_stream, g->pool_id);
            g->capturing = false;
            TP_MUSA_CHECK(st);
        }
        TP_CHECK(graph != nullptr,
                 "the device discarded the recording; a recorded sequence must hold "
                 "device work only");
        musaGraphExec_t exec = nullptr;
        {
            DeviceGuard guard(g->device);
            musaError_t st = musaGraphInstantiate(&exec, graph, 0);
            if (st != musaSuccess) {
                musaGraphDestroy(graph);
                TP_MUSA_CHECK(st);
            }
        }
        g->graph = graph;
        g->exec = exec;
    });
}

int tp_musa_graph_replay(void* handle, void* raw_stream) {
    return guarded([&] {
        TP_CHECK(handle != nullptr, "null MUSA graph handle");
        auto* g = static_cast<GraphInstance*>(handle);
        std::lock_guard<std::mutex> lock(g->lock);
        TP_CHECK(g->exec != nullptr, "nothing has been recorded yet");
        DeviceGuard guard(g->device);
        musaStream_t s =
            raw_stream != nullptr ? static_cast<musaStream_t>(raw_stream) : stream(g->device);
        TP_MUSA_CHECK(musaGraphLaunch(g->exec, s));
    });
}

int tp_musa_graph_reset(void* handle) {
    return guarded([&] {
        if (handle == nullptr) return;
        reset_instance(static_cast<GraphInstance*>(handle));
    });
}

// Legacy single-graph C ABI kept for backward compatibility.
int tp_musa_capture_ready() { return tp_musa_graph_ready(&legacy_instance()); }
void tp_musa_capture_stats(int64_t* out) { tp_musa_graph_stats(&legacy_instance(), out); }
int tp_musa_capture_begin(int index) {
    return tp_musa_graph_capture_begin(&legacy_instance(), index, nullptr, 0, 2);
}
int tp_musa_capture_end(int index) {
    (void)index;
    return tp_musa_graph_capture_end(&legacy_instance());
}
int tp_musa_capture_invoke(int index) {
    (void)index;
    return tp_musa_graph_replay(&legacy_instance(), nullptr);
}
int tp_musa_capture_reset() { return tp_musa_graph_reset(&legacy_instance()); }

} // extern "C"
