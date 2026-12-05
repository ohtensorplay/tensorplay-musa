// Recording a fixed sequence of device work so it replays in one call.
//
// A decode step issues the same operators on the same shapes every token, so
// the cost of issuing them is pure overhead.  The device records the work
// queued on a stream into a graph, instantiates that graph once, and then runs
// the whole sequence with a single launch.
//
// Three rules shape the implementation.
//
//   * A recording holds device work only.  Anything the host does while a
//     sequence is recorded -- running an operator on the processor, reading a
//     value back, synchronizing -- is not part of the recording, so a step
//     that falls back to the host cannot be recorded.
//   * Every buffer the recorded work touches has to stay where it is.  The
//     caller therefore keeps the values the recorded call returns alive, and
//     the allocator sets aside the blocks handed out during the recording
//     once it ends.
//   * The stream has to be idle when the recording starts, because the
//     recording does not run the work it takes in.

#include <exception>
#include <mutex>
#include <string>

#include "MusaAllocator.h"
#include "MusaRuntime.h"

namespace tensorplay {
namespace musa {
namespace {

std::mutex g_lock;
musaGraph_t g_graph = nullptr;
musaGraphExec_t g_exec = nullptr;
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

} // namespace
} // namespace musa
} // namespace tensorplay

using namespace tensorplay::musa;

extern "C" {

// Text of the failure the last capture call reported, empty when it succeeded.
const char* tp_musa_capture_last_error() { return g_message.c_str(); }

// Whether a recording is held and can be invoked.
int tp_musa_capture_ready() { return g_exec != nullptr ? 1 : 0; }

// Blocks handed out while the recording ran, and blocks it holds.
void tp_musa_capture_stats(int64_t* out) {
    out[0] = capture_allocations();
    out[1] = capture_blocks();
}

// Start recording on the current device's stream.
int tp_musa_capture_begin(int index) {
    return guarded([&] {
        std::lock_guard<std::mutex> lock(g_lock);
        TP_CHECK(g_exec == nullptr && g_graph == nullptr,
                 "a recorded sequence is held already; drop it before recording another");
        DeviceGuard guard(index);
        TP_MUSA_CHECK(musaStreamBeginCapture(stream(index), musaStreamCaptureModeRelaxed));
        set_capture_holding(true);
    });
}

// Stop recording and make the sequence invokable.
int tp_musa_capture_end(int index) {
    return guarded([&] {
        std::lock_guard<std::mutex> lock(g_lock);
        TP_CHECK(g_exec == nullptr, "a recorded sequence is held already");
        musaGraph_t graph = nullptr;
        {
            DeviceGuard guard(index);
            const musaError_t status = musaStreamEndCapture(stream(index), &graph);
            set_capture_holding(false);
            TP_MUSA_CHECK(status);
        }
        TP_CHECK(graph != nullptr,
                 "the device discarded the recording; a recorded sequence has to hold "
                 "device work only, and the step must not allocate");
        freeze_capture_blocks();
        musaGraphExec_t exec = nullptr;
        {
            DeviceGuard guard(index);
            TP_MUSA_CHECK(musaGraphInstantiate(&exec, graph, 0));
        }
        g_graph = graph;
        g_exec = exec;
    });
}

// Queue one run of the recorded sequence.
int tp_musa_capture_invoke(int index) {
    return guarded([&] {
        std::lock_guard<std::mutex> lock(g_lock);
        TP_CHECK(g_exec != nullptr, "nothing has been recorded yet");
        DeviceGuard guard(index);
        TP_MUSA_CHECK(musaGraphLaunch(g_exec, stream(index)));
    });
}

// Drop the recording and return the blocks it held.
int tp_musa_capture_reset() {
    return guarded([&] {
        std::lock_guard<std::mutex> lock(g_lock);
        if (g_exec != nullptr) {
            musaGraphExecDestroy(g_exec);
            g_exec = nullptr;
        }
        if (g_graph != nullptr) {
            musaGraphDestroy(g_graph);
            g_graph = nullptr;
        }
        drop_capture_blocks();
    });
}

} // extern "C"