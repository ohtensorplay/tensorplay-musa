// Production collective communication for the MUSA device backend via MCCL.
//
// Features:
//   - Dedicated per-device high-priority communication stream for compute/comm
//     overlap (ordered with the caller's active stream via MUSA events).
//   - Automatic CachingAllocator ``record_stream`` lifetime tracking for all
//     send/recv device buffers used on the communication stream.
//   - Full dtype support including BF16 (``mcclBfloat16``), FP16/FP32/FP64,
//     and signed/unsigned integers (Int8/UInt8/Int32/UInt32/Int64/UInt64).
//   - Watchdog async error inspection (``mcclCommGetAsyncError``).

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

#include <mccl.h>

#include "MusaAllocator.h"
#include "MusaRuntime.h"

namespace tensorplay {
namespace musa {
namespace {

constexpr int kMaxDevices = 64;

thread_local std::string g_last_error;

void set_last_error(const char* message) {
    g_last_error = message == nullptr ? std::string() : std::string(message);
}

// Per-device dedicated communication stream (high priority, non-blocking).
musaStream_t comm_stream(int device) {
    static std::mutex mu;
    static std::array<musaStream_t, kMaxDevices> streams{};
    if (device < 0 || device >= kMaxDevices) return stream(device);
    std::lock_guard<std::mutex> lock(mu);
    if (streams[device] == nullptr) {
        DeviceGuard guard(device);
        int least_prio = 0, greatest_prio = 0;
        if (musaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == musaSuccess) {
            if (musaStreamCreateWithPriority(&streams[device], musaStreamNonBlocking,
                                             greatest_prio) != musaSuccess) {
                TP_MUSA_CHECK(
                    musaStreamCreateWithFlags(&streams[device], musaStreamNonBlocking));
            }
        } else {
            TP_MUSA_CHECK(musaStreamCreateWithFlags(&streams[device], musaStreamNonBlocking));
        }
    }
    return streams[device];
}

// Ensure ``comm_stream(device)`` waits for all prior compute queued on the
// caller's active stream for ``device`` without stalling the host.
void sync_compute_to_comm(int device) {
    musaStream_t compute = stream(device);
    musaStream_t comm = comm_stream(device);
    if (compute == comm) return;
    DeviceGuard guard(device);
    musaEvent_t ev = nullptr;
    TP_MUSA_CHECK(musaEventCreateWithFlags(&ev, musaEventDisableTiming));
    TP_MUSA_CHECK(musaEventRecord(ev, compute));
    TP_MUSA_CHECK(musaStreamWaitEvent(comm, ev, 0));
    musaEventDestroy(ev);
}

void track_comm_buffer(const void* ptr, int device) {
    if (ptr != nullptr) {
        record_stream(ptr, comm_stream(device));
    }
}

bool mccl_data_type(int code, mcclDataType_t* out) {
    switch (code) {
        case 0: *out = mcclUint8; return true;
        case 1: *out = mcclInt32; return true;
        case 2: *out = mcclInt64; return true;
        case 3: *out = mcclFloat16; return true;
        case 4: *out = mcclFloat32; return true;
        case 5: *out = mcclFloat64; return true;
#if defined(MARCH_TYPE) && (MARCH_TYPE >= 220)
        case 6: *out = mcclBfloat16; return true;
#endif
        case 7: *out = mcclInt8; return true;
        case 8: *out = mcclUint32; return true;
        case 9: *out = mcclUint64; return true;
        default: return false;
    }
}

bool mccl_reduce_op(int code, mcclRedOp_t* out) {
    switch (code) {
        case 0: *out = mcclSum; return true;
        case 1: *out = mcclProd; return true;
        case 2: *out = mcclMax; return true;
        case 3: *out = mcclMin; return true;
        default: return false;
    }
}

void check(mcclResult_t status, const char* what) {
    TP_CHECK(status == mcclSuccess, "MCCL error: ", status, " (", what, ")");
}

mcclComm_t as_comm(void* handle) {
    TP_CHECK(handle != nullptr, "MCCL: null communicator handle");
    return static_cast<mcclComm_t>(handle);
}

} // namespace

extern "C" {

const char* tp_musa_mccl_last_error() { return g_last_error.c_str(); }

int tp_musa_mccl_unique_id_bytes() { return static_cast<int>(sizeof(mcclUniqueId)); }

int tp_musa_mccl_get_unique_id(void* out) {
    try {
        TP_CHECK(out != nullptr, "MCCL: null unique identifier buffer");
        DeviceGuard guard(current_device());
        check(mcclGetUniqueId(static_cast<mcclUniqueId*>(out)), "getUniqueId");
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

int tp_musa_mccl_comm_init(int rank, int nranks, const void* id, void** comm_out) {
    try {
        TP_CHECK(comm_out != nullptr, "MCCL: null output communicator");
        TP_CHECK(rank >= 0 && rank < nranks, "MCCL: rank ", rank, " out of [0, ", nranks, ")");
        TP_CHECK(id != nullptr, "MCCL: null unique identifier");
        mcclUniqueId unique;
        for (int i = 0; i < static_cast<int>(sizeof(mcclUniqueId)); ++i) {
            unique.internal[i] = static_cast<const char*>(id)[i];
        }
        mcclComm_t comm = nullptr;
        check(mcclCommInitRank(&comm, nranks, unique, rank), "commInitRank");
        *comm_out = comm;
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

int tp_musa_mccl_comm_destroy(void* handle) {
    try {
        check(mcclCommDestroy(as_comm(handle)), "commDestroy");
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

int tp_musa_mccl_comm_abort(void* handle) {
    try {
        check(mcclCommAbort(as_comm(handle)), "commAbort");
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

int tp_musa_mccl_comm_get_async_error(void* handle) {
    try {
        mcclResult_t async_err = mcclSuccess;
        check(mcclCommGetAsyncError(as_comm(handle), &async_err), "commGetAsyncError");
        if (async_err != mcclSuccess) {
            set_last_error("MCCL asynchronous communicator error");
            return -static_cast<int>(async_err);
        }
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

int tp_musa_mccl_comm_rank(void* handle, int* rank_out) {
    try {
        check(mcclCommUserRank(as_comm(handle), rank_out), "commUserRank");
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

int tp_musa_mccl_comm_count(void* handle, int* count_out) {
    try {
        check(mcclCommCount(as_comm(handle), count_out), "commCount");
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

void* tp_musa_mccl_comm_stream(int device) {
    try {
        return comm_stream(device);
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return nullptr;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return nullptr;
    }
}

// Record a completion event on ``comm_stream(device)`` for async overlap.
void* tp_musa_mccl_record_done(int device) {
    try {
        DeviceGuard guard(device);
        musaEvent_t ev = nullptr;
        TP_MUSA_CHECK(musaEventCreateWithFlags(&ev, musaEventDisableTiming));
        TP_MUSA_CHECK(musaEventRecord(ev, comm_stream(device)));
        return ev;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return nullptr;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return nullptr;
    }
}

// Make the caller's active compute stream wait on a comm completion event (GPU-side).
int tp_musa_mccl_wait_on_compute_stream(int device, void* event_handle) {
    try {
        if (event_handle == nullptr) return 0;
        DeviceGuard guard(device);
        TP_MUSA_CHECK(musaStreamWaitEvent(stream(device), static_cast<musaEvent_t>(event_handle), 0));
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

int tp_musa_mccl_event_query(void* event_handle) {
    try {
        if (event_handle == nullptr) return 1;
        const musaError_t st = musaEventQuery(static_cast<musaEvent_t>(event_handle));
        if (st == musaSuccess) return 1;
        if (st == musaErrorNotReady) return 0;
        TP_MUSA_CHECK(st);
        return -1;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

int tp_musa_mccl_event_sync(void* event_handle) {
    try {
        if (event_handle == nullptr) return 0;
        TP_MUSA_CHECK(musaEventSynchronize(static_cast<musaEvent_t>(event_handle)));
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

void tp_musa_mccl_event_destroy(void* event_handle) {
    if (event_handle != nullptr) {
        musaEventDestroy(static_cast<musaEvent_t>(event_handle));
    }
}

int tp_musa_mccl_all_reduce(const void* send, void* recv, size_t count, int dtype, int op,
                            int device, void* handle) {
    try {
        mcclDataType_t type;
        mcclRedOp_t reduce;
        TP_CHECK(mccl_data_type(dtype, &type), "MCCL: unsupported data type code ", dtype);
        TP_CHECK(mccl_reduce_op(op, &reduce), "MCCL: unsupported reduction code ", op);
        DeviceGuard guard(device);
        sync_compute_to_comm(device);
        track_comm_buffer(send, device);
        track_comm_buffer(recv, device);
        check(mcclAllReduce(send, recv, count, type, reduce, as_comm(handle), comm_stream(device)),
              "allReduce");
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

int tp_musa_mccl_broadcast(const void* send, void* recv, size_t count, int dtype, int root,
                           int device, void* handle) {
    try {
        mcclDataType_t type;
        TP_CHECK(mccl_data_type(dtype, &type), "MCCL: unsupported data type code ", dtype);
        DeviceGuard guard(device);
        sync_compute_to_comm(device);
        track_comm_buffer(send, device);
        track_comm_buffer(recv, device);
        check(mcclBroadcast(send, recv, count, type, root, as_comm(handle), comm_stream(device)),
              "broadcast");
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

int tp_musa_mccl_reduce(const void* send, void* recv, size_t count, int dtype, int op, int root,
                        int device, void* handle) {
    try {
        mcclDataType_t type;
        mcclRedOp_t reduce;
        TP_CHECK(mccl_data_type(dtype, &type), "MCCL: unsupported data type code ", dtype);
        TP_CHECK(mccl_reduce_op(op, &reduce), "MCCL: unsupported reduction code ", op);
        DeviceGuard guard(device);
        sync_compute_to_comm(device);
        track_comm_buffer(send, device);
        track_comm_buffer(recv, device);
        check(mcclReduce(send, recv, count, type, reduce, root, as_comm(handle),
                         comm_stream(device)),
              "reduce");
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

int tp_musa_mccl_all_gather(const void* send, void* recv, size_t count, int dtype, int device,
                            void* handle) {
    try {
        mcclDataType_t type;
        TP_CHECK(mccl_data_type(dtype, &type), "MCCL: unsupported data type code ", dtype);
        DeviceGuard guard(device);
        sync_compute_to_comm(device);
        track_comm_buffer(send, device);
        track_comm_buffer(recv, device);
        check(mcclAllGather(send, recv, count, type, as_comm(handle), comm_stream(device)),
              "allGather");
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

int tp_musa_mccl_reduce_scatter(const void* send, void* recv, size_t count, int dtype, int op,
                                int device, void* handle) {
    try {
        mcclDataType_t type;
        mcclRedOp_t reduce;
        TP_CHECK(mccl_data_type(dtype, &type), "MCCL: unsupported data type code ", dtype);
        TP_CHECK(mccl_reduce_op(op, &reduce), "MCCL: unsupported reduction code ", op);
        DeviceGuard guard(device);
        sync_compute_to_comm(device);
        track_comm_buffer(send, device);
        track_comm_buffer(recv, device);
        check(mcclReduceScatter(send, recv, count, type, reduce, as_comm(handle),
                                comm_stream(device)),
              "reduceScatter");
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

int tp_musa_mccl_send(const void* buffer, size_t count, int dtype, int peer, int device,
                      void* handle) {
    try {
        mcclDataType_t type;
        TP_CHECK(mccl_data_type(dtype, &type), "MCCL: unsupported data type code ", dtype);
        DeviceGuard guard(device);
        sync_compute_to_comm(device);
        track_comm_buffer(buffer, device);
        check(mcclSend(buffer, count, type, peer, as_comm(handle), comm_stream(device)), "send");
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

int tp_musa_mccl_recv(void* buffer, size_t count, int dtype, int peer, int device, void* handle) {
    try {
        mcclDataType_t type;
        TP_CHECK(mccl_data_type(dtype, &type), "MCCL: unsupported data type code ", dtype);
        DeviceGuard guard(device);
        sync_compute_to_comm(device);
        track_comm_buffer(buffer, device);
        check(mcclRecv(buffer, count, type, peer, as_comm(handle), comm_stream(device)), "recv");
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

int tp_musa_mccl_group_start() {
    try {
        check(mcclGroupStart(), "groupStart");
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

int tp_musa_mccl_group_end() {
    try {
        check(mcclGroupEnd(), "groupEnd");
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

int tp_musa_mccl_synchronize(int device) {
    try {
        DeviceGuard guard(device);
        TP_MUSA_CHECK(musaStreamSynchronize(comm_stream(device)));
        synchronize_current_stream(device);
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

int tp_musa_mccl_stream_idle(int device) {
    try {
        DeviceGuard guard(device);
        const musaError_t status = musaStreamQuery(comm_stream(device));
        if (status == musaSuccess) return 1;
        if (status == musaErrorNotReady) return 0;
        TP_MUSA_CHECK(status);
        return -1;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

int tp_musa_mccl_all_reduce_premul_sum(const void* sendbuf, void* recvbuf, size_t count,
                                       int dtype_code, double factor, int device, void* comm_handle) {
    try {
        mcclDataType_t dtype{};
        TP_CHECK(mccl_data_type(dtype_code, &dtype), "MCCL: unsupported dtype code ", dtype_code);
        mcclComm_t comm = as_comm(comm_handle);
        DeviceGuard guard(device);
        sync_compute_to_comm(device);
        track_comm_buffer(sendbuf, device);
        track_comm_buffer(recvbuf, device);
        mcclRedOp_t op{};
        float f32 = static_cast<float>(factor);
        double f64 = factor;
        const void* scalar_ptr = (dtype == mcclFloat64) ? static_cast<const void*>(&f64)
                                                        : static_cast<const void*>(&f32);
        if (dtype == mcclFloat16 || dtype == mcclBfloat16) {
            // Host scalar in FP32 for non-FP64 types or fallback if unsupported.
            mcclResult_t st = mcclRedOpCreatePreMulSum(&op, const_cast<void*>(scalar_ptr), dtype,
                                                       mcclScalarHostImmediate, comm);
            if (st != mcclSuccess) {
                set_last_error("mcclRedOpCreatePreMulSum unsupported for dtype");
                return -2;
            }
        } else {
            check(mcclRedOpCreatePreMulSum(&op, const_cast<void*>(scalar_ptr), dtype,
                                           mcclScalarHostImmediate, comm),
                  "mcclRedOpCreatePreMulSum");
        }
        mcclResult_t ar_st =
            mcclAllReduce(sendbuf, recvbuf, count, dtype, op, comm, comm_stream(device));
        (void)mcclRedOpDestroy(op, comm);
        check(ar_st, "mcclAllReduce(PreMulSum)");
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

} // extern "C"

} // namespace musa
} // namespace tensorplay
