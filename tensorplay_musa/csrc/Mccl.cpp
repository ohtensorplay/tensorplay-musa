// Collective communication for the MUSA device backend, on top of the MCCL
// library.
//
// Everything here is exported through a flat C ABI: the Python process-group
// object marshals tensors as device pointers, so a generated binding layer
// would only add a second place to describe the same arguments.  Each entry
// point returns 0 on success and a negative code on failure, with the message
// readable from ``tp_musa_mccl_last_error``; no exception is allowed to cross
// the ``ctypes`` boundary.

#include <cstddef>
#include <cstdint>
#include <string>

#include <mccl.h>

#include "MusaRuntime.h"

namespace tensorplay {
namespace musa {
namespace {

thread_local std::string g_last_error;

void set_last_error(const char* message) {
    g_last_error = message == nullptr ? std::string() : std::string(message);
}

// Reduction codes and element-type codes are a private convention shared with
// ``tensorplay_musa.distributed``; the values are chosen so the Python side
// never has to mirror the MCCL enumerations.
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

// Human-readable message for the most recent failure on this thread.
const char* tp_musa_mccl_last_error() { return g_last_error.c_str(); }

// Bytes of an opaque unique identifier; the caller shares that many bytes
// verbatim to let every rank join the same communicator.
int tp_musa_mccl_unique_id_bytes() { return static_cast<int>(sizeof(mcclUniqueId)); }

// Prepare ``out`` (``tp_musa_mccl_unique_id_bytes()`` bytes) as a unique
// communicator identifier.  Only the rank that hosts the rendezvous needs to
// call it.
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

// Create the communicator of ``rank`` (of ``nranks``) joining the unique
// identifier ``id``.  ``*comm_out`` receives an opaque handle.  This call is
// collective and must be issued by every rank.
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

// Tear down a communicator once all of its work has completed.
int tp_musa_mccl_comm_destroy(void* handle) {
    try {
        mcclComm_t comm = as_comm(handle);
        check(mcclCommDestroy(comm), "commDestroy");
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

// Abort a communicator; in-flight work is not waited on.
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

// Accessors used when a caller has to decide what to exchange.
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

// Queue the collectives on ``device``.  ``send``/``recv`` are device
// pointers; ``count`` is an element count in ``dtype``.
int tp_musa_mccl_all_reduce(const void* send, void* recv, size_t count, int dtype, int op,
                            int device, void* handle) {
    try {
        mcclDataType_t type;
        mcclRedOp_t reduce;
        TP_CHECK(mccl_data_type(dtype, &type), "MCCL: unsupported data type code ", dtype);
        TP_CHECK(mccl_reduce_op(op, &reduce), "MCCL: unsupported reduction code ", op);
        DeviceGuard guard(device);
        check(mcclAllReduce(send, recv, count, type, reduce, as_comm(handle), stream(device)),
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
        check(mcclBroadcast(send, recv, count, type, root, as_comm(handle), stream(device)),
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
        check(mcclReduce(send, recv, count, type, reduce, root, as_comm(handle), stream(device)),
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
        check(mcclAllGather(send, recv, count, type, as_comm(handle), stream(device)),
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
        check(mcclReduceScatter(send, recv, count, type, reduce, as_comm(handle), stream(device)),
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

// Point-to-point primitives.  A matched send/recv pair must be issued inside
// one group so the library can order them without deadlocking.
int tp_musa_mccl_send(const void* buffer, size_t count, int dtype, int peer, int device,
                      void* handle) {
    try {
        mcclDataType_t type;
        TP_CHECK(mccl_data_type(dtype, &type), "MCCL: unsupported data type code ", dtype);
        DeviceGuard guard(device);
        check(mcclSend(buffer, count, type, peer, as_comm(handle), stream(device)), "send");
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
        check(mcclRecv(buffer, count, type, peer, as_comm(handle), stream(device)), "recv");
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

// Group delimiters, so a set of point-to-point primitives is submitted as one
// batch.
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

// Block until every collective queued on ``device`` has finished.
int tp_musa_mccl_synchronize(int device) {
    try {
        synchronize(device);
        return 0;
    } catch (const std::exception& error) {
        set_last_error(error.what());
        return -1;
    } catch (...) {
        set_last_error("unknown MCCL failure");
        return -1;
    }
}

// 1 when the device stream is idle, 0 while work is outstanding, negative on
// failure.  Lets a work handle answer ``is_completed`` without blocking.
int tp_musa_mccl_stream_idle(int device) {
    try {
        DeviceGuard guard(device);
        const musaError_t status = musaStreamQuery(stream(device));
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

} // extern "C"

} // namespace musa
} // namespace tensorplay