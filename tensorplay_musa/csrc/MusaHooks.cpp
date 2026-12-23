// Device-level hooks for the MUSA slot: device count, current device,
// synchronization, peer-aware byte copies, pinned-pointer queries, and memory info.

#include <cstring>
#include <exception>

#include "MusaAllocator.h"
#include "MusaRuntime.h"

#if __has_include("tensorplay/stable/c_api.h")
#include "tensorplay/stable/c_api.h"
#define TP_MUSA_USE_STABLE_ABI 1
#else
#include "PrivateUse1Hooks.h"
#define TP_MUSA_USE_STABLE_ABI 0
#endif

namespace tensorplay {
namespace musa {

namespace {

#if TP_MUSA_USE_STABLE_ABI

int32_t stable_is_available(void*) { return musa::device_count() > 0 ? 1 : 0; }
int64_t stable_device_count(void*) { return musa::device_count(); }
int64_t stable_current_device(void*) { return musa::current_device(); }

int stable_index_of(TP_Device dev) {
    return dev.index < 0 ? musa::current_device() : static_cast<int>(dev.index);
}

TP_Status stable_set_device(void*, int64_t index) {
    try {
        musa::set_device(static_cast<int>(index));
        return TP_OK;
    } catch (const std::exception& e) {
        tp_stable_set_error(TP_ERR_RUNTIME, e.what());
        return TP_ERR_RUNTIME;
    } catch (...) {
        tp_stable_set_error(TP_ERR_UNKNOWN, "unknown error in musa::set_device");
        return TP_ERR_UNKNOWN;
    }
}

TP_Status stable_synchronize(void*, int64_t index) {
    try {
        musa::synchronize(index < 0 ? musa::current_device() : static_cast<int>(index));
        return TP_OK;
    } catch (const std::exception& e) {
        tp_stable_set_error(TP_ERR_RUNTIME, e.what());
        return TP_ERR_RUNTIME;
    } catch (...) {
        tp_stable_set_error(TP_ERR_UNKNOWN, "unknown error in musa::synchronize");
        return TP_ERR_UNKNOWN;
    }
}

TP_Status stable_copy_bytes(void*, void* dst, TP_Device dst_device, const void* src,
                            TP_Device src_device, size_t nbytes) {
    try {
        const bool dst_musa = dst_device.type == TP_DEVICE_PRIVATEUSE1;
        const bool src_musa = src_device.type == TP_DEVICE_PRIVATEUSE1;
        if (dst_musa && src_musa) {
            copy_peer_to_peer(dst, stable_index_of(dst_device), src, stable_index_of(src_device),
                              nbytes);
        } else if (dst_musa) {
            copy_to_device(dst, src, nbytes, stable_index_of(dst_device), false);
        } else if (src_musa) {
            copy_to_host(dst, src, nbytes, stable_index_of(src_device), false);
        } else if (nbytes > 0) {
            std::memcpy(dst, src, nbytes);
        }
        return TP_OK;
    } catch (const std::exception& e) {
        tp_stable_set_error(TP_ERR_RUNTIME, e.what());
        return TP_ERR_RUNTIME;
    } catch (...) {
        tp_stable_set_error(TP_ERR_UNKNOWN, "unknown error in musa::copy_bytes");
        return TP_ERR_UNKNOWN;
    }
}

TP_Status stable_memory_info(void*, int64_t index, size_t* out_free, size_t* out_total) {
    try {
        DeviceGuard guard(index < 0 ? musa::current_device() : static_cast<int>(index));
        size_t free_bytes = 0, total_bytes = 0;
        TP_MUSA_CHECK(musaMemGetInfo(&free_bytes, &total_bytes));
        if (out_free) *out_free = free_bytes;
        if (out_total) *out_total = total_bytes;
        return TP_OK;
    } catch (const std::exception& e) {
        tp_stable_set_error(TP_ERR_RUNTIME, e.what());
        return TP_ERR_RUNTIME;
    } catch (...) {
        tp_stable_set_error(TP_ERR_UNKNOWN, "unknown error in musa::memory_info");
        return TP_ERR_UNKNOWN;
    }
}

int32_t stable_is_pinned_ptr(void*, const void* data) {
    return musa::is_pinned_host_ptr(data) ? 1 : 0;
}

const TP_DeviceHooksVTable g_stable_hooks = {
    sizeof(TP_DeviceHooksVTable),
    nullptr,
    &stable_is_available,
    &stable_device_count,
    &stable_current_device,
    &stable_set_device,
    &stable_synchronize,
    &stable_copy_bytes,
    &stable_memory_info,
    &stable_is_pinned_ptr,
    nullptr,
    nullptr,
};

struct MusaStableHooksRegistrar {
    MusaStableHooksRegistrar() {
        (void)tp_stable_register_privateuse1_hooks(&g_stable_hooks);
    }
};

MusaStableHooksRegistrar g_hooks_registrar;

#else

struct MusaHooks final : PrivateUse1HooksInterface {
    bool is_available() const override { return device_count() > 0; }
    int64_t device_count() const override { return musa::device_count(); }
    int64_t current_device() const override { return musa::current_device(); }
    void set_device(int64_t index) const override {
        musa::set_device(static_cast<int>(index));
    }
    void synchronize(int64_t index) const override {
        musa::synchronize(index < 0 ? musa::current_device() : static_cast<int>(index));
    }

    void copy_bytes(void* dst, const Device& dst_device, const void* src,
                    const Device& src_device, size_t nbytes) const override {
        const bool dst_musa = dst_device.is_privateuse1();
        const bool src_musa = src_device.is_privateuse1();
        if (dst_musa && src_musa) {
            const int dst_index = index_of(dst_device);
            const int src_index = index_of(src_device);
            copy_peer_to_peer(dst, dst_index, src, src_index, nbytes);
        } else if (dst_musa) {
            copy_to_device(dst, src, nbytes, index_of(dst_device), false);
        } else if (src_musa) {
            copy_to_host(dst, src, nbytes, index_of(src_device), false);
        } else {
            std::memcpy(dst, src, nbytes);
        }
    }

    std::pair<size_t, size_t> memory_info(int64_t index) const override {
        DeviceGuard guard(index < 0 ? musa::current_device() : static_cast<int>(index));
        size_t free_bytes = 0, total_bytes = 0;
        TP_MUSA_CHECK(musaMemGetInfo(&free_bytes, &total_bytes));
        return {free_bytes, total_bytes};
    }

    bool is_pinned_ptr(const void* data) const override {
        return musa::is_pinned_host_ptr(data);
    }
};

MusaHooks g_hooks;
REGISTER_PRIVATEUSE1_HOOKS(&g_hooks);

#endif

} // namespace

} // namespace musa
} // namespace tensorplay
