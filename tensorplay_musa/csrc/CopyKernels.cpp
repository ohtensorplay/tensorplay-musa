// Allocation, copies, casts and fills: the kernels every other kernel of the
// backend (and the host fallback) is built on.

#include <cmath>
#include <cstring>
#include <optional>
#include <utility>

#include "Dispatcher.h"
#include "LocalDispatchKeySet.h"
#include "MusaKernels.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

namespace {

int64_t numel_of(const std::vector<int64_t>& sizes) {
    int64_t n = 1;
    for (int64_t d : sizes) {
        TP_CHECK(d >= 0, "MUSA: negative dimension ", d, " in a requested size");
        n *= d;
    }
    return n;
}

// Run the host copy kernel directly: the call that reached this kernel has
// already passed autograd.
void host_copy(Tensor& dst, const Tensor& src) {
    impl::ExcludeDispatchKeyGuard below(DispatchKeySet::autograd_keys());
    DispatchStub<Tensor&, Tensor&, const Tensor&, bool>::call("copy_", DispatchKey::CPU, dst,
                                                              src, false);
}

Tensor host_tensor(const std::vector<int64_t>& sizes, DType dtype) {
    return Tensor(Storage(static_cast<size_t>(numel_of(sizes)) * elementSize(dtype)), sizes,
                  dtype);
}

Tensor to_host_dense(const Tensor& src) {
    const Tensor dense = contiguous_on_device(src);
    Tensor host = host_tensor(dense.sizes().vec(), dense.dtype());
    copy_to_host(host.data_ptr(), dense.data_ptr(),
                 static_cast<size_t>(dense.numel()) * elementSize(dense.dtype()),
                 index_of(dense.device()));
    return host;
}

void host_to_device(Tensor& dst, const Tensor& src, bool non_blocking) {
    // Shape, dtype and layout are settled while both tensors are on the host,
    // so only dense bytes cross the bus.  If ``src`` is already dense and
    // pinned, preserve its buffer so ``non_blocking`` stays truly async.
    const bool direct = src.is_contiguous() && src.dtype() == dst.dtype() &&
                        src.sizes().vec() == dst.sizes().vec();
    Tensor host = src;
    if (!direct) {
        if (host.sizes().vec() != dst.sizes().vec()) host = host.expand(dst.sizes().vec());
        if (host.dtype() != dst.dtype()) host = host.to(dst.dtype());
        host = host.contiguous();
    }
    const bool async_ok = direct && non_blocking;
    const size_t nbytes = static_cast<size_t>(dst.numel()) * elementSize(dst.dtype());
    const int index = index_of(dst.device());
    if (dst.is_contiguous()) {
        copy_to_device(dst.data_ptr(), host.data_ptr(), nbytes, index, async_ok);
        return;
    }
    Tensor staging = empty_on(dst.sizes().vec(), dst.dtype(), index);
    copy_to_device(staging.data_ptr(), host.data_ptr(), nbytes, index, async_ok);
    strided_copy(dst, staging);
}

void device_to_host(Tensor& dst, const Tensor& src, bool non_blocking) {
    if (dst.is_contiguous() && src.is_contiguous() && dst.dtype() == src.dtype() &&
        dst.sizes().vec() == src.sizes().vec()) {
        copy_to_host(dst.data_ptr(), src.data_ptr(),
                     static_cast<size_t>(dst.numel()) * elementSize(dst.dtype()),
                     index_of(src.device()), non_blocking);
        return;
    }
    host_copy(dst, to_host_dense(src));
}

void device_to_device(Tensor& dst, const Tensor& src) {
    const int dst_index = index_of(dst.device());
    const int src_index = index_of(src.device());
    if (src_index != dst_index) {
        Tensor src_ready = src;
        if (src_ready.sizes().vec() != dst.sizes().vec()) {
            src_ready = src_ready.expand(dst.sizes().vec());
        }
        if (src_ready.dtype() != dst.dtype()) {
            src_ready = to_dtype(src_ready, dst.dtype());
        }
        src_ready = contiguous_on_device(src_ready);
        const size_t nbytes = static_cast<size_t>(dst.numel()) * elementSize(dst.dtype());
        if (dst.is_contiguous()) {
            copy_peer_to_peer(dst.data_ptr(), dst_index, src_ready.data_ptr(), src_index, nbytes);
            return;
        }
        Tensor dst_staging = empty_on(dst.sizes().vec(), dst.dtype(), dst_index);
        copy_peer_to_peer(dst_staging.data_ptr(), dst_index, src_ready.data_ptr(), src_index,
                          nbytes);
        strided_copy(dst, dst_staging);
        return;
    }
    Tensor source = src;
    if (source.sizes().vec() != dst.sizes().vec()) source = source.expand(dst.sizes().vec());
    if (source.dtype() != dst.dtype()) source = to_dtype(source, dst.dtype());
    strided_copy(dst, source);
}

bool fill_supported(DType dtype) { return dtype_code(dtype).has_value(); }

void fill_device(Tensor& self, const Scalar& value) {
    const int index = index_of(self.device());
    const auto code = dtype_code(self.dtype());
    TP_CHECK(code.has_value(), "MUSA fill: dtype ", toString(self.dtype()),
             " has no device kernel");
    double f = 0;
    int64_t i = 0;
    switch (self.dtype()) {
        case DType::Bool:
            i = value.to<bool>() ? 1 : 0;
            f = static_cast<double>(i);
            break;
        case DType::Int8:
        case DType::UInt8:
        case DType::Int16:
        case DType::Int32:
        case DType::Int64:
            i = value.to<int64_t>();
            f = static_cast<double>(i);
            break;
        default:
            f = value.to<double>();
            i = static_cast<int64_t>(f);
            break;
    }
    Tensor dense = self.is_contiguous() ? self
                                        : empty_on(self.sizes().vec(), self.dtype(), index);
    if (dense.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_fill(dense.data_ptr(), *code, f, i, dense.numel(), stream(index)),
                     "fill");
    }
    if (!self.is_contiguous()) strided_copy(self, dense);
}

Tensor empty_kernel(const std::vector<int64_t>& size, std::optional<DType> dtype,
                    std::optional<Device> device, bool pin_memory) {
    TP_CHECK(!pin_memory, "MUSA tensors cannot be pinned host memory");
    numel_of(size);
    const int index = device ? index_of(*device) : current_device();
    return empty_on(size, dtype.value_or(DType::Float32), index);
}

Tensor empty_memory_format_kernel(const std::vector<int64_t>& size,
                                  std::optional<DType> dtype, std::optional<int64_t> layout,
                                  std::optional<Device> device,
                                  std::optional<bool> pin_memory,
                                  std::optional<int64_t> memory_format) {
    (void)layout;
    TP_CHECK(!pin_memory.value_or(false), "MUSA tensors cannot be pinned host memory");
    numel_of(size);
    const int index = device ? index_of(*device) : current_device();
    const DType dt = dtype.value_or(DType::Float32);
    if (memory_format) {
        const auto fmt = static_cast<MemoryFormat>(*memory_format);
        if (fmt == MemoryFormat::ChannelsLast || fmt == MemoryFormat::ChannelsLast3d) {
            return empty_on_format(size, dt, index, fmt);
        }
    }
    return empty_on(size, dt, index);
}

Tensor& copy_kernel(Tensor& self, const Tensor& src, bool non_blocking) {
    if (self.numel() == 0) return self;
    const bool self_musa = self.device().is_privateuse1();
    const bool src_musa = src.device().is_privateuse1();
    TP_CHECK((self_musa || self.device().is_cpu()) && (src_musa || src.device().is_cpu()),
             "MUSA copies run between MUSA devices and the host, not ",
             src.device().toString(), " -> ", self.device().toString());
    if (self_musa && src_musa) {
        device_to_device(self, src);
    } else if (self_musa) {
        host_to_device(self, src, non_blocking);
    } else {
        device_to_host(self, src, non_blocking);
    }
    return self;
}

Tensor& fill_kernel(Tensor& self, const Scalar& value) {
    if (self.numel() == 0) return self;
    if (!fill_supported(self.dtype())) {
        Tensor host = host_tensor(self.sizes().vec(), self.dtype());
        impl::ExcludeDispatchKeyGuard below(DispatchKeySet::autograd_keys());
        DispatchStub<Tensor&, Tensor&, const Scalar&>::call("fill_.Scalar", DispatchKey::CPU,
                                                            host, value);
        host_to_device(self, host, false);
        return self;
    }
    fill_device(self, value);
    return self;
}

Tensor& zero_kernel(Tensor& self) {
    if (self.numel() == 0) return self;
    if (self.is_contiguous()) {
        const int index = index_of(self.device());
        const size_t nbytes = static_cast<size_t>(self.numel()) * elementSize(self.dtype());
        DeviceGuard guard(index);
        TP_MUSA_CHECK(musaMemsetAsync(self.data_ptr(), 0, nbytes, stream(index)));
        return self;
    }
    return fill_kernel(self, Scalar(int64_t(0)));
}

Tensor zeros_kernel(const std::vector<int64_t>& size, std::optional<DType> dtype,
                    std::optional<Device> device, bool pin_memory) {
    Tensor out = empty_kernel(size, dtype, device, pin_memory);
    zero_kernel(out);
    return out;
}

Tensor ones_kernel(const std::vector<int64_t>& size, std::optional<DType> dtype,
                   std::optional<Device> device, bool pin_memory) {
    Tensor out = empty_kernel(size, dtype, device, pin_memory);
    fill_kernel(out, Scalar(int64_t(1)));
    return out;
}

int64_t compute_arange_length(const Scalar& start, const Scalar& end, const Scalar& step) {
    const double s_d = start.toDouble();
    const double e_d = end.toDouble();
    const double st_d = step.toDouble();
    TP_CHECK(st_d != 0.0, "arange: step must be nonzero");
    if (start.isIntegral() && end.isIntegral() && step.isIntegral()) {
        const int64_t s = start.to<int64_t>();
        const int64_t e = end.to<int64_t>();
        const int64_t st = step.to<int64_t>();
        if ((st > 0 && s >= e) || (st < 0 && s <= e)) return 0;
        const int64_t len = static_cast<int64_t>(std::ceil((e_d - s_d) / st_d));
        return len > 0 ? len : 0;
    }
    if ((st_d > 0.0 && s_d >= e_d) || (st_d < 0.0 && s_d <= e_d)) return 0;
    const int64_t len = static_cast<int64_t>(std::ceil((e_d - s_d) / st_d));
    return len > 0 ? len : 0;
}

Tensor arange_native(const Scalar& start, const Scalar& end, const Scalar& step, DType dtype,
                     std::optional<Device> device) {
    const int64_t len = compute_arange_length(start, end, step);
    if (dtype == DType::Undefined) {
        dtype = (start.isFloatingPoint() || end.isFloatingPoint() || step.isFloatingPoint())
                    ? DType::Float32
                    : DType::Int64;
    }
    const int index = device ? index_of(*device) : current_device();
    const auto code = dtype_code(dtype);
    TP_CHECK(code.has_value() && dtype != DType::Bool,
             "MUSA arange: unsupported dtype ", toString(dtype));
    Tensor out = empty_on({len}, dtype, index);
    if (len > 0) {
        const double sf = start.toDouble();
        const double stf = step.toDouble();
        const int64_t si = start.isIntegral() ? start.to<int64_t>() : static_cast<int64_t>(sf);
        const int64_t sti = step.isIntegral() ? step.to<int64_t>() : static_cast<int64_t>(stf);
        DeviceGuard guard(index);
        check_launch(tp_musa_arange(out.data_ptr(), *code, sf, stf, si, sti, len, stream(index)),
                     "arange");
    }
    return out;
}

Tensor arange_kernel(const Scalar& start, const Scalar& end, const Scalar& step, DType dtype,
                     std::optional<Device> device) {
    return arange_native(start, end, step, dtype, device);
}

Tensor arange_end_kernel(const Scalar& end, DType dtype, std::optional<Device> device) {
    return arange_native(Scalar(int64_t(0)), end, Scalar(int64_t(1)), dtype, device);
}

Tensor arange_start_kernel(const Scalar& start, const Scalar& end, std::optional<DType> dtype,
                           std::optional<int64_t> layout, std::optional<Device> device,
                           std::optional<bool> pin_memory) {
    (void)layout;
    TP_CHECK(!pin_memory.value_or(false), "MUSA tensors cannot be pinned host memory");
    return arange_native(start, end, Scalar(int64_t(1)), dtype.value_or(DType::Undefined), device);
}

Tensor arange_start_step_kernel(const Scalar& start, const Scalar& end, const Scalar& step,
                                std::optional<DType> dtype, std::optional<int64_t> layout,
                                std::optional<Device> device, std::optional<bool> pin_memory) {
    (void)layout;
    TP_CHECK(!pin_memory.value_or(false), "MUSA tensors cannot be pinned host memory");
    return arange_native(start, end, step, dtype.value_or(DType::Undefined), device);
}

Tensor clone_kernel(const Tensor& self, std::optional<int64_t> memory_format) {
    const int index = index_of(self.device());
    const auto fmt = memory_format ? static_cast<MemoryFormat>(*memory_format)
                                   : MemoryFormat::Preserve;
    Tensor out;
    if (fmt == MemoryFormat::ChannelsLast || fmt == MemoryFormat::ChannelsLast3d) {
        out = empty_on_format(self.sizes().vec(), self.dtype(), index, fmt);
    } else if (fmt == MemoryFormat::Preserve) {
        out = empty_like_layout_on(self, self.sizes().vec(), self.dtype(), index);
    } else {
        out = empty_on(self.sizes().vec(), self.dtype(), index);
    }
    if (out.numel() > 0) strided_copy(out, self);
    return out;
}

Tensor contiguous_kernel(const Tensor& self, int64_t memory_format) {
    const auto fmt = static_cast<MemoryFormat>(memory_format);
    if (fmt == MemoryFormat::ChannelsLast || fmt == MemoryFormat::ChannelsLast3d) {
        if (self.is_contiguous(fmt)) return self;
        return clone_kernel(self, memory_format);
    }
    if (self.is_contiguous()) return self;
    return clone_kernel(self, static_cast<int64_t>(MemoryFormat::Contiguous));
}

Tensor empty_like_kernel(const Tensor& self, DType dtype, std::optional<Device> device) {
    const DType type = dtype == DType::Undefined ? self.dtype() : dtype;
    if (device && !device->is_privateuse1()) {
        return Tensor(self.sizes().vec(), type, *device);
    }
    const int index = device ? index_of(*device) : index_of(self.device());
    return empty_like_layout_on(self, self.sizes().vec(), type, index);
}

Tensor full_like_kernel(const Tensor& self, const Scalar& value, DType dtype,
                        std::optional<Device> device) {
    Tensor result = empty_like_kernel(self, dtype, device);
    result.fill_(value);
    return result;
}

Tensor zeros_like_kernel(const Tensor& self, DType dtype, std::optional<Device> device) {
    return full_like_kernel(self, Scalar(int64_t(0)), dtype, device);
}

Tensor ones_like_kernel(const Tensor& self, DType dtype, std::optional<Device> device) {
    return full_like_kernel(self, Scalar(int64_t(1)), dtype, device);
}

Scalar item_kernel(const Tensor& self) {
    TP_CHECK(self.numel() == 1, "item() only supported for 1-element tensors");
    Tensor host = host_tensor(self.sizes().vec(), self.dtype());
    device_to_host(host, self, false);
    return host.item();
}

Tensor pin_memory_kernel(const Tensor& self, std::optional<Device> device) {
    (void)device;
    return pin_memory_tensor(self);
}

bool is_pinned_kernel(const Tensor& self, std::optional<Device> device) {
    (void)device;
    return self.device().is_cpu() && is_pinned_host_ptr(self.data_ptr());
}

namespace sig = kernel_signatures;

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSACopyKernels) {
    m.impl("empty_like", static_cast<sig::empty_like*>(&empty_like_kernel));
    m.impl("zeros_like", static_cast<sig::zeros_like*>(&zeros_like_kernel));
    m.impl("ones_like", static_cast<sig::ones_like*>(&ones_like_kernel));
    m.impl("full_like", static_cast<sig::full_like*>(&full_like_kernel));
    m.impl("item", static_cast<sig::item*>(&item_kernel));
    m.impl("_local_scalar_dense", static_cast<sig::_local_scalar_dense*>(&item_kernel));
    m.impl("empty", static_cast<sig::empty*>(&empty_kernel));
    m.impl("empty.memory_format",
           static_cast<sig::empty__memory_format*>(&empty_memory_format_kernel));
    m.impl("zeros", static_cast<sig::zeros*>(&zeros_kernel));
    m.impl("ones", static_cast<sig::ones*>(&ones_kernel));
    m.impl("arange", static_cast<sig::arange*>(&arange_kernel));
    m.impl("arange.end", static_cast<sig::arange__end*>(&arange_end_kernel));
    m.impl("arange.start", static_cast<sig::arange__start*>(&arange_start_kernel));
    m.impl("arange.start_step",
           static_cast<sig::arange__start_step*>(&arange_start_step_kernel));
    m.impl("copy_", static_cast<sig::copy_*>(&copy_kernel));
    m.impl("fill_.Scalar", static_cast<sig::fill___Scalar*>(&fill_kernel));
    m.impl("zero_", static_cast<sig::zero_*>(&zero_kernel));
    m.impl("clone", static_cast<sig::clone*>(&clone_kernel));
    m.impl("contiguous", static_cast<sig::contiguous*>(&contiguous_kernel));
    m.impl("pin_memory", static_cast<sig::pin_memory*>(&pin_memory_kernel));
    m.impl("_pin_memory", static_cast<sig::_pin_memory*>(&pin_memory_kernel));
    m.impl("is_pinned", static_cast<sig::is_pinned*>(&is_pinned_kernel));
}

TENSORPLAY_LIBRARY_IMPL(CPU, MUSAPinnedHostMemory) {
    m.impl("pin_memory", static_cast<sig::pin_memory*>(&pin_memory_kernel));
    m.impl("_pin_memory", static_cast<sig::_pin_memory*>(&pin_memory_kernel));
    m.impl("is_pinned", static_cast<sig::is_pinned*>(&is_pinned_kernel));
}

} // namespace

} // namespace musa
} // namespace tensorplay