// Index selection and masked selection: index_select replaces one axis with a
// list of indices, gather reads one entry per output position along a chosen
// axis, and the masked pair compacts the selected entries or scatters them
// back.  All read the source in place; only the output is materialized.

#include <optional>
#include <vector>

#include "CpuFallback.h"
#include "Dispatcher.h"
#include "MusaKernels.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

namespace {

namespace sig = kernel_signatures;

bool index_device_ok(const Tensor& t) {
    return t.defined() && t.device().is_privateuse1();
}

bool index_dtype_ok(DType dtype) {
    return dtype == DType::Int64 || dtype == DType::Int32;
}

std::optional<int64_t> normalize_dim(int64_t dim, int64_t nd) {
    if (nd <= 0 || dim < -nd || dim >= nd) return std::nullopt;
    return dim < 0 ? dim + nd : dim;
}

Geo selection_geo(const Tensor& input, const Tensor& out) {
    Geo g;
    const int64_t nd = out.dim();
    g.nd = static_cast<int>(nd);
    g.n = out.numel();
    for (int64_t d = 0; d < nd; ++d) {
        g.sizes[d] = out.size(d);
        g.a_stride[d] = input.stride(d);
        g.c_stride[d] = out.stride(d);
    }
    return g;
}

Tensor index_select_kernel(const Tensor& self, int64_t dim, const Tensor& index) {
    if (!index_device_ok(self) || !index_device_ok(index) ||
        index_of(self.device()) != index_of(index.device()) || !index_dtype_ok(index.dtype())) {
        return cpu_fallback::Kernel<"index_select", sig::index_select>::call(self, dim, index);
    }
    const auto axis = normalize_dim(dim, self.dim());
    const auto code = dtype_code(self.dtype());
    const auto index_code = dtype_code(index.dtype());
    if (!axis || !code || !index_code || index.dim() != 1) {
        return cpu_fallback::Kernel<"index_select", sig::index_select>::call(self, dim, index);
    }

    const int index_device = index_of(self.device());
    std::vector<int64_t> out_shape = self.sizes().vec();
    out_shape[static_cast<size_t>(*axis)] = index.numel();
    Tensor out = empty_on(out_shape, self.dtype(), index_device);
    if (out.numel() == 0) return out;

    const Tensor source = contiguous_on_device(self);
    const Tensor picks = contiguous_on_device(index);
    const Geo g = selection_geo(source, out);
    {
        DeviceGuard guard(index_device);
        check_launch(tp_musa_index_select(out.data_ptr(), source.data_ptr(), picks.data_ptr(),
                                          *code, *index_code, static_cast<int>(*axis), 0, g,
                                          stream(index_device)),
                     "index_select");
    }
    return out;
}

Tensor gather_kernel(const Tensor& self, int64_t dim, const Tensor& index) {
    if (!index_device_ok(self) || !index_device_ok(index) ||
        index_of(self.device()) != index_of(index.device()) || !index_dtype_ok(index.dtype())) {
        return cpu_fallback::Kernel<"gather", sig::gather>::call(self, dim, index);
    }
    const auto axis = normalize_dim(dim, self.dim());
    const auto code = dtype_code(self.dtype());
    const auto index_code = dtype_code(index.dtype());
    if (!axis || !code || !index_code || index.dim() != self.dim()) {
        return cpu_fallback::Kernel<"gather", sig::gather>::call(self, dim, index);
    }

    const int index_device = index_of(self.device());
    Tensor out = empty_on(index.sizes().vec(), self.dtype(), index_device);
    if (out.numel() == 0) return out;

    const Tensor source = contiguous_on_device(self);
    const Tensor picks = contiguous_on_device(index);
    const Geo g = selection_geo(source, out);
    {
        DeviceGuard guard(index_device);
        check_launch(tp_musa_gather(out.data_ptr(), source.data_ptr(), picks.data_ptr(), *code,
                                    *index_code, static_cast<int>(*axis), g,
                                    stream(index_device)),
                     "gather");
    }
    return out;
}

bool mask_dtype_ok(DType dtype) {
    return dtype == DType::Bool || dtype == DType::UInt8;
}

std::optional<std::vector<int64_t>> checked_broadcast(const std::vector<int64_t>& a,
                                                      const std::vector<int64_t>& b) {
    try {
        return broadcast_shape(a, b);
    } catch (...) {
        return std::nullopt;
    }
}

struct MaskScan {
    Tensor counts;
    Tensor offsets;
    Tensor total;
    int64_t value = 0;
};

MaskScan scan_mask(const Tensor& mask, const Geo& g, int index) {
    const int64_t blocks = (g.n + 255) / 256;
    MaskScan scan;
    scan.counts = empty_on({blocks}, DType::Int64, index);
    scan.offsets = empty_on({blocks}, DType::Int64, index);
    scan.total = empty_on({1}, DType::Int64, index);
    {
        DeviceGuard guard(index);
        check_launch(tp_musa_masked_count(mask.data_ptr(), g, scan.counts.data_ptr(),
                                          scan.offsets.data_ptr(), scan.total.data_ptr(),
                                          stream(index)),
                     "masked_select count");
    }
    copy_to_host(&scan.value, scan.total.data_ptr(), sizeof(int64_t), index);
    return scan;
}

Tensor masked_select_kernel(const Tensor& self, const Tensor& mask) {
    if (!index_device_ok(self) || !index_device_ok(mask) ||
        index_of(self.device()) != index_of(mask.device()) || !mask_dtype_ok(mask.dtype())) {
        return cpu_fallback::Kernel<"masked_select", sig::masked_select>::call(self, mask);
    }
    const auto code = dtype_code(self.dtype());
    const auto shape = checked_broadcast(self.sizes().vec(), mask.sizes().vec());
    if (!code || !shape) {
        return cpu_fallback::Kernel<"masked_select", sig::masked_select>::call(self, mask);
    }

    const int index = index_of(self.device());
    const Geo g = make_broadcast_geo(self, mask, *shape);
    if (g.n == 0) return empty_on({0}, self.dtype(), index);

    const MaskScan scan = scan_mask(mask, g, index);
    Tensor result = empty_on({scan.value}, self.dtype(), index);
    if (scan.value == 0) return result;

    {
        DeviceGuard guard(index);
        check_launch(tp_musa_masked_select(result.data_ptr(), self.data_ptr(), mask.data_ptr(),
                                           *code, g, scan.offsets.data_ptr(), stream(index)),
                     "masked_select");
    }
    return result;
}

Tensor masked_scatter_kernel(const Tensor& self, const Tensor& mask, const Tensor& source) {
    if (!index_device_ok(self) || !index_device_ok(mask) || !index_device_ok(source) ||
        index_of(self.device()) != index_of(mask.device()) ||
        index_of(self.device()) != index_of(source.device()) ||
        !mask_dtype_ok(mask.dtype()) || source.dtype() != self.dtype()) {
        return cpu_fallback::Kernel<"masked_scatter", sig::masked_scatter>::call(self, mask,
                                                                                 source);
    }
    const auto code = dtype_code(self.dtype());
    const auto shape = checked_broadcast(self.sizes().vec(), mask.sizes().vec());
    if (!code || !shape || *shape != self.sizes().vec()) {
        return cpu_fallback::Kernel<"masked_scatter", sig::masked_scatter>::call(self, mask,
                                                                                 source);
    }

    const int index = index_of(self.device());
    const Geo g = make_broadcast_geo(self, mask, *shape);
    if (g.n == 0) return empty_on(self.sizes().vec(), self.dtype(), index);

    const MaskScan scan = scan_mask(mask, g, index);
    TP_CHECK(scan.value <= source.numel(),
             "masked_scatter: source has fewer elements than the mask selects");

    const Tensor dense = contiguous_on_device(self);
    const Tensor packed = contiguous_on_device(source);
    Tensor result = empty_on(self.sizes().vec(), self.dtype(), index);
    copy_on_device(result.data_ptr(), dense.data_ptr(),
                   static_cast<size_t>(result.numel()) * elementSize(self.dtype()), index);
    if (scan.value == 0) return result;

    {
        DeviceGuard guard(index);
        check_launch(tp_musa_masked_scatter(result.data_ptr(), packed.data_ptr(),
                                            mask.data_ptr(), *code, g, scan.offsets.data_ptr(),
                                            stream(index)),
                     "masked_scatter");
    }
    return result;
}

bool scatter_add_dtype_ok(DType dtype) {
    return dtype == DType::Float32 || dtype == DType::Float16 ||
           dtype == DType::Int32 || dtype == DType::Int64;
}

std::optional<Tensor> scatter_native(const Tensor& self, int64_t dim, const Tensor& index,
                                     const Tensor& source, bool add) {
    if (!index_device_ok(self) || !index_device_ok(index) || !index_device_ok(source) ||
        index_of(self.device()) != index_of(index.device()) ||
        index_of(self.device()) != index_of(source.device()) ||
        index.dtype() != DType::Int64) {
        return std::nullopt;
    }
    const auto axis = normalize_dim(dim, self.dim());
    const auto code = dtype_code(self.dtype());
    if (!axis || !code || index.dim() != self.dim()) return std::nullopt;
    if (add && !scatter_add_dtype_ok(self.dtype())) return std::nullopt;

    const std::vector<int64_t> idx_shape = index.sizes().vec();
    Tensor grown;
    if (source.numel() == 1) {
        grown = source.expand(idx_shape);
    } else {
        const auto shape = checked_broadcast(source.sizes().vec(), idx_shape);
        if (!shape || *shape != idx_shape) return std::nullopt;
        grown = source.expand(idx_shape);
    }

    const int index_device = index_of(self.device());
    Scatter sc;
    for (int64_t d = 0; d < *axis; ++d) sc.outer *= idx_shape[static_cast<size_t>(d)];
    sc.dim = idx_shape[static_cast<size_t>(*axis)];
    for (int64_t d = *axis + 1; d < self.dim(); ++d) {
        sc.inner *= idx_shape[static_cast<size_t>(d)];
        sc.self_inner *= self.size(d);
    }
    sc.n = sc.outer * sc.dim * sc.inner;
    sc.self_dim = self.size(*axis);

    const Tensor dense = contiguous_on_device(self);
    Tensor result = empty_on(self.sizes().vec(), self.dtype(), index_device);
    copy_on_device(result.data_ptr(), dense.data_ptr(),
                   static_cast<size_t>(result.numel()) * elementSize(self.dtype()), index_device);
    if (sc.n == 0) return result;

    const Tensor values = to_dtype(contiguous_on_device(grown), self.dtype());
    const Tensor picks = contiguous_on_device(index);
    {
        DeviceGuard guard(index_device);
        check_launch(tp_musa_scatter(result.data_ptr(), values.data_ptr(), picks.data_ptr(),
                                     *code, I64, add ? 1 : 0, sc, stream(index_device)),
                     add ? "scatter_add" : "scatter");
    }
    return result;
}

Tensor scatter_src_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                          const Tensor& src) {
    if (auto r = scatter_native(self, dim, index, src, false)) return *r;
    return cpu_fallback::Kernel<"scatter.src", sig::scatter__src>::call(self, dim, index, src);
}

Tensor scatter_value_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                            const Scalar& value) {
    const Tensor full = Tensor::full({}, value, self.dtype(), self.device());
    if (auto r = scatter_native(self, dim, index, full, false)) return *r;
    return cpu_fallback::Kernel<"scatter.value", sig::scatter__value>::call(self, dim, index,
                                                                             value);
}

Tensor& scatter_inplace_src_kernel(Tensor& self, int64_t dim, const Tensor& index,
                                   const Tensor& src) {
    if (auto r = scatter_native(self, dim, index, src, false)) {
        self.copy_(*r);
        return self;
    }
    return cpu_fallback::Kernel<"scatter_.src", sig::scatter___src>::call(self, dim, index,
                                                                          src);
}

Tensor& scatter_inplace_value_kernel(Tensor& self, int64_t dim, const Tensor& index,
                                     const Scalar& value) {
    const Tensor full = Tensor::full({}, value, self.dtype(), self.device());
    if (auto r = scatter_native(self, dim, index, full, false)) {
        self.copy_(*r);
        return self;
    }
    return cpu_fallback::Kernel<"scatter_.value", sig::scatter___value>::call(self, dim, index,
                                                                              value);
}

Tensor scatter_add_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                          const Tensor& src) {
    if (auto r = scatter_native(self, dim, index, src, true)) return *r;
    return cpu_fallback::Kernel<"scatter_add", sig::scatter_add>::call(self, dim, index, src);
}

Tensor& scatter_add_inplace_kernel(Tensor& self, int64_t dim, const Tensor& index,
                                   const Tensor& src) {
    if (auto r = scatter_native(self, dim, index, src, true)) {
        self.copy_(*r);
        return self;
    }
    return cpu_fallback::Kernel<"scatter_add_", sig::scatter_add_>::call(self, dim, index,
                                                                         src);
}

// Shared geometry for index_add, index_copy and index_fill: the index names
// slices along ``dim`` and the source repeats the outer and inner extents.
std::optional<Scatter> dim_index_geometry(const Tensor& self, int64_t dim,
                                          const Tensor& index, int64_t num_index) {
    const auto axis = normalize_dim(dim, self.dim());
    if (!axis || index.dim() == 0) return std::nullopt;
    Scatter sc;
    for (int64_t d = 0; d < *axis; ++d) sc.outer *= self.size(d);
    sc.dim = num_index;
    for (int64_t d = *axis + 1; d < self.dim(); ++d) {
        sc.inner *= self.size(d);
        sc.self_inner *= self.size(d);
    }
    sc.n = sc.outer * sc.dim * sc.inner;
    sc.self_dim = self.size(*axis);
    return sc;
}

std::optional<Tensor> dim_index_native(const Tensor& self, int64_t dim, const Tensor& index,
                                       const Tensor& source, int mode) {
    if (!index_device_ok(self) || !index_device_ok(index) ||
        (mode != 2 && !index_device_ok(source)) ||
        index_of(self.device()) != index_of(index.device()) ||
        (mode != 2 && index_of(self.device()) != index_of(source.device())) ||
        index.dtype() != DType::Int64) {
        return std::nullopt;
    }
    const auto code = dtype_code(self.dtype());
    if (!code) return std::nullopt;
    if (mode == 1 && !scatter_add_dtype_ok(self.dtype())) return std::nullopt;

    const int64_t num_index = index.numel();
    const auto geometry = dim_index_geometry(self, dim, index, num_index);
    if (!geometry) return std::nullopt;
    Scatter sc = *geometry;
    const auto axis = normalize_dim(dim, self.dim());

    bool scalar_source = false;
    if (mode != 2) {
        scalar_source = source.dim() == 0;
        if (!scalar_source) {
            if (source.dim() != self.dim() || source.size(*axis) != num_index) {
                return std::nullopt;
            }
            for (int64_t d = 0; d < self.dim(); ++d) {
                if (d != *axis && source.size(d) != self.size(d)) return std::nullopt;
            }
        }
    }
    sc.src_scalar = scalar_source ? 1 : 0;

    const int index_device = index_of(self.device());
    const Tensor dense = contiguous_on_device(self);
    Tensor result = empty_on(self.sizes().vec(), self.dtype(), index_device);
    copy_on_device(result.data_ptr(), dense.data_ptr(),
                   static_cast<size_t>(result.numel()) * elementSize(self.dtype()), index_device);
    if (sc.n == 0) return result;

    Tensor values;
    if (mode != 2) values = to_dtype(contiguous_on_device(source), self.dtype());
    const Tensor picks = contiguous_on_device(index);
    const void* src_ptr = mode == 2 ? nullptr : values.data_ptr();
    {
        DeviceGuard guard(index_device);
        check_launch(tp_musa_index_dim(result.data_ptr(), src_ptr, picks.data_ptr(), *code, I64,
                                       mode, sc, 0.0, 0, stream(index_device)),
                     mode == 1 ? "index_add" : (mode == 2 ? "index_fill" : "index_copy"));
    }
    return result;
}

Tensor index_add_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                        const Tensor& source) {
    if (auto r = dim_index_native(self, dim, index, source, 1)) return *r;
    return cpu_fallback::Kernel<"index_add", sig::index_add>::call(self, dim, index, source);
}

Tensor& index_add_inplace_kernel(Tensor& self, int64_t dim, const Tensor& index,
                                 const Tensor& source) {
    if (auto r = dim_index_native(self, dim, index, source, 1)) {
        self.copy_(*r);
        return self;
    }
    return cpu_fallback::Kernel<"index_add_", sig::index_add_>::call(self, dim, index, source);
}

Tensor index_copy_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                         const Tensor& source) {
    if (auto r = dim_index_native(self, dim, index, source, 0)) return *r;
    return cpu_fallback::Kernel<"index_copy", sig::index_copy>::call(self, dim, index, source);
}

Tensor& index_copy_inplace_kernel(Tensor& self, int64_t dim, const Tensor& index,
                                  const Tensor& source) {
    if (auto r = dim_index_native(self, dim, index, source, 0)) {
        self.copy_(*r);
        return self;
    }
    return cpu_fallback::Kernel<"index_copy_", sig::index_copy_>::call(self, dim, index,
                                                                       source);
}

std::optional<Tensor> index_fill_native(const Tensor& self, int64_t dim, const Tensor& index,
                                        const Scalar& value) {
    if (!index_device_ok(self) || !index_device_ok(index) ||
        index_of(self.device()) != index_of(index.device()) || index.dtype() != DType::Int64) {
        return std::nullopt;
    }
    const auto code = dtype_code(self.dtype());
    if (!code) return std::nullopt;
    const int64_t num_index = index.numel();
    const auto geometry = dim_index_geometry(self, dim, index, num_index);
    if (!geometry) return std::nullopt;

    const int index_device = index_of(self.device());
    const Tensor dense = contiguous_on_device(self);
    Tensor result = empty_on(self.sizes().vec(), self.dtype(), index_device);
    copy_on_device(result.data_ptr(), dense.data_ptr(),
                   static_cast<size_t>(result.numel()) * elementSize(self.dtype()), index_device);
    if (geometry->n == 0) return result;

    const Tensor picks = contiguous_on_device(index);
    {
        DeviceGuard guard(index_device);
        check_launch(tp_musa_index_dim(result.data_ptr(), nullptr, picks.data_ptr(), *code, I64,
                                       2, *geometry, value.toDouble(), value.to<int64_t>(),
                                       stream(index_device)),
                     "index_fill");
    }
    return result;
}

Tensor index_fill_scalar_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                                const Scalar& value) {
    if (auto r = index_fill_native(self, dim, index, value)) return *r;
    return cpu_fallback::Kernel<"index_fill.Scalar", sig::index_fill__Scalar>::call(
        self, dim, index, value);
}

Tensor index_fill_tensor_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                                const Tensor& value) {
    if (value.dim() != 0) {
        return cpu_fallback::Kernel<"index_fill.Tensor", sig::index_fill__Tensor>::call(
            self, dim, index, value);
    }
    if (auto r = index_fill_native(self, dim, index, value.item())) return *r;
    return cpu_fallback::Kernel<"index_fill.Tensor", sig::index_fill__Tensor>::call(
        self, dim, index, value);
}

Tensor& index_fill_scalar_inplace_kernel(Tensor& self, int64_t dim, const Tensor& index,
                                         const Scalar& value) {
    if (auto r = index_fill_native(self, dim, index, value)) {
        self.copy_(*r);
        return self;
    }
    return cpu_fallback::Kernel<"index_fill_.Scalar", sig::index_fill___Scalar>::call(
        self, dim, index, value);
}

Tensor& index_fill_tensor_inplace_kernel(Tensor& self, int64_t dim, const Tensor& index,
                                         const Tensor& value) {
    if (value.dim() == 0) {
        if (auto r = index_fill_native(self, dim, index, value.item())) {
            self.copy_(*r);
            return self;
        }
    }
    return cpu_fallback::Kernel<"index_fill_.Tensor", sig::index_fill___Tensor>::call(
        self, dim, index, value);
}

Tensor take_kernel(const Tensor& self, const Tensor& index) {
    if (!index_device_ok(self) || !index_device_ok(index) ||
        index_of(self.device()) != index_of(index.device()) || !index_dtype_ok(index.dtype())) {
        return cpu_fallback::Kernel<"take", sig::take>::call(self, index);
    }
    const auto code = dtype_code(self.dtype());
    const auto index_code = dtype_code(index.dtype());
    if (!code || !index_code) {
        return cpu_fallback::Kernel<"take", sig::take>::call(self, index);
    }

    const int index_device = index_of(self.device());
    const Tensor flat = self.reshape({self.numel()});
    const Tensor source = contiguous_on_device(flat);
    const Tensor picks = contiguous_on_device(index);
    Tensor out = empty_on({index.numel()}, self.dtype(), index_device);
    if (out.numel() == 0) return out;

    std::vector<int64_t> out_shape = index.sizes().vec();
    Geo g;
    g.nd = 1;
    g.n = out.numel();
    g.sizes[0] = out.numel();
    g.a_stride[0] = 1;
    g.c_stride[0] = 1;
    {
        DeviceGuard guard(index_device);
        check_launch(tp_musa_index_select(out.data_ptr(), source.data_ptr(), picks.data_ptr(),
                                          *code, *index_code, 0,
                                          static_cast<int>(self.numel()), g, stream(index_device)),
                     "take");
    }
    return out.reshape(out_shape);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSAIndexKernels) {
    m.impl("index_select", static_cast<sig::index_select*>(&index_select_kernel));
    m.impl("take", static_cast<sig::take*>(&take_kernel));
    m.impl("gather", static_cast<sig::gather*>(&gather_kernel));
    m.impl("masked_select", static_cast<sig::masked_select*>(&masked_select_kernel));
    m.impl("masked_scatter", static_cast<sig::masked_scatter*>(&masked_scatter_kernel));
    m.impl("scatter.src", static_cast<sig::scatter__src*>(&scatter_src_kernel));
    m.impl("scatter.value", static_cast<sig::scatter__value*>(&scatter_value_kernel));
    m.impl("scatter_.src", static_cast<sig::scatter___src*>(&scatter_inplace_src_kernel));
    m.impl("scatter_.value", static_cast<sig::scatter___value*>(&scatter_inplace_value_kernel));
    m.impl("scatter_add", static_cast<sig::scatter_add*>(&scatter_add_kernel));
    m.impl("scatter_add_", static_cast<sig::scatter_add_*>(&scatter_add_inplace_kernel));
    m.impl("index_add", static_cast<sig::index_add*>(&index_add_kernel));
    m.impl("index_add_", static_cast<sig::index_add_*>(&index_add_inplace_kernel));
    m.impl("index_copy", static_cast<sig::index_copy*>(&index_copy_kernel));
    m.impl("index_copy_", static_cast<sig::index_copy_*>(&index_copy_inplace_kernel));
    m.impl("index_fill.Tensor", static_cast<sig::index_fill__Tensor*>(&index_fill_tensor_kernel));
    m.impl("index_fill.Scalar", static_cast<sig::index_fill__Scalar*>(&index_fill_scalar_kernel));
    m.impl("index_fill_.Tensor",
           static_cast<sig::index_fill___Tensor*>(&index_fill_tensor_inplace_kernel));
    m.impl("index_fill_.Scalar",
           static_cast<sig::index_fill___Scalar*>(&index_fill_scalar_inplace_kernel));
}

} // namespace musa
} // namespace tensorplay