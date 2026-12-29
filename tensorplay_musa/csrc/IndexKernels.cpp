// Index selection and masked selection: index_select replaces one axis with a
// list of indices, gather reads one entry per output position along a chosen
// axis, and the masked pair compacts the selected entries or scatters them
// back.  All read the source in place; only the output is materialized.

#include <optional>
#include <vector>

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
        return audited_host_fallback<"index_select", sig::index_select>(self, dim, index);
    }
    const auto axis = normalize_dim(dim, self.dim());
    const auto code = dtype_code(self.dtype());
    const auto index_code = dtype_code(index.dtype());
    if (!axis || !code || !index_code || index.dim() != 1) {
        return audited_host_fallback<"index_select", sig::index_select>(self, dim, index);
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
        return audited_host_fallback<"gather", sig::gather>(self, dim, index);
    }
    const auto axis = normalize_dim(dim, self.dim());
    const auto code = dtype_code(self.dtype());
    const auto index_code = dtype_code(index.dtype());
    if (!axis || !code || !index_code || index.dim() != self.dim()) {
        return audited_host_fallback<"gather", sig::gather>(self, dim, index);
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
        return audited_host_fallback<"masked_select", sig::masked_select>(self, mask);
    }
    const auto code = dtype_code(self.dtype());
    const auto shape = checked_broadcast(self.sizes().vec(), mask.sizes().vec());
    if (!code || !shape) {
        return audited_host_fallback<"masked_select", sig::masked_select>(self, mask);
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
        return audited_host_fallback<"masked_scatter", sig::masked_scatter>(self, mask,
                                                                                 source);
    }
    const auto code = dtype_code(self.dtype());
    const auto shape = checked_broadcast(self.sizes().vec(), mask.sizes().vec());
    if (!code || !shape || *shape != self.sizes().vec()) {
        return audited_host_fallback<"masked_scatter", sig::masked_scatter>(self, mask,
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
    return audited_host_fallback<"scatter.src", sig::scatter__src>(self, dim, index, src);
}

Tensor scatter_value_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                            const Scalar& value) {
    const Tensor full = Tensor::full({}, value, self.dtype(), self.device());
    if (auto r = scatter_native(self, dim, index, full, false)) return *r;
    return audited_host_fallback<"scatter.value", sig::scatter__value>(self, dim, index,
                                                                             value);
}

Tensor& scatter_inplace_src_kernel(Tensor& self, int64_t dim, const Tensor& index,
                                   const Tensor& src) {
    if (auto r = scatter_native(self, dim, index, src, false)) {
        self.copy_(*r);
        return self;
    }
    return audited_host_fallback<"scatter_.src", sig::scatter___src>(self, dim, index,
                                                                          src);
}

Tensor& scatter_inplace_value_kernel(Tensor& self, int64_t dim, const Tensor& index,
                                     const Scalar& value) {
    const Tensor full = Tensor::full({}, value, self.dtype(), self.device());
    if (auto r = scatter_native(self, dim, index, full, false)) {
        self.copy_(*r);
        return self;
    }
    return audited_host_fallback<"scatter_.value", sig::scatter___value>(self, dim, index,
                                                                              value);
}

Tensor scatter_add_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                          const Tensor& src) {
    if (auto r = scatter_native(self, dim, index, src, true)) return *r;
    return audited_host_fallback<"scatter_add", sig::scatter_add>(self, dim, index, src);
}

Tensor& scatter_add_inplace_kernel(Tensor& self, int64_t dim, const Tensor& index,
                                   const Tensor& src) {
    if (auto r = scatter_native(self, dim, index, src, true)) {
        self.copy_(*r);
        return self;
    }
    return audited_host_fallback<"scatter_add_", sig::scatter_add_>(self, dim, index,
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
    return audited_host_fallback<"index_add", sig::index_add>(self, dim, index, source);
}

Tensor& index_add_inplace_kernel(Tensor& self, int64_t dim, const Tensor& index,
                                 const Tensor& source) {
    if (auto r = dim_index_native(self, dim, index, source, 1)) {
        self.copy_(*r);
        return self;
    }
    return audited_host_fallback<"index_add_", sig::index_add_>(self, dim, index, source);
}

Tensor index_copy_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                         const Tensor& source) {
    if (auto r = dim_index_native(self, dim, index, source, 0)) return *r;
    return audited_host_fallback<"index_copy", sig::index_copy>(self, dim, index, source);
}

Tensor& index_copy_inplace_kernel(Tensor& self, int64_t dim, const Tensor& index,
                                  const Tensor& source) {
    if (auto r = dim_index_native(self, dim, index, source, 0)) {
        self.copy_(*r);
        return self;
    }
    return audited_host_fallback<"index_copy_", sig::index_copy_>(self, dim, index,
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
    return audited_host_fallback<"index_fill.Scalar", sig::index_fill__Scalar>(
        self, dim, index, value);
}

Tensor index_fill_tensor_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                                const Tensor& value) {
    if (value.dim() != 0) {
        return audited_host_fallback<"index_fill.Tensor", sig::index_fill__Tensor>(
            self, dim, index, value);
    }
    if (auto r = index_fill_native(self, dim, index, value.item())) return *r;
    return audited_host_fallback<"index_fill.Tensor", sig::index_fill__Tensor>(
        self, dim, index, value);
}

Tensor& index_fill_scalar_inplace_kernel(Tensor& self, int64_t dim, const Tensor& index,
                                         const Scalar& value) {
    if (auto r = index_fill_native(self, dim, index, value)) {
        self.copy_(*r);
        return self;
    }
    return audited_host_fallback<"index_fill_.Scalar", sig::index_fill___Scalar>(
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
    return audited_host_fallback<"index_fill_.Tensor", sig::index_fill___Tensor>(
        self, dim, index, value);
}

Tensor take_kernel(const Tensor& self, const Tensor& index) {
    if (!index_device_ok(self) || !index_device_ok(index) ||
        index_of(self.device()) != index_of(index.device()) || !index_dtype_ok(index.dtype())) {
        return audited_host_fallback<"take", sig::take>(self, index);
    }
    const auto code = dtype_code(self.dtype());
    const auto index_code = dtype_code(index.dtype());
    if (!code || !index_code) {
        return audited_host_fallback<"take", sig::take>(self, index);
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

// Native GPU implementation of index.Tensor covering single-axis integer
// indexing (1D or N-D index, negative indices wrapped), single boolean mask
// indexing, and leading-dimension multi-tensor integer indexing.
std::optional<Tensor> index_tensor_native(const Tensor& self,
                                          const std::vector<std::optional<Tensor>>& indices) {
    if (!index_device_ok(self)) return std::nullopt;
    const int dev = index_of(self.device());
    const auto code = dtype_code(self.dtype());
    if (!code) return std::nullopt;

    std::vector<int64_t> active_axes;
    active_axes.reserve(indices.size());
    for (size_t i = 0; i < indices.size(); ++i) {
        if (indices[i].has_value() && indices[i]->defined()) {
            active_axes.push_back(static_cast<int64_t>(i));
        }
    }
    if (active_axes.empty()) return self;

    // Case 1: single boolean/uint8 mask matching self shape.
    if (active_axes.size() == 1 && active_axes[0] == 0) {
        const Tensor& idx = *indices[0];
        if (mask_dtype_ok(idx.dtype()) && idx.device().is_privateuse1() &&
            index_of(idx.device()) == dev && idx.sizes().vec() == self.sizes().vec()) {
            return masked_select_kernel(self, idx);
        }
    }

    // Case 2: single integer index tensor at axis d (arbitrary index rank).
    if (active_axes.size() == 1) {
        const int64_t axis = active_axes[0];
        if (axis >= self.dim()) return std::nullopt;
        const Tensor& idx = *indices[static_cast<size_t>(axis)];
        if (!index_device_ok(idx) || index_of(idx.device()) != dev ||
            !index_dtype_ok(idx.dtype())) {
            return std::nullopt;
        }
        const auto idx_code = dtype_code(idx.dtype());
        if (!idx_code) return std::nullopt;

        const Tensor source = contiguous_on_device(self);
        const Tensor flat_idx = contiguous_on_device(idx).reshape({idx.numel()});
        std::vector<int64_t> flat_shape = source.sizes().vec();
        flat_shape[static_cast<size_t>(axis)] = flat_idx.numel();
        Tensor out_flat = empty_on(flat_shape, source.dtype(), dev);
        if (out_flat.numel() > 0) {
            const Geo g = selection_geo(source, out_flat);
            DeviceGuard guard(dev);
            check_launch(tp_musa_index_select(out_flat.data_ptr(), source.data_ptr(),
                                              flat_idx.data_ptr(), *code, *idx_code,
                                              static_cast<int>(axis), source.size(axis), g,
                                              stream(dev)),
                         "index.Tensor");
        }
        // Replace axis with idx.sizes().
        std::vector<int64_t> final_shape;
        final_shape.reserve(static_cast<size_t>(self.dim() - 1 + idx.dim()));
        for (int64_t d = 0; d < axis; ++d) final_shape.push_back(self.size(d));
        for (int64_t d = 0; d < idx.dim(); ++d) final_shape.push_back(idx.size(d));
        for (int64_t d = axis + 1; d < self.dim(); ++d) final_shape.push_back(self.size(d));
        return out_flat.reshape(final_shape);
    }

    // Case 3: contiguous leading integer index tensors at axes 0..k-1.
    const int64_t k = static_cast<int64_t>(active_axes.size());
    if (k <= self.dim()) {
        bool leading = true;
        for (int64_t i = 0; i < k; ++i) {
            if (active_axes[static_cast<size_t>(i)] != i) {
                leading = false;
                break;
            }
            const Tensor& t = *indices[static_cast<size_t>(i)];
            if (!index_device_ok(t) || index_of(t.device()) != dev || !index_dtype_ok(t.dtype())) {
                leading = false;
                break;
            }
        }
        if (leading) {
            std::vector<int64_t> bshape = indices[0]->sizes().vec();
            for (int64_t i = 1; i < k; ++i) {
                auto next = checked_broadcast(bshape, indices[static_cast<size_t>(i)]->sizes().vec());
                if (!next) return std::nullopt;
                bshape = std::move(*next);
            }
            // Compute flattened index = sum_{i=0..k-1} wrapped(idx_i) * stride_i.
            int64_t lead_size = 1;
            for (int64_t i = 0; i < k; ++i) lead_size *= self.size(i);
            int64_t stride = lead_size;
            Tensor flat_idx;
            for (int64_t i = 0; i < k; ++i) {
                const int64_t dim_sz = self.size(i);
                stride /= dim_sz;
                Tensor idx_i = to_dtype(contiguous_on_device(indices[static_cast<size_t>(i)]->expand(bshape)),
                                        DType::Int64);
                Tensor wrapped =
                    Tensor::where(idx_i.lt(Scalar(int64_t(0))), idx_i.add(Scalar(dim_sz)), idx_i);
                Tensor contrib = (stride == 1) ? wrapped : wrapped.mul(Scalar(stride));
                flat_idx = (i == 0) ? contrib : flat_idx.add(contrib);
            }
            std::vector<int64_t> src_flat_shape;
            src_flat_shape.push_back(lead_size);
            for (int64_t d = k; d < self.dim(); ++d) src_flat_shape.push_back(self.size(d));
            Tensor src_flat = contiguous_on_device(self).reshape(src_flat_shape);
            Tensor idx_1d = contiguous_on_device(flat_idx).reshape({flat_idx.numel()});
            std::vector<int64_t> out_flat_shape = src_flat_shape;
            out_flat_shape[0] = idx_1d.numel();
            Tensor out_flat = empty_on(out_flat_shape, self.dtype(), dev);
            if (out_flat.numel() > 0) {
                const Geo g = selection_geo(src_flat, out_flat);
                DeviceGuard guard(dev);
                check_launch(tp_musa_index_select(out_flat.data_ptr(), src_flat.data_ptr(),
                                                  idx_1d.data_ptr(), *code, I64, 0, lead_size, g,
                                                  stream(dev)),
                             "index.Tensor");
            }
            std::vector<int64_t> final_shape = bshape;
            for (int64_t d = k; d < self.dim(); ++d) final_shape.push_back(self.size(d));
            return out_flat.reshape(final_shape);
        }
    }
    return std::nullopt;
}

Tensor index_tensor_kernel(const Tensor& self,
                           const std::vector<std::optional<Tensor>>& indices) {
    if (auto r = index_tensor_native(self, indices)) return *r;
    return audited_host_fallback<"index.Tensor", sig::index__Tensor>(self, indices);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSAIndexKernels) {
    m.impl("index.Tensor", static_cast<sig::index__Tensor*>(&index_tensor_kernel));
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