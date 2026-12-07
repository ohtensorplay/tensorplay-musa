// Host dispatch for argmax/argmin, cumsum/cumprod, sort/argsort, topk,
// nonzero, and unique/unique_consecutive on MUSA devices.

#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include "Dispatcher.h"
#include "MusaKernels.h"
#include "CpuFallback.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

namespace sig = kernel_signatures;

namespace {
struct Shape8 {
    int nd = 0;
    int64_t sizes[8] = {};
};
} // namespace

extern "C" {
int tp_musa_arg_reduce(const void* src, int64_t* dst, int dtype, int64_t outer, int64_t dim_sz,
                       int64_t inner, int is_min, musaStream_t s);
int tp_musa_cum(const void* src, void* dst, int dtype, int64_t outer, int64_t dim_sz,
                int64_t inner, int is_prod, musaStream_t s);
int tp_musa_sort_small(const void* src, void* dst_val, int64_t* dst_idx, int dtype, int64_t rows,
                       int64_t cols, int descending, musaStream_t s);
int tp_musa_sort_row_cub(const void* src, void* dst_val, int64_t* dst_idx, int dtype, int64_t n,
                         int descending, void* scratch, size_t* scratch_bytes, musaStream_t s);
int tp_musa_nonzero_scan(const void* src, int dtype, int64_t n, int64_t* flags, int64_t* offsets,
                         void* temp, size_t* temp_bytes, musaStream_t s);
int tp_musa_nonzero_scatter(const int64_t* flags, const int64_t* offsets, int64_t* out, int64_t n,
                            Shape8 shape, musaStream_t s);
int tp_musa_unique_flags_scan(const void* sorted, int dtype, int64_t n, int64_t* flags,
                              int64_t* scan, void* temp, size_t* temp_bytes, musaStream_t s);
int tp_musa_unique_scatter(const void* sorted, const int64_t* orig_idx, const int64_t* flags,
                           const int64_t* scan, void* uniques, int64_t* head_pos,
                           int64_t* inverse, int64_t* counts, int dtype, int64_t n,
                           int64_t num_unique, musaStream_t s);
}

namespace {

int64_t wrap_dim(int64_t d, int64_t ndim) {
    if (d < 0) d += ndim;
    TP_CHECK(d >= 0 && d < ndim, "dimension out of range: ", d, " for ndim=", ndim);
    return d;
}

// ---------------------------------------------------------------------------
// Argmax / Argmin
// ---------------------------------------------------------------------------

Tensor run_arg_reduce(const Tensor& self, std::optional<int64_t> dim, bool keepdim, bool is_min) {
    const int index = index_of(self.device());
    TP_CHECK(self.numel() > 0, "argmax/argmin: cannot perform reduction on empty tensor");
    Tensor x = contiguous_on_device(self);
    const auto code = dtype_code(x.dtype());
    TP_CHECK(code.has_value(), "MUSA argmax/argmin: unsupported dtype");

    if (!dim.has_value()) {
        Tensor out = empty_on({}, DType::Int64, index);
        DeviceGuard guard(index);
        check_launch(tp_musa_arg_reduce(x.data_ptr(), out.data_ptr<int64_t>(), *code, 1, x.numel(),
                                        1, is_min ? 1 : 0, stream(index)),
                     is_min ? "argmin" : "argmax");
        return out;
    }

    const int64_t ndim = x.dim();
    if (ndim == 0) {
        Tensor out = empty_on({}, DType::Int64, index);
        out.zero_();
        return out;
    }
    const int64_t d = wrap_dim(*dim, ndim);
    int64_t outer = 1, inner = 1;
    std::vector<int64_t> out_shape;
    for (int64_t i = 0; i < ndim; ++i) {
        if (i < d) outer *= x.size(i);
        else if (i > d) inner *= x.size(i);
        if (i == d) {
            if (keepdim) out_shape.push_back(1);
        } else {
            out_shape.push_back(x.size(i));
        }
    }
    Tensor out = empty_on(out_shape, DType::Int64, index);
    DeviceGuard guard(index);
    check_launch(tp_musa_arg_reduce(x.data_ptr(), out.data_ptr<int64_t>(), *code, outer, x.size(d),
                                    inner, is_min ? 1 : 0, stream(index)),
                 is_min ? "argmin" : "argmax");
    return out;
}

Tensor argmax_kernel(const Tensor& self, std::optional<int64_t> dim, bool keepdim) {
    return run_arg_reduce(self, dim, keepdim, false);
}

Tensor argmin_kernel(const Tensor& self, std::optional<int64_t> dim, bool keepdim) {
    return run_arg_reduce(self, dim, keepdim, true);
}

// ---------------------------------------------------------------------------
// Cumsum / Cumprod
// ---------------------------------------------------------------------------

Tensor run_cum(const Tensor& self, int64_t dim, std::optional<DType> dtype, bool is_prod) {
    const int index = index_of(self.device());
    DType out_dt = dtype.value_or(self.dtype());
    if (out_dt == DType::Bool || out_dt == DType::Int8 || out_dt == DType::UInt8 ||
        out_dt == DType::Int16) {
        if (!dtype.has_value()) out_dt = DType::Int64;
    }
    Tensor x = self.dtype() == out_dt ? self : to_dtype(self, out_dt);
    x = contiguous_on_device(x);
    Tensor out = empty_on(x.sizes().vec(), out_dt, index);
    if (x.numel() == 0) return out;
    if (x.dim() == 0) {
        strided_copy(out, x);
        return out;
    }
    const int64_t d = wrap_dim(dim, x.dim());
    int64_t outer = 1, inner = 1;
    for (int64_t i = 0; i < d; ++i) outer *= x.size(i);
    for (int64_t i = d + 1; i < x.dim(); ++i) inner *= x.size(i);
    const auto code = dtype_code(out_dt);
    TP_CHECK(code.has_value(), "MUSA cumsum/cumprod: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_cum(x.data_ptr(), out.data_ptr(), *code, outer, x.size(d), inner,
                             is_prod ? 1 : 0, stream(index)),
                 is_prod ? "cumprod" : "cumsum");
    return out;
}

Tensor cumsum_kernel(const Tensor& self, int64_t dim, std::optional<DType> dtype) {
    return run_cum(self, dim, dtype, false);
}

Tensor cumprod_kernel(const Tensor& self, int64_t dim, std::optional<DType> dtype) {
    return run_cum(self, dim, dtype, true);
}

// ---------------------------------------------------------------------------
// Sort / Argsort / TopK
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> sort_kernel(const Tensor& self, int64_t dim, bool descending) {
    const int index = index_of(self.device());
    if (self.numel() == 0) {
        return {empty_on(self.sizes().vec(), self.dtype(), index),
                empty_on(self.sizes().vec(), DType::Int64, index)};
    }
    if (self.dim() == 0) {
        Tensor idx = empty_on({}, DType::Int64, index);
        idx.zero_();
        return {self.clone(), idx};
    }
    const int64_t ndim = self.dim();
    const int64_t d = wrap_dim(dim, ndim);
    bool transposed = (d != ndim - 1);
    Tensor x = transposed ? self.transpose(d, ndim - 1) : self;
    x = contiguous_on_device(x);
    const int64_t cols = x.size(ndim - 1);
    const int64_t rows = x.numel() / cols;

    Tensor vals = empty_on(x.sizes().vec(), x.dtype(), index);
    Tensor idxs = empty_on(x.sizes().vec(), DType::Int64, index);
    const auto code = dtype_code(x.dtype());
    TP_CHECK(code.has_value(), "MUSA sort: unsupported dtype");

    DeviceGuard guard(index);
    if (cols <= 1024) {
        check_launch(tp_musa_sort_small(x.data_ptr(), vals.data_ptr(), idxs.data_ptr<int64_t>(),
                                        *code, rows, cols, descending ? 1 : 0, stream(index)),
                     "sort");
    } else {
        size_t scratch_bytes = 0;
        check_launch(tp_musa_sort_row_cub(x.data_ptr(), vals.data_ptr(), idxs.data_ptr<int64_t>(),
                                          *code, cols, descending ? 1 : 0, nullptr, &scratch_bytes,
                                          stream(index)),
                     "sort_cub_query");
        DataPtr scratch =
            allocator()->allocate(scratch_bytes, Device(DeviceType::PrivateUse1, index));
        const size_t elem_sz = elementSize(x.dtype());
        const char* src_base = static_cast<const char*>(x.data_ptr());
        char* val_base = static_cast<char*>(vals.data_ptr());
        int64_t* idx_base = idxs.data_ptr<int64_t>();
        for (int64_t r = 0; r < rows; ++r) {
            check_launch(tp_musa_sort_row_cub(src_base + r * cols * elem_sz,
                                              val_base + r * cols * elem_sz, idx_base + r * cols,
                                              *code, cols, descending ? 1 : 0, scratch.get(),
                                              &scratch_bytes, stream(index)),
                         "sort_cub");
        }
    }
    if (transposed) {
        vals = contiguous_on_device(vals.transpose(d, ndim - 1));
        idxs = contiguous_on_device(idxs.transpose(d, ndim - 1));
    }
    return {vals, idxs};
}

Tensor argsort_kernel(const Tensor& self, int64_t dim, bool descending) {
    return std::get<1>(sort_kernel(self, dim, descending));
}

std::tuple<Tensor, Tensor> topk_kernel(const Tensor& self, int64_t k, int64_t dim, bool largest,
                                       bool sorted, int64_t impl) {
    (void)sorted;
    (void)impl;
    const int64_t ndim = self.dim();
    if (ndim == 0) {
        TP_CHECK(k == 0 || k == 1, "topk: k out of range for 0D tensor");
        const int index = index_of(self.device());
        Tensor idx = empty_on({}, DType::Int64, index);
        idx.zero_();
        return {self.clone(), idx};
    }
    const int64_t d = wrap_dim(dim, ndim);
    TP_CHECK(k >= 0 && k <= self.size(d), "topk: selected index k=", k, " out of range [0, ",
             self.size(d), "]");
    auto [sv, si] = sort_kernel(self, d, largest);
    Tensor tv = contiguous_on_device(sv.narrow(d, 0, k));
    Tensor ti = contiguous_on_device(si.narrow(d, 0, k));
    return {tv, ti};
}

// ---------------------------------------------------------------------------
// Nonzero
// ---------------------------------------------------------------------------

Tensor nonzero_kernel(const Tensor& self) {
    const int index = index_of(self.device());
    const int64_t ndim = self.dim();
    if (self.numel() == 0) {
        return empty_on({0, ndim}, DType::Int64, index);
    }
    TP_CHECK(ndim <= 8, "MUSA nonzero supports up to 8 dimensions");
    Tensor x = contiguous_on_device(self);
    const int64_t n = x.numel();
    const auto code = dtype_code(x.dtype());
    TP_CHECK(code.has_value(), "MUSA nonzero: unsupported dtype");

    Tensor flags = empty_on({n}, DType::Int64, index);
    Tensor offsets = empty_on({n}, DType::Int64, index);
    size_t temp_bytes = 0;
    DeviceGuard guard(index);
    check_launch(tp_musa_nonzero_scan(x.data_ptr(), *code, n, flags.data_ptr<int64_t>(),
                                      offsets.data_ptr<int64_t>(), nullptr, &temp_bytes,
                                      stream(index)),
                 "nonzero_query");
    DataPtr temp = allocator()->allocate(std::max<size_t>(temp_bytes, 16),
                                         Device(DeviceType::PrivateUse1, index));
    check_launch(tp_musa_nonzero_scan(x.data_ptr(), *code, n, flags.data_ptr<int64_t>(),
                                      offsets.data_ptr<int64_t>(), temp.get(), &temp_bytes,
                                      stream(index)),
                 "nonzero_scan");
    int64_t last_flag = 0, last_off = 0;
    copy_to_host(&last_flag, flags.data_ptr<int64_t>() + (n - 1), sizeof(int64_t), index, false);
    copy_to_host(&last_off, offsets.data_ptr<int64_t>() + (n - 1), sizeof(int64_t), index, false);
    const int64_t count = last_off + last_flag;

    Tensor out = empty_on({count, ndim}, DType::Int64, index);
    if (count == 0 || ndim == 0) return out;
    Shape8 shape{};
    shape.nd = static_cast<int>(ndim);
    for (int d = 0; d < shape.nd; ++d) shape.sizes[d] = x.size(d);
    check_launch(tp_musa_nonzero_scatter(flags.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(),
                                         out.data_ptr<int64_t>(), n, shape, stream(index)),
                 "nonzero_scatter");
    return out;
}

// ---------------------------------------------------------------------------
// Unique / Unique Consecutive
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor, Tensor> run_unique(const Tensor& self, bool sorted_flag,
                                              bool return_inverse, bool return_counts,
                                              bool consecutive) {
    (void)sorted_flag;
    const int index = index_of(self.device());
    if (self.numel() == 0) {
        return {empty_on({0}, self.dtype(), index),
                return_inverse ? empty_on(self.sizes().vec(), DType::Int64, index)
                               : empty_on({0}, DType::Int64, index),
                empty_on({0}, DType::Int64, index)};
    }
    DType orig_dt = self.dtype();
    DType work_dt = orig_dt;
    if (orig_dt == DType::Float16 || orig_dt == DType::BFloat16) work_dt = DType::Float32;
    else if (orig_dt == DType::Int8 || orig_dt == DType::UInt8 || orig_dt == DType::Int16 ||
             orig_dt == DType::Bool) {
        work_dt = DType::Int64;
    }

    Tensor flat = contiguous_on_device(self.dtype() == work_dt ? self : to_dtype(self, work_dt))
                      .reshape({self.numel()});
    const int64_t n = flat.numel();
    Tensor sorted_vals;
    Tensor orig_idx;
    if (consecutive) {
        sorted_vals = flat;
    } else {
        auto [sv, si] = sort_kernel(flat, 0, false);
        sorted_vals = sv;
        orig_idx = si;
    }

    const auto code = dtype_code(work_dt);
    TP_CHECK(code.has_value(), "MUSA unique: unsupported dtype");
    Tensor flags = empty_on({n}, DType::Int64, index);
    Tensor scan = empty_on({n}, DType::Int64, index);
    size_t temp_bytes = 0;
    DeviceGuard guard(index);
    check_launch(tp_musa_unique_flags_scan(sorted_vals.data_ptr(), *code, n,
                                           flags.data_ptr<int64_t>(), scan.data_ptr<int64_t>(),
                                           nullptr, &temp_bytes, stream(index)),
                 "unique_query");
    DataPtr temp = allocator()->allocate(std::max<size_t>(temp_bytes, 16),
                                         Device(DeviceType::PrivateUse1, index));
    check_launch(tp_musa_unique_flags_scan(sorted_vals.data_ptr(), *code, n,
                                           flags.data_ptr<int64_t>(), scan.data_ptr<int64_t>(),
                                           temp.get(), &temp_bytes, stream(index)),
                 "unique_scan");
    int64_t last_flag = 0, last_scan = 0;
    copy_to_host(&last_flag, flags.data_ptr<int64_t>() + (n - 1), sizeof(int64_t), index, false);
    copy_to_host(&last_scan, scan.data_ptr<int64_t>() + (n - 1), sizeof(int64_t), index, false);
    const int64_t num_unique = last_scan + last_flag;

    Tensor uniques = empty_on({num_unique}, work_dt, index);
    Tensor head_pos = return_counts ? empty_on({num_unique}, DType::Int64, index) : Tensor();
    Tensor counts =
        return_counts ? empty_on({num_unique}, DType::Int64, index) : empty_on({0}, DType::Int64, index);
    Tensor inverse = return_inverse ? empty_on(self.sizes().vec(), DType::Int64, index)
                                    : empty_on({0}, DType::Int64, index);

    check_launch(tp_musa_unique_scatter(
                     sorted_vals.data_ptr(), orig_idx.defined() ? orig_idx.data_ptr<int64_t>() : nullptr,
                     flags.data_ptr<int64_t>(), scan.data_ptr<int64_t>(), uniques.data_ptr(),
                     head_pos.defined() ? head_pos.data_ptr<int64_t>() : nullptr,
                     return_inverse ? inverse.data_ptr<int64_t>() : nullptr,
                     return_counts ? counts.data_ptr<int64_t>() : nullptr, *code, n, num_unique,
                     stream(index)),
                 "unique_scatter");

    if (work_dt != orig_dt) uniques = to_dtype(uniques, orig_dt);
    return {uniques, inverse, counts};
}

std::tuple<Tensor, Tensor, Tensor> unique2_kernel(const Tensor& self, bool sorted,
                                                  bool return_inverse, bool return_counts) {
    return run_unique(self, sorted, return_inverse, return_counts, false);
}

std::tuple<Tensor, Tensor> unique1_kernel(const Tensor& self, bool sorted, bool return_inverse) {
    auto [u, inv, cnt] = run_unique(self, sorted, return_inverse, false, false);
    (void)cnt;
    return {u, inv};
}

std::tuple<Tensor, Tensor, Tensor> unique_consecutive_kernel(const Tensor& self,
                                                             bool return_inverse,
                                                             bool return_counts,
                                                             std::optional<int64_t> dim) {
    TP_CHECK(!dim.has_value(), "MUSA unique_consecutive along dim falls back to host");
    return run_unique(self, true, return_inverse, return_counts, true);
}

Tensor searchsorted_tensor_kernel(const Tensor& sorted_sequence, const Tensor& self, bool out_int32,
                                  bool right, const std::optional<std::string>& side,
                                  const std::optional<Tensor>& sorter) {
    bool is_right = right || (side.has_value() && *side == "right");
    if ((!sorter || !sorter->defined()) && sorted_sequence.device().is_privateuse1() &&
        self.device().is_privateuse1()) {
        const DType dt = (isFloatingType(sorted_sequence.dtype()) || isFloatingType(self.dtype()))
                             ? DType::Float32
                             : sorted_sequence.dtype();
        if (auto code = dtype_code(dt)) {
            const int index = index_of(sorted_sequence.device());
            Tensor seq = to_dtype(contiguous_on_device(sorted_sequence), dt);
            Tensor vals = to_dtype(contiguous_on_device(self), dt);
            const bool seq_1d = (seq.dim() == 1);
            const int64_t seq_len = seq.size(seq.dim() - 1);
            const int64_t val_len = vals.dim() == 0 ? 1 : vals.size(vals.dim() - 1);
            const int64_t num_rows = vals.numel() == 0 ? 0 : vals.numel() / val_len;
            if (seq_1d || (seq.numel() / seq_len == num_rows)) {
                Tensor out = empty_on(vals.sizes().vec(), out_int32 ? DType::Int32 : DType::Int64,
                                      index);
                if (out.numel() > 0) {
                    DeviceGuard guard(index);
                    check_launch(tp_musa_searchsorted(seq.data_ptr(), vals.data_ptr(),
                                                      out.data_ptr(), *code, num_rows, seq_len,
                                                      val_len, seq_1d ? 1 : 0, is_right ? 1 : 0,
                                                      out_int32 ? 1 : 0, stream(index)),
                                 "searchsorted");
                }
                return out;
            }
        }
    }
    return cpu_fallback::Kernel<"searchsorted.Tensor", sig::searchsorted__Tensor>::call(
        sorted_sequence, self, out_int32, right, side, sorter);
}

Tensor searchsorted_scalar_kernel(const Tensor& sorted_sequence, const Scalar& self, bool out_int32,
                                  bool right, const std::optional<std::string>& side,
                                  const std::optional<Tensor>& sorter) {
    if (sorted_sequence.device().is_privateuse1()) {
        Tensor t = empty_on({}, sorted_sequence.dtype(), index_of(sorted_sequence.device()));
        t.fill_(self);
        return searchsorted_tensor_kernel(sorted_sequence, t, out_int32, right, side, sorter);
    }
    return cpu_fallback::Kernel<"searchsorted.Scalar", sig::searchsorted__Scalar>::call(
        sorted_sequence, self, out_int32, right, side, sorter);
}

Tensor bucketize_tensor_kernel(const Tensor& self, const Tensor& boundaries, bool out_int32,
                               bool right) {
    return searchsorted_tensor_kernel(boundaries, self, out_int32, right, std::nullopt,
                                      std::nullopt);
}

Tensor bucketize_scalar_kernel(const Scalar& self, const Tensor& boundaries, bool out_int32,
                               bool right) {
    return searchsorted_scalar_kernel(boundaries, self, out_int32, right, std::nullopt,
                                      std::nullopt);
}

Tensor bincount_kernel(const Tensor& self, const std::optional<Tensor>& weights,
                       int64_t minlength) {
    if ((!weights || !weights->defined()) && self.device().is_privateuse1() && self.dim() == 1 &&
        (self.dtype() == DType::Int64 || self.dtype() == DType::Int32)) {
        const int index = index_of(self.device());
        int64_t bins = minlength;
        if (self.numel() > 0) {
            int64_t mx = Tensor::amax(self, {0}, false).item().to<int64_t>();
            if (mx + 1 > bins) bins = mx + 1;
        }
        Tensor out = empty_on({bins}, DType::Int64, index);
        if (bins > 0) {
            out.fill_(Scalar(int64_t(0)));
            Tensor x = contiguous_on_device(self);
            if (x.numel() > 0) {
                DeviceGuard guard(index);
                check_launch(tp_musa_bincount_int(x.data_ptr(),
                                                  static_cast<int64_t*>(out.data_ptr()),
                                                  *dtype_code(x.dtype()), x.numel(), bins,
                                                  stream(index)),
                             "bincount");
            }
        }
        return out;
    }
    return cpu_fallback::Kernel<"bincount", sig::bincount>::call(self, weights, minlength);
}

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSASelectionKernels) {
    m.impl("argmax", static_cast<sig::argmax*>(&argmax_kernel));
    m.impl("argmin", static_cast<sig::argmin*>(&argmin_kernel));
    m.impl("cumsum", static_cast<sig::cumsum*>(&cumsum_kernel));
    m.impl("cumprod", static_cast<sig::cumprod*>(&cumprod_kernel));
    m.impl("sort", static_cast<sig::sort*>(&sort_kernel));
    m.impl("argsort", static_cast<sig::argsort*>(&argsort_kernel));
    m.impl("topk", static_cast<sig::topk*>(&topk_kernel));
    m.impl("nonzero", static_cast<sig::nonzero*>(&nonzero_kernel));
    m.impl("unique", static_cast<sig::unique*>(&unique2_kernel));
    m.impl("_unique2", static_cast<sig::_unique2*>(&unique2_kernel));
    m.impl("_unique", static_cast<sig::_unique*>(&unique1_kernel));
    m.impl("unique_consecutive",
           static_cast<sig::unique_consecutive*>(&unique_consecutive_kernel));
    m.impl("searchsorted.Tensor",
           static_cast<sig::searchsorted__Tensor*>(&searchsorted_tensor_kernel));
    m.impl("searchsorted.Scalar",
           static_cast<sig::searchsorted__Scalar*>(&searchsorted_scalar_kernel));
    m.impl("bucketize.Tensor", static_cast<sig::bucketize__Tensor*>(&bucketize_tensor_kernel));
    m.impl("bucketize.Scalar", static_cast<sig::bucketize__Scalar*>(&bucketize_scalar_kernel));
    m.impl("bincount", static_cast<sig::bincount*>(&bincount_kernel));
}

} // namespace
} // namespace musa
} // namespace tensorplay
