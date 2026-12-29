#include "MusaKernels.h"
#include "Mudnn.h"

#include <algorithm>
#include <cstring>
#include <numeric>

#include "Dispatcher.h"
#include "Exception.h"
#include "TypePromotion.h"

namespace tensorplay {
namespace musa {

std::optional<int> dtype_code(DType dtype) {
    switch (dtype) {
        case DType::Float32: return F32;
        case DType::Float16: return F16;
        case DType::BFloat16: return BF16;
        case DType::Int32: return I32;
        case DType::Int64: return I64;
        case DType::Bool: return BOOL;
        case DType::Float64: return F64;
        case DType::Int16: return I16;
        case DType::UInt8: return U8;
        case DType::Int8: return I8;
        default: return std::nullopt;
    }
}

bool native_float(DType dtype, int index) {
    if (dtype == DType::Float32 || dtype == DType::Float16 || dtype == DType::Float64) return true;
    if (dtype == DType::BFloat16) {
        return index >= 0 && index < device_count() ? arch_caps(index).has_bf16 : true;
    }
    return false;
}

bool native_dtype(DType dtype, int index) {
    if (dtype == DType::BFloat16) {
        return index >= 0 && index < device_count() ? arch_caps(index).has_bf16 : true;
    }
    return dtype_code(dtype).has_value();
}

Tensor empty_on(const std::vector<int64_t>& sizes, DType dtype, int index) {
    int64_t numel = 1;
    for (int64_t d : sizes) numel *= d;
    const Device placed(DeviceType::PrivateUse1, index);
    Storage storage(static_cast<size_t>(numel) * elementSize(dtype), allocator(), placed);
    return Tensor(std::move(storage), sizes, dtype);
}

void strided_copy(const Tensor& dst, const Tensor& src) {
    TP_CHECK(dst.dtype() == src.dtype(), "MUSA strided copy: dtype mismatch");
    if (dst.numel() == 0) return;
    const int index = index_of(dst.device());
    const auto sizes = dst.sizes().vec();
    TP_CHECK(sizes == src.sizes().vec(), "MUSA strided copy: shape mismatch");
    if (dst.is_contiguous() && src.is_contiguous()) {
        copy_on_device(dst.data_ptr(), src.data_ptr(),
                       static_cast<size_t>(dst.numel()) * elementSize(dst.dtype()), index);
        return;
    }

    const auto dst_strides = dst.strides();
    auto src_strides = src.strides();
    std::vector<int64_t> sstr(src_strides.begin(), src_strides.end());
    if (sstr.size() < sizes.size()) sstr.insert(sstr.begin(), sizes.size() - sstr.size(), 0);

    // Drop size-1 axes and coalesce adjacent dimensions that share a linear
    // stride progression in BOTH dst and src, supporting arbitrary rank (> 8).
    std::vector<int64_t> c_sizes, c_dstr, c_sstr;
    c_sizes.reserve(sizes.size());
    c_dstr.reserve(sizes.size());
    c_sstr.reserve(sizes.size());
    for (size_t d = 0; d < sizes.size(); ++d) {
        if (sizes[d] == 1) continue;
        if (!c_sizes.empty() && c_dstr.back() == dst_strides[d] * sizes[d] &&
            c_sstr.back() == sstr[d] * sizes[d]) {
            c_sizes.back() *= sizes[d];
            c_dstr.back() = dst_strides[d];
            c_sstr.back() = sstr[d];
        } else {
            c_sizes.push_back(sizes[d]);
            c_dstr.push_back(dst_strides[d]);
            c_sstr.push_back(sstr[d]);
        }
    }
    if (c_sizes.empty()) {
        c_sizes.push_back(1);
        c_dstr.push_back(0);
        c_sstr.push_back(0);
    }

    // If still > kMaxMusaDims after coalescing, recursively slice along outer dim
    // so we NEVER overflow Geo::sizes[kMaxMusaDims].
    if (static_cast<int>(c_sizes.size()) > kMaxMusaDims) {
        for (int64_t i = 0; i < dst.size(0); ++i) {
            strided_copy(dst.select(0, i), src.select(0, i));
        }
        return;
    }

    Geo g;
    g.nd = static_cast<int>(c_sizes.size());
    g.n = dst.numel();
    for (int d = 0; d < g.nd; ++d) {
        g.sizes[d] = c_sizes[static_cast<size_t>(d)];
        g.c_stride[d] = c_dstr[static_cast<size_t>(d)];
        g.a_stride[d] = c_sstr[static_cast<size_t>(d)];
    }
    if (g.nd == 1 && g.c_stride[0] == 1 && g.a_stride[0] == 1) {
        copy_on_device(dst.data_ptr(), src.data_ptr(),
                       static_cast<size_t>(g.n) * elementSize(dst.dtype()), index);
        return;
    }
    DeviceGuard guard(index);
    const auto code = dtype_code(dst.dtype());
    if (code.has_value()) {
        check_launch(tp_musa_copy_strided(dst.data_ptr(), src.data_ptr(), *code, g, stream(index)),
                     "copy_strided");
    } else {
        check_launch(tp_musa_copy_bytes(dst.data_ptr(), src.data_ptr(),
                                        static_cast<int>(elementSize(dst.dtype())), g,
                                        stream(index)),
                     "copy_bytes");
    }
}

Tensor contiguous_on_device(const Tensor& t) {
    if (t.is_contiguous()) return t;
    Tensor out = empty_on(t.sizes().vec(), t.dtype(), index_of(t.device()));
    strided_copy(out, t);
    return out;
}

Tensor to_dtype(const Tensor& t, DType dtype) {
    if (t.dtype() == dtype) return t;
    const int index = index_of(t.device());
    const Tensor src = contiguous_on_device(t);
    Tensor out = empty_on(src.sizes().vec(), dtype, index);
    const auto src_code = dtype_code(src.dtype());
    const auto dst_code = dtype_code(dtype);
    TP_CHECK(src_code && dst_code, "MUSA cast: unsupported dtype pair ", toString(src.dtype()),
             " -> ", toString(dtype));
    Geo g = make_geo(src, out);
    DeviceGuard guard(index);
    check_launch(tp_musa_cast(out.data_ptr(), *dst_code, src.data_ptr(), *src_code, g,
                              stream(index)),
                 "cast");
    return out;
}

std::vector<int64_t> broadcast_shape(const std::vector<int64_t>& a,
                                     const std::vector<int64_t>& b) {
    const size_t n = std::max(a.size(), b.size());
    std::vector<int64_t> out(n, 1);
    for (size_t i = 0; i < n; ++i) {
        const int64_t da = i < n - a.size() ? 1 : a[i - (n - a.size())];
        const int64_t db = i < n - b.size() ? 1 : b[i - (n - b.size())];
        TP_CHECK(da == db || da == 1 || db == 1, "shapes cannot be broadcast together");
        out[i] = da == 1 ? db : da;
    }
    return out;
}

namespace {

void fill_geo(Geo& g, const std::vector<int64_t>& sizes, const std::vector<int64_t>& strides,
              int64_t* target) {
    const int64_t nd = static_cast<int64_t>(sizes.size());
    TP_CHECK(nd <= kMaxMusaDims, "MUSA launches describe at most ", kMaxMusaDims,
             " dimensions, got ", nd);
    int64_t numel = 1;
    for (int64_t d = 0; d < nd; ++d) numel *= sizes[d];
    g.nd = static_cast<int>(std::max<int64_t>(nd, 1));
    g.n = numel;
    for (int64_t d = 0; d < nd; ++d) {
        g.sizes[d] = sizes[d];
        target[d] = strides[d];
    }
    if (nd == 0) {
        g.sizes[0] = 1;
        target[0] = 0;
    }
}

// A lower-rank operand lines up with the trailing axes of the result; axes it
// does not have, and axes of size one, read the same element everywhere.
void broadcast_strides(const Tensor& t, size_t nd, int64_t* target) {
    const int64_t td = t.dim();
    const auto ts = t.strides();
    const auto tsz = t.sizes();
    const int64_t shift = static_cast<int64_t>(nd) - td;
    for (size_t d = 0; d < nd; ++d) {
        const int64_t src = static_cast<int64_t>(d) - shift;
        if (src < 0) {
            target[d] = 0;
            continue;
        }
        target[d] = tsz[static_cast<size_t>(src)] == 1 ? 0 : ts[static_cast<size_t>(src)];
    }
}

} // namespace

Geo make_geo(const Tensor& a, const Tensor& b, const Tensor& out) {
    Geo g;
    const auto sizes = out.sizes().vec();
    const auto dstr = out.strides();
    fill_geo(g, sizes, dstr, g.c_stride);
    broadcast_strides(a, sizes.size(), g.a_stride);
    broadcast_strides(b, sizes.size(), g.b_stride);
    return g;
}

Geo make_cond_geo(const Tensor& cond, const Tensor& a, const Tensor& b, const Tensor& out) {
    Geo g = make_geo(a, b, out);
    broadcast_strides(cond, out.dim(), g.d_stride);
    return g;
}

Geo make_broadcast_geo(const Tensor& values, const Tensor& mask,
                       const std::vector<int64_t>& shape) {
    Geo g;
    fill_geo(g, shape, std::vector<int64_t>(shape.size(), 0), g.c_stride);
    broadcast_strides(values, shape.size(), g.a_stride);
    broadcast_strides(mask, shape.size(), g.d_stride);
    return g;
}

Geo make_geo(const Tensor& a, const Tensor& out) {
    Geo g;
    const auto sizes = out.sizes().vec();
    const auto dstr = out.strides();
    fill_geo(g, sizes, dstr, g.c_stride);
    broadcast_strides(a, sizes.size(), g.a_stride);
    return g;
}

void check_launch(int status, const char* name) {
    TP_CHECK(status == 0, "MUSA kernel launch failed (", name, "): ",
             musaGetErrorName(static_cast<musaError_t>(status)));
}

bool is_dense_channels_last(const Tensor& t) {
    if (!is_channels_last(t)) return false;
    const int64_t n = t.numel();
    if (n == 0) return true;
    if (t.unsafeGetTensorImpl()->storage_offset() != 0) return false;
    const auto sz = t.sizes();
    const auto st = t.strides();
    int64_t max_offset = 0;
    for (size_t d = 0; d < sz.size(); ++d) {
        if (sz[d] > 1) max_offset += (sz[d] - 1) * st[d];
    }
    return max_offset == n - 1;
}

Tensor empty_on_format(const std::vector<int64_t>& sizes, DType dtype, int index,
                       MemoryFormat fmt) {
    if ((fmt == MemoryFormat::ChannelsLast && sizes.size() == 4) ||
        (fmt == MemoryFormat::ChannelsLast3d && sizes.size() == 5)) {
        int64_t numel = 1;
        for (int64_t d : sizes) numel *= d;
        const Device placed(DeviceType::PrivateUse1, index);
        Storage storage(static_cast<size_t>(numel) * elementSize(dtype), allocator(), placed);
        return Tensor(std::move(storage), sizes, get_channels_last_strides(sizes), dtype);
    }
    return empty_on(sizes, dtype, index);
}

Tensor empty_like_layout_on(const Tensor& ref, const std::vector<int64_t>& sizes, DType dtype,
                            int index) {
    if (is_dense_channels_last(ref) && ref.sizes().vec() == sizes) {
        if (sizes.size() == 4) {
            return empty_on_format(sizes, dtype, index, MemoryFormat::ChannelsLast);
        }
        if (sizes.size() == 5) {
            return empty_on_format(sizes, dtype, index, MemoryFormat::ChannelsLast3d);
        }
    }
    return empty_on(sizes, dtype, index);
}

} // namespace musa
} // namespace tensorplay