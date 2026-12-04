// Pooling on MUSA kernels: the sliding-window forms (maximum with the winning
// positions, average) and the adaptive forms, each with the backward pass that
// scatters or spreads an output gradient.
//
// The device kernel walks a window described by at most three spatial axes,
// with hidden axes carrying unit extent; a 1-D or 2-D call therefore runs the
// same loops as the 3-D one.  A maximum reports its winning position as the
// offset inside the input plane, which is exactly the layout the operator
// carries, so no translation is needed.  Every kernel returns nothing when the
// shape, the type or the device leaves it without a device path, and the
// operator then runs on the host.

#include <algorithm>
#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include "CpuFallback.h"
#include "Dispatcher.h"
#include "MusaKernels.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

namespace {

namespace sig = kernel_signatures;

// The backward passes scatter with atomics, which the narrow bfloat16 storage
// only offers on the newest architecture; a bfloat16 backward is left to the
// host while its forward stays on the device.
bool backward_dtype(DType dtype) {
    return dtype == DType::Float32 || dtype == DType::Float16;
}

// ================================================================ geometry

struct PoolGeometry {
    int rank = 2;  // spatial rank: 2 for a 2-D pooling, 3 for a 3-D one
    std::vector<int> kernel;
    std::vector<int> stride;
    std::vector<int> padding;
    std::vector<int> dilation;
    bool ceil_mode = false;
};

// Division truncated toward negative infinity.
int64_t div_floor(int64_t a, int64_t b) {
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
}

// One parameter value per spatial axis: an empty list takes the fallback, a
// single entry broadcasts, and anything else must match the rank.
std::optional<std::vector<int>> expand(const std::vector<int64_t>& list, int n,
                                       int64_t fallback) {
    std::vector<int> out(static_cast<size_t>(n), static_cast<int>(fallback));
    if (list.empty()) return out;
    if (list.size() == 1) {
        std::fill(out.begin(), out.end(), static_cast<int>(list[0]));
        return out;
    }
    if (static_cast<int>(list.size()) != n) return std::nullopt;
    for (int i = 0; i < n; ++i) out[static_cast<size_t>(i)] = static_cast<int>(list[i]);
    return out;
}

// The extent one spatial axis pools to.  A ceil-mode window that would start
// inside the operand's padding folds back.
int64_t pooled_extent(int64_t in, int64_t k, int64_t pad, int64_t stride, int64_t dil,
                      bool ceil_mode) {
    int64_t out = div_floor(in + 2 * pad - dil * (k - 1) - 1 + (ceil_mode ? stride - 1 : 0),
                            stride) + 1;
    if (ceil_mode && (out - 1) * stride >= in + pad) --out;
    return out;
}

// Validates a call's tensor and parameters and returns the normalized
// geometry, or nothing when the device cannot run the call.
std::optional<PoolGeometry> prepare_pool(const Tensor& input, int rank,
                                         const std::vector<int64_t>& kernel_size,
                                         const std::vector<int64_t>& stride,
                                         const std::vector<int64_t>& padding,
                                         const std::vector<int64_t>& dilation, bool ceil_mode) {
    if (!input.device().is_privateuse1()) return std::nullopt;
    const int index = index_of(input.device());
    if (!native_float(input.dtype(), index)) return std::nullopt;
    if (input.dim() != rank + 2) return std::nullopt;
    if (kernel_size.empty()) return std::nullopt;

    auto k = expand(kernel_size, rank, 1);
    auto s = expand(stride.empty() ? kernel_size : stride, rank, 1);
    auto p = expand(padding, rank, 0);
    auto d = expand(dilation, rank, 1);
    if (!k || !s || !p || !d) return std::nullopt;

    PoolGeometry g;
    g.rank = rank;
    g.kernel = *k;
    g.stride = *s;
    g.padding = *p;
    g.dilation = *d;
    g.ceil_mode = ceil_mode;
    for (int i = 0; i < rank; ++i) {
        const size_t u = static_cast<size_t>(i);
        if (g.kernel[u] <= 0 || g.stride[u] <= 0 || g.padding[u] < 0 || g.dilation[u] < 1) {
            return std::nullopt;
        }
    }
    if (input.size(0) <= 0 || input.size(1) <= 0) return std::nullopt;
    for (int i = 0; i < rank; ++i) {
        if (input.size(2 + i) <= 0) return std::nullopt;
    }
    return g;
}

// Output shape of a sliding-window pooling; nothing when an extent is
// non-positive.
std::optional<std::vector<int64_t>> pooled_sizes(const Tensor& input, const PoolGeometry& g) {
    std::vector<int64_t> sizes = {input.size(0), input.size(1)};
    for (int i = 0; i < g.rank; ++i) {
        const size_t u = static_cast<size_t>(i);
        const int64_t out = pooled_extent(input.size(2 + i), g.kernel[u], g.padding[u],
                                          g.stride[u], g.dilation[u], g.ceil_mode);
        if (out <= 0) return std::nullopt;
        sizes.push_back(out);
    }
    return sizes;
}

// Output shape of an adaptive pooling; nothing when the requested extents do
// not match the operand's spatial rank.
std::optional<std::vector<int64_t>> adaptive_sizes(const Tensor& input, int rank,
                                                   const std::vector<int64_t>& output_size) {
    if (input.dim() != rank + 2) return std::nullopt;
    if (static_cast<int>(output_size.size()) != rank) return std::nullopt;
    std::vector<int64_t> sizes = {input.size(0), input.size(1)};
    for (int64_t out : output_size) {
        if (out <= 0) return std::nullopt;
        sizes.push_back(out);
    }
    return sizes;
}

// The device window description for a batched operand.
Pool make_window(const Tensor& input, const std::vector<int64_t>& out_sizes, int rank, int mode,
                 bool adaptive, bool include_pad, std::optional<int64_t> divisor_override,
                 const PoolGeometry* g) {
    Pool p;
    p.sp = rank;
    p.n = input.size(0);
    p.c = input.size(1);
    p.mode = mode;
    p.adaptive = adaptive ? 1 : 0;
    p.include_pad = include_pad ? 1 : 0;
    p.divisor = divisor_override.value_or(0);
    for (int i = 0; i < 3; ++i) {
        const size_t u = static_cast<size_t>(i);
        if (i < rank) {
            p.in[u] = input.size(2 + i);
            p.out[u] = out_sizes[static_cast<size_t>(2 + i)];
            if (adaptive) {
                p.k[u] = 1;
                p.s[u] = 1;
                p.pad[u] = 0;
                p.d[u] = 1;
            } else {
                p.k[u] = g->kernel[u];
                p.s[u] = g->stride[u];
                p.pad[u] = g->padding[u];
                p.d[u] = g->dilation[u];
            }
        } else {
            p.in[u] = 1;
            p.out[u] = 1;
            p.k[u] = 1;
            p.s[u] = 1;
            p.pad[u] = 0;
            p.d[u] = 1;
        }
    }
    return p;
}

// ================================================================= launch

void launch_forward(const Tensor& x, const Tensor& y, const Tensor* idx, const Pool& window,
                    const char* name) {
    const int index = index_of(x.device());
    const auto code = dtype_code(x.dtype());
    TP_CHECK(code.has_value(), "MUSA pooling: dtype ", toString(x.dtype()),
             " has no device kernel");
    DeviceGuard guard(index);
    int64_t* idx_ptr = idx != nullptr ? static_cast<int64_t*>(idx->data_ptr()) : nullptr;
    check_launch(tp_musa_pool_forward(x.data_ptr(), y.data_ptr(), idx_ptr, *code, window,
                                      stream(index)),
                 name);
}

void launch_backward(const Tensor& grad_output, const Tensor& input, const Tensor& grad_input,
                     const Pool& window, const char* name) {
    const int index = index_of(input.device());
    const auto code = dtype_code(input.dtype());
    TP_CHECK(code.has_value(), "MUSA pooling: dtype ", toString(input.dtype()),
             " has no device kernel");
    DeviceGuard guard(index);
    check_launch(tp_musa_pool_backward(grad_output.data_ptr(), input.data_ptr(),
                                       grad_input.data_ptr(), *code, window, stream(index)),
                 name);
}

void launch_backward_indices(const Tensor& grad_output, const Tensor& indices,
                             const Tensor& grad_input, int64_t out_spatial, int64_t in_plane,
                             const char* name) {
    const int index = index_of(grad_output.device());
    const auto code = dtype_code(grad_output.dtype());
    TP_CHECK(code.has_value(), "MUSA pooling: dtype ", toString(grad_output.dtype()),
             " has no device kernel");
    DeviceGuard guard(index);
    check_launch(tp_musa_pool_backward_indices(grad_output.data_ptr(), indices.data_ptr(),
                                               grad_input.data_ptr(), *code, grad_output.numel(),
                                               out_spatial, in_plane, stream(index)),
                 name);
}

// ================================================================= forward

std::optional<std::tuple<Tensor, Tensor>> max_forward_core(
    const Tensor& input, const PoolGeometry& g, bool with_indices) {
    const auto sizes = pooled_sizes(input, g);
    if (!sizes) return std::nullopt;
    const int index = index_of(input.device());
    const Tensor x = contiguous_on_device(input);

    Tensor y = empty_on(*sizes, input.dtype(), index);
    Tensor idx;
    if (with_indices) idx = empty_on(*sizes, DType::Int64, index);
    if (y.numel() > 0) {
        const Pool window = make_window(x, *sizes, g.rank, 0, false, true, std::nullopt, &g);
        launch_forward(x, y, with_indices ? &idx : nullptr, window, "max_pool");
    }
    return std::make_tuple(y, idx);
}

std::optional<Tensor> avg_forward_core(const Tensor& input, const PoolGeometry& g,
                                       bool count_include_pad,
                                       std::optional<int64_t> divisor_override) {
    const auto sizes = pooled_sizes(input, g);
    if (!sizes) return std::nullopt;
    const int index = index_of(input.device());
    const Tensor x = contiguous_on_device(input);

    Tensor y = empty_on(*sizes, input.dtype(), index);
    if (y.numel() > 0) {
        const Pool window = make_window(x, *sizes, g.rank, 1, false, count_include_pad,
                                        divisor_override, &g);
        launch_forward(x, y, nullptr, window, "avg_pool");
    }
    return y;
}

std::optional<std::tuple<Tensor, Tensor>> adaptive_forward_core(
    const Tensor& input, int rank, const std::vector<int64_t>& output_size, int mode,
    bool with_indices) {
    if (!input.device().is_privateuse1()) return std::nullopt;
    const int index = index_of(input.device());
    if (!native_float(input.dtype(), index)) return std::nullopt;
    const auto sizes = adaptive_sizes(input, rank, output_size);
    if (!sizes) return std::nullopt;
    const Tensor x = contiguous_on_device(input);

    Tensor y = empty_on(*sizes, input.dtype(), index);
    Tensor idx;
    if (with_indices) idx = empty_on(*sizes, DType::Int64, index);
    if (y.numel() > 0) {
        const Pool window =
            make_window(x, *sizes, rank, mode, true, true, std::nullopt, nullptr);
        launch_forward(x, y, with_indices ? &idx : nullptr, window, "adaptive_pool");
    }
    return std::make_tuple(y, idx);
}

// ================================================================ backward

std::optional<Tensor> max_backward_core(const Tensor& grad_output, const Tensor& input,
                                        const PoolGeometry& g) {
    const auto sizes = pooled_sizes(input, g);
    if (!sizes) return std::nullopt;
    if (grad_output.sizes().vec() != *sizes) return std::nullopt;
    const int index = index_of(input.device());
    if (index_of(grad_output.device()) != index || grad_output.dtype() != input.dtype() ||
        !backward_dtype(input.dtype())) {
        return std::nullopt;
    }
    const Tensor x = contiguous_on_device(input);
    const Tensor go = contiguous_on_device(grad_output);

    Tensor dx = empty_on(input.sizes().vec(), input.dtype(), index);
    if (dx.numel() > 0) {
        dx.zero_();
        const Pool window = make_window(x, *sizes, g.rank, 0, false, true, std::nullopt, &g);
        launch_backward(go, x, dx, window, "max_pool_backward");
    }
    return dx;
}

std::optional<Tensor> max_backward_indices_core(const Tensor& grad_output, const Tensor& input,
                                                const PoolGeometry& g, const Tensor& indices) {
    if (!indices.device().is_privateuse1()) return std::nullopt;
    const auto out_sizes = pooled_sizes(input, g);
    if (!out_sizes) return std::nullopt;
    if (grad_output.sizes().vec() != *out_sizes ||
        grad_output.sizes().vec() != indices.sizes().vec()) {
        return std::nullopt;
    }
    if (indices.dtype() != DType::Int64) return std::nullopt;
    const int index = index_of(input.device());
    if (index_of(grad_output.device()) != index || index_of(indices.device()) != index ||
        grad_output.dtype() != input.dtype() || !backward_dtype(input.dtype())) {
        return std::nullopt;
    }
    const Tensor go = contiguous_on_device(grad_output);
    const Tensor idx = contiguous_on_device(indices);

    Tensor dx = empty_on(input.sizes().vec(), input.dtype(), index);
    if (dx.numel() > 0) {
        dx.zero_();
        int64_t out_spatial = 1;
        for (size_t d = 2; d < out_sizes->size(); ++d) out_spatial *= (*out_sizes)[d];
        int64_t in_plane = 1;
        for (int64_t d = 2; d < input.dim(); ++d) in_plane *= input.size(d);
        launch_backward_indices(go, idx, dx, out_spatial, in_plane, "max_pool_backward_indices");
    }
    return dx;
}

std::optional<Tensor> avg_backward_core(const Tensor& grad_output, const Tensor& input,
                                        const PoolGeometry& g, bool count_include_pad,
                                        std::optional<int64_t> divisor_override) {
    const auto sizes = pooled_sizes(input, g);
    if (!sizes) return std::nullopt;
    if (grad_output.sizes().vec() != *sizes) return std::nullopt;
    const int index = index_of(input.device());
    if (index_of(grad_output.device()) != index || grad_output.dtype() != input.dtype() ||
        !backward_dtype(input.dtype())) {
        return std::nullopt;
    }
    const Tensor x = contiguous_on_device(input);
    const Tensor go = contiguous_on_device(grad_output);

    Tensor dx = empty_on(input.sizes().vec(), input.dtype(), index);
    if (dx.numel() > 0) {
        dx.zero_();
        const Pool window = make_window(x, *sizes, g.rank, 1, false, count_include_pad,
                                        divisor_override, &g);
        launch_backward(go, x, dx, window, "avg_pool_backward");
    }
    return dx;
}

std::optional<Tensor> adaptive_backward_core(const Tensor& grad_output, const Tensor& input,
                                             int rank, int mode, const Tensor* indices) {
    if (!input.device().is_privateuse1() || !grad_output.device().is_privateuse1()) {
        return std::nullopt;
    }
    const int index = index_of(input.device());
    if (index_of(grad_output.device()) != index || grad_output.dtype() != input.dtype() ||
        !backward_dtype(input.dtype())) {
        return std::nullopt;
    }
    if (!native_float(input.dtype(), index)) return std::nullopt;
    if (input.dim() != rank + 2 || grad_output.dim() != rank + 2) return std::nullopt;
    if (indices != nullptr &&
        (indices->dtype() != DType::Int64 ||
         indices->sizes().vec() != grad_output.sizes().vec() ||
         index_of(indices->device()) != index)) {
        return std::nullopt;
    }

    std::vector<int64_t> out_sizes = grad_output.sizes().vec();
    const Tensor x = contiguous_on_device(input);
    const Tensor go = contiguous_on_device(grad_output);
    Tensor dx = empty_on(input.sizes().vec(), input.dtype(), index);
    if (dx.numel() == 0) return dx;
    dx.zero_();

    if (indices != nullptr) {
        const Tensor idx = contiguous_on_device(*indices);
        int64_t out_spatial = 1;
        for (size_t d = 2; d < out_sizes.size(); ++d) out_spatial *= out_sizes[d];
        int64_t in_plane = 1;
        for (int64_t d = 2; d < input.dim(); ++d) in_plane *= input.size(d);
        launch_backward_indices(go, idx, dx, out_spatial, in_plane, "adaptive_pool_backward");
        return dx;
    }

    const Pool window = make_window(x, out_sizes, rank, mode, true, true, std::nullopt, nullptr);
    launch_backward(go, x, dx, window, "adaptive_pool_backward");
    return dx;
}

// ================================================================= entries

Tensor max_pool2d_kernel(const Tensor& input, const std::vector<int64_t>& kernel_size,
                         const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                         const std::vector<int64_t>& dilation, bool ceil_mode) {
    const bool unbatched = input.dim() == 3;
    const Tensor x = unbatched ? input.unsqueeze(0) : input;
    if (const auto g = prepare_pool(x, 2, kernel_size, stride, padding, dilation, ceil_mode)) {
        if (auto r = max_forward_core(x, *g, false)) {
            const Tensor& y = std::get<0>(*r);
            return unbatched ? y.squeeze(0) : y;
        }
    }
    return cpu_fallback::Kernel<"max_pool2d", sig::max_pool2d>::call(
        input, kernel_size, stride, padding, dilation, ceil_mode);
}

std::tuple<Tensor, Tensor> max_pool2d_with_indices_kernel(
    const Tensor& input, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode) {
    const bool unbatched = input.dim() == 3;
    const Tensor x = unbatched ? input.unsqueeze(0) : input;
    if (const auto g = prepare_pool(x, 2, kernel_size, stride, padding, dilation, ceil_mode)) {
        if (auto r = max_forward_core(x, *g, true)) {
            Tensor y = std::get<0>(*r), idx = std::get<1>(*r);
            return unbatched ? std::make_tuple(y.squeeze(0), idx.squeeze(0))
                             : std::make_tuple(y, idx);
        }
    }
    return cpu_fallback::Kernel<"max_pool2d_with_indices", sig::max_pool2d_with_indices>::call(
        input, kernel_size, stride, padding, dilation, ceil_mode);
}

std::tuple<Tensor, Tensor> max_pool3d_with_indices_kernel(
    const Tensor& input, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode) {
    const bool unbatched = input.dim() == 4;
    const Tensor x = unbatched ? input.unsqueeze(0) : input;
    if (const auto g = prepare_pool(x, 3, kernel_size, stride, padding, dilation, ceil_mode)) {
        if (auto r = max_forward_core(x, *g, true)) {
            Tensor y = std::get<0>(*r), idx = std::get<1>(*r);
            return unbatched ? std::make_tuple(y.squeeze(0), idx.squeeze(0))
                             : std::make_tuple(y, idx);
        }
    }
    return cpu_fallback::Kernel<"max_pool3d_with_indices", sig::max_pool3d_with_indices>::call(
        input, kernel_size, stride, padding, dilation, ceil_mode);
}

Tensor avg_pool2d_kernel(const Tensor& input, const std::vector<int64_t>& kernel_size,
                         const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                         bool ceil_mode, bool count_include_pad,
                         std::optional<int64_t> divisor_override) {
    const bool unbatched = input.dim() == 3;
    const Tensor x = unbatched ? input.unsqueeze(0) : input;
    if (const auto g = prepare_pool(x, 2, kernel_size, stride, padding, {}, ceil_mode)) {
        if (auto r = avg_forward_core(x, *g, count_include_pad, divisor_override)) {
            return unbatched ? r->squeeze(0) : *r;
        }
    }
    return cpu_fallback::Kernel<"avg_pool2d", sig::avg_pool2d>::call(
        input, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override);
}

Tensor avg_pool3d_kernel(const Tensor& input, const std::vector<int64_t>& kernel_size,
                         const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                         bool ceil_mode, bool count_include_pad,
                         std::optional<int64_t> divisor_override) {
    const bool unbatched = input.dim() == 4;
    const Tensor x = unbatched ? input.unsqueeze(0) : input;
    if (const auto g = prepare_pool(x, 3, kernel_size, stride, padding, {}, ceil_mode)) {
        if (auto r = avg_forward_core(x, *g, count_include_pad, divisor_override)) {
            return unbatched ? r->squeeze(0) : *r;
        }
    }
    return cpu_fallback::Kernel<"avg_pool3d", sig::avg_pool3d>::call(
        input, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override);
}

Tensor max_pool2d_backward_kernel(const Tensor& grad_output, const Tensor& input,
                                  const std::vector<int64_t>& kernel_size,
                                  const std::vector<int64_t>& stride,
                                  const std::vector<int64_t>& padding,
                                  const std::vector<int64_t>& dilation, bool ceil_mode) {
    const bool unbatched = input.dim() == 3;
    const Tensor x = unbatched ? input.unsqueeze(0) : input;
    const Tensor go = unbatched ? grad_output.unsqueeze(0) : grad_output;
    if (const auto g = prepare_pool(x, 2, kernel_size, stride, padding, dilation, ceil_mode)) {
        if (auto r = max_backward_core(go, x, *g)) {
            return unbatched ? r->squeeze(0) : *r;
        }
    }
    return cpu_fallback::Kernel<"max_pool2d_backward", sig::max_pool2d_backward>::call(
        grad_output, input, kernel_size, stride, padding, dilation, ceil_mode);
}

Tensor max_pool3d_backward_kernel(const Tensor& grad_output, const Tensor& input,
                                  const std::vector<int64_t>& kernel_size,
                                  const std::vector<int64_t>& stride,
                                  const std::vector<int64_t>& padding,
                                  const std::vector<int64_t>& dilation, bool ceil_mode) {
    const bool unbatched = input.dim() == 4;
    const Tensor x = unbatched ? input.unsqueeze(0) : input;
    const Tensor go = unbatched ? grad_output.unsqueeze(0) : grad_output;
    if (const auto g = prepare_pool(x, 3, kernel_size, stride, padding, dilation, ceil_mode)) {
        if (auto r = max_backward_core(go, x, *g)) {
            return unbatched ? r->squeeze(0) : *r;
        }
    }
    return cpu_fallback::Kernel<"max_pool3d_backward", sig::max_pool3d_backward>::call(
        grad_output, input, kernel_size, stride, padding, dilation, ceil_mode);
}

Tensor max_pool2d_with_indices_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode,
    const std::optional<Tensor>& indices) {
    const bool unbatched = input.dim() == 3;
    const Tensor x = unbatched ? input.unsqueeze(0) : input;
    const Tensor go = unbatched ? grad_output.unsqueeze(0) : grad_output;
    if (indices.has_value() && indices->defined()) {
        const Tensor idx = unbatched ? indices->unsqueeze(0) : *indices;
        if (const auto g = prepare_pool(x, 2, kernel_size, stride, padding, dilation, ceil_mode)) {
            if (auto r = max_backward_indices_core(go, x, *g, idx)) {
                return unbatched ? r->squeeze(0) : *r;
            }
        }
    }
    return cpu_fallback::Kernel<"max_pool2d_with_indices_backward",
                                sig::max_pool2d_with_indices_backward>::call(
        grad_output, input, kernel_size, stride, padding, dilation, ceil_mode, indices);
}

Tensor max_pool3d_with_indices_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode,
    const std::optional<Tensor>& indices) {
    const bool unbatched = input.dim() == 4;
    const Tensor x = unbatched ? input.unsqueeze(0) : input;
    const Tensor go = unbatched ? grad_output.unsqueeze(0) : grad_output;
    if (indices.has_value() && indices->defined()) {
        const Tensor idx = unbatched ? indices->unsqueeze(0) : *indices;
        if (const auto g = prepare_pool(x, 3, kernel_size, stride, padding, dilation, ceil_mode)) {
            if (auto r = max_backward_indices_core(go, x, *g, idx)) {
                return unbatched ? r->squeeze(0) : *r;
            }
        }
    }
    return cpu_fallback::Kernel<"max_pool3d_with_indices_backward",
                                sig::max_pool3d_with_indices_backward>::call(
        grad_output, input, kernel_size, stride, padding, dilation, ceil_mode, indices);
}

Tensor avg_pool2d_backward_kernel(const Tensor& grad_output, const Tensor& input,
                                  const std::vector<int64_t>& kernel_size,
                                  const std::vector<int64_t>& stride,
                                  const std::vector<int64_t>& padding, bool ceil_mode,
                                  bool count_include_pad,
                                  std::optional<int64_t> divisor_override) {
    const bool unbatched = input.dim() == 3;
    const Tensor x = unbatched ? input.unsqueeze(0) : input;
    const Tensor go = unbatched ? grad_output.unsqueeze(0) : grad_output;
    if (const auto g = prepare_pool(x, 2, kernel_size, stride, padding, {}, ceil_mode)) {
        if (auto r = avg_backward_core(go, x, *g, count_include_pad, divisor_override)) {
            return unbatched ? r->squeeze(0) : *r;
        }
    }
    return cpu_fallback::Kernel<"avg_pool2d_backward", sig::avg_pool2d_backward>::call(
        grad_output, input, kernel_size, stride, padding, ceil_mode, count_include_pad,
        divisor_override);
}

Tensor avg_pool3d_backward_kernel(const Tensor& grad_output, const Tensor& input,
                                  const std::vector<int64_t>& kernel_size,
                                  const std::vector<int64_t>& stride,
                                  const std::vector<int64_t>& padding, bool ceil_mode,
                                  bool count_include_pad,
                                  std::optional<int64_t> divisor_override) {
    const bool unbatched = input.dim() == 4;
    const Tensor x = unbatched ? input.unsqueeze(0) : input;
    const Tensor go = unbatched ? grad_output.unsqueeze(0) : grad_output;
    if (const auto g = prepare_pool(x, 3, kernel_size, stride, padding, {}, ceil_mode)) {
        if (auto r = avg_backward_core(go, x, *g, count_include_pad, divisor_override)) {
            return unbatched ? r->squeeze(0) : *r;
        }
    }
    return cpu_fallback::Kernel<"avg_pool3d_backward", sig::avg_pool3d_backward>::call(
        grad_output, input, kernel_size, stride, padding, ceil_mode, count_include_pad,
        divisor_override);
}

Tensor adaptive_avg_pool2d_kernel(const Tensor& input,
                                  const std::vector<int64_t>& output_size) {
    const bool unbatched = input.dim() == 3;
    const Tensor x = unbatched ? input.unsqueeze(0) : input;
    if (auto r = adaptive_forward_core(x, 2, output_size, 1, false)) {
        const Tensor& y = std::get<0>(*r);
        return unbatched ? y.squeeze(0) : y;
    }
    return cpu_fallback::Kernel<"adaptive_avg_pool2d", sig::adaptive_avg_pool2d>::call(
        input, output_size);
}

Tensor adaptive_avg_pool3d_kernel(const Tensor& input,
                                  const std::vector<int64_t>& output_size) {
    const bool unbatched = input.dim() == 4;
    const Tensor x = unbatched ? input.unsqueeze(0) : input;
    if (auto r = adaptive_forward_core(x, 3, output_size, 1, false)) {
        const Tensor& y = std::get<0>(*r);
        return unbatched ? y.squeeze(0) : y;
    }
    return cpu_fallback::Kernel<"adaptive_avg_pool3d", sig::adaptive_avg_pool3d>::call(
        input, output_size);
}

std::tuple<Tensor, Tensor> adaptive_max_pool2d_with_indices_kernel(
    const Tensor& input, const std::vector<int64_t>& output_size) {
    const bool unbatched = input.dim() == 3;
    const Tensor x = unbatched ? input.unsqueeze(0) : input;
    if (auto r = adaptive_forward_core(x, 2, output_size, 0, true)) {
        Tensor y = std::get<0>(*r), idx = std::get<1>(*r);
        return unbatched ? std::make_tuple(y.squeeze(0), idx.squeeze(0))
                         : std::make_tuple(y, idx);
    }
    return cpu_fallback::Kernel<"adaptive_max_pool2d_with_indices",
                                sig::adaptive_max_pool2d_with_indices>::call(input, output_size);
}

std::tuple<Tensor, Tensor> adaptive_max_pool3d_kernel(const Tensor& input,
                                                      const std::vector<int64_t>& output_size) {
    const bool unbatched = input.dim() == 4;
    const Tensor x = unbatched ? input.unsqueeze(0) : input;
    if (auto r = adaptive_forward_core(x, 3, output_size, 0, true)) {
        Tensor y = std::get<0>(*r), idx = std::get<1>(*r);
        return unbatched ? std::make_tuple(y.squeeze(0), idx.squeeze(0))
                         : std::make_tuple(y, idx);
    }
    return cpu_fallback::Kernel<"adaptive_max_pool3d", sig::adaptive_max_pool3d>::call(
        input, output_size);
}

Tensor adaptive_avg_pool2d_backward_kernel(const Tensor& grad_output, const Tensor& input) {
    const bool unbatched = input.dim() == 3;
    const Tensor x = unbatched ? input.unsqueeze(0) : input;
    const Tensor go = unbatched ? grad_output.unsqueeze(0) : grad_output;
    if (auto r = adaptive_backward_core(go, x, 2, 1, nullptr)) {
        return unbatched ? r->squeeze(0) : *r;
    }
    return cpu_fallback::Kernel<"adaptive_avg_pool2d_backward",
                                sig::adaptive_avg_pool2d_backward>::call(grad_output, input);
}

Tensor adaptive_avg_pool3d_backward_kernel(const Tensor& grad_output, const Tensor& input) {
    const bool unbatched = input.dim() == 4;
    const Tensor x = unbatched ? input.unsqueeze(0) : input;
    const Tensor go = unbatched ? grad_output.unsqueeze(0) : grad_output;
    if (auto r = adaptive_backward_core(go, x, 3, 1, nullptr)) {
        return unbatched ? r->squeeze(0) : *r;
    }
    return cpu_fallback::Kernel<"adaptive_avg_pool3d_backward",
                                sig::adaptive_avg_pool3d_backward>::call(grad_output, input);
}

Tensor adaptive_max_pool2d_backward_kernel(const Tensor& grad_output, const Tensor& input) {
    const bool unbatched = input.dim() == 3;
    const Tensor x = unbatched ? input.unsqueeze(0) : input;
    const Tensor go = unbatched ? grad_output.unsqueeze(0) : grad_output;
    if (auto r = adaptive_backward_core(go, x, 2, 0, nullptr)) {
        return unbatched ? r->squeeze(0) : *r;
    }
    return cpu_fallback::Kernel<"adaptive_max_pool2d_backward",
                                sig::adaptive_max_pool2d_backward>::call(grad_output, input);
}

Tensor adaptive_max_pool2d_with_indices_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const std::vector<int64_t>& output_size,
    const Tensor& indices) {
    const bool unbatched = input.dim() == 3;
    const Tensor x = unbatched ? input.unsqueeze(0) : input;
    const Tensor go = unbatched ? grad_output.unsqueeze(0) : grad_output;
    const Tensor idx = unbatched ? indices.unsqueeze(0) : indices;
    if (auto r = adaptive_backward_core(go, x, 2, 0, &idx)) {
        return unbatched ? r->squeeze(0) : *r;
    }
    return cpu_fallback::Kernel<"adaptive_max_pool2d_with_indices_backward",
                                sig::adaptive_max_pool2d_with_indices_backward>::call(
        grad_output, input, output_size, indices);
}

Tensor adaptive_max_pool3d_backward_kernel(const Tensor& grad_output, const Tensor& input,
                                           const Tensor& indices) {
    const bool unbatched = input.dim() == 4;
    const Tensor x = unbatched ? input.unsqueeze(0) : input;
    const Tensor go = unbatched ? grad_output.unsqueeze(0) : grad_output;
    const Tensor idx = unbatched ? indices.unsqueeze(0) : indices;
    if (auto r = adaptive_backward_core(go, x, 3, 0, &idx)) {
        return unbatched ? r->squeeze(0) : *r;
    }
    return cpu_fallback::Kernel<"adaptive_max_pool3d_backward",
                                sig::adaptive_max_pool3d_backward>::call(grad_output, input,
                                                                        indices);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSAPoolKernels) {
    m.impl("max_pool2d", static_cast<sig::max_pool2d*>(&max_pool2d_kernel));
    m.impl("max_pool2d_with_indices",
           static_cast<sig::max_pool2d_with_indices*>(&max_pool2d_with_indices_kernel));
    m.impl("max_pool3d_with_indices",
           static_cast<sig::max_pool3d_with_indices*>(&max_pool3d_with_indices_kernel));
    m.impl("max_pool2d_with_indices_backward",
           static_cast<sig::max_pool2d_with_indices_backward*>(
               &max_pool2d_with_indices_backward_kernel));
    m.impl("max_pool3d_with_indices_backward",
           static_cast<sig::max_pool3d_with_indices_backward*>(
               &max_pool3d_with_indices_backward_kernel));
    m.impl("max_pool2d_backward",
           static_cast<sig::max_pool2d_backward*>(&max_pool2d_backward_kernel));
    m.impl("max_pool3d_backward",
           static_cast<sig::max_pool3d_backward*>(&max_pool3d_backward_kernel));
    m.impl("avg_pool2d", static_cast<sig::avg_pool2d*>(&avg_pool2d_kernel));
    m.impl("avg_pool3d", static_cast<sig::avg_pool3d*>(&avg_pool3d_kernel));
    m.impl("avg_pool2d_backward",
           static_cast<sig::avg_pool2d_backward*>(&avg_pool2d_backward_kernel));
    m.impl("avg_pool3d_backward",
           static_cast<sig::avg_pool3d_backward*>(&avg_pool3d_backward_kernel));
    m.impl("adaptive_avg_pool2d",
           static_cast<sig::adaptive_avg_pool2d*>(&adaptive_avg_pool2d_kernel));
    m.impl("_adaptive_avg_pool2d",
           static_cast<sig::_adaptive_avg_pool2d*>(&adaptive_avg_pool2d_kernel));
    m.impl("adaptive_avg_pool3d",
           static_cast<sig::adaptive_avg_pool3d*>(&adaptive_avg_pool3d_kernel));
    m.impl("_adaptive_avg_pool3d",
           static_cast<sig::_adaptive_avg_pool3d*>(&adaptive_avg_pool3d_kernel));
    m.impl("adaptive_avg_pool2d_backward",
           static_cast<sig::adaptive_avg_pool2d_backward*>(
               &adaptive_avg_pool2d_backward_kernel));
    m.impl("_adaptive_avg_pool2d_backward",
           static_cast<sig::_adaptive_avg_pool2d_backward*>(
               &adaptive_avg_pool2d_backward_kernel));
    m.impl("adaptive_avg_pool3d_backward",
           static_cast<sig::adaptive_avg_pool3d_backward*>(
               &adaptive_avg_pool3d_backward_kernel));
    m.impl("_adaptive_avg_pool3d_backward",
           static_cast<sig::_adaptive_avg_pool3d_backward*>(
               &adaptive_avg_pool3d_backward_kernel));
    m.impl("adaptive_max_pool2d_with_indices",
           static_cast<sig::adaptive_max_pool2d_with_indices*>(
               &adaptive_max_pool2d_with_indices_kernel));
    m.impl("adaptive_max_pool2d_with_indices_backward",
           static_cast<sig::adaptive_max_pool2d_with_indices_backward*>(
               &adaptive_max_pool2d_with_indices_backward_kernel));
    m.impl("adaptive_max_pool2d_backward",
           static_cast<sig::adaptive_max_pool2d_backward*>(
               &adaptive_max_pool2d_backward_kernel));
    m.impl("adaptive_max_pool3d", static_cast<sig::adaptive_max_pool3d*>(
                                      &adaptive_max_pool3d_kernel));
    m.impl("adaptive_max_pool3d_backward",
           static_cast<sig::adaptive_max_pool3d_backward*>(
               &adaptive_max_pool3d_backward_kernel));
}

} // namespace musa
} // namespace tensorplay