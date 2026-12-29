// Batch normalization: the training and inference forward passes and their
// backward passes.  A batch is normalized per channel using statistics taken
// over the batch and spatial axes; in training the running statistics are
// updated as well.
//
// The arithmetic is composed from the backend's own elementwise and reduction
// kernels, so the statistics and the normalization never leave the device.  A
// half or bfloat16 operand accumulates in float32 and is rounded back, which
// is the width the saved statistics are reported in.

#include <cmath>
#include <cstdint>
#include <optional>
#include <ranges>
#include <tuple>
#include <vector>

#include "Dispatcher.h"
#include "LocalDispatchKeySet.h"
#include "MusaKernels.h"
#include "Mudnn.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

namespace {

namespace sig = kernel_signatures;

// An optional parameter this operator can read: a per-channel vector on the
// same device, either in the compute width or in the input's own width.
bool param_ok(const std::optional<Tensor>& p, int64_t channels, int index, DType input_dtype) {
    if (!p.has_value() || !p->defined()) return true;
    if (!p->device().is_privateuse1() || index_of(p->device()) != index || p->numel() != channels) {
        return false;
    }
    if (input_dtype == DType::Float32) return p->dtype() == DType::Float32;
    return p->dtype() == DType::Float32 || p->dtype() == input_dtype;
}

// The parameter values in float32 on the device, ``fill`` when absent.
Tensor param_f32(const std::optional<Tensor>& p, int64_t channels, int index, double fill) {
    if (p.has_value() && p->defined()) {
        return contiguous_on_device(to_dtype(contiguous_on_device(*p), DType::Float32));
    }
    Tensor out = empty_on({channels}, DType::Float32, index);
    out.fill_(Scalar(fill));
    return out;
}

// The per-channel shape that broadcasts over a channel-first operand.
std::vector<int64_t> channel_shape(int64_t dims, int64_t channels) {
    std::vector<int64_t> shape(static_cast<size_t>(dims), 1);
    shape[1] = channels;
    return shape;
}

// Per-row mean, inverse standard deviation and (optionally) variance of a
// packed (rows, count) float32 operand.  The kernel subtracts the row mean
// before squaring, so the variance stays accurate for rows far from zero.
struct RowStats {
    Tensor mean;
    Tensor invstd;
    Tensor var;
};

RowStats row_stats(const Tensor& rows, int index, double eps, bool want_var) {
    const int64_t n_rows = rows.numel() == 0 ? 0 : rows.size(0);
    const int64_t count = rows.numel() == 0 ? 0 : rows.size(1);
    RowStats out{empty_on({n_rows}, DType::Float32, index),
                 empty_on({n_rows}, DType::Float32, index), Tensor()};
    if (want_var) out.var = empty_on({n_rows}, DType::Float32, index);
    if (n_rows > 0 && count > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_row_stats(rows.data_ptr(), out.mean.data_ptr(),
                                       out.invstd.data_ptr(),
                                       want_var ? out.var.data_ptr() : nullptr,
                                       *dtype_code(DType::Float32), n_rows, count,
                                       static_cast<float>(eps), stream(index)),
                     "row_stats");
    }
    return out;
}

// Copy a float32 gradient-style buffer into a caller's buffer, converting to
// its width and layout.
void write_param(const Tensor& dst, const Tensor& src) {
    strided_copy(dst, contiguous_on_device(to_dtype(src, dst.dtype())));
}

struct BatchStats {
    Tensor mean;    // (1, C, 1, ...)
    Tensor invstd;  // (1, C, 1, ...)
};

// The per-channel moments of ``x`` in float32, plus the variance the running
// statistics are updated from.
std::optional<std::tuple<BatchStats, Tensor>> compute_stats(const Tensor& xf, int index,
                                                            double eps) {
    const int64_t n = xf.size(0);
    const int64_t channels = xf.size(1);
    const int64_t spatial = xf.numel() / (n * channels);
    if (n <= 0 || channels <= 0 || spatial <= 0) return std::nullopt;
    Tensor mean = empty_on({channels}, DType::Float32, index);
    Tensor invstd = empty_on({channels}, DType::Float32, index);
    Tensor var = empty_on({channels}, DType::Float32, index);
    {
        DeviceGuard guard(index);
        check_launch(tp_musa_channel_stats(xf.data_ptr(), mean.data_ptr(), invstd.data_ptr(),
                                           var.data_ptr(), *dtype_code(DType::Float32), n,
                                           channels, spatial, static_cast<float>(eps),
                                           stream(index)),
                     "channel_stats");
    }
    const auto shape = channel_shape(xf.dim(), channels);
    return std::make_tuple(BatchStats{mean.reshape(shape), invstd.reshape(shape)},
                           var.reshape(shape));
}

// The moments an inference pass normalizes with, read from running statistics.
BatchStats running_stats(const Tensor& running_mean, const Tensor& running_var,
                         int64_t channels, int64_t dims, double eps) {
    const Tensor mean = running_mean.reshape(channel_shape(dims, channels));
    const Tensor invstd = running_var.add(Scalar(eps)).rsqrt().reshape(channel_shape(dims, channels));
    return BatchStats{mean, invstd};
}

// ================================================================= forward

std::optional<std::tuple<Tensor, Tensor, Tensor>> batch_norm_forward(
    const Tensor& input, const std::optional<Tensor>& weight, const std::optional<Tensor>& bias,
    const std::optional<Tensor>& running_mean, const std::optional<Tensor>& running_var,
    bool training, double momentum, double eps) {
    if (!input.device().is_privateuse1()) return std::nullopt;
    const int index = index_of(input.device());
    const int64_t nd = input.dim();
    if (nd < 2 || nd > 5) return std::nullopt;
    if (!native_float(input.dtype(), index)) return std::nullopt;
    const int64_t channels = input.size(1);
    if (channels <= 0 || input.size(0) <= 0) return std::nullopt;
    for (int64_t d = 2; d < nd; ++d) {
        if (input.size(d) <= 0) return std::nullopt;
    }

    const bool has_mean = running_mean.has_value() && running_mean->defined();
    const bool has_var = running_var.has_value() && running_var->defined();
    if (has_mean != has_var) return std::nullopt;
    if (!training && !has_mean) return std::nullopt;
    if (!param_ok(weight, channels, index, input.dtype()) ||
        !param_ok(bias, channels, index, input.dtype()) ||
        !param_ok(running_mean, channels, index, input.dtype()) ||
        !param_ok(running_var, channels, index, input.dtype())) {
        return std::nullopt;
    }

    impl::ExcludeDispatchKeyGuard no_autograd(DispatchKeySet::autograd_keys());
    const int64_t count = input.numel() / channels;
    const Tensor x = contiguous_on_device(input);
    const Tensor xf = contiguous_on_device(to_dtype(x, DType::Float32));

    Tensor mean, invstd, var;
    if (training) {
        auto stats = compute_stats(xf, index, eps);
        if (!stats) return std::nullopt;
        mean = std::get<0>(*stats).mean;
        invstd = std::get<0>(*stats).invstd;
        var = std::get<1>(*stats);
    } else {
        const BatchStats stats = running_stats(
            param_f32(running_mean, channels, index, 0.0),
            param_f32(running_var, channels, index, 0.0), channels, nd, eps);
        mean = stats.mean;
        invstd = stats.invstd;
    }

    const auto shaped = channel_shape(nd, channels);
    const Tensor w = param_f32(weight, channels, index, 1.0).reshape(shaped);
    const Tensor b = param_f32(bias, channels, index, 0.0).reshape(shaped);
    const Tensor alpha = invstd.mul(w);
    const Tensor beta = b.sub(mean.mul(alpha));
    Tensor out = contiguous_on_device(to_dtype(xf.mul(alpha).add(beta), input.dtype()));

    Tensor save_mean, save_invstd;
    if (training) {
        save_mean = contiguous_on_device(mean.reshape({channels}));
        save_invstd = contiguous_on_device(invstd.reshape({channels}));
        if (has_mean) {
            const double unbiased = count > 1 ? static_cast<double>(count) / (count - 1) : 1.0;
            const Tensor rm = param_f32(running_mean, channels, index, 0.0);
            const Tensor rv = param_f32(running_var, channels, index, 0.0);
            const Tensor mean_flat = mean.reshape({channels});
            const Tensor var_flat = var.reshape({channels});
            write_param(*running_mean, rm.mul(Scalar(1.0 - momentum))
                                           .add(mean_flat.mul(Scalar(momentum))));
            write_param(*running_var, rv.mul(Scalar(1.0 - momentum))
                                          .add(var_flat.mul(Scalar(unbiased * momentum))));
        }
    } else {
        save_mean = empty_on({0}, DType::Float32, index);
        save_invstd = empty_on({0}, DType::Float32, index);
    }
    Tensor out_ret = out;
    if (is_channels_last_2d(input)) {
        out_ret = out.contiguous(static_cast<int64_t>(MemoryFormat::ChannelsLast));
    } else if (is_channels_last_3d(input)) {
        out_ret = out.contiguous(static_cast<int64_t>(MemoryFormat::ChannelsLast3d));
    }
    return std::make_tuple(out_ret, save_mean, save_invstd);
}

// ================================================================ backward

std::optional<std::tuple<Tensor, Tensor, Tensor>> batch_norm_backward(
    const Tensor& grad_output, const Tensor& input, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& running_mean, const std::optional<Tensor>& running_var,
    const std::optional<Tensor>& save_mean, const std::optional<Tensor>& save_invstd,
    bool training, double eps, const std::vector<bool>* mask) {
    if (!input.device().is_privateuse1() || !grad_output.device().is_privateuse1()) {
        return std::nullopt;
    }
    const int index = index_of(input.device());
    const int64_t nd = input.dim();
    if (nd < 2 || nd > 5) return std::nullopt;
    if (!native_float(input.dtype(), index) || !native_float(grad_output.dtype(), index)) {
        return std::nullopt;
    }
    if (grad_output.sizes().vec() != input.sizes().vec()) return std::nullopt;
    const int64_t channels = input.size(1);
    if (channels <= 0 || input.numel() == 0) return std::nullopt;
    if (!param_ok(weight, channels, index, input.dtype()) ||
        !param_ok(running_mean, channels, index, input.dtype()) ||
        !param_ok(running_var, channels, index, input.dtype())) {
        return std::nullopt;
    }

    const bool has_weight = weight.has_value() && weight->defined();
    // Resolve the request flags from the mask, or from what a plain call wants.
    bool want_input = true;
    bool want_w = has_weight, want_b = has_weight;
    if (mask != nullptr && !mask->empty()) {
        want_input = (*mask)[0];
        want_w = has_weight && mask->size() > 1 && (*mask)[1];
        want_b = mask->size() > 2 && (*mask)[2];
    }

    const bool saved = save_mean.has_value() && save_mean->defined() && save_invstd.has_value() &&
                       save_invstd->defined() && save_mean->numel() == channels &&
                       save_invstd->numel() == channels;
    const bool has_running = running_mean.has_value() && running_mean->defined() &&
                             running_var.has_value() && running_var->defined();
    if (!saved && !training && !has_running) return std::nullopt;
    if (!saved && training) {
        // Statistics are recomputed; nothing else is needed.
    }

    impl::ExcludeDispatchKeyGuard no_autograd(DispatchKeySet::autograd_keys());
    const Tensor x = contiguous_on_device(input);
    const Tensor xf = contiguous_on_device(to_dtype(x, DType::Float32));
    const Tensor dy =
        contiguous_on_device(to_dtype(contiguous_on_device(grad_output), DType::Float32));

    BatchStats stats;
    if (saved) {
        const auto shaped = channel_shape(nd, channels);
        stats.mean = contiguous_on_device(to_dtype(contiguous_on_device(*save_mean),
                                                   DType::Float32))
                         .reshape(shaped);
        stats.invstd = contiguous_on_device(to_dtype(contiguous_on_device(*save_invstd),
                                                     DType::Float32))
                           .reshape(shaped);
    } else if (training) {
        auto computed = compute_stats(xf, index, eps);
        if (!computed) return std::nullopt;
        stats = std::get<0>(*computed);
    } else {
        stats = running_stats(param_f32(running_mean, channels, index, 0.0),
                              param_f32(running_var, channels, index, 0.0), channels, nd, eps);
    }

    const int64_t count = input.numel() / channels;
    const auto shaped = channel_shape(nd, channels);
    const Tensor xmu = xf.sub(stats.mean);
    Tensor sum_dy_flat = empty_on({channels}, DType::Float32, index);
    Tensor sum_dyx_flat = empty_on({channels}, DType::Float32, index);
    {
        DeviceGuard guard(index);
        check_launch(tp_musa_channel_sums(dy.data_ptr(), xf.data_ptr(),
                                          static_cast<const float*>(stats.mean.data_ptr()),
                                          sum_dy_flat.data_ptr(), sum_dyx_flat.data_ptr(),
                                          *dtype_code(DType::Float32), input.size(0), channels,
                                          count / input.size(0), stream(index)),
                     "channel_sums");
    }
    const Tensor sum_dy = sum_dy_flat.reshape(shaped);
    const Tensor sum_dy_xmu = sum_dyx_flat.reshape(shaped);
    const Tensor w = param_f32(weight, channels, index, 1.0).reshape(shaped);

    Tensor dxf;
    if (training) {
        const Tensor mean_dy = sum_dy.mul(Scalar(1.0 / count));
        const Tensor k = sum_dy_xmu.mul(stats.invstd).mul(stats.invstd).mul(Scalar(1.0 / count));
        dxf = dy.sub(mean_dy).sub(xmu.mul(k)).mul(stats.invstd).mul(w);
    } else {
        dxf = dy.mul(stats.invstd).mul(w);
    }

    const Tensor dotp_flat = sum_dy_xmu.reshape({channels});
    const Tensor sum_flat = sum_dy.reshape({channels});
    const Tensor dw = dotp_flat.mul(stats.invstd.reshape({channels}));

    Tensor grad_input, grad_weight, grad_bias;
    if (want_input) grad_input = contiguous_on_device(to_dtype(dxf, grad_output.dtype()));
    if (want_w) grad_weight = contiguous_on_device(to_dtype(dw, weight->dtype()));
    if (want_b) {
        const DType dt = has_weight ? weight->dtype() : DType::Float32;
        grad_bias = contiguous_on_device(to_dtype(sum_flat, dt));
    }
    if (grad_input.defined()) {
        if (is_channels_last_2d(input)) {
            grad_input = grad_input.contiguous(static_cast<int64_t>(MemoryFormat::ChannelsLast));
        } else if (is_channels_last_3d(input)) {
            grad_input = grad_input.contiguous(static_cast<int64_t>(MemoryFormat::ChannelsLast3d));
        }
    }
    return std::make_tuple(grad_input, grad_weight, grad_bias);
}

// ============================================================== layer norm

// The shape of the saved moments: the input shape with the trailing
// normalized extents set to one.
std::vector<int64_t> stats_shape(const Tensor& input, const std::vector<int64_t>& normalized_shape) {
    std::vector<int64_t> shape = input.sizes().vec();
    const size_t first = shape.size() - normalized_shape.size();
    std::fill(shape.begin() + static_cast<std::ptrdiff_t>(first), shape.end(), 1);
    return shape;
}

std::vector<int64_t> range(int64_t begin, int64_t end) {
    std::vector<int64_t> out;
    for (int64_t i = begin; i < end; ++i) out.push_back(i);
    return out;
}

bool normalized_shape_ok(const Tensor& input, const std::vector<int64_t>& normalized_shape) {
    if (normalized_shape.empty() ||
        static_cast<int64_t>(normalized_shape.size()) > input.dim()) return false;
    const int64_t axis = input.dim() - static_cast<int64_t>(normalized_shape.size());
    for (size_t i = 0; i < normalized_shape.size(); ++i) {
        if (input.size(axis + static_cast<int64_t>(i)) != normalized_shape[i]) return false;
    }
    for (int64_t s : normalized_shape) {
        if (s <= 0) return false;
    }
    return true;
}

// An affine parameter of a layer norm: exactly the normalized shape.
bool affine_ok(const std::optional<Tensor>& p, const std::vector<int64_t>& normalized_shape,
               int index, DType input_dtype) {
    if (!p.has_value() || !p->defined()) return true;
    if (!p->device().is_privateuse1() || index_of(p->device()) != index) return false;
    if (p->sizes().vec() != normalized_shape) return false;
    if (input_dtype == DType::Float32) return p->dtype() == DType::Float32;
    return p->dtype() == DType::Float32 || p->dtype() == input_dtype;
}

Tensor affine_f32(const std::optional<Tensor>& p, const std::vector<int64_t>& normalized_shape,
                  int index, double fill) {
    if (p.has_value() && p->defined()) {
        return contiguous_on_device(to_dtype(contiguous_on_device(*p), DType::Float32));
    }
    Tensor out = empty_on(normalized_shape, DType::Float32, index);
    out.fill_(Scalar(fill));
    return out;
}

std::optional<std::tuple<Tensor, Tensor, Tensor>> layer_norm_forward(
    const Tensor& input, const std::vector<int64_t>& normalized_shape,
    const std::optional<Tensor>& weight, const std::optional<Tensor>& bias, double eps,
    bool need_stats = true) {
    if (!input.device().is_privateuse1()) return std::nullopt;
    const int index = index_of(input.device());
    if (!native_float(input.dtype(), index) || input.numel() == 0) return std::nullopt;
    if (!normalized_shape_ok(input, normalized_shape)) return std::nullopt;
    if (!affine_ok(weight, normalized_shape, index, input.dtype()) ||
        !affine_ok(bias, normalized_shape, index, input.dtype())) {
        return std::nullopt;
    }

    impl::ExcludeDispatchKeyGuard no_autograd(DispatchKeySet::autograd_keys());

    const Tensor x = contiguous_on_device(input);
    int64_t inner = 1;
    for (int64_t s : normalized_shape) inner *= s;
    const int64_t outer = x.numel() / inner;

    Tensor y = empty_on(x.sizes().vec(), x.dtype(), index);
    Tensor mean, rstd;
    if (need_stats) {
        const auto shape = stats_shape(input, normalized_shape);
        mean = empty_on(shape, DType::Float32, index);
        rstd = empty_on(shape, DType::Float32, index);
    }

    Tensor w_t, b_t;
    DType param_dt = x.dtype();
    const bool has_w = weight.has_value() && weight->defined();
    const bool has_b = bias.has_value() && bias->defined();
    if (has_w) {
        w_t = contiguous_on_device(*weight);
        param_dt = w_t.dtype();
    }
    if (has_b) {
        b_t = contiguous_on_device(*bias);
        if (!has_w) param_dt = b_t.dtype();
        else if (b_t.dtype() != param_dt) b_t = contiguous_on_device(to_dtype(b_t, param_dt));
    }

    const auto xcode = dtype_code(x.dtype());
    const auto pcode = dtype_code(param_dt);
    if (!xcode || !pcode) return std::nullopt;
    DeviceGuard guard(index);
    check_launch(tp_musa_layer_norm_fwd(
                     x.data_ptr(), has_w ? w_t.data_ptr() : nullptr,
                     has_b ? b_t.data_ptr() : nullptr, y.data_ptr(),
                     need_stats ? mean.data_ptr<float>() : nullptr,
                     need_stats ? rstd.data_ptr<float>() : nullptr, *xcode, *pcode, outer, inner,
                     static_cast<float>(eps), stream(index)),
                 "layer_norm_fwd");
    return std::make_tuple(y, mean, rstd);
}

std::optional<std::tuple<Tensor, Tensor, Tensor>> layer_norm_backward(
    const Tensor& grad_output, const Tensor& input, const std::vector<int64_t>& normalized_shape,
    const Tensor* saved_mean, const Tensor* saved_rstd, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias, double eps, const std::vector<bool>* mask,
    bool have_saved) {
    if (!input.device().is_privateuse1() || !grad_output.device().is_privateuse1()) {
        return std::nullopt;
    }
    const int index = index_of(input.device());
    if (!native_float(input.dtype(), index) || input.numel() == 0) return std::nullopt;
    if (!normalized_shape_ok(input, normalized_shape)) return std::nullopt;
    if (grad_output.sizes().vec() != input.sizes().vec()) return std::nullopt;
    if (!affine_ok(weight, normalized_shape, index, input.dtype()) ||
        !affine_ok(bias, normalized_shape, index, input.dtype())) {
        return std::nullopt;
    }

    int64_t inner = 1;
    for (int64_t s : normalized_shape) inner *= s;
    const int64_t outer = inner == 0 ? 0 : input.numel() / inner;

    impl::ExcludeDispatchKeyGuard no_autograd(DispatchKeySet::autograd_keys());
    const Tensor x = contiguous_on_device(input);
    const Tensor dy = contiguous_on_device(
        grad_output.dtype() == x.dtype() ? grad_output : to_dtype(grad_output, x.dtype()));

    Tensor mean, rstd;
    if (have_saved) {
        if (saved_mean == nullptr || saved_rstd == nullptr || !saved_mean->defined() ||
            !saved_rstd->defined() || saved_mean->numel() != outer ||
            saved_rstd->numel() != outer) {
            return std::nullopt;
        }
        mean = contiguous_on_device(saved_mean->dtype() == DType::Float32
                                        ? *saved_mean
                                        : to_dtype(*saved_mean, DType::Float32));
        rstd = contiguous_on_device(saved_rstd->dtype() == DType::Float32
                                        ? *saved_rstd
                                        : to_dtype(*saved_rstd, DType::Float32));
    } else {
        const Tensor xf = contiguous_on_device(to_dtype(x, DType::Float32));
        const RowStats moments = row_stats(xf.reshape({outer, inner}), index, eps, false);
        mean = moments.mean;
        rstd = moments.invstd;
    }

    const bool has_weight = weight.has_value() && weight->defined();
    const bool has_bias = bias.has_value() && bias->defined();
    bool want_input = true, want_weight = has_weight, want_bias = has_bias;
    if (mask != nullptr && !mask->empty()) {
        want_input = (*mask)[0];
        want_weight = has_weight && mask->size() > 1 && (*mask)[1];
        want_bias = mask->size() > 2 && (*mask)[2];
    }

    Tensor w_t;
    DType param_dt = x.dtype();
    if (has_weight) {
        w_t = contiguous_on_device(*weight);
        param_dt = w_t.dtype();
    }

    Tensor dx = want_input ? empty_on(x.sizes().vec(), x.dtype(), index) : Tensor();
    Tensor dw_f32 = want_weight ? empty_on(normalized_shape, DType::Float32, index) : Tensor();
    Tensor db_f32 = want_bias ? empty_on(normalized_shape, DType::Float32, index) : Tensor();
    if (want_weight) dw_f32.zero_();
    if (want_bias) db_f32.zero_();

    const auto xcode = dtype_code(x.dtype());
    const auto pcode = dtype_code(param_dt);
    if (!xcode || !pcode) return std::nullopt;
    if (want_input || want_weight || want_bias) {
        DeviceGuard guard(index);
        check_launch(tp_musa_layer_norm_bwd(
                         dy.data_ptr(), x.data_ptr(), mean.data_ptr<float>(),
                         rstd.data_ptr<float>(), has_weight ? w_t.data_ptr() : nullptr,
                         want_input ? dx.data_ptr() : nullptr,
                         want_weight ? dw_f32.data_ptr<float>() : nullptr,
                         want_bias ? db_f32.data_ptr<float>() : nullptr, *xcode, *pcode, outer,
                         inner, want_input ? 1 : 0, want_weight ? 1 : 0, want_bias ? 1 : 0,
                         stream(index)),
                     "layer_norm_bwd");
    }

    Tensor grad_input =
        want_input ? (dx.dtype() == grad_output.dtype() ? dx : to_dtype(dx, grad_output.dtype()))
                   : Tensor();
    Tensor grad_weight =
        want_weight ? (weight->dtype() == DType::Float32 ? dw_f32 : to_dtype(dw_f32, weight->dtype()))
                    : Tensor();
    Tensor grad_bias;
    if (want_bias) {
        const DType dt = has_bias ? bias->dtype() : input.dtype();
        grad_bias = (dt == DType::Float32) ? db_f32 : to_dtype(db_f32, dt);
    }
    if (grad_input.defined()) {
        if (is_channels_last_2d(input)) {
            grad_input = grad_input.contiguous(static_cast<int64_t>(MemoryFormat::ChannelsLast));
        } else if (is_channels_last_3d(input)) {
            grad_input = grad_input.contiguous(static_cast<int64_t>(MemoryFormat::ChannelsLast3d));
        }
    }
    return std::make_tuple(grad_input, grad_weight, grad_bias);
}

Tensor layer_norm_kernel(const Tensor& input, const std::vector<int64_t>& normalized_shape,
                         const std::optional<Tensor>& weight, const std::optional<Tensor>& bias,
                         double eps) {
    if (auto r = layer_norm_forward(input, normalized_shape, weight, bias, eps,
                                    /*need_stats=*/false)) {
        return std::get<0>(*r);
    }
    return audited_host_fallback<"layer_norm", sig::layer_norm>(input, normalized_shape,
                                                                     weight, bias, eps);
}

std::tuple<Tensor, Tensor, Tensor> native_layer_norm_kernel(
    const Tensor& input, const std::vector<int64_t>& normalized_shape,
    const std::optional<Tensor>& weight, const std::optional<Tensor>& bias, double eps) {
    if (auto r = layer_norm_forward(input, normalized_shape, weight, bias, eps)) return *r;
    return audited_host_fallback<"native_layer_norm", sig::native_layer_norm>(
        input, normalized_shape, weight, bias, eps);
}

std::tuple<Tensor, Tensor, Tensor> native_layer_norm_backward_kernel(
    const Tensor& grad_out, const Tensor& input, const std::vector<int64_t>& normalized_shape,
    const Tensor& mean, const Tensor& rstd, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias, const std::vector<bool>& output_mask) {
    if (auto r = layer_norm_backward(grad_out, input, normalized_shape, &mean, &rstd, weight,
                                     bias, 0.0, &output_mask, true)) {
        return *r;
    }
    return audited_host_fallback<"native_layer_norm_backward",
                                sig::native_layer_norm_backward>(
        grad_out, input, normalized_shape, mean, rstd, weight, bias, output_mask);
}

std::tuple<Tensor, Tensor, Tensor> layer_norm_backward_kernel(
    const Tensor& grad_out, const Tensor& input, const std::vector<int64_t>& normalized_shape,
    const std::optional<Tensor>& weight, const std::optional<Tensor>& bias, double eps) {
    if (auto r = layer_norm_backward(grad_out, input, normalized_shape, nullptr, nullptr, weight,
                                     bias, eps, nullptr, false)) {
        return *r;
    }
    return audited_host_fallback<"layer_norm_backward", sig::layer_norm_backward>(
        grad_out, input, normalized_shape, weight, bias, eps);
}

// ============================================================== group norm

struct GroupDims {
    int64_t N;
    int64_t C;
    int64_t spatial;
    int64_t cpg;
    int64_t inner;
};

// The dimensions a group norm runs with, or false when the input cannot be
// normalized this way.
bool group_dims_ok(const Tensor& input, int64_t groups, GroupDims* d) {
    if (input.dim() < 2 || groups <= 0) return false;
    const int64_t N = input.size(0);
    const int64_t C = input.size(1);
    if (N <= 0 || C <= 0 || C % groups != 0) return false;
    const int64_t spatial = input.numel() / (N * C);
    if (spatial <= 0) return false;
    d->N = N;
    d->C = C;
    d->spatial = spatial;
    d->cpg = C / groups;
    d->inner = d->cpg * spatial;
    return true;
}

// Tiling a per-channel parameter to one entry per row of a (batch*channel) axis.
Tensor repeat_channels(const Tensor& t, int64_t b, DType dt) {
    const int64_t c = t.numel();
    Tensor x = contiguous_on_device(to_dtype(contiguous_on_device(t), dt)).reshape({1, c, 1});
    if (b == 1) return contiguous_on_device(x.reshape({c}));
    return contiguous_on_device(x.expand({b, c, 1}).reshape({b * c}));
}

std::optional<std::tuple<Tensor, Tensor, Tensor>> group_norm_forward(
    const Tensor& input, int64_t groups, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias, double eps, bool want_stats) {
    if (!input.device().is_privateuse1()) return std::nullopt;
    const int index = index_of(input.device());
    if (!native_float(input.dtype(), index)) return std::nullopt;
    GroupDims d;
    if (!group_dims_ok(input, groups, &d)) return std::nullopt;
    if (!param_ok(weight, d.C, index, input.dtype()) ||
        !param_ok(bias, d.C, index, input.dtype())) {
        return std::nullopt;
    }

    impl::ExcludeDispatchKeyGuard no_autograd(DispatchKeySet::autograd_keys());
    const Tensor x = contiguous_on_device(input);
    const Tensor xf = contiguous_on_device(to_dtype(x, DType::Float32));
    // Each group is one row of a (N*G, C/G * spatial) operand, so the row
    // normalization already computes the group's moments.
    const Tensor rows = xf.reshape({d.N, groups, d.inner});
    auto normalized = layer_norm_forward(rows, {d.inner}, std::nullopt, std::nullopt, eps);
    if (!normalized) return std::nullopt;

    const Tensor centered = std::get<0>(*normalized).reshape(input.sizes().vec());
    const auto axis = channel_shape(input.dim(), d.C);
    const Tensor w = param_f32(weight, d.C, index, 1.0).reshape(axis);
    const Tensor b = param_f32(bias, d.C, index, 0.0).reshape(axis);
    const Tensor out =
        contiguous_on_device(to_dtype(centered.mul(w).add(b), input.dtype()));
    if (!want_stats) return std::make_tuple(out, Tensor(), Tensor());
    const Tensor mean = contiguous_on_device(std::get<1>(*normalized).reshape({d.N, groups}));
    const Tensor rstd = contiguous_on_device(std::get<2>(*normalized).reshape({d.N, groups}));
    return std::make_tuple(out, mean, rstd);
}

std::optional<std::tuple<Tensor, Tensor, Tensor>> group_norm_backward(
    const Tensor& grad_output, const Tensor& input, int64_t groups,
    const std::optional<Tensor>& weight, const std::optional<Tensor>& bias, double eps,
    const std::vector<bool>* mask, const Tensor* saved_mean, const Tensor* saved_rstd) {
    if (!input.device().is_privateuse1() || !grad_output.device().is_privateuse1()) {
        return std::nullopt;
    }
    const int index = index_of(input.device());
    if (!native_float(input.dtype(), index) || !native_float(grad_output.dtype(), index)) {
        return std::nullopt;
    }
    GroupDims d;
    if (!group_dims_ok(input, groups, &d)) return std::nullopt;
    if (grad_output.sizes().vec() != input.sizes().vec()) return std::nullopt;
    if (!param_ok(weight, d.C, index, input.dtype()) ||
        !param_ok(bias, d.C, index, input.dtype())) {
        return std::nullopt;
    }

    impl::ExcludeDispatchKeyGuard no_autograd(DispatchKeySet::autograd_keys());
    const Tensor x = contiguous_on_device(input);
    const Tensor xf = contiguous_on_device(to_dtype(x, DType::Float32));
    const Tensor dy =
        contiguous_on_device(to_dtype(contiguous_on_device(grad_output), DType::Float32));
    const Tensor xr = xf.reshape({d.N, groups, d.inner});
    const Tensor dyr = dy.reshape({d.N, groups, d.inner});

    Tensor mean, rstd;
    if (saved_mean != nullptr && saved_rstd != nullptr && saved_mean->defined() &&
        saved_rstd->defined()) {
        if (saved_mean->numel() != d.N * groups || saved_rstd->numel() != d.N * groups) {
            return std::nullopt;
        }
        mean = contiguous_on_device(to_dtype(contiguous_on_device(*saved_mean), DType::Float32))
                   .reshape({d.N, groups, 1});
        rstd = contiguous_on_device(to_dtype(contiguous_on_device(*saved_rstd), DType::Float32))
                   .reshape({d.N, groups, 1});
    } else {
        mean = xr.mean({2}, true);
        const Tensor var = xr.sub(mean).square().mean({2}, true);
        rstd = var.add(Scalar(eps)).rsqrt();
    }

    const auto channel3 = channel_shape(3, d.C);
    const Tensor w = param_f32(weight, d.C, index, 1.0).reshape(channel3);
    const Tensor xhat = xr.sub(mean).mul(rstd);
    const Tensor dyc = dyr.reshape({d.N, d.C, d.spatial});
    const Tensor dy_eff = dyc.mul(w).reshape({d.N, groups, d.inner});
    const Tensor s = dy_eff.sum({2}, true);
    const Tensor s_xhat = dy_eff.mul(xhat).sum({2}, true);
    const Tensor dxr = dy_eff.mul(Scalar(static_cast<double>(d.inner)))
                           .sub(s)
                           .sub(xhat.mul(s_xhat))
                           .mul(rstd)
                           .mul(Scalar(1.0 / static_cast<double>(d.inner)));
    const Tensor dx = dxr.reshape(input.sizes().vec());

    const Tensor xhatc = xhat.reshape({d.N, d.C, d.spatial});
    const Tensor dw = dyc.mul(xhatc).sum({0, 2}, true).reshape({d.C});
    const Tensor db = dyc.sum({0, 2}, true).reshape({d.C});

    const bool has_weight = weight.has_value() && weight->defined();
    const bool has_bias = bias.has_value() && bias->defined();
    bool want_input = true, want_weight = has_weight, want_bias = has_bias;
    if (mask != nullptr && !mask->empty()) {
        want_input = (*mask)[0];
        want_weight = has_weight && mask->size() > 1 && (*mask)[1];
        want_bias = mask->size() > 2 ? (*mask)[2] : false;
    }

    Tensor grad_input, grad_weight, grad_bias;
    if (want_input) grad_input = contiguous_on_device(to_dtype(dx, grad_output.dtype()));
    if (want_weight) {
        grad_weight = contiguous_on_device(to_dtype(dw, weight->dtype()));
    }
    if (want_bias) {
        const DType dt = has_bias ? bias->dtype() : input.dtype();
        grad_bias = contiguous_on_device(to_dtype(db, dt));
    }
    if (grad_input.defined()) {
        if (is_channels_last_2d(input)) {
            grad_input = grad_input.contiguous(static_cast<int64_t>(MemoryFormat::ChannelsLast));
        } else if (is_channels_last_3d(input)) {
            grad_input = grad_input.contiguous(static_cast<int64_t>(MemoryFormat::ChannelsLast3d));
        }
    }
    return std::make_tuple(grad_input, grad_weight, grad_bias);
}

Tensor group_norm_kernel(const Tensor& input, int64_t num_groups,
                         const std::optional<Tensor>& weight, const std::optional<Tensor>& bias,
                         double eps) {
    if (auto r = group_norm_forward(input, num_groups, weight, bias, eps, false)) {
        return std::get<0>(*r);
    }
    return audited_host_fallback<"group_norm", sig::group_norm>(input, num_groups, weight,
                                                                    bias, eps);
}

std::tuple<Tensor, Tensor, Tensor> native_group_norm_kernel(
    const Tensor& input, const std::optional<Tensor>& weight, const std::optional<Tensor>& bias,
    int64_t N, int64_t C, int64_t HxW, int64_t group, double eps) {
    GroupDims d;
    if (N == input.size(0) && C == input.size(1) && HxW > 0 && group_dims_ok(input, group, &d)) {
        if (auto r = group_norm_forward(input, group, weight, bias, eps, true)) return *r;
    }
    return audited_host_fallback<"native_group_norm", sig::native_group_norm>(
        input, weight, bias, N, C, HxW, group, eps);
}

std::tuple<Tensor, Tensor, Tensor> native_group_norm_backward_kernel(
    const Tensor& grad_out, const Tensor& input, const Tensor& mean, const Tensor& rstd,
    const std::optional<Tensor>& weight, int64_t N, int64_t C, int64_t HxW, int64_t group,
    const std::vector<bool>& output_mask) {
    GroupDims d;
    if (N == input.size(0) && C == input.size(1) && HxW > 0 && group_dims_ok(input, group, &d)) {
        if (auto r = group_norm_backward(grad_out, input, group, weight, std::nullopt, 0.0,
                                         &output_mask, &mean, &rstd)) {
            return *r;
        }
    }
    return audited_host_fallback<"native_group_norm_backward",
                                sig::native_group_norm_backward>(
        grad_out, input, mean, rstd, weight, N, C, HxW, group, output_mask);
}

std::tuple<Tensor, Tensor, Tensor> group_norm_backward_kernel(
    const Tensor& grad_out, const Tensor& input, int64_t num_groups,
    const std::optional<Tensor>& weight, const std::optional<Tensor>& bias, double eps) {
    if (auto r = group_norm_backward(grad_out, input, num_groups, weight, bias, eps, nullptr,
                                     nullptr, nullptr)) {
        return *r;
    }
    return audited_host_fallback<"group_norm_backward", sig::group_norm_backward>(
        grad_out, input, num_groups, weight, bias, eps);
}

// ============================================================== instance norm

Tensor instance_norm_kernel(const Tensor& input, const std::optional<Tensor>& weight,
                            const std::optional<Tensor>& bias,
                            const std::optional<Tensor>& running_mean,
                            const std::optional<Tensor>& running_var, bool use_input_stats,
                            double momentum, double eps) {
    if (!input.device().is_privateuse1()) {
        return audited_host_fallback<"instance_norm", sig::instance_norm>(
            input, weight, bias, running_mean, running_var, use_input_stats, momentum, eps);
    }
    const int index = index_of(input.device());
    const int64_t b = input.dim() >= 3 ? input.size(0) : 0;
    const int64_t c = input.dim() >= 3 ? input.size(1) : 0;
    const bool has_rm = running_mean.has_value() && running_mean->defined();
    const bool has_rv = running_var.has_value() && running_var->defined();
    if (b <= 0 || c <= 0 || !native_float(input.dtype(), index) || has_rm != has_rv ||
        (!use_input_stats && !(has_rm && has_rv)) ||
        !param_ok(weight, c, index, input.dtype()) ||
        !param_ok(bias, c, index, input.dtype())) {
        return audited_host_fallback<"instance_norm", sig::instance_norm>(
            input, weight, bias, running_mean, running_var, use_input_stats, momentum, eps);
    }

    const Tensor x = contiguous_on_device(input);
    const Tensor reshaped = x.reshape({1, b * c, x.numel() / (b * c)});
    std::optional<Tensor> weight_r, bias_r, rm_r, rv_r;
    if (weight.has_value() && weight->defined()) weight_r = repeat_channels(*weight, b, DType::Float32);
    if (bias.has_value() && bias->defined()) bias_r = repeat_channels(*bias, b, DType::Float32);
    if (has_rm) rm_r = repeat_channels(*running_mean, b, DType::Float32);
    if (has_rv) rv_r = repeat_channels(*running_var, b, DType::Float32);

    auto out = batch_norm_forward(reshaped, weight_r, bias_r, rm_r, rv_r, use_input_stats,
                                  momentum, eps);
    if (!out) {
        return audited_host_fallback<"instance_norm", sig::instance_norm>(
            input, weight, bias, running_mean, running_var, use_input_stats, momentum, eps);
    }

    // The per-sample updates are averaged back into the running statistics.
    if (use_input_stats && has_rm) {
        const Tensor fold = rm_r->reshape({b, c}).mean({0}, true).reshape({c});
        write_param(*running_mean, contiguous_on_device(to_dtype(fold, running_mean->dtype())));
    }
    if (use_input_stats && has_rv) {
        const Tensor fold = rv_r->reshape({b, c}).mean({0}, true).reshape({c});
        write_param(*running_var, contiguous_on_device(to_dtype(fold, running_var->dtype())));
    }
    return contiguous_on_device(std::get<0>(*out).reshape(input.sizes().vec()));
}

std::tuple<Tensor, Tensor, Tensor> instance_norm_backward_kernel(
    const Tensor& grad_out, const Tensor& input, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias, const std::optional<Tensor>& running_mean,
    const std::optional<Tensor>& running_var, bool use_input_stats, double eps) {
    if (!input.device().is_privateuse1() || !grad_out.device().is_privateuse1()) {
        return audited_host_fallback<"instance_norm_backward", sig::instance_norm_backward>(
            grad_out, input, weight, bias, running_mean, running_var, use_input_stats, eps);
    }
    const int index = index_of(input.device());
    const int64_t c = input.dim() >= 3 ? input.size(1) : 0;
    if (c <= 0 || !native_float(input.dtype(), index) ||
        !native_float(grad_out.dtype(), index) ||
        !param_ok(weight, c, index, input.dtype()) ||
        !param_ok(bias, c, index, input.dtype())) {
        return audited_host_fallback<"instance_norm_backward", sig::instance_norm_backward>(
            grad_out, input, weight, bias, running_mean, running_var, use_input_stats, eps);
    }
    if (use_input_stats) {
        if (auto r = group_norm_backward(grad_out, input, c, weight, bias, eps, nullptr,
                                         nullptr, nullptr)) {
            return *r;
        }
    } else if (auto r = batch_norm_backward(grad_out, input, weight, running_mean, running_var,
                                            std::nullopt, std::nullopt, false, eps, nullptr)) {
        return *r;
    }
    return audited_host_fallback<"instance_norm_backward", sig::instance_norm_backward>(
        grad_out, input, weight, bias, running_mean, running_var, use_input_stats, eps);
}

// ================================================================= kernels

std::tuple<Tensor, Tensor, Tensor> native_batch_norm_kernel(
    const Tensor& input, const std::optional<Tensor>& weight, const std::optional<Tensor>& bias,
    const std::optional<Tensor>& running_mean, const std::optional<Tensor>& running_var,
    bool training, double momentum, double eps) {
    if (auto r = batch_norm_forward(input, weight, bias, running_mean, running_var, training,
                                    momentum, eps)) {
        return *r;
    }
    return audited_host_fallback<"native_batch_norm", sig::native_batch_norm>(
        input, weight, bias, running_mean, running_var, training, momentum, eps);
}

Tensor batch_norm_kernel(const Tensor& input, const std::optional<Tensor>& weight,
                         const std::optional<Tensor>& bias,
                         const std::optional<Tensor>& running_mean,
                         const std::optional<Tensor>& running_var, bool training, double momentum,
                         double eps) {
    if (auto r = batch_norm_forward(input, weight, bias, running_mean, running_var, training,
                                    momentum, eps)) {
        return std::get<0>(*r);
    }
    return audited_host_fallback<"batch_norm", sig::batch_norm>(
        input, weight, bias, running_mean, running_var, training, momentum, eps);
}

std::tuple<Tensor, Tensor, Tensor> native_batch_norm_backward_kernel(
    const Tensor& grad_out, const Tensor& input, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& running_mean, const std::optional<Tensor>& running_var,
    const std::optional<Tensor>& save_mean, const std::optional<Tensor>& save_invstd, bool train,
    double eps, const std::vector<bool>& output_mask) {
    if (auto r = batch_norm_backward(grad_out, input, weight, running_mean, running_var,
                                     save_mean, save_invstd, train, eps, &output_mask)) {
        return *r;
    }
    return audited_host_fallback<"native_batch_norm_backward",
                                sig::native_batch_norm_backward>(
        grad_out, input, weight, running_mean, running_var, save_mean, save_invstd, train, eps,
        output_mask);
}

std::tuple<Tensor, Tensor, Tensor> batch_norm_backward_kernel(
    const Tensor& grad_out, const Tensor& input, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& running_mean, const std::optional<Tensor>& running_var,
    bool training, double eps) {
    if (auto r = batch_norm_backward(grad_out, input, weight, running_mean, running_var,
                                     std::nullopt, std::nullopt, training, eps, nullptr)) {
        return *r;
    }
    return audited_host_fallback<"batch_norm_backward", sig::batch_norm_backward>(
        grad_out, input, weight, running_mean, running_var, training, eps);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSANormKernels) {
    m.impl("batch_norm", static_cast<sig::batch_norm*>(&batch_norm_kernel));
    m.impl("batch_norm_backward",
           static_cast<sig::batch_norm_backward*>(&batch_norm_backward_kernel));
    m.impl("native_batch_norm", static_cast<sig::native_batch_norm*>(&native_batch_norm_kernel));
    m.impl("native_batch_norm_backward",
           static_cast<sig::native_batch_norm_backward*>(&native_batch_norm_backward_kernel));
    m.impl("layer_norm", static_cast<sig::layer_norm*>(&layer_norm_kernel));
    m.impl("native_layer_norm", static_cast<sig::native_layer_norm*>(&native_layer_norm_kernel));
    m.impl("layer_norm_backward",
           static_cast<sig::layer_norm_backward*>(&layer_norm_backward_kernel));
    m.impl("native_layer_norm_backward",
           static_cast<sig::native_layer_norm_backward*>(&native_layer_norm_backward_kernel));
    m.impl("group_norm", static_cast<sig::group_norm*>(&group_norm_kernel));
    m.impl("native_group_norm", static_cast<sig::native_group_norm*>(&native_group_norm_kernel));
    m.impl("group_norm_backward",
           static_cast<sig::group_norm_backward*>(&group_norm_backward_kernel));
    m.impl("native_group_norm_backward",
           static_cast<sig::native_group_norm_backward*>(&native_group_norm_backward_kernel));
    m.impl("instance_norm", static_cast<sig::instance_norm*>(&instance_norm_kernel));
    m.impl("instance_norm_backward",
           static_cast<sig::instance_norm_backward*>(&instance_norm_backward_kernel));
}

} // namespace musa
} // namespace tensorplay