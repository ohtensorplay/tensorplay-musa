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
#include <tuple>
#include <vector>

#include "CpuFallback.h"
#include "Dispatcher.h"
#include "LocalDispatchKeySet.h"
#include "MusaKernels.h"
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

Tensor filled(const std::vector<int64_t>& sizes, DType dtype, int index, double value) {
    Tensor out = empty_on(sizes, dtype, index);
    out.fill_(Scalar(value));
    return out;
}

// The per-channel shape that broadcasts over a channel-first operand.
std::vector<int64_t> channel_shape(int64_t dims, int64_t channels) {
    std::vector<int64_t> shape(static_cast<size_t>(dims), 1);
    shape[1] = channels;
    return shape;
}

// Every axis but the channel one.
std::vector<int64_t> batch_axes(int64_t dims) {
    std::vector<int64_t> axes;
    for (int64_t d = 0; d < dims; ++d) {
        if (d != 1) axes.push_back(d);
    }
    return axes;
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
std::optional<std::tuple<BatchStats, Tensor>> compute_stats(const Tensor& x, double eps) {
    const auto axes = batch_axes(x.dim());
    const Tensor mean = x.mean(axes, true);
    const Tensor centered = x.sub(mean);
    const Tensor var = centered.square().mean(axes, true);
    const Tensor invstd = var.add(Scalar(eps)).rsqrt();
    return std::make_tuple(BatchStats{mean, invstd}, var);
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
        auto stats = compute_stats(xf, eps);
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
    const Tensor out = contiguous_on_device(to_dtype(xf.mul(alpha).add(beta), input.dtype()));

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
    return std::make_tuple(out, save_mean, save_invstd);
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
        auto computed = compute_stats(xf, eps);
        if (!computed) return std::nullopt;
        stats = std::get<0>(*computed);
    } else {
        stats = running_stats(param_f32(running_mean, channels, index, 0.0),
                              param_f32(running_var, channels, index, 0.0), channels, nd, eps);
    }

    const auto axes = batch_axes(nd);
    const int64_t count = input.numel() / channels;
    const auto shaped = channel_shape(nd, channels);
    const Tensor xmu = xf.sub(stats.mean);
    const Tensor sum_dy = dy.sum(axes, true);
    const Tensor sum_dy_xmu = dy.mul(xmu).sum(axes, true);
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
    return std::make_tuple(grad_input, grad_weight, grad_bias);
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
    return cpu_fallback::Kernel<"native_batch_norm", sig::native_batch_norm>::call(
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
    return cpu_fallback::Kernel<"batch_norm", sig::batch_norm>::call(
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
    return cpu_fallback::Kernel<"native_batch_norm_backward",
                                sig::native_batch_norm_backward>::call(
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
    return cpu_fallback::Kernel<"batch_norm_backward", sig::batch_norm_backward>::call(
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
}

} // namespace musa
} // namespace tensorplay