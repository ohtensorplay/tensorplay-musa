// Convolutions on muDNN: the direct form, its three gradients, and the
// transposed form, which is the direct form's backward-data with the operands
// exchanged.  The card runs 4-D and 5-D convolutions, so a 1-D convolution is
// lifted to the 2-D one with a unit third axis.  Every operand is made
// contiguous channel-first; every kernel returns nothing when the shape, the
// type or the device leaves it without a muDNN kernel, and the operator then
// runs on the host.
//
// The backward routes follow from the adjoint of the forward convolution:
// with ``y = conv(x, w)`` the gradient of the input is the backward-data pass
// ``BwdData(filter=w, diff_y=dy)``, the gradient of the filter is
// ``BwdFilter(x=x, diff_y=dy)``, and the gradient of the bias is ``dy`` summed
// over every axis but the channel one.  The transposed convolution is
// ``BwdData(filter=w, diff_y=x)``; its input gradient is the forward pass on
// the output gradient with the same weight, and its filter gradient is the
// backward-filter pass with the two data operands exchanged.

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#include "CpuFallback.h"
#include "Dispatcher.h"
#include "Mudnn.h"
#include "MusaKernels.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

namespace {

namespace sig = kernel_signatures;

// ================================================================ geometry

// A convolution's geometry once its spatial parameters are expanded to one
// entry per spatial dimension.
struct Geometry {
    int dim = 4;  // 4 for a 2-D convolution, 5 for a 3-D one
    std::vector<int> stride;
    std::vector<int> padding;
    std::vector<int> dilation;
    std::vector<int> output_padding;  // transposed form only
    int64_t groups = 1;

    int spatial() const { return dim - 2; }
};

// Validates an operator call's tensors and parameters and returns the
// normalized geometry, or nothing when the card cannot run the call.
std::optional<Geometry> prepare(const Tensor& input, const Tensor& weight, int64_t groups,
                                const std::vector<int64_t>& stride,
                                const std::vector<int64_t>& padding,
                                const std::vector<int64_t>& dilation,
                                const std::vector<int64_t>& output_padding, bool transposed) {
    if (!input.device().is_privateuse1() || !weight.device().is_privateuse1()) {
        return std::nullopt;
    }
    if (input.dim() != weight.dim() || input.dim() < 4 || input.dim() > 5) return std::nullopt;
    const int index = index_of(input.device());
    if (index_of(weight.device()) != index || weight.dtype() != input.dtype()) {
        return std::nullopt;
    }
    if (!mudnn_float(input.dtype())) return std::nullopt;

    const int n = static_cast<int>(input.dim()) - 2;
    Geometry g;
    g.dim = static_cast<int>(input.dim());
    g.groups = groups;
    auto s = spread(stride, n, 1);
    auto p = spread(padding, n, 0);
    auto d = spread(dilation, n, 1);
    auto op = spread(output_padding, n, 0);
    if (!s || !p || !d || !op || groups < 1) return std::nullopt;
    g.stride = *s;
    g.padding = *p;
    g.dilation = *d;
    g.output_padding = *op;

    for (int i = 0; i < n; ++i) {
        const size_t u = static_cast<size_t>(i);
        if (g.stride[u] < 1 || g.padding[u] < 0 || g.dilation[u] < 1 || g.output_padding[u] < 0) {
            return std::nullopt;
        }
        // A transposed convolution widens its result by less than one stride;
        // the direct form has no output padding at all.
        const int limit = transposed ? g.stride[u] : 1;
        if (g.output_padding[u] >= limit) return std::nullopt;
    }

    const int64_t in_channels = input.size(1);
    if (input.size(0) <= 0 || in_channels <= 0 || weight.size(0) <= 0 || weight.size(1) <= 0) {
        return std::nullopt;
    }
    if (transposed) {
        // weight = (input channels, output channels per group, kernel...)
        if (weight.size(0) != in_channels || in_channels % groups != 0 ||
            weight.size(1) % groups != 0) {
            return std::nullopt;
        }
    } else {
        // weight = (output channels, input channels per group, kernel...)
        if (weight.size(1) * groups != in_channels || weight.size(0) % groups != 0) {
            return std::nullopt;
        }
    }
    for (int i = 0; i < n; ++i) {
        if (input.size(2 + i) <= 0 || weight.size(2 + i) <= 0) return std::nullopt;
    }
    return g;
}

// ================================================================ muDNN glue

// ``t`` reduced to its leading region of shape ``sizes`` (output padding can
// make a derived shape one step too wide for the operator's own shape).
Tensor leading_region(const Tensor& t, const std::vector<int64_t>& sizes) {
    if (t.sizes().vec() == sizes) return t;
    Tensor out = t;
    for (size_t d = 0; d < sizes.size(); ++d) {
        if (out.size(static_cast<int64_t>(d)) != sizes[d]) {
            out = out.slice(static_cast<int64_t>(d), 0, sizes[d]);
        }
    }
    return out.contiguous();
}

// Owning convolution descriptor.
class ConvOpDesc {
public:
    ConvOpDesc() = default;
    ConvOpDesc(const ConvOpDesc&) = delete;
    ConvOpDesc& operator=(const ConvOpDesc&) = delete;
    ~ConvOpDesc() {
        if (desc_ != nullptr) mudnnDestroyConvolutionDescriptor(desc_);
    }

    // False when the card declines the geometry.
    bool build(const Geometry& g) {
        if (!ok(mudnnCreateConvolutionDescriptor(&desc_))) return false;
        const int n = g.spatial();
        if (!ok(mudnnSetConvolutionNdDescriptor(desc_, n, g.padding.data(), g.stride.data(),
                                                g.dilation.data(), MUDNN_CROSS_CORRELATION,
                                                MUDNN_DATA_FLOAT))) {
            return false;
        }
        if (!ok(mudnnSetConvolutionGroupCount(desc_, static_cast<int>(g.groups)))) return false;
        // Full float precision: the reduced-precision fast path would drift
        // the result away from the exact convolution.
        mudnnSetConvolutionMathType(desc_, MUDNN_FMA_MATH);
        return true;
    }

    mudnnConvolutionDescriptor_t get() const { return desc_; }

private:
    mudnnConvolutionDescriptor_t desc_ = nullptr;
};

// out += bias, broadcast over every axis but the channel one.
void add_channel_bias(Tensor& out, const Tensor& bias) {
    if (out.numel() == 0) return;
    std::vector<int64_t> shape(static_cast<size_t>(out.dim()), 1);
    shape[1] = bias.numel();
    out.add_(bias.reshape(shape));
}

// y = convolution of ``x`` with ``w``; every operand is contiguous
// channel-first already.
bool launch_forward(const Tensor& x, const Tensor& w, const Geometry& g, const Tensor& y) {
    const int index = index_of(y.device());
    DeviceGuard guard(index);
    mudnnHandle_t h = handle(index);
    if (h == nullptr) return false;
    TensorDesc x_desc(x), y_desc(y);
    FilterDesc w_desc(w);
    if (!x_desc.valid() || !y_desc.valid() || !w_desc.valid()) return false;
    ConvOpDesc conv;
    if (!conv.build(g)) return false;

    const auto algo = MUDNN_CONVOLUTION_FWD_ALGO_GEMM;
    size_t ws_size = 0;
    if (!ok(mudnnGetConvolutionForwardWorkspaceSize(h, x_desc.get(), w_desc.get(), conv.get(),
                                                    y_desc.get(), algo, &ws_size))) {
        return false;
    }
    Workspace ws(ws_size, index);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    return ok(mudnnConvolutionForward(h, &alpha, x_desc.get(), x.data_ptr(), w_desc.get(),
                                      w.data_ptr(), conv.get(), algo, ws.get(), ws.size(), &beta,
                                      y_desc.get(), y.data_ptr()));
}

// diff_x = backward-data(filter, diff_y): the gradient of a convolution's
// input, and equally the transposed convolution's forward result.
bool launch_bwd_data(const Tensor& filter, const Tensor& diff_y, const Geometry& g,
                     const Tensor& diff_x) {
    const int index = index_of(diff_x.device());
    DeviceGuard guard(index);
    mudnnHandle_t h = handle(index);
    if (h == nullptr) return false;
    FilterDesc f_desc(filter);
    TensorDesc dy_desc(diff_y), dx_desc(diff_x);
    if (!f_desc.valid() || !dy_desc.valid() || !dx_desc.valid()) return false;
    ConvOpDesc conv;
    if (!conv.build(g)) return false;

    const auto algo = MUDNN_CONVOLUTION_BWD_DATA_ALGO_GEMM;
    size_t ws_size = 0;
    if (!ok(mudnnGetConvolutionBackwardDataWorkspaceSize(h, f_desc.get(), dy_desc.get(),
                                                         conv.get(), dx_desc.get(), algo,
                                                         &ws_size))) {
        return false;
    }
    Workspace ws(ws_size, index);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    return ok(mudnnConvolutionBackwardData(h, &alpha, f_desc.get(), filter.data_ptr(),
                                           dy_desc.get(), diff_y.data_ptr(), conv.get(), algo,
                                           ws.get(), ws.size(), &beta, dx_desc.get(),
                                           diff_x.data_ptr()));
}

// diff_w = backward-filter(x, diff_y): the gradient of a convolution's filter.
bool launch_bwd_filter(const Tensor& x, const Tensor& diff_y, const Geometry& g,
                       const Tensor& diff_w) {
    const int index = index_of(diff_w.device());
    DeviceGuard guard(index);
    mudnnHandle_t h = handle(index);
    if (h == nullptr) return false;
    TensorDesc x_desc(x), dy_desc(diff_y);
    FilterDesc dw_desc(diff_w);
    if (!x_desc.valid() || !dy_desc.valid() || !dw_desc.valid()) return false;
    ConvOpDesc conv;
    if (!conv.build(g)) return false;

    const auto algo = MUDNN_CONVOLUTION_BWD_FILTER_ALGO_GEMM;
    size_t ws_size = 0;
    if (!ok(mudnnGetConvolutionBackwardFilterWorkspaceSize(h, x_desc.get(), dy_desc.get(),
                                                           conv.get(), dw_desc.get(), algo,
                                                           &ws_size))) {
        return false;
    }
    Workspace ws(ws_size, index);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    return ok(mudnnConvolutionBackwardFilter(h, &alpha, x_desc.get(), x.data_ptr(),
                                             dy_desc.get(), diff_y.data_ptr(), conv.get(), algo,
                                             ws.get(), ws.size(), &beta, dw_desc.get(),
                                             diff_w.data_ptr()));
}

// =================================================================== cores

// Whether the card can add ``bias`` to a result with ``channels`` channels.
bool bias_matches(const Tensor* bias, int64_t channels, const Tensor& like) {
    if (bias == nullptr) return true;
    return bias->defined() && bias->numel() == channels && bias->dtype() == like.dtype() &&
           index_of(bias->device()) == index_of(like.device());
}

std::optional<Tensor> conv_forward_core(const Tensor& input, const Tensor& weight,
                                        const Tensor* bias, const Geometry& g) {
    const int index = index_of(input.device());
    const int n = g.spatial();
    const int64_t nd = g.dim;

    std::vector<int64_t> y_sizes(static_cast<size_t>(nd));
    y_sizes[0] = input.size(0);
    y_sizes[1] = weight.size(0);
    for (int i = 0; i < n; ++i) {
        const size_t u = static_cast<size_t>(i);
        const int64_t in = input.size(2 + i);
        const int64_t kernel = weight.size(2 + i);
        const int64_t numerator = in + 2 * g.padding[u] -
                                  static_cast<int64_t>(g.dilation[u]) * (kernel - 1) - 1;
        if (numerator < 0) return std::nullopt;
        const int64_t out = numerator / g.stride[u] + 1;
        if (out <= 0) return std::nullopt;
        y_sizes[u + 2] = out;
    }
    if (!bias_matches(bias, y_sizes[1], input)) return std::nullopt;

    Tensor y = empty_on(y_sizes, input.dtype(), index);
    if (y.numel() > 0) {
        if (!launch_forward(contiguous_on_device(input), contiguous_on_device(weight), g, y)) {
            return std::nullopt;
        }
        if (bias != nullptr) add_channel_bias(y, contiguous_on_device(*bias));
    }
    return y;
}

std::optional<Tensor> grad_input_core(const Tensor& grad_output, const Tensor& input,
                                      const Tensor& weight, const Geometry& g) {
    const int index = index_of(input.device());
    Tensor dx = empty_on(input.sizes().vec(), input.dtype(), index);
    if (dx.numel() == 0) return dx;
    dx.zero_();
    if (!launch_bwd_data(contiguous_on_device(weight), contiguous_on_device(grad_output), g, dx)) {
        return std::nullopt;
    }
    return dx;
}

std::optional<Tensor> grad_weight_core(const Tensor& grad_output, const Tensor& input,
                                       const Tensor& weight, const Geometry& g) {
    const int index = index_of(input.device());
    Tensor dw = empty_on(weight.sizes().vec(), input.dtype(), index);
    if (dw.numel() == 0) return dw;
    dw.zero_();
    if (!launch_bwd_filter(contiguous_on_device(input), contiguous_on_device(grad_output), g,
                           dw)) {
        return std::nullopt;
    }
    return dw;
}

std::optional<Tensor> transpose_core(const Tensor& input, const Tensor& weight, const Tensor* bias,
                                     const Geometry& g) {
    const int index = index_of(input.device());
    const int n = g.spatial();
    const int64_t nd = g.dim;
    const int64_t channels = weight.size(1) * g.groups;

    // The transposed form's result is the backward-data pass over an input of
    // the whole output size; ``output_padding`` widens that size.
    std::vector<int64_t> out_sizes(static_cast<size_t>(nd));
    out_sizes[0] = input.size(0);
    out_sizes[1] = channels;
    for (int i = 0; i < n; ++i) {
        const size_t u = static_cast<size_t>(i);
        const int64_t in = input.size(2 + i);
        const int64_t kernel = weight.size(2 + i);
        const int64_t out = (in - 1) * g.stride[u] - 2 * g.padding[u] +
                            static_cast<int64_t>(g.dilation[u]) * (kernel - 1) +
                            g.output_padding[u] + 1;
        if (out <= 0) return std::nullopt;
        out_sizes[u + 2] = out;
    }
    if (!bias_matches(bias, channels, input)) return std::nullopt;

    Tensor out = empty_on(out_sizes, input.dtype(), index);
    if (out.numel() > 0) {
        out.zero_();
        if (!launch_bwd_data(contiguous_on_device(weight), contiguous_on_device(input), g, out)) {
            return std::nullopt;
        }
        if (bias != nullptr) add_channel_bias(out, contiguous_on_device(*bias));
    }
    return out;
}

std::optional<Tensor> transpose_grad_weight_core(const Tensor& grad_output, const Tensor& input,
                                                 const Tensor& weight, const Geometry& g) {
    const int index = index_of(input.device());
    Tensor dw = empty_on(weight.sizes().vec(), input.dtype(), index);
    if (dw.numel() == 0) return dw;
    dw.zero_();
    if (!launch_bwd_filter(contiguous_on_device(grad_output), contiguous_on_device(input), g,
                           dw)) {
        return std::nullopt;
    }
    return dw;
}

// The bias gradient is the output gradient summed over every axis but the
// channel one.
std::optional<Tensor> grad_bias_core(const Tensor& grad_output, int64_t channels) {
    const int index = index_of(grad_output.device());
    if (!grad_output.device().is_privateuse1() || grad_output.dim() < 3 ||
        grad_output.dim() > 5 || grad_output.size(1) != channels) {
        return std::nullopt;
    }
    if (!mudnn_float(grad_output.dtype())) return std::nullopt;
    std::vector<int64_t> dims;
    for (int64_t i = 0; i < grad_output.dim(); ++i) {
        if (i != 1) dims.push_back(i);
    }
    Tensor out = grad_output.sum(dims, false);
    if (out.dim() != 1 || out.size(0) != channels) return std::nullopt;
    return out;
}

// ================================================================== entries

std::optional<Tensor> forward_entry(const Tensor& input, const Tensor& weight, const Tensor* bias,
                                    const std::vector<int64_t>& stride,
                                    const std::vector<int64_t>& padding,
                                    const std::vector<int64_t>& dilation, int64_t groups) {
    const UnitAxis axis(input.dim() == 3);
    const Tensor x = axis.lift(input);
    const Tensor w = axis.lift(weight);
    const auto g = prepare(x, w, groups, axis.lift(stride, 1), axis.lift(padding, 0),
                           axis.lift(dilation, 1),
                           {}, false);
    if (!g) return std::nullopt;
    const Tensor* b = bias != nullptr ? bias : nullptr;
    auto r = conv_forward_core(x, w, b, *g);
    if (!r) return std::nullopt;
    return axis.lower(*r);
}

std::optional<Tensor> grad_input_entry(const Tensor& grad_output, const Tensor& input,
                                       const Tensor& weight, const std::vector<int64_t>& stride,
                                       const std::vector<int64_t>& padding,
                                       const std::vector<int64_t>& dilation, int64_t groups) {
    const UnitAxis axis(input.dim() == 3);
    const Tensor x = axis.lift(input);
    const Tensor w = axis.lift(weight);
    const auto g = prepare(x, w, groups, axis.lift(stride, 1), axis.lift(padding, 0),
                           axis.lift(dilation, 1),
                           {}, false);
    if (!g) return std::nullopt;
    auto r = grad_input_core(axis.lift(grad_output), x, w, *g);
    if (!r) return std::nullopt;
    return axis.lower(*r);
}

std::optional<Tensor> grad_weight_entry(const Tensor& grad_output, const Tensor& input,
                                        const Tensor& weight, const std::vector<int64_t>& stride,
                                        const std::vector<int64_t>& padding,
                                        const std::vector<int64_t>& dilation, int64_t groups) {
    const UnitAxis axis(input.dim() == 3);
    const Tensor x = axis.lift(input);
    const Tensor w = axis.lift(weight);
    const auto g = prepare(x, w, groups, axis.lift(stride, 1), axis.lift(padding, 0),
                           axis.lift(dilation, 1),
                           {}, false);
    if (!g) return std::nullopt;
    auto r = grad_weight_core(axis.lift(grad_output), x, w, *g);
    if (!r) return std::nullopt;
    return axis.lower(*r);
}

std::optional<Tensor> transpose_entry(const Tensor& input, const Tensor& weight, const Tensor* bias,
                                      const std::vector<int64_t>& stride,
                                      const std::vector<int64_t>& padding,
                                      const std::vector<int64_t>& output_padding, int64_t groups,
                                      const std::vector<int64_t>& dilation) {
    const UnitAxis axis(input.dim() == 3);
    const Tensor x = axis.lift(input);
    const Tensor w = axis.lift(weight);
    const auto g = prepare(x, w, groups, axis.lift(stride, 1), axis.lift(padding, 0),
                           axis.lift(dilation, 1), axis.lift(output_padding, 0), true);
    if (!g) return std::nullopt;
    auto r = transpose_core(x, w, bias, *g);
    if (!r) return std::nullopt;
    return axis.lower(*r);
}

std::optional<Tensor> transpose_grad_input_entry(const Tensor& grad_output, const Tensor& input,
                                                 const Tensor& weight,
                                                 const std::vector<int64_t>& stride,
                                                 const std::vector<int64_t>& padding,
                                                 const std::vector<int64_t>& output_padding,
                                                 int64_t groups,
                                                 const std::vector<int64_t>& dilation) {
    const UnitAxis axis(input.dim() == 3);
    const Tensor x = axis.lift(input);
    const Tensor w = axis.lift(weight);
    const auto g = prepare(x, w, groups, axis.lift(stride, 1), axis.lift(padding, 0),
                           axis.lift(dilation, 1), axis.lift(output_padding, 0), true);
    if (!g) return std::nullopt;
    // The gradient of the input of a transposed convolution is the forward
    // pass on the output gradient, with the same weight.
    auto r = conv_forward_core(axis.lift(grad_output), w, nullptr, *g);
    if (!r) return std::nullopt;
    const std::vector<int64_t> want = x.sizes().vec();
    const std::vector<int64_t> got = r->sizes().vec();
    for (size_t d = 0; d < want.size(); ++d) {
        if (got[d] < want[d]) return std::nullopt;
    }
    return axis.lower(leading_region(*r, want));
}

std::optional<Tensor> transpose_grad_weight_entry(const Tensor& grad_output, const Tensor& input,
                                                  const Tensor& weight,
                                                  const std::vector<int64_t>& stride,
                                                  const std::vector<int64_t>& padding,
                                                  const std::vector<int64_t>& output_padding,
                                                  int64_t groups,
                                                  const std::vector<int64_t>& dilation) {
    const UnitAxis axis(input.dim() == 3);
    const Tensor x = axis.lift(input);
    const Tensor w = axis.lift(weight);
    const auto g = prepare(x, w, groups, axis.lift(stride, 1), axis.lift(padding, 0),
                           axis.lift(dilation, 1), axis.lift(output_padding, 0), true);
    if (!g) return std::nullopt;
    auto r = transpose_grad_weight_core(axis.lift(grad_output), x, w, *g);
    if (!r) return std::nullopt;
    return axis.lower(*r);
}

const Tensor* bias_or_null(const Tensor& bias) { return bias.defined() ? &bias : nullptr; }

const Tensor* bias_or_null(const std::optional<Tensor>& bias) {
    return bias.has_value() && bias->defined() ? &*bias : nullptr;
}

// ================================================================= kernels

Tensor conv1d_kernel(const Tensor& input, const Tensor& weight, const Tensor& bias,
                     const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = forward_entry(input, weight, bias_or_null(bias), stride, padding, dilation,
                               groups)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv1d", sig::conv1d>::call(input, weight, bias, stride, padding,
                                                             dilation, groups);
}

Tensor conv2d_kernel(const Tensor& input, const Tensor& weight, const Tensor& bias,
                     const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = forward_entry(input, weight, bias_or_null(bias), stride, padding, dilation,
                               groups)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv2d", sig::conv2d>::call(input, weight, bias, stride, padding,
                                                             dilation, groups);
}

Tensor conv3d_kernel(const Tensor& input, const Tensor& weight, const Tensor& bias,
                     const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = forward_entry(input, weight, bias_or_null(bias), stride, padding, dilation,
                               groups)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv3d", sig::conv3d>::call(input, weight, bias, stride, padding,
                                                             dilation, groups);
}

Tensor conv1d_grad_input_kernel(const Tensor& grad_output, const Tensor& input,
                                const Tensor& weight, const std::vector<int64_t>& stride,
                                const std::vector<int64_t>& padding,
                                const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_input_entry(grad_output, input, weight, stride, padding, dilation, groups)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv1d_grad_input", sig::conv1d_grad_input>::call(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv2d_grad_input_kernel(const Tensor& grad_output, const Tensor& input,
                                const Tensor& weight, const std::vector<int64_t>& stride,
                                const std::vector<int64_t>& padding,
                                const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_input_entry(grad_output, input, weight, stride, padding, dilation, groups)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv2d_grad_input", sig::conv2d_grad_input>::call(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv3d_grad_input_kernel(const Tensor& grad_output, const Tensor& input,
                                const Tensor& weight, const std::vector<int64_t>& stride,
                                const std::vector<int64_t>& padding,
                                const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_input_entry(grad_output, input, weight, stride, padding, dilation, groups)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv3d_grad_input", sig::conv3d_grad_input>::call(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv1d_grad_weight_kernel(const Tensor& grad_output, const Tensor& input,
                                 const Tensor& weight, const std::vector<int64_t>& stride,
                                 const std::vector<int64_t>& padding,
                                 const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_weight_entry(grad_output, input, weight, stride, padding, dilation, groups)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv1d_grad_weight", sig::conv1d_grad_weight>::call(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv2d_grad_weight_kernel(const Tensor& grad_output, const Tensor& input,
                                 const Tensor& weight, const std::vector<int64_t>& stride,
                                 const std::vector<int64_t>& padding,
                                 const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_weight_entry(grad_output, input, weight, stride, padding, dilation, groups)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv2d_grad_weight", sig::conv2d_grad_weight>::call(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv3d_grad_weight_kernel(const Tensor& grad_output, const Tensor& input,
                                 const Tensor& weight, const std::vector<int64_t>& stride,
                                 const std::vector<int64_t>& padding,
                                 const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_weight_entry(grad_output, input, weight, stride, padding, dilation, groups)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv3d_grad_weight", sig::conv3d_grad_weight>::call(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv1d_grad_bias_kernel(const Tensor& grad_output, const Tensor& input,
                               const Tensor& weight, const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_bias_core(grad_output, weight.size(0))) return *r;
    return cpu_fallback::Kernel<"conv1d_grad_bias", sig::conv1d_grad_bias>::call(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv2d_grad_bias_kernel(const Tensor& grad_output, const Tensor& input,
                               const Tensor& weight, const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_bias_core(grad_output, weight.size(0))) return *r;
    return cpu_fallback::Kernel<"conv2d_grad_bias", sig::conv2d_grad_bias>::call(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv3d_grad_bias_kernel(const Tensor& grad_output, const Tensor& input,
                               const Tensor& weight, const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_bias_core(grad_output, weight.size(0))) return *r;
    return cpu_fallback::Kernel<"conv3d_grad_bias", sig::conv3d_grad_bias>::call(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv_transpose1d_kernel(const Tensor& input, const Tensor& weight, const Tensor& bias,
                               const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& output_padding, int64_t groups,
                               const std::vector<int64_t>& dilation) {
    if (auto r = transpose_entry(input, weight, bias_or_null(bias), stride, padding, output_padding,
                                 groups, dilation)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv_transpose1d", sig::conv_transpose1d>::call(
        input, weight, bias, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose2d_kernel(const Tensor& input, const Tensor& weight, const Tensor& bias,
                               const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& output_padding, int64_t groups,
                               const std::vector<int64_t>& dilation) {
    if (auto r = transpose_entry(input, weight, bias_or_null(bias), stride, padding, output_padding,
                                 groups, dilation)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv_transpose2d", sig::conv_transpose2d>::call(
        input, weight, bias, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose3d_kernel(const Tensor& input, const Tensor& weight, const Tensor& bias,
                               const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& output_padding, int64_t groups,
                               const std::vector<int64_t>& dilation) {
    if (auto r = transpose_entry(input, weight, bias_or_null(bias), stride, padding, output_padding,
                                 groups, dilation)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv_transpose3d", sig::conv_transpose3d>::call(
        input, weight, bias, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose1d_grad_input_kernel(const Tensor& grad_output, const Tensor& input,
                                          const Tensor& weight, const std::vector<int64_t>& stride,
                                          const std::vector<int64_t>& padding,
                                          const std::vector<int64_t>& output_padding,
                                          int64_t groups, const std::vector<int64_t>& dilation) {
    if (auto r = transpose_grad_input_entry(grad_output, input, weight, stride, padding,
                                            output_padding, groups, dilation)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv_transpose1d_grad_input",
                                sig::conv_transpose1d_grad_input>::call(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose2d_grad_input_kernel(const Tensor& grad_output, const Tensor& input,
                                          const Tensor& weight, const std::vector<int64_t>& stride,
                                          const std::vector<int64_t>& padding,
                                          const std::vector<int64_t>& output_padding,
                                          int64_t groups, const std::vector<int64_t>& dilation) {
    if (auto r = transpose_grad_input_entry(grad_output, input, weight, stride, padding,
                                            output_padding, groups, dilation)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv_transpose2d_grad_input",
                                sig::conv_transpose2d_grad_input>::call(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose3d_grad_input_kernel(const Tensor& grad_output, const Tensor& input,
                                          const Tensor& weight, const std::vector<int64_t>& stride,
                                          const std::vector<int64_t>& padding,
                                          const std::vector<int64_t>& output_padding,
                                          int64_t groups, const std::vector<int64_t>& dilation) {
    if (auto r = transpose_grad_input_entry(grad_output, input, weight, stride, padding,
                                            output_padding, groups, dilation)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv_transpose3d_grad_input",
                                sig::conv_transpose3d_grad_input>::call(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose1d_grad_weight_kernel(const Tensor& grad_output, const Tensor& input,
                                           const Tensor& weight,
                                           const std::vector<int64_t>& stride,
                                           const std::vector<int64_t>& padding,
                                           const std::vector<int64_t>& output_padding,
                                           int64_t groups, const std::vector<int64_t>& dilation) {
    if (auto r = transpose_grad_weight_entry(grad_output, input, weight, stride, padding,
                                             output_padding, groups, dilation)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv_transpose1d_grad_weight",
                                sig::conv_transpose1d_grad_weight>::call(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose2d_grad_weight_kernel(const Tensor& grad_output, const Tensor& input,
                                           const Tensor& weight,
                                           const std::vector<int64_t>& stride,
                                           const std::vector<int64_t>& padding,
                                           const std::vector<int64_t>& output_padding,
                                           int64_t groups, const std::vector<int64_t>& dilation) {
    if (auto r = transpose_grad_weight_entry(grad_output, input, weight, stride, padding,
                                             output_padding, groups, dilation)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv_transpose2d_grad_weight",
                                sig::conv_transpose2d_grad_weight>::call(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose3d_grad_weight_kernel(const Tensor& grad_output, const Tensor& input,
                                           const Tensor& weight,
                                           const std::vector<int64_t>& stride,
                                           const std::vector<int64_t>& padding,
                                           const std::vector<int64_t>& output_padding,
                                           int64_t groups, const std::vector<int64_t>& dilation) {
    if (auto r = transpose_grad_weight_entry(grad_output, input, weight, stride, padding,
                                             output_padding, groups, dilation)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv_transpose3d_grad_weight",
                                sig::conv_transpose3d_grad_weight>::call(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose1d_grad_bias_kernel(const Tensor& grad_output, const Tensor& input,
                                         const Tensor& weight, const std::vector<int64_t>& stride,
                                         const std::vector<int64_t>& padding,
                                         const std::vector<int64_t>& output_padding, int64_t groups,
                                         const std::vector<int64_t>& dilation) {
    if (auto r = grad_bias_core(grad_output, weight.size(1) * groups)) return *r;
    return cpu_fallback::Kernel<"conv_transpose1d_grad_bias",
                                sig::conv_transpose1d_grad_bias>::call(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose2d_grad_bias_kernel(const Tensor& grad_output, const Tensor& input,
                                         const Tensor& weight, const std::vector<int64_t>& stride,
                                         const std::vector<int64_t>& padding,
                                         const std::vector<int64_t>& output_padding, int64_t groups,
                                         const std::vector<int64_t>& dilation) {
    if (auto r = grad_bias_core(grad_output, weight.size(1) * groups)) return *r;
    return cpu_fallback::Kernel<"conv_transpose2d_grad_bias",
                                sig::conv_transpose2d_grad_bias>::call(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose3d_grad_bias_kernel(const Tensor& grad_output, const Tensor& input,
                                         const Tensor& weight, const std::vector<int64_t>& stride,
                                         const std::vector<int64_t>& padding,
                                         const std::vector<int64_t>& output_padding, int64_t groups,
                                         const std::vector<int64_t>& dilation) {
    if (auto r = grad_bias_core(grad_output, weight.size(1) * groups)) return *r;
    return cpu_fallback::Kernel<"conv_transpose3d_grad_bias",
                                sig::conv_transpose3d_grad_bias>::call(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSADnnKernels) {
    m.impl("conv1d", static_cast<sig::conv1d*>(&conv1d_kernel));
    m.impl("conv2d", static_cast<sig::conv2d*>(&conv2d_kernel));
    m.impl("conv3d", static_cast<sig::conv3d*>(&conv3d_kernel));
    m.impl("conv1d_grad_input", static_cast<sig::conv1d_grad_input*>(&conv1d_grad_input_kernel));
    m.impl("conv2d_grad_input", static_cast<sig::conv2d_grad_input*>(&conv2d_grad_input_kernel));
    m.impl("conv3d_grad_input", static_cast<sig::conv3d_grad_input*>(&conv3d_grad_input_kernel));
    m.impl("conv1d_grad_weight", static_cast<sig::conv1d_grad_weight*>(&conv1d_grad_weight_kernel));
    m.impl("conv2d_grad_weight", static_cast<sig::conv2d_grad_weight*>(&conv2d_grad_weight_kernel));
    m.impl("conv3d_grad_weight", static_cast<sig::conv3d_grad_weight*>(&conv3d_grad_weight_kernel));
    m.impl("conv1d_grad_bias", static_cast<sig::conv1d_grad_bias*>(&conv1d_grad_bias_kernel));
    m.impl("conv2d_grad_bias", static_cast<sig::conv2d_grad_bias*>(&conv2d_grad_bias_kernel));
    m.impl("conv3d_grad_bias", static_cast<sig::conv3d_grad_bias*>(&conv3d_grad_bias_kernel));
    m.impl("conv_transpose1d", static_cast<sig::conv_transpose1d*>(&conv_transpose1d_kernel));
    m.impl("conv_transpose2d", static_cast<sig::conv_transpose2d*>(&conv_transpose2d_kernel));
    m.impl("conv_transpose3d", static_cast<sig::conv_transpose3d*>(&conv_transpose3d_kernel));
    m.impl("conv_transpose1d_grad_input",
           static_cast<sig::conv_transpose1d_grad_input*>(&conv_transpose1d_grad_input_kernel));
    m.impl("conv_transpose2d_grad_input",
           static_cast<sig::conv_transpose2d_grad_input*>(&conv_transpose2d_grad_input_kernel));
    m.impl("conv_transpose3d_grad_input",
           static_cast<sig::conv_transpose3d_grad_input*>(&conv_transpose3d_grad_input_kernel));
    m.impl("conv_transpose1d_grad_weight",
           static_cast<sig::conv_transpose1d_grad_weight*>(&conv_transpose1d_grad_weight_kernel));
    m.impl("conv_transpose2d_grad_weight",
           static_cast<sig::conv_transpose2d_grad_weight*>(&conv_transpose2d_grad_weight_kernel));
    m.impl("conv_transpose3d_grad_weight",
           static_cast<sig::conv_transpose3d_grad_weight*>(&conv_transpose3d_grad_weight_kernel));
    m.impl("conv_transpose1d_grad_bias",
           static_cast<sig::conv_transpose1d_grad_bias*>(&conv_transpose1d_grad_bias_kernel));
    m.impl("conv_transpose2d_grad_bias",
           static_cast<sig::conv_transpose2d_grad_bias*>(&conv_transpose2d_grad_bias_kernel));
    m.impl("conv_transpose3d_grad_bias",
           static_cast<sig::conv_transpose3d_grad_bias*>(&conv_transpose3d_grad_bias_kernel));
}

} // namespace musa
} // namespace tensorplay