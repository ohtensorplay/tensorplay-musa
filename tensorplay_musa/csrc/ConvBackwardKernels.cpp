// Backward convolution kernels (direct & transposed 1D/2D/3D) on muDNN.

#include <cstdint>
#include <optional>
#include <vector>

#include "Dispatcher.h"
#include "MusaKernels.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

namespace conv_detail {
std::optional<Tensor> grad_input_entry(const Tensor& grad_output, const Tensor& input,
                                       const Tensor& weight, const std::vector<int64_t>& stride,
                                       const std::vector<int64_t>& padding,
                                       const std::vector<int64_t>& dilation, int64_t groups);
std::optional<Tensor> grad_weight_entry(const Tensor& grad_output, const Tensor& input,
                                        const Tensor& weight, const std::vector<int64_t>& stride,
                                        const std::vector<int64_t>& padding,
                                        const std::vector<int64_t>& dilation, int64_t groups);
std::optional<Tensor> transpose_grad_input_entry(const Tensor& grad_output, const Tensor& input,
                                                 const Tensor& weight,
                                                 const std::vector<int64_t>& stride,
                                                 const std::vector<int64_t>& padding,
                                                 const std::vector<int64_t>& output_padding,
                                                 int64_t groups,
                                                 const std::vector<int64_t>& dilation);
std::optional<Tensor> transpose_grad_weight_entry(const Tensor& grad_output, const Tensor& input,
                                                  const Tensor& weight,
                                                  const std::vector<int64_t>& stride,
                                                  const std::vector<int64_t>& padding,
                                                  const std::vector<int64_t>& output_padding,
                                                  int64_t groups,
                                                  const std::vector<int64_t>& dilation);
std::optional<Tensor> grad_bias_core(const Tensor& grad_output, int64_t channels);
} // namespace conv_detail

namespace {

namespace sig = kernel_signatures;
using conv_detail::grad_bias_core;
using conv_detail::grad_input_entry;
using conv_detail::grad_weight_entry;
using conv_detail::transpose_grad_input_entry;
using conv_detail::transpose_grad_weight_entry;

Tensor conv1d_grad_input_kernel(const Tensor& grad_output, const Tensor& input,
                                const Tensor& weight, const std::vector<int64_t>& stride,
                                const std::vector<int64_t>& padding,
                                const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_input_entry(grad_output, input, weight, stride, padding, dilation, groups)) {
        return *r;
    }
    return audited_host_fallback<"conv1d_grad_input", sig::conv1d_grad_input>(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv2d_grad_input_kernel(const Tensor& grad_output, const Tensor& input,
                                const Tensor& weight, const std::vector<int64_t>& stride,
                                const std::vector<int64_t>& padding,
                                const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_input_entry(grad_output, input, weight, stride, padding, dilation, groups)) {
        return *r;
    }
    return audited_host_fallback<"conv2d_grad_input", sig::conv2d_grad_input>(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv3d_grad_input_kernel(const Tensor& grad_output, const Tensor& input,
                                const Tensor& weight, const std::vector<int64_t>& stride,
                                const std::vector<int64_t>& padding,
                                const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_input_entry(grad_output, input, weight, stride, padding, dilation, groups)) {
        return *r;
    }
    return audited_host_fallback<"conv3d_grad_input", sig::conv3d_grad_input>(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv1d_grad_weight_kernel(const Tensor& grad_output, const Tensor& input,
                                 const Tensor& weight, const std::vector<int64_t>& stride,
                                 const std::vector<int64_t>& padding,
                                 const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_weight_entry(grad_output, input, weight, stride, padding, dilation, groups)) {
        return *r;
    }
    return audited_host_fallback<"conv1d_grad_weight", sig::conv1d_grad_weight>(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv2d_grad_weight_kernel(const Tensor& grad_output, const Tensor& input,
                                 const Tensor& weight, const std::vector<int64_t>& stride,
                                 const std::vector<int64_t>& padding,
                                 const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_weight_entry(grad_output, input, weight, stride, padding, dilation, groups)) {
        return *r;
    }
    return audited_host_fallback<"conv2d_grad_weight", sig::conv2d_grad_weight>(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv3d_grad_weight_kernel(const Tensor& grad_output, const Tensor& input,
                                 const Tensor& weight, const std::vector<int64_t>& stride,
                                 const std::vector<int64_t>& padding,
                                 const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_weight_entry(grad_output, input, weight, stride, padding, dilation, groups)) {
        return *r;
    }
    return audited_host_fallback<"conv3d_grad_weight", sig::conv3d_grad_weight>(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv1d_grad_bias_kernel(const Tensor& grad_output, const Tensor& input,
                               const Tensor& weight, const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_bias_core(grad_output, weight.size(0))) return *r;
    return audited_host_fallback<"conv1d_grad_bias", sig::conv1d_grad_bias>(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv2d_grad_bias_kernel(const Tensor& grad_output, const Tensor& input,
                               const Tensor& weight, const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_bias_core(grad_output, weight.size(0))) return *r;
    return audited_host_fallback<"conv2d_grad_bias", sig::conv2d_grad_bias>(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv3d_grad_bias_kernel(const Tensor& grad_output, const Tensor& input,
                               const Tensor& weight, const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_bias_core(grad_output, weight.size(0))) return *r;
    return audited_host_fallback<"conv3d_grad_bias", sig::conv3d_grad_bias>(
        grad_output, input, weight, stride, padding, dilation, groups);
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
    return audited_host_fallback<"conv_transpose1d_grad_input",
                                sig::conv_transpose1d_grad_input>(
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
    return audited_host_fallback<"conv_transpose2d_grad_input",
                                sig::conv_transpose2d_grad_input>(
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
    return audited_host_fallback<"conv_transpose3d_grad_input",
                                sig::conv_transpose3d_grad_input>(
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
    return audited_host_fallback<"conv_transpose1d_grad_weight",
                                sig::conv_transpose1d_grad_weight>(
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
    return audited_host_fallback<"conv_transpose2d_grad_weight",
                                sig::conv_transpose2d_grad_weight>(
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
    return audited_host_fallback<"conv_transpose3d_grad_weight",
                                sig::conv_transpose3d_grad_weight>(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose1d_grad_bias_kernel(const Tensor& grad_output, const Tensor& input,
                                         const Tensor& weight, const std::vector<int64_t>& stride,
                                         const std::vector<int64_t>& padding,
                                         const std::vector<int64_t>& output_padding, int64_t groups,
                                         const std::vector<int64_t>& dilation) {
    if (auto r = grad_bias_core(grad_output, weight.size(1) * groups)) return *r;
    return audited_host_fallback<"conv_transpose1d_grad_bias",
                                sig::conv_transpose1d_grad_bias>(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose2d_grad_bias_kernel(const Tensor& grad_output, const Tensor& input,
                                         const Tensor& weight, const std::vector<int64_t>& stride,
                                         const std::vector<int64_t>& padding,
                                         const std::vector<int64_t>& output_padding, int64_t groups,
                                         const std::vector<int64_t>& dilation) {
    if (auto r = grad_bias_core(grad_output, weight.size(1) * groups)) return *r;
    return audited_host_fallback<"conv_transpose2d_grad_bias",
                                sig::conv_transpose2d_grad_bias>(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose3d_grad_bias_kernel(const Tensor& grad_output, const Tensor& input,
                                         const Tensor& weight, const std::vector<int64_t>& stride,
                                         const std::vector<int64_t>& padding,
                                         const std::vector<int64_t>& output_padding, int64_t groups,
                                         const std::vector<int64_t>& dilation) {
    if (auto r = grad_bias_core(grad_output, weight.size(1) * groups)) return *r;
    return audited_host_fallback<"conv_transpose3d_grad_bias",
                                sig::conv_transpose3d_grad_bias>(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}



} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSADnnBackwardKernels) {
    m.impl("conv1d_grad_input", static_cast<sig::conv1d_grad_input*>(&conv1d_grad_input_kernel));
    m.impl("conv2d_grad_input", static_cast<sig::conv2d_grad_input*>(&conv2d_grad_input_kernel));
    m.impl("conv3d_grad_input", static_cast<sig::conv3d_grad_input*>(&conv3d_grad_input_kernel));
    m.impl("conv1d_grad_weight", static_cast<sig::conv1d_grad_weight*>(&conv1d_grad_weight_kernel));
    m.impl("conv2d_grad_weight", static_cast<sig::conv2d_grad_weight*>(&conv2d_grad_weight_kernel));
    m.impl("conv3d_grad_weight", static_cast<sig::conv3d_grad_weight*>(&conv3d_grad_weight_kernel));
    m.impl("conv1d_grad_bias", static_cast<sig::conv1d_grad_bias*>(&conv1d_grad_bias_kernel));
    m.impl("conv2d_grad_bias", static_cast<sig::conv2d_grad_bias*>(&conv2d_grad_bias_kernel));
    m.impl("conv3d_grad_bias", static_cast<sig::conv3d_grad_bias*>(&conv3d_grad_bias_kernel));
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
