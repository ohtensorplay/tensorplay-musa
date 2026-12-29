// Host dispatch for NN embedding & loss kernels (embedding, NLL 1D/2D, MSE,
// L1, SmoothL1, Huber, BCE, BCEWithLogits, KLDiv) on MUSA.

#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include "Dispatcher.h"
#include "MusaKernels.h"
#include "TypePromotion.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {
namespace {

namespace sig = kernel_signatures;

Tensor embedding_kernel(const Tensor& weight, const Tensor& indices, int64_t padding_idx,
                        bool scale_grad_by_freq, bool sparse) {
    (void)padding_idx;
    (void)scale_grad_by_freq;
    (void)sparse;
    TP_CHECK(weight.dim() == 2, "embedding weight must be 2D");
    const int index = index_of(weight.device());
    Tensor w = contiguous_on_device(weight);
    Tensor idx = contiguous_on_device(indices);
    if (idx.dtype() != DType::Int64 && idx.dtype() != DType::Int32) {
        idx = to_dtype(idx, DType::Int64);
    }
    std::vector<int64_t> out_shape = idx.sizes().vec();
    out_shape.push_back(w.size(1));
    Tensor out = empty_on(out_shape, w.dtype(), index);
    if (out.numel() == 0) return out;
    const auto wcode = dtype_code(w.dtype());
    const auto icode = dtype_code(idx.dtype());
    TP_CHECK(wcode.has_value() && icode.has_value(), "MUSA embedding: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_embedding_fwd(w.data_ptr(), idx.data_ptr(), out.data_ptr(), *wcode,
                                       *icode, idx.numel(), w.size(1), w.size(0), stream(index)),
                 "embedding");
    return out;
}

Tensor embedding_dense_backward_kernel(const Tensor& grad_output, const Tensor& indices,
                                       int64_t num_weights, int64_t padding_idx,
                                       bool scale_grad_by_freq) {
    const int index = index_of(grad_output.device());
    const int64_t dim = grad_output.size(grad_output.dim() - 1);
    Tensor gw = empty_on({num_weights, dim}, grad_output.dtype(), index);
    gw.zero_();
    if (indices.numel() == 0 || dim == 0) return gw;
    Tensor go = contiguous_on_device(grad_output);
    Tensor idx = contiguous_on_device(indices);
    if (idx.dtype() != DType::Int64 && idx.dtype() != DType::Int32) {
        idx = to_dtype(idx, DType::Int64);
    }
    Tensor freq_t;
    if (scale_grad_by_freq) {
        freq_t = empty_on({num_weights}, DType::Int32, index);
        freq_t.zero_();
    }
    const auto gcode = dtype_code(go.dtype());
    const auto icode = dtype_code(idx.dtype());
    TP_CHECK(gcode.has_value() && icode.has_value(), "MUSA embedding_bwd: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_embedding_bwd(go.data_ptr(), idx.data_ptr(), gw.data_ptr(),
                                       scale_grad_by_freq ? freq_t.data_ptr() : nullptr, *gcode,
                                       *icode, idx.numel(), dim, num_weights, padding_idx,
                                       scale_grad_by_freq ? 1 : 0, stream(index)),
                 "embedding_dense_backward");
    return gw;
}

// ---------------------------------------------------------------------------
// NLL Loss (1D/2D & 2D spatial)
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> run_nll_loss(const Tensor& self, const Tensor& target,
                                        const std::optional<Tensor>& weight, int64_t reduction,
                                        int64_t ignore_index, bool spatial_2d) {
    const int index = index_of(self.device());
    Tensor inp = contiguous_on_device(self);
    Tensor tgt = contiguous_on_device(target.dtype() == DType::Int64 ? target
                                                                     : to_dtype(target, DType::Int64));
    Tensor w;
    if (weight.has_value() && weight->defined()) {
        w = contiguous_on_device(weight->dtype() == inp.dtype() ? *weight
                                                                : to_dtype(*weight, inp.dtype()));
    }
    int64_t N = 1, C = 1, spatial = 1;
    std::vector<int64_t> none_shape;
    if (spatial_2d) {
        TP_CHECK(inp.dim() == 4, "nll_loss2d expects 4D input");
        N = inp.size(0);
        C = inp.size(1);
        spatial = inp.size(2) * inp.size(3);
        none_shape = {N, inp.size(2), inp.size(3)};
    } else if (inp.dim() == 1) {
        N = 1;
        C = inp.size(0);
        spatial = 1;
        none_shape = {};
    } else {
        TP_CHECK(inp.dim() == 2, "nll_loss expects 1D or 2D input");
        N = inp.size(0);
        C = inp.size(1);
        spatial = 1;
        none_shape = {N};
    }

    Tensor out = (reduction == 0) ? empty_on(none_shape, inp.dtype(), index)
                                  : empty_on({}, inp.dtype(), index);
    Tensor tw = empty_on({}, inp.dtype(), index);
    if (reduction == 0) tw.zero_();
    DataPtr scratch =
        (reduction == 0) ? DataPtr()
                         : allocator()->allocate(2 * sizeof(float),
                                                 Device(DeviceType::PrivateUse1, index));
    const auto code = dtype_code(inp.dtype());
    TP_CHECK(code.has_value(), "MUSA nll_loss: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_nll_loss_fwd(inp.data_ptr(), tgt.data_ptr(),
                                      w.defined() ? w.data_ptr() : nullptr, out.data_ptr(),
                                      tw.data_ptr(), scratch.get(), *code, N, C, spatial,
                                      static_cast<int>(reduction), ignore_index, stream(index)),
                 "nll_loss");
    return {out, tw};
}

Tensor run_nll_loss_bwd(const Tensor& grad_output, const Tensor& self, const Tensor& target,
                        const std::optional<Tensor>& weight, int64_t reduction,
                        int64_t ignore_index, const Tensor& total_weight, bool spatial_2d) {
    const int index = index_of(self.device());
    Tensor go = contiguous_on_device(
        grad_output.dtype() == self.dtype() ? grad_output : to_dtype(grad_output, self.dtype()));
    Tensor tgt = contiguous_on_device(target.dtype() == DType::Int64 ? target
                                                                     : to_dtype(target, DType::Int64));
    Tensor tw = contiguous_on_device(total_weight.dtype() == self.dtype()
                                         ? total_weight
                                         : to_dtype(total_weight, self.dtype()));
    Tensor w;
    if (weight.has_value() && weight->defined()) {
        w = contiguous_on_device(weight->dtype() == self.dtype() ? *weight
                                                                 : to_dtype(*weight, self.dtype()));
    }
    int64_t N = 1, C = 1, spatial = 1;
    if (spatial_2d) {
        N = self.size(0);
        C = self.size(1);
        spatial = self.size(2) * self.size(3);
    } else if (self.dim() == 1) {
        N = 1;
        C = self.size(0);
        spatial = 1;
    } else {
        N = self.size(0);
        C = self.size(1);
        spatial = 1;
    }
    Tensor grad_in = empty_on(self.sizes().vec(), self.dtype(), index);
    grad_in.zero_();
    const auto code = dtype_code(self.dtype());
    TP_CHECK(code.has_value(), "MUSA nll_loss_backward: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_nll_loss_bwd(go.data_ptr(), tgt.data_ptr(),
                                      w.defined() ? w.data_ptr() : nullptr, tw.data_ptr(),
                                      grad_in.data_ptr(), *code, N, C, spatial,
                                      static_cast<int>(reduction), ignore_index, stream(index)),
                 "nll_loss_backward");
    return grad_in;
}

Tensor nll_loss_kernel(const Tensor& self, const Tensor& target,
                       const std::optional<Tensor>& weight, int64_t reduction,
                       int64_t ignore_index) {
    return std::get<0>(run_nll_loss(self, target, weight, reduction, ignore_index, false));
}

Tensor nll_loss_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                const Tensor& target, const std::optional<Tensor>& weight,
                                int64_t reduction, int64_t ignore_index,
                                const Tensor& total_weight) {
    return run_nll_loss_bwd(grad_output, self, target, weight, reduction, ignore_index,
                            total_weight, false);
}

Tensor nll_loss2d_kernel(const Tensor& self, const Tensor& target,
                         const std::optional<Tensor>& weight, int64_t reduction,
                         int64_t ignore_index) {
    return std::get<0>(run_nll_loss(self, target, weight, reduction, ignore_index, true));
}

Tensor nll_loss2d_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                  const Tensor& target, const std::optional<Tensor>& weight,
                                  int64_t reduction, int64_t ignore_index,
                                  const Tensor& total_weight) {
    return run_nll_loss_bwd(grad_output, self, target, weight, reduction, ignore_index,
                            total_weight, true);
}


Tensor apply_loss_reduction(const Tensor& elem, int64_t reduction) {
    if (reduction == 0) return elem;
    if (reduction == 1) return elem.mean();
    return elem.sum();
}

std::optional<Tensor> loss_elem_native(const Tensor& self, const Tensor& target, int kind,
                                       float p0, int64_t reduction) {
    if (!self.device().is_privateuse1() || !target.device().is_privateuse1()) return std::nullopt;
    const auto code = dtype_code(self.dtype());
    if (!code || !isFloatingType(self.dtype())) return std::nullopt;
    const int index = index_of(self.device());
    const Tensor a = contiguous_on_device(self);
    const Tensor b = to_dtype(contiguous_on_device(target), self.dtype());
    if (a.sizes().vec() != b.sizes().vec()) return std::nullopt;
    Tensor elem = empty_on(a.sizes().vec(), a.dtype(), index);
    if (elem.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_loss_elem(a.data_ptr(), b.data_ptr(), elem.data_ptr(), *code,
                                       elem.numel(), kind, p0, stream(index)),
                     "loss_elem");
    }
    return apply_loss_reduction(elem, reduction);
}

std::optional<Tensor> loss_bwd_elem_native(const Tensor& grad_output, const Tensor& self,
                                           const Tensor& target, int kind, float p0,
                                           int64_t reduction) {
    if (!grad_output.device().is_privateuse1() || !self.device().is_privateuse1() ||
        !target.device().is_privateuse1())
        return std::nullopt;
    const auto code = dtype_code(self.dtype());
    if (!code || !isFloatingType(self.dtype())) return std::nullopt;
    const int index = index_of(self.device());
    const Tensor a = contiguous_on_device(self);
    const Tensor b = to_dtype(contiguous_on_device(target), self.dtype());
    if (a.sizes().vec() != b.sizes().vec()) return std::nullopt;
    Tensor dy = to_dtype(contiguous_on_device(grad_output), self.dtype());
    if (dy.numel() == 1 && a.numel() > 1) dy = dy.expand(a.sizes().vec()).contiguous();
    Tensor dx = empty_on(a.sizes().vec(), a.dtype(), index);
    const float scale = (reduction == 1 && a.numel() > 0) ? (1.0f / static_cast<float>(a.numel()))
                                                          : 1.0f;
    if (dx.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_loss_bwd_elem(dy.data_ptr(), a.data_ptr(), b.data_ptr(), dx.data_ptr(),
                                           *code, dx.numel(), kind, scale, p0, stream(index)),
                     "loss_bwd_elem");
    }
    return dx;
}

Tensor mse_loss_kernel(const Tensor& self, const Tensor& target, int64_t reduction) {
    if (auto r = loss_elem_native(self, target, 0, 0.0f, reduction)) return *r;
    return audited_host_fallback<"mse_loss", sig::mse_loss>(self, target, reduction);
}

Tensor mse_loss_backward_kernel(const Tensor& grad_output, const Tensor& self, const Tensor& target,
                                int64_t reduction) {
    if (auto r = loss_bwd_elem_native(grad_output, self, target, 0, 0.0f, reduction)) return *r;
    return audited_host_fallback<"mse_loss_backward", sig::mse_loss_backward>(
        grad_output, self, target, reduction);
}

Tensor l1_loss_kernel(const Tensor& self, const Tensor& target, int64_t reduction) {
    if (auto r = loss_elem_native(self, target, 1, 0.0f, reduction)) return *r;
    return audited_host_fallback<"l1_loss", sig::l1_loss>(self, target, reduction);
}

Tensor l1_loss_backward_kernel(const Tensor& grad_output, const Tensor& self, const Tensor& target,
                               int64_t reduction) {
    if (auto r = loss_bwd_elem_native(grad_output, self, target, 1, 0.0f, reduction)) return *r;
    return audited_host_fallback<"l1_loss_backward", sig::l1_loss_backward>(
        grad_output, self, target, reduction);
}

Tensor smooth_l1_loss_kernel(const Tensor& self, const Tensor& target, int64_t reduction,
                             double beta) {
    if (auto r = loss_elem_native(self, target, 2, static_cast<float>(beta), reduction)) return *r;
    return audited_host_fallback<"smooth_l1_loss", sig::smooth_l1_loss>(self, target, reduction,
                                                                             beta);
}

Tensor smooth_l1_loss_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                      const Tensor& target, int64_t reduction, double beta) {
    if (auto r = loss_bwd_elem_native(grad_output, self, target, 2, static_cast<float>(beta),
                                      reduction))
        return *r;
    return audited_host_fallback<"smooth_l1_loss_backward", sig::smooth_l1_loss_backward>(
        grad_output, self, target, reduction, beta);
}

Tensor huber_loss_kernel(const Tensor& self, const Tensor& target, int64_t reduction,
                         double delta) {
    if (auto r = loss_elem_native(self, target, 3, static_cast<float>(delta), reduction)) return *r;
    return audited_host_fallback<"huber_loss", sig::huber_loss>(self, target, reduction,
                                                                     delta);
}

Tensor huber_loss_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                  const Tensor& target, int64_t reduction, double delta) {
    if (auto r = loss_bwd_elem_native(grad_output, self, target, 3, static_cast<float>(delta),
                                      reduction))
        return *r;
    return audited_host_fallback<"huber_loss_backward", sig::huber_loss_backward>(
        grad_output, self, target, reduction, delta);
}

Tensor binary_cross_entropy_kernel(const Tensor& self, const Tensor& target,
                                   const std::optional<Tensor>& weight, int64_t reduction) {
    if (!weight || !weight->defined()) {
        if (auto r = loss_elem_native(self, target, 4, 0.0f, reduction)) return *r;
    } else if (self.device().is_privateuse1() && target.device().is_privateuse1() &&
               weight->device().is_privateuse1()) {
        if (auto r = loss_elem_native(self, target, 4, 0.0f, 0)) {
            return apply_loss_reduction(r->mul(*weight), reduction);
        }
    }
    return audited_host_fallback<"binary_cross_entropy", sig::binary_cross_entropy>(
        self, target, weight, reduction);
}

Tensor binary_cross_entropy_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                            const Tensor& target,
                                            const std::optional<Tensor>& weight,
                                            int64_t reduction) {
    if (!weight || !weight->defined()) {
        if (auto r = loss_bwd_elem_native(grad_output, self, target, 4, 0.0f, reduction)) return *r;
    } else if (self.device().is_privateuse1() && target.device().is_privateuse1() &&
               weight->device().is_privateuse1()) {
        if (auto r = loss_bwd_elem_native(grad_output, self, target, 4, 0.0f, reduction)) {
            return r->mul(*weight);
        }
    }
    return audited_host_fallback<"binary_cross_entropy_backward",
                                sig::binary_cross_entropy_backward>(grad_output, self,
                                                                          target, weight,
                                                                          reduction);
}

Tensor binary_cross_entropy_with_logits_kernel(const Tensor& self, const Tensor& target,
                                               const std::optional<Tensor>& weight,
                                               const std::optional<Tensor>& pos_weight,
                                               int64_t reduction) {
    if ((!weight || !weight->defined()) && (!pos_weight || !pos_weight->defined())) {
        if (auto r = loss_elem_native(self, target, 5, 0.0f, reduction)) return *r;
    }
    return audited_host_fallback<"binary_cross_entropy_with_logits",
                                sig::binary_cross_entropy_with_logits>(self, target, weight,
                                                                             pos_weight, reduction);
}

Tensor binary_cross_entropy_with_logits_backward_kernel(const Tensor& grad_output,
                                                        const Tensor& self, const Tensor& target,
                                                        const std::optional<Tensor>& weight,
                                                        const std::optional<Tensor>& pos_weight,
                                                        int64_t reduction) {
    if ((!weight || !weight->defined()) && (!pos_weight || !pos_weight->defined())) {
        if (auto r = loss_bwd_elem_native(grad_output, self, target, 5, 0.0f, reduction)) return *r;
    }
    return audited_host_fallback<"binary_cross_entropy_with_logits_backward",
                                sig::binary_cross_entropy_with_logits_backward>(
        grad_output, self, target, weight, pos_weight, reduction);
}

Tensor kl_div_kernel(const Tensor& self, const Tensor& target, int64_t reduction, bool log_target) {
    if (auto r = loss_elem_native(self, target, 6, log_target ? 1.0f : 0.0f, reduction)) return *r;
    return audited_host_fallback<"kl_div", sig::kl_div>(self, target, reduction, log_target);
}

Tensor kl_div_backward_kernel(const Tensor& grad_output, const Tensor& input,
                                 const Tensor& target, int64_t reduction, bool log_target) {
    if (grad_output.device().is_privateuse1() && input.device().is_privateuse1() &&
        target.device().is_privateuse1() && isFloatingType(input.dtype())) {
        Tensor t = to_dtype(target, input.dtype());
        Tensor g = to_dtype(grad_output, input.dtype());
        Tensor coeff = log_target ? t.exp().neg() : t.neg();
        if (reduction == 1 && input.numel() > 0) {
            g = g.div(Scalar(static_cast<double>(input.numel())));
        }
        return coeff.mul(g);
    }
    return audited_host_fallback<"kl_div_backward", sig::kl_div_backward>(
        grad_output, input, target, reduction, log_target);
}

Tensor embedding_backward_kernel(const Tensor& grad, const Tensor& indices, int64_t num_weights,
                                 int64_t padding_idx, bool scale_grad_by_freq, bool sparse) {
    if (!sparse && grad.device().is_privateuse1() && indices.device().is_privateuse1()) {
        return embedding_dense_backward_kernel(grad, indices, num_weights, padding_idx,
                                               scale_grad_by_freq);
    }
    return audited_host_fallback<"embedding_backward", sig::embedding_backward>(
        grad, indices, num_weights, padding_idx, scale_grad_by_freq, sparse);
}



TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSANnLossKernels) {
    m.impl("embedding", static_cast<sig::embedding*>(&embedding_kernel));
    m.impl("embedding_dense_backward",
           static_cast<sig::embedding_dense_backward*>(&embedding_dense_backward_kernel));
    m.impl("embedding_backward", static_cast<sig::embedding_backward*>(&embedding_backward_kernel));
    m.impl("nll_loss", static_cast<sig::nll_loss*>(&nll_loss_kernel));
    m.impl("nll_loss_backward", static_cast<sig::nll_loss_backward*>(&nll_loss_backward_kernel));
    m.impl("nll_loss2d", static_cast<sig::nll_loss2d*>(&nll_loss2d_kernel));
    m.impl("nll_loss2d_backward",
           static_cast<sig::nll_loss2d_backward*>(&nll_loss2d_backward_kernel));
    m.impl("mse_loss", static_cast<sig::mse_loss*>(&mse_loss_kernel));
    m.impl("mse_loss_backward", static_cast<sig::mse_loss_backward*>(&mse_loss_backward_kernel));
    m.impl("l1_loss", static_cast<sig::l1_loss*>(&l1_loss_kernel));
    m.impl("l1_loss_backward", static_cast<sig::l1_loss_backward*>(&l1_loss_backward_kernel));
    m.impl("smooth_l1_loss", static_cast<sig::smooth_l1_loss*>(&smooth_l1_loss_kernel));
    m.impl("smooth_l1_loss_backward",
           static_cast<sig::smooth_l1_loss_backward*>(&smooth_l1_loss_backward_kernel));
    m.impl("huber_loss", static_cast<sig::huber_loss*>(&huber_loss_kernel));
    m.impl("huber_loss_backward",
           static_cast<sig::huber_loss_backward*>(&huber_loss_backward_kernel));
    m.impl("binary_cross_entropy",
           static_cast<sig::binary_cross_entropy*>(&binary_cross_entropy_kernel));
    m.impl("binary_cross_entropy_backward",
           static_cast<sig::binary_cross_entropy_backward*>(&binary_cross_entropy_backward_kernel));
    m.impl("binary_cross_entropy_with_logits",
           static_cast<sig::binary_cross_entropy_with_logits*>(
               &binary_cross_entropy_with_logits_kernel));
    m.impl("binary_cross_entropy_with_logits_backward",
           static_cast<sig::binary_cross_entropy_with_logits_backward*>(
               &binary_cross_entropy_with_logits_backward_kernel));
    m.impl("kl_div", static_cast<sig::kl_div*>(&kl_div_kernel));
    m.impl("kl_div_backward", static_cast<sig::kl_div_backward*>(&kl_div_backward_kernel));
}

} // namespace
} // namespace musa
} // namespace tensorplay
