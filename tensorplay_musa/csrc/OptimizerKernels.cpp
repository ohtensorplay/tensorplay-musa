// Zero-sync, MUSAGraph-capturable AMP GradScaler kernels, fused multi-tensor
// Adam / AdamW / SGD optimizers, and multi-tensor foreach arithmetic kernels.

#include <cstdint>
#include <optional>
#include <vector>

#include "Dispatcher.h"
#include "MusaKernels.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

extern "C" {
int tp_musa_amp_unscale_check_host(void* const* h_grads, const int64_t* h_sizes, int count,
                                   int dtype, float* found_inf, const float* inv_scale,
                                   musaStream_t s);
int tp_musa_amp_update_scale(float* scale, int32_t* growth_tracker, const float* found_inf,
                             float growth_factor, float backoff_factor, int32_t growth_interval,
                             musaStream_t s);
int tp_musa_increment_steps_host(float* const* h_step_ptrs, int count, const float* found_inf,
                                 musaStream_t s);
int tp_musa_fused_adam_host(void* const* h_params, void* const* h_grads, void* const* h_exp_avgs,
                            void* const* h_exp_avg_sqs, void* const* h_max_exp_avg_sqs,
                            const float* const* h_step_ptrs, const int64_t* h_step_vals,
                            const int64_t* h_sizes, int count, int dtype, float lr_scalar,
                            const float* lr_ptr, float beta1, float beta2, float eps,
                            float weight_decay, int adamw, int amsgrad, int maximize,
                            const float* grad_scale, const float* found_inf, musaStream_t s);
int tp_musa_fused_sgd_host(void* const* h_params, void* const* h_grads, void* const* h_mom_bufs,
                           const int64_t* h_sizes, int count, int dtype, float lr, float momentum,
                           float dampening, float weight_decay, int nesterov,
                           int first_momentum_step, int has_momentum_buf, musaStream_t s);
int tp_musa_foreach_scalar_host(void* const* h_tensors, const int64_t* h_sizes, int count,
                                int dtype, int op, float val, musaStream_t s);
int tp_musa_foreach_list_host(void* const* h_dsts, void* const* h_srcs, const int64_t* h_sizes,
                              int count, int dtype, int op, float alpha, musaStream_t s);
int tp_musa_fused_sgd_tensor(void* param, const void* grad, void* buf, int has_buf, int dtype,
                             int64_t n, float lr, float momentum, float weight_decay,
                             float dampening, float grad_scale, int nesterov, int maximize,
                             int is_first_step, musaStream_t s);
int tp_musa_foreach_unary_tensor(const void* src, void* dst, int dtype, int64_t n, int op,
                                 musaStream_t s);
int tp_musa_foreach_ternary_tensor(const void* self_ptr, const void* t1, const void* t2, void* dst,
                                   int dtype, int64_t n, int op, float val, musaStream_t s);
}

namespace {

bool all_contiguous_same_dtype(const std::vector<Tensor>& ts) {
    if (ts.empty()) return false;
    const DType dt = ts[0].dtype();
    if (!isFloatingType(dt)) return false;
    const int dev = index_of(ts[0].device());
    for (const auto& t : ts) {
        if (!t.defined() || !t.device().is_privateuse1() || index_of(t.device()) != dev ||
            t.dtype() != dt || !t.is_contiguous()) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// AMP GradScaler ops
// ---------------------------------------------------------------------------

void amp_unscale_kernel(std::vector<Tensor> self, Tensor& found_inf, const Tensor& inv_scale) {
    if (self.empty()) return;
    const int index = index_of(self[0].device());
    if (all_contiguous_same_dtype(self)) {
        std::vector<void*> ptrs;
        std::vector<int64_t> sizes;
        ptrs.reserve(self.size());
        sizes.reserve(self.size());
        for (const auto& t : self) {
            ptrs.push_back(t.data_ptr());
            sizes.push_back(t.numel());
        }
        const auto code = dtype_code(self[0].dtype());
        TP_CHECK(code.has_value(), "MUSA amp unscale: unsupported dtype");
        DeviceGuard guard(index);
        check_launch(tp_musa_amp_unscale_check_host(
                         ptrs.data(), sizes.data(), static_cast<int>(ptrs.size()), *code,
                         found_inf.data_ptr<float>(), inv_scale.data_ptr<float>(), stream(index)),
                     "_amp_foreach_non_finite_check_and_unscale_");
        return;
    }
    for (Tensor& g : self) {
        if (g.numel() == 0) continue;
        Tensor dense = contiguous_on_device(g);
        void* ptr = dense.data_ptr();
        int64_t sz = dense.numel();
        const auto code = dtype_code(dense.dtype());
        TP_CHECK(code.has_value(), "MUSA amp unscale: unsupported dtype");
        DeviceGuard guard(index);
        check_launch(tp_musa_amp_unscale_check_host(&ptr, &sz, 1, *code,
                                                    found_inf.data_ptr<float>(),
                                                    inv_scale.data_ptr<float>(), stream(index)),
                     "_amp_foreach_non_finite_check_and_unscale_");
        if (!g.is_contiguous()) strided_copy(g, dense);
    }
}

Tensor& amp_update_scale_kernel(Tensor& self, Tensor& growth_tracker, const Tensor& found_inf,
                                double growth_factor, double backoff_factor,
                                int64_t growth_interval) {
    const int index = index_of(self.device());
    DeviceGuard guard(index);
    check_launch(tp_musa_amp_update_scale(
                     self.data_ptr<float>(), growth_tracker.data_ptr<int32_t>(),
                     found_inf.data_ptr<float>(), static_cast<float>(growth_factor),
                     static_cast<float>(backoff_factor), static_cast<int32_t>(growth_interval),
                     stream(index)),
                 "_amp_update_scale_");
    return self;
}

// ---------------------------------------------------------------------------
// Zero-Sync Fused Adam / AdamW (100% MUSAGraph-capturable)
// ---------------------------------------------------------------------------

void run_fused_adam(std::vector<Tensor>& params, std::vector<Tensor>& grads,
                    std::vector<Tensor>& exp_avgs, std::vector<Tensor>& exp_avg_sqs,
                    std::vector<Tensor>& max_exp_avg_sqs,
                    const std::vector<Tensor>& state_steps, double lr_scalar,
                    const Tensor* lr_tensor, double beta1, double beta2, double weight_decay,
                    double eps, bool amsgrad, bool maximize,
                    const std::optional<Tensor>& grad_scale,
                    const std::optional<Tensor>& found_inf, bool adamw) {
    if (params.empty()) return;
    const int index = index_of(params[0].device());
    const auto code = dtype_code(params[0].dtype());
    TP_CHECK(code.has_value() && isFloatingType(params[0].dtype()),
             "MUSA fused_adam: requires floating-point parameters");

    const size_t n = params.size();
    std::vector<void*> p_ptrs(n), g_ptrs(n), m_ptrs(n), v_ptrs(n), vmax_ptrs(n, nullptr);
    std::vector<float*> step_ptrs(n);
    std::vector<int64_t> sizes(n);
    for (size_t i = 0; i < n; ++i) {
        p_ptrs[i] = params[i].data_ptr();
        g_ptrs[i] = grads[i].data_ptr();
        m_ptrs[i] = exp_avgs[i].data_ptr();
        v_ptrs[i] = exp_avg_sqs[i].data_ptr();
        if (amsgrad) vmax_ptrs[i] = max_exp_avg_sqs[i].data_ptr();
        step_ptrs[i] = state_steps[i].data_ptr<float>();
        sizes[i] = params[i].numel();
    }

    const float* gs_ptr =
        (grad_scale.has_value() && grad_scale->defined()) ? grad_scale->data_ptr<float>() : nullptr;
    const float* fi_ptr =
        (found_inf.has_value() && found_inf->defined()) ? found_inf->data_ptr<float>() : nullptr;
    const float* lr_ptr =
        (lr_tensor != nullptr && lr_tensor->defined()) ? lr_tensor->data_ptr<float>() : nullptr;

    DeviceGuard guard(index);
    check_launch(tp_musa_increment_steps_host(step_ptrs.data(), static_cast<int>(n), fi_ptr,
                                              stream(index)),
                 "fused_adam_step_inc");
    check_launch(
        tp_musa_fused_adam_host(p_ptrs.data(), g_ptrs.data(), m_ptrs.data(), v_ptrs.data(),
                                amsgrad ? vmax_ptrs.data() : nullptr, step_ptrs.data(), nullptr,
                                sizes.data(), static_cast<int>(n), *code,
                                static_cast<float>(lr_scalar), lr_ptr, static_cast<float>(beta1),
                                static_cast<float>(beta2), static_cast<float>(eps),
                                static_cast<float>(weight_decay), adamw ? 1 : 0, amsgrad ? 1 : 0,
                                maximize ? 1 : 0, gs_ptr, fi_ptr, stream(index)),
        adamw ? "_fused_adamw_" : "_fused_adam_");
}

void fused_adam_kernel(std::vector<Tensor> self, std::vector<Tensor> grads,
                       std::vector<Tensor> exp_avgs, std::vector<Tensor> exp_avg_sqs,
                       std::vector<Tensor> max_exp_avg_sqs,
                       const std::vector<Tensor>& state_steps, double lr, double beta1,
                       double beta2, double weight_decay, double eps, bool amsgrad, bool maximize,
                       const std::optional<Tensor>& grad_scale,
                       const std::optional<Tensor>& found_inf, bool exact) {
    (void)exact;
    run_fused_adam(self, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, lr, nullptr,
                   beta1, beta2, weight_decay, eps, amsgrad, maximize, grad_scale, found_inf,
                   false);
}

void fused_adam_tensor_lr_kernel(std::vector<Tensor> self, std::vector<Tensor> grads,
                                 std::vector<Tensor> exp_avgs, std::vector<Tensor> exp_avg_sqs,
                                 std::vector<Tensor> max_exp_avg_sqs,
                                 const std::vector<Tensor>& state_steps, const Tensor& lr,
                                 double beta1, double beta2, double weight_decay, double eps,
                                 bool amsgrad, bool maximize,
                                 const std::optional<Tensor>& grad_scale,
                                 const std::optional<Tensor>& found_inf, bool exact) {
    (void)exact;
    run_fused_adam(self, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, 0.0, &lr,
                   beta1, beta2, weight_decay, eps, amsgrad, maximize, grad_scale, found_inf,
                   false);
}

void fused_adamw_kernel(std::vector<Tensor> self, std::vector<Tensor> grads,
                        std::vector<Tensor> exp_avgs, std::vector<Tensor> exp_avg_sqs,
                        std::vector<Tensor> max_exp_avg_sqs,
                        const std::vector<Tensor>& state_steps, double lr, double beta1,
                        double beta2, double weight_decay, double eps, bool amsgrad, bool maximize,
                        const std::optional<Tensor>& grad_scale,
                        const std::optional<Tensor>& found_inf, bool exact) {
    (void)exact;
    run_fused_adam(self, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, lr, nullptr,
                   beta1, beta2, weight_decay, eps, amsgrad, maximize, grad_scale, found_inf,
                   true);
}

void fused_adamw_tensor_lr_kernel(std::vector<Tensor> self, std::vector<Tensor> grads,
                                  std::vector<Tensor> exp_avgs, std::vector<Tensor> exp_avg_sqs,
                                  std::vector<Tensor> max_exp_avg_sqs,
                                  const std::vector<Tensor>& state_steps, const Tensor& lr,
                                  double beta1, double beta2, double weight_decay, double eps,
                                  bool amsgrad, bool maximize,
                                  const std::optional<Tensor>& grad_scale,
                                  const std::optional<Tensor>& found_inf, bool exact) {
    (void)exact;
    run_fused_adam(self, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, 0.0, &lr,
                   beta1, beta2, weight_decay, eps, amsgrad, maximize, grad_scale, found_inf,
                   true);
}

std::vector<Tensor> foreach_adam_kernel(const std::vector<Tensor>& params,
                                        const std::vector<Tensor>& grads,
                                        const std::vector<Tensor>& exp_avgs,
                                        const std::vector<Tensor>& exp_avg_sqs,
                                        const std::vector<Tensor>& max_exp_avg_sqs,
                                        const std::vector<int64_t>& steps, double lr,
                                        double beta1, double beta2, double eps,
                                        double weight_decay, bool amsgrad) {
    if (params.empty()) return params;
    const int index = index_of(params[0].device());
    const auto code = dtype_code(params[0].dtype());
    TP_CHECK(code.has_value(), "MUSA _foreach_adam: unsupported dtype");

    const size_t n = params.size();
    std::vector<void*> p_ptrs(n), g_ptrs(n), m_ptrs(n), v_ptrs(n), vmax_ptrs(n, nullptr);
    std::vector<int64_t> sizes(n);
    for (size_t i = 0; i < n; ++i) {
        p_ptrs[i] = params[i].data_ptr();
        g_ptrs[i] = grads[i].data_ptr();
        m_ptrs[i] = exp_avgs[i].data_ptr();
        v_ptrs[i] = exp_avg_sqs[i].data_ptr();
        if (amsgrad) vmax_ptrs[i] = max_exp_avg_sqs[i].data_ptr();
        sizes[i] = params[i].numel();
    }
    DeviceGuard guard(index);
    check_launch(
        tp_musa_fused_adam_host(p_ptrs.data(), g_ptrs.data(), m_ptrs.data(), v_ptrs.data(),
                                amsgrad ? vmax_ptrs.data() : nullptr, nullptr, steps.data(),
                                sizes.data(), static_cast<int>(n), *code, static_cast<float>(lr),
                                nullptr, static_cast<float>(beta1), static_cast<float>(beta2),
                                static_cast<float>(eps), static_cast<float>(weight_decay), 0,
                                amsgrad ? 1 : 0, 0, nullptr, nullptr, stream(index)),
        "_foreach_adam");
    return params;
}

std::vector<Tensor> foreach_sgd_kernel(const std::vector<Tensor>& params,
                                       const std::vector<Tensor>& grads,
                                       const std::vector<Tensor>& momentum_buffers, double lr,
                                       double momentum, double dampening, double weight_decay,
                                       bool nesterov, bool first_momentum_step) {
    if (params.empty()) return params;
    const int index = index_of(params[0].device());
    const auto code = dtype_code(params[0].dtype());
    TP_CHECK(code.has_value(), "MUSA _foreach_sgd: unsupported dtype");

    const size_t n = params.size();
    const bool has_buf = !momentum_buffers.empty();
    std::vector<void*> p_ptrs(n), g_ptrs(n), b_ptrs(n, nullptr);
    std::vector<int64_t> sizes(n);
    for (size_t i = 0; i < n; ++i) {
        p_ptrs[i] = params[i].data_ptr();
        g_ptrs[i] = grads[i].data_ptr();
        if (has_buf) b_ptrs[i] = momentum_buffers[i].data_ptr();
        sizes[i] = params[i].numel();
    }
    DeviceGuard guard(index);
    check_launch(
        tp_musa_fused_sgd_host(p_ptrs.data(), g_ptrs.data(), has_buf ? b_ptrs.data() : nullptr,
                               sizes.data(), static_cast<int>(n), *code, static_cast<float>(lr),
                               static_cast<float>(momentum), static_cast<float>(dampening),
                               static_cast<float>(weight_decay), nesterov ? 1 : 0,
                               first_momentum_step ? 1 : 0, has_buf ? 1 : 0, stream(index)),
        "_foreach_sgd");
    return params;
}

// ---------------------------------------------------------------------------
// Multi-tensor foreach ops
// ---------------------------------------------------------------------------

void foreach_scalar_op(std::vector<Tensor>& self, int op, double val) {
    if (self.empty()) return;
    if (all_contiguous_same_dtype(self)) {
        const int index = index_of(self[0].device());
        std::vector<void*> ptrs;
        std::vector<int64_t> sizes;
        ptrs.reserve(self.size());
        sizes.reserve(self.size());
        for (const auto& t : self) {
            ptrs.push_back(t.data_ptr());
            sizes.push_back(t.numel());
        }
        const auto code = dtype_code(self[0].dtype());
        DeviceGuard guard(index);
        check_launch(tp_musa_foreach_scalar_host(ptrs.data(), sizes.data(),
                                                 static_cast<int>(ptrs.size()), *code, op,
                                                 static_cast<float>(val), stream(index)),
                     "_foreach_scalar_");
        return;
    }
    for (Tensor& t : self) {
        if (op == 0) t.add_(Scalar(val));
        else if (op == 1) t.add_(Scalar(-val));
        else if (op == 2) t.mul_(Scalar(val));
        else if (op == 3) t.div_(Scalar(val));
        else if (op == 4) t.zero_();
    }
}

void foreach_list_op(std::vector<Tensor>& self, const std::vector<Tensor>& other, int op,
                     double alpha) {
    if (self.empty()) return;
    TP_CHECK(self.size() == other.size(), "foreach list sizes must match");
    if (all_contiguous_same_dtype(self) && all_contiguous_same_dtype(other) &&
        self[0].dtype() == other[0].dtype()) {
        const int index = index_of(self[0].device());
        std::vector<void*> dsts, srcs;
        std::vector<int64_t> sizes;
        dsts.reserve(self.size());
        srcs.reserve(other.size());
        sizes.reserve(self.size());
        for (size_t i = 0; i < self.size(); ++i) {
            dsts.push_back(self[i].data_ptr());
            srcs.push_back(other[i].data_ptr());
            sizes.push_back(self[i].numel());
        }
        const auto code = dtype_code(self[0].dtype());
        DeviceGuard guard(index);
        check_launch(tp_musa_foreach_list_host(dsts.data(), srcs.data(), sizes.data(),
                                               static_cast<int>(dsts.size()), *code, op,
                                               static_cast<float>(alpha), stream(index)),
                     "_foreach_list_");
        return;
    }
    for (size_t i = 0; i < self.size(); ++i) {
        if (op == 0) self[i].add_(other[i], Scalar(alpha));
        else if (op == 1) self[i].sub_(other[i], Scalar(alpha));
        else if (op == 2) self[i].mul_(other[i]);
        else if (op == 3) self[i].div_(other[i]);
        else if (op == 4) self[i].copy_(other[i]);
    }
}

void foreach_zero_kernel(std::vector<Tensor> self) { foreach_scalar_op(self, 4, 0.0); }
void foreach_copy_kernel(std::vector<Tensor> self, const std::vector<Tensor>& src,
                         bool non_blocking) {
    (void)non_blocking;
    foreach_list_op(self, src, 4, 1.0);
}
void foreach_add_scalar_kernel(std::vector<Tensor> self, const Scalar& s) {
    foreach_scalar_op(self, 0, s.to<double>());
}
void foreach_sub_scalar_kernel(std::vector<Tensor> self, const Scalar& s) {
    foreach_scalar_op(self, 1, s.to<double>());
}
void foreach_mul_scalar_kernel(std::vector<Tensor> self, const Scalar& s) {
    foreach_scalar_op(self, 2, s.to<double>());
}
void foreach_div_scalar_kernel(std::vector<Tensor> self, const Scalar& s) {
    foreach_scalar_op(self, 3, s.to<double>());
}
void foreach_add_list_kernel(std::vector<Tensor> self, const std::vector<Tensor>& other,
                             const Scalar& alpha) {
    foreach_list_op(self, other, 0, alpha.to<double>());
}
void foreach_sub_list_kernel(std::vector<Tensor> self, const std::vector<Tensor>& other,
                             const Scalar& alpha) {
    foreach_list_op(self, other, 1, alpha.to<double>());
}
void foreach_mul_list_kernel(std::vector<Tensor> self, const std::vector<Tensor>& other) {
    foreach_list_op(self, other, 2, 1.0);
}
void foreach_div_list_kernel(std::vector<Tensor> self, const std::vector<Tensor>& other) {
    foreach_list_op(self, other, 3, 1.0);
}

namespace sig = kernel_signatures;

void fused_sgd_impl(std::vector<Tensor>& params, std::vector<Tensor>& grads,
                    std::vector<Tensor>& momentum_buffer_list, double weight_decay, double momentum,
                    double lr, double dampening, bool nesterov, bool maximize, bool is_first_step,
                    const std::optional<Tensor>& grad_scale, const std::optional<Tensor>& found_inf) {
    if (params.empty()) return;
    if (found_inf.has_value() && found_inf->defined()) {
        if (found_inf->item().toDouble() != 0.0) return;
    }
    const float gscale = (grad_scale.has_value() && grad_scale->defined())
                             ? static_cast<float>(1.0 / grad_scale->item().toDouble())
                             : 1.0f;
    const int index = index_of(params[0].device());
    DeviceGuard guard(index);
    const bool has_buf = !momentum_buffer_list.empty();
    for (size_t i = 0; i < params.size(); ++i) {
        Tensor& p = params[i];
        const Tensor& g = grads[i];
        if (!p.device().is_privateuse1() || !g.device().is_privateuse1()) continue;
        const auto code = dtype_code(p.dtype());
        if (!code) continue;
        Tensor p_c = p.is_contiguous() ? p : contiguous_on_device(p);
        Tensor g_c = to_dtype(contiguous_on_device(g), p.dtype());
        void* buf_ptr = nullptr;
        Tensor b_c;
        if (has_buf && i < momentum_buffer_list.size() && momentum_buffer_list[i].defined()) {
            b_c = momentum_buffer_list[i].is_contiguous()
                      ? momentum_buffer_list[i]
                      : contiguous_on_device(momentum_buffer_list[i]);
            buf_ptr = b_c.data_ptr();
        }
        check_launch(tp_musa_fused_sgd_tensor(
                         p_c.data_ptr(), g_c.data_ptr(), buf_ptr, buf_ptr != nullptr ? 1 : 0, *code,
                         p_c.numel(), static_cast<float>(lr), static_cast<float>(momentum),
                         static_cast<float>(weight_decay), static_cast<float>(dampening), gscale,
                         nesterov ? 1 : 0, maximize ? 1 : 0, is_first_step ? 1 : 0, stream(index)),
                     "fused_sgd");
        if (p_c.data_ptr() != p.data_ptr()) strided_copy(p, p_c);
        if (buf_ptr && b_c.data_ptr() != momentum_buffer_list[i].data_ptr()) {
            strided_copy(momentum_buffer_list[i], b_c);
        }
    }
}

void fused_sgd__kernel(std::vector<Tensor> params, std::vector<Tensor> grads,
                       std::vector<Tensor> momentum_buffer_list, double weight_decay,
                       double momentum, double lr, double dampening, bool nesterov, bool maximize,
                       bool is_first_step, const std::optional<Tensor>& grad_scale,
                       const std::optional<Tensor>& found_inf) {
    fused_sgd_impl(params, grads, momentum_buffer_list, weight_decay, momentum, lr, dampening,
                   nesterov, maximize, is_first_step, grad_scale, found_inf);
}

void fused_sgd__tensor_lr_kernel(std::vector<Tensor> params, std::vector<Tensor> grads,
                                 std::vector<Tensor> momentum_buffer_list, double weight_decay,
                                 double momentum, const Tensor& lr, double dampening, bool nesterov,
                                 bool maximize, bool is_first_step,
                                 const std::optional<Tensor>& grad_scale,
                                 const std::optional<Tensor>& found_inf) {
    fused_sgd_impl(params, grads, momentum_buffer_list, weight_decay, momentum, lr.item().toDouble(),
                   dampening, nesterov, maximize, is_first_step, grad_scale, found_inf);
}

std::vector<Tensor> foreach_norm_scalar_kernel(const std::vector<Tensor>& self, const Scalar& ord,
                                               std::optional<DType> dtype) {
    std::vector<Tensor> out;
    out.reserve(self.size());
    const double p = ord.toDouble();
    for (const auto& t : self) {
        Tensor x = dtype.has_value() ? to_dtype(t, *dtype) : t;
        out.push_back(x.norm(p));
    }
    return out;
}

std::vector<Tensor> foreach_unary_out(const std::vector<Tensor>& self, int op) {
    std::vector<Tensor> out;
    out.reserve(self.size());
    for (const auto& t : self) {
        const int index = index_of(t.device());
        const auto code = dtype_code(t.dtype());
        TP_CHECK(code.has_value(), "unsupported dtype in _foreach unary");
        Tensor x = contiguous_on_device(t);
        Tensor y = empty_on(x.sizes().vec(), x.dtype(), index);
        if (y.numel() > 0) {
            DeviceGuard guard(index);
            check_launch(tp_musa_foreach_unary_tensor(x.data_ptr(), y.data_ptr(), *code, y.numel(),
                                                      op, stream(index)),
                         "foreach_unary");
        }
        out.push_back(y);
    }
    return out;
}

void foreach_unary_inplace(std::vector<Tensor>& self, int op) {
    for (auto& t : self) {
        const int index = index_of(t.device());
        const auto code = dtype_code(t.dtype());
        TP_CHECK(code.has_value(), "unsupported dtype in _foreach unary_");
        Tensor x = contiguous_on_device(t);
        if (x.numel() > 0) {
            DeviceGuard guard(index);
            check_launch(tp_musa_foreach_unary_tensor(x.data_ptr(), x.data_ptr(), *code, x.numel(),
                                                      op, stream(index)),
                         "foreach_unary_");
        }
        if (x.data_ptr() != t.data_ptr()) strided_copy(t, x);
    }
}

std::vector<Tensor> foreach_neg_kernel(const std::vector<Tensor>& self) {
    return foreach_unary_out(self, 0);
}
void foreach_neg__kernel(std::vector<Tensor> self) { foreach_unary_inplace(self, 0); }
std::vector<Tensor> foreach_abs_kernel(const std::vector<Tensor>& self) {
    return foreach_unary_out(self, 1);
}
void foreach_abs__kernel(std::vector<Tensor> self) { foreach_unary_inplace(self, 1); }
std::vector<Tensor> foreach_sqrt_kernel(const std::vector<Tensor>& self) {
    return foreach_unary_out(self, 2);
}
void foreach_sqrt__kernel(std::vector<Tensor> self) { foreach_unary_inplace(self, 2); }

std::vector<Tensor> foreach_ternary_out(const std::vector<Tensor>& self,
                                        const std::vector<Tensor>& t1,
                                        const std::vector<Tensor>& t2, int op, const Scalar& val) {
    std::vector<Tensor> out;
    out.reserve(self.size());
    const float v = static_cast<float>(val.toDouble());
    for (size_t i = 0; i < self.size(); ++i) {
        const int index = index_of(self[i].device());
        const auto code = dtype_code(self[i].dtype());
        TP_CHECK(code.has_value(), "unsupported dtype in _foreach ternary");
        Tensor s = contiguous_on_device(self[i]);
        Tensor a = to_dtype(contiguous_on_device(t1[i]), s.dtype());
        Tensor b = to_dtype(contiguous_on_device(t2[i]), s.dtype());
        Tensor y = empty_on(s.sizes().vec(), s.dtype(), index);
        if (y.numel() > 0) {
            DeviceGuard guard(index);
            check_launch(tp_musa_foreach_ternary_tensor(s.data_ptr(), a.data_ptr(), b.data_ptr(),
                                                        y.data_ptr(), *code, y.numel(), op, v,
                                                        stream(index)),
                         "foreach_ternary");
        }
        out.push_back(y);
    }
    return out;
}

void foreach_ternary_inplace(std::vector<Tensor>& self, const std::vector<Tensor>& t1,
                             const std::vector<Tensor>& t2, int op, const Scalar& val) {
    const float v = static_cast<float>(val.toDouble());
    for (size_t i = 0; i < self.size(); ++i) {
        const int index = index_of(self[i].device());
        const auto code = dtype_code(self[i].dtype());
        TP_CHECK(code.has_value(), "unsupported dtype in _foreach ternary_");
        Tensor s = contiguous_on_device(self[i]);
        Tensor a = to_dtype(contiguous_on_device(t1[i]), s.dtype());
        Tensor b = to_dtype(contiguous_on_device(t2[i]), s.dtype());
        if (s.numel() > 0) {
            DeviceGuard guard(index);
            check_launch(tp_musa_foreach_ternary_tensor(s.data_ptr(), a.data_ptr(), b.data_ptr(),
                                                        s.data_ptr(), *code, s.numel(), op, v,
                                                        stream(index)),
                         "foreach_ternary_");
        }
        if (s.data_ptr() != self[i].data_ptr()) strided_copy(self[i], s);
    }
}

std::vector<Tensor> foreach_addcmul_scalar_kernel(const std::vector<Tensor>& self,
                                                  const std::vector<Tensor>& tensor1,
                                                  const std::vector<Tensor>& tensor2,
                                                  const Scalar& value) {
    return foreach_ternary_out(self, tensor1, tensor2, 0, value);
}
void foreach_addcmul__scalar_kernel(std::vector<Tensor> self, const std::vector<Tensor>& tensor1,
                                    const std::vector<Tensor>& tensor2, const Scalar& value) {
    foreach_ternary_inplace(self, tensor1, tensor2, 0, value);
}
std::vector<Tensor> foreach_addcdiv_scalar_kernel(const std::vector<Tensor>& self,
                                                  const std::vector<Tensor>& tensor1,
                                                  const std::vector<Tensor>& tensor2,
                                                  const Scalar& value) {
    return foreach_ternary_out(self, tensor1, tensor2, 1, value);
}
void foreach_addcdiv__scalar_kernel(std::vector<Tensor> self, const std::vector<Tensor>& tensor1,
                                    const std::vector<Tensor>& tensor2, const Scalar& value) {
    foreach_ternary_inplace(self, tensor1, tensor2, 1, value);
}
std::vector<Tensor> foreach_lerp_scalar_kernel(const std::vector<Tensor>& self,
                                               const std::vector<Tensor>& tensors1,
                                               const Scalar& weight) {
    return foreach_ternary_out(self, tensors1, tensors1, 2, weight);
}
void foreach_lerp__scalar_kernel(std::vector<Tensor> self, const std::vector<Tensor>& tensors1,
                                 const Scalar& weight) {
    foreach_ternary_inplace(self, tensors1, tensors1, 2, weight);
}

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSAOptimizerKernels) {
    m.impl("_amp_foreach_non_finite_check_and_unscale_",
           static_cast<sig::_amp_foreach_non_finite_check_and_unscale_*>(&amp_unscale_kernel));
    m.impl("_amp_update_scale_",
           static_cast<sig::_amp_update_scale_*>(&amp_update_scale_kernel));
    m.impl("_fused_adam_", static_cast<sig::_fused_adam_*>(&fused_adam_kernel));
    m.impl("_fused_adam_.tensor_lr",
           static_cast<sig::_fused_adam___tensor_lr*>(&fused_adam_tensor_lr_kernel));
    m.impl("_fused_adamw_", static_cast<sig::_fused_adamw_*>(&fused_adamw_kernel));
    m.impl("_fused_adamw_.tensor_lr",
           static_cast<sig::_fused_adamw___tensor_lr*>(&fused_adamw_tensor_lr_kernel));
    m.impl("_foreach_adam", static_cast<sig::_foreach_adam*>(&foreach_adam_kernel));
    m.impl("_foreach_sgd", static_cast<sig::_foreach_sgd*>(&foreach_sgd_kernel));
    m.impl("_foreach_zero_", static_cast<sig::_foreach_zero_*>(&foreach_zero_kernel));
    m.impl("_foreach_copy_", static_cast<sig::_foreach_copy_*>(&foreach_copy_kernel));
    m.impl("_foreach_add_.Scalar",
           static_cast<sig::_foreach_add___Scalar*>(&foreach_add_scalar_kernel));
    m.impl("_foreach_add_.List",
           static_cast<sig::_foreach_add___List*>(&foreach_add_list_kernel));
    m.impl("_foreach_sub_.Scalar",
           static_cast<sig::_foreach_sub___Scalar*>(&foreach_sub_scalar_kernel));
    m.impl("_foreach_sub_.List",
           static_cast<sig::_foreach_sub___List*>(&foreach_sub_list_kernel));
    m.impl("_foreach_mul_.Scalar",
           static_cast<sig::_foreach_mul___Scalar*>(&foreach_mul_scalar_kernel));
    m.impl("_foreach_mul_.List",
           static_cast<sig::_foreach_mul___List*>(&foreach_mul_list_kernel));
    m.impl("_foreach_div_.Scalar",
           static_cast<sig::_foreach_div___Scalar*>(&foreach_div_scalar_kernel));
    m.impl("_foreach_div_.List",
           static_cast<sig::_foreach_div___List*>(&foreach_div_list_kernel));
    m.impl("_fused_sgd_", static_cast<sig::_fused_sgd_*>(&fused_sgd__kernel));
    m.impl("_fused_sgd_.tensor_lr",
           static_cast<sig::_fused_sgd___tensor_lr*>(&fused_sgd__tensor_lr_kernel));
    m.impl("_foreach_norm.Scalar",
           static_cast<sig::_foreach_norm__Scalar*>(&foreach_norm_scalar_kernel));
    m.impl("_foreach_neg", static_cast<sig::_foreach_neg*>(&foreach_neg_kernel));
    m.impl("_foreach_neg_", static_cast<sig::_foreach_neg_*>(&foreach_neg__kernel));
    m.impl("_foreach_abs", static_cast<sig::_foreach_abs*>(&foreach_abs_kernel));
    m.impl("_foreach_abs_", static_cast<sig::_foreach_abs_*>(&foreach_abs__kernel));
    m.impl("_foreach_sqrt", static_cast<sig::_foreach_sqrt*>(&foreach_sqrt_kernel));
    m.impl("_foreach_sqrt_", static_cast<sig::_foreach_sqrt_*>(&foreach_sqrt__kernel));
    m.impl("_foreach_addcmul.Scalar",
           static_cast<sig::_foreach_addcmul__Scalar*>(&foreach_addcmul_scalar_kernel));
    m.impl("_foreach_addcmul_.Scalar",
           static_cast<sig::_foreach_addcmul___Scalar*>(&foreach_addcmul__scalar_kernel));
    m.impl("_foreach_addcdiv.Scalar",
           static_cast<sig::_foreach_addcdiv__Scalar*>(&foreach_addcdiv_scalar_kernel));
    m.impl("_foreach_addcdiv_.Scalar",
           static_cast<sig::_foreach_addcdiv___Scalar*>(&foreach_addcdiv__scalar_kernel));
    m.impl("_foreach_lerp.Scalar",
           static_cast<sig::_foreach_lerp__Scalar*>(&foreach_lerp_scalar_kernel));
    m.impl("_foreach_lerp_.Scalar",
           static_cast<sig::_foreach_lerp___Scalar*>(&foreach_lerp__scalar_kernel));
}

} // namespace
} // namespace musa
} // namespace tensorplay
