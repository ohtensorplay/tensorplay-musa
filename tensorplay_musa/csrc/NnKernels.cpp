// Host dispatch for NN kernels (embedding, NLL loss 1D/2D, activation &
// softmax backwards, upsample 2D) and core tensor ops (cat, stack, clamp,
// pow, tril, triu, flip, roll, constant_pad_nd).

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "CpuFallback.h"
#include "Dispatcher.h"
#include "MusaKernels.h"
#include "CpuFallback.h"
#include "TypePromotion.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

namespace {

struct NdInfo {
    int nd = 0;
    int64_t n = 0;
    int64_t out_sizes[8] = {};
    int64_t in_sizes[8] = {};
    int64_t in_strides[8] = {};
    int64_t pad_left[8] = {};
    int64_t shifts[8] = {};
    int flip_mask = 0;
};

} // namespace

extern "C" {
int tp_musa_embedding_fwd(const void* weight, const void* indices, void* out, int dtype,
                          int idx_dtype, int64_t num_indices, int64_t dim, int64_t num_weights,
                          musaStream_t s);
int tp_musa_embedding_bwd(const void* grad_out, const void* indices, void* grad_weight,
                          void* freq_buf, int dtype, int idx_dtype, int64_t num_indices,
                          int64_t dim, int64_t num_weights, int64_t padding_idx,
                          int scale_by_freq, musaStream_t s);
int tp_musa_nll_loss_fwd(const void* input, const void* target, const void* weight, void* out,
                         void* total_weight, void* scratch, int dtype, int64_t N, int64_t C,
                         int64_t spatial, int reduction, int64_t ignore_index, musaStream_t s);
int tp_musa_nll_loss_bwd(const void* grad_out, const void* target, const void* weight,
                         const void* total_weight, void* grad_in, int dtype, int64_t N, int64_t C,
                         int64_t spatial, int reduction, int64_t ignore_index, musaStream_t s);
int tp_musa_silu_bwd(const void* dy, const void* x, void* dx, int dtype, int64_t n,
                     musaStream_t s);
int tp_musa_gelu_bwd(const void* dy, const void* x, void* dx, int dtype, int64_t n,
                     int tanh_approx, musaStream_t s);
int tp_musa_softmax_bwd(const void* dy, const void* y, void* dx, int dtype, int64_t rows,
                        int64_t cols, int is_log, musaStream_t s);
int tp_musa_clamp(const void* src, void* dst, int dtype, int64_t n, int has_min, double min_f,
                  int64_t min_i, int has_max, double max_f, int64_t max_i, musaStream_t s);
int tp_musa_clamp_bwd(const void* dy, const void* x, void* dx, int dtype, int64_t n, int has_min,
                      double min_f, int has_max, double max_f, musaStream_t s);
int tp_musa_pow_scalar(const void* src, void* dst, int dtype, int64_t n, double exp_v,
                       musaStream_t s);
int tp_musa_pow_tensor(const void* a, const void* b, void* dst, int dtype, Geo g, musaStream_t s);
int tp_musa_tri(const void* src, void* dst, int dtype, int64_t batches, int64_t rows, int64_t cols,
                int64_t diagonal, int upper, musaStream_t s);
int tp_musa_flip_roll(const void* src, void* dst, int dtype, NdInfo info, int is_roll,
                      musaStream_t s);
int tp_musa_constant_pad(const void* src, void* dst, int dtype, NdInfo info, double val_f,
                         int64_t val_i, musaStream_t s);
int tp_musa_cat_slice(const void* src, void* dst, int elem_size, int64_t outer, int64_t src_dim,
                      int64_t dst_dim, int64_t dst_off, int64_t inner, musaStream_t s);
int tp_musa_upsample_nearest2d(const void* src, void* dst, int dtype, int64_t nc, int64_t ih,
                               int64_t iw, int64_t oh, int64_t ow, float scale_h, float scale_w,
                               int backward, musaStream_t s);
int tp_musa_upsample_bilinear2d(const void* src, void* dst, int dtype, int64_t nc, int64_t ih,
                                int64_t iw, int64_t oh, int64_t ow, float rheight, float rwidth,
                                int align_corners, int backward, musaStream_t s);
int tp_musa_act_bwd(const void* dy, const void* xy, void* dx, int dtype, int64_t n, int op,
                    float p0, float p1, float p2, musaStream_t s);
int tp_musa_loss_elem(const void* a, const void* b, void* out, int dtype, int64_t n, int kind,
                      float p0, musaStream_t s);
int tp_musa_loss_bwd_elem(const void* dy, const void* a, const void* b, void* dx, int dtype,
                          int64_t n, int kind, float scale, float p0, musaStream_t s);
int tp_musa_grid_sampler_2d_fwd(const void* inp, const void* grid, void* out, int dtype,
                                int64_t N, int64_t C, int64_t IH, int64_t IW, int64_t OH,
                                int64_t OW, int interp_mode, int pad_mode, int align_corners,
                                musaStream_t s);
int tp_musa_grid_sampler_2d_bwd_f32(const float* go, const float* inp, const float* grid,
                                    float* gi, float* gg, int64_t N, int64_t C, int64_t IH,
                                    int64_t IW, int64_t OH, int64_t OW, int interp_mode,
                                    int pad_mode, int align_corners, int want_gi, int want_gg,
                                    musaStream_t s);
}

namespace {

int64_t wrap_dim(int64_t d, int64_t ndim) {
    if (d < 0) d += ndim;
    TP_CHECK(d >= 0 && d < ndim, "dimension out of range: ", d, " for ndim=", ndim);
    return d;
}

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Activation & Softmax Backwards
// ---------------------------------------------------------------------------

Tensor silu_backward_kernel(const Tensor& grad_output, const Tensor& self) {
    const int index = index_of(self.device());
    Tensor dy = contiguous_on_device(grad_output);
    Tensor x = contiguous_on_device(self);
    Tensor dx = empty_on(x.sizes().vec(), x.dtype(), index);
    if (dx.numel() == 0) return dx;
    const auto code = dtype_code(x.dtype());
    TP_CHECK(code.has_value(), "MUSA silu_backward: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_silu_bwd(dy.data_ptr(), x.data_ptr(), dx.data_ptr(), *code, dx.numel(),
                                  stream(index)),
                 "silu_backward");
    return dx;
}

Tensor gelu_backward_kernel(const Tensor& grad_output, const Tensor& self,
                            const std::string& approximate) {
    const int index = index_of(self.device());
    Tensor dy = contiguous_on_device(grad_output);
    Tensor x = contiguous_on_device(self);
    Tensor dx = empty_on(x.sizes().vec(), x.dtype(), index);
    if (dx.numel() == 0) return dx;
    const auto code = dtype_code(x.dtype());
    TP_CHECK(code.has_value(), "MUSA gelu_backward: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_gelu_bwd(dy.data_ptr(), x.data_ptr(), dx.data_ptr(), *code, dx.numel(),
                                  approximate == "tanh" ? 1 : 0, stream(index)),
                 "gelu_backward");
    return dx;
}

Tensor run_softmax_bwd(const Tensor& grad_output, const Tensor& output, int64_t dim,
                       DType input_dtype, bool is_log) {
    const int index = index_of(output.device());
    const int64_t ndim = output.dim();
    if (output.numel() == 0) {
        return empty_on(output.sizes().vec(),
                        input_dtype == DType::Undefined ? output.dtype() : input_dtype, index);
    }
    const int64_t d = ndim == 0 ? 0 : wrap_dim(dim, ndim);
    Tensor dy = grad_output;
    Tensor y = output;
    bool transposed = (ndim > 1 && d != ndim - 1);
    if (transposed) {
        dy = dy.transpose(d, ndim - 1);
        y = y.transpose(d, ndim - 1);
    }
    dy = contiguous_on_device(dy);
    y = contiguous_on_device(y);
    const int64_t cols = ndim == 0 ? 1 : y.size(ndim - 1);
    const int64_t rows = y.numel() / cols;
    Tensor dx = empty_on(y.sizes().vec(), y.dtype(), index);
    const auto code = dtype_code(y.dtype());
    TP_CHECK(code.has_value(), "MUSA softmax_bwd: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_softmax_bwd(dy.data_ptr(), y.data_ptr(), dx.data_ptr(), *code, rows, cols,
                                     is_log ? 1 : 0, stream(index)),
                 is_log ? "_log_softmax_backward_data" : "_softmax_backward_data");
    if (transposed) dx = contiguous_on_device(dx.transpose(d, ndim - 1));
    if (input_dtype != DType::Undefined && dx.dtype() != input_dtype) {
        dx = to_dtype(dx, input_dtype);
    }
    return dx;
}

Tensor softmax_backward_kernel(const Tensor& grad_output, const Tensor& output, int64_t dim,
                               DType input_dtype) {
    return run_softmax_bwd(grad_output, output, dim, input_dtype, false);
}

Tensor log_softmax_backward_kernel(const Tensor& grad_output, const Tensor& output, int64_t dim,
                                   DType input_dtype) {
    return run_softmax_bwd(grad_output, output, dim, input_dtype, true);
}

// ---------------------------------------------------------------------------
// Clamp, Pow, Tril, Triu, Flip, Roll, Constant Pad ND, Cat, Stack
// ---------------------------------------------------------------------------

Tensor clamp_kernel(const Tensor& self, const std::optional<Scalar>& min_s,
                    const std::optional<Scalar>& max_s) {
    const int index = index_of(self.device());
    Tensor x = contiguous_on_device(self);
    Tensor out = empty_on(x.sizes().vec(), x.dtype(), index);
    if (out.numel() == 0) return out;
    const auto code = dtype_code(x.dtype());
    TP_CHECK(code.has_value(), "MUSA clamp: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_clamp(x.data_ptr(), out.data_ptr(), *code, x.numel(),
                               min_s.has_value() ? 1 : 0,
                               min_s.has_value() ? min_s->to<double>() : 0.0,
                               min_s.has_value() ? min_s->to<int64_t>() : 0,
                               max_s.has_value() ? 1 : 0,
                               max_s.has_value() ? max_s->to<double>() : 0.0,
                               max_s.has_value() ? max_s->to<int64_t>() : 0, stream(index)),
                 "clamp");
    return out;
}

Tensor clamp_min_kernel(const Tensor& self, const Scalar& min_s) {
    return clamp_kernel(self, min_s, std::nullopt);
}

Tensor clamp_max_kernel(const Tensor& self, const Scalar& max_s) {
    return clamp_kernel(self, std::nullopt, max_s);
}

Tensor clamp_backward_kernel(const Tensor& grad_output, const Tensor& self,
                             const std::optional<Scalar>& min_s,
                             const std::optional<Scalar>& max_s) {
    const int index = index_of(self.device());
    Tensor dy = contiguous_on_device(grad_output);
    Tensor x = contiguous_on_device(self);
    Tensor dx = empty_on(x.sizes().vec(), x.dtype(), index);
    if (dx.numel() == 0) return dx;
    const auto code = dtype_code(x.dtype());
    TP_CHECK(code.has_value(), "MUSA clamp_backward: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_clamp_bwd(dy.data_ptr(), x.data_ptr(), dx.data_ptr(), *code, x.numel(),
                                   min_s.has_value() ? 1 : 0,
                                   min_s.has_value() ? min_s->to<double>() : 0.0,
                                   max_s.has_value() ? 1 : 0,
                                   max_s.has_value() ? max_s->to<double>() : 0.0, stream(index)),
                 "clamp_backward");
    return dx;
}

Tensor pow_scalar_kernel(const Tensor& self, const Scalar& exponent) {
    const int index = index_of(self.device());
    DType dt = isFloatingType(self.dtype()) ? self.dtype() : DType::Float32;
    Tensor x = contiguous_on_device(self.dtype() == dt ? self : to_dtype(self, dt));
    Tensor out = empty_on(x.sizes().vec(), dt, index);
    if (out.numel() == 0) return out;
    const auto code = dtype_code(dt);
    DeviceGuard guard(index);
    check_launch(tp_musa_pow_scalar(x.data_ptr(), out.data_ptr(), *code, x.numel(),
                                    exponent.to<double>(), stream(index)),
                 "pow.Tensor_Scalar");
    return out;
}

Tensor pow_tensor_kernel(const Tensor& self, const Tensor& exponent) {
    const int index = index_of(self.device());
    DType common = promoteTypes(self.dtype(), exponent.dtype());
    if (!isFloatingType(common)) common = DType::Float32;
    Tensor a = self.dtype() == common ? self : to_dtype(self, common);
    Tensor b = exponent.dtype() == common ? exponent : to_dtype(exponent, common);
    auto shape = broadcast_shape(a.sizes().vec(), b.sizes().vec());
    Tensor out = empty_on(shape, common, index);
    if (out.numel() == 0) return out;
    Geo g = make_geo(a, b, out);
    const auto code = dtype_code(common);
    DeviceGuard guard(index);
    check_launch(tp_musa_pow_tensor(a.data_ptr(), b.data_ptr(), out.data_ptr(), *code, g,
                                    stream(index)),
                 "pow.Tensor_Tensor");
    return out;
}

Tensor tri_op(const Tensor& self, int64_t diagonal, bool upper) {
    TP_CHECK(self.dim() >= 2, "tril/triu requires at least 2D tensor");
    const int index = index_of(self.device());
    Tensor x = contiguous_on_device(self);
    Tensor out = empty_on(x.sizes().vec(), x.dtype(), index);
    if (out.numel() == 0) return out;
    const int64_t rows = x.size(x.dim() - 2);
    const int64_t cols = x.size(x.dim() - 1);
    const int64_t batches = x.numel() / (rows * cols);
    const auto code = dtype_code(x.dtype());
    TP_CHECK(code.has_value(), "MUSA tril/triu: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_tri(x.data_ptr(), out.data_ptr(), *code, batches, rows, cols, diagonal,
                             upper ? 1 : 0, stream(index)),
                 upper ? "triu" : "tril");
    return out;
}

Tensor tril_kernel(const Tensor& self, int64_t diagonal) { return tri_op(self, diagonal, false); }
Tensor triu_kernel(const Tensor& self, int64_t diagonal) { return tri_op(self, diagonal, true); }

Tensor flip_kernel(const Tensor& self, const std::vector<int64_t>& dims) {
    const int index = index_of(self.device());
    if (self.dim() == 0 || self.numel() == 0) return self.clone();
    TP_CHECK(self.dim() <= 8, "MUSA flip supports up to 8 dimensions");
    Tensor x = contiguous_on_device(self);
    Tensor out = empty_on(x.sizes().vec(), x.dtype(), index);
    NdInfo info{};
    info.nd = static_cast<int>(x.dim());
    info.n = x.numel();
    for (int d = 0; d < info.nd; ++d) {
        info.out_sizes[d] = x.size(d);
        info.in_sizes[d] = x.size(d);
        info.in_strides[d] = x.stride(d);
    }
    for (int64_t dim : dims) {
        int64_t wd = wrap_dim(dim, x.dim());
        info.flip_mask |= (1 << wd);
    }
    const auto code = dtype_code(x.dtype());
    TP_CHECK(code.has_value(), "MUSA flip: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_flip_roll(x.data_ptr(), out.data_ptr(), *code, info, 0, stream(index)),
                 "flip");
    return out;
}

Tensor roll_kernel(const Tensor& self, const std::vector<int64_t>& shifts,
                   const std::vector<int64_t>& dims) {
    const int index = index_of(self.device());
    if (self.numel() == 0) return self.clone();
    if (dims.empty()) {
        Tensor flat = contiguous_on_device(self).reshape({self.numel()});
        Tensor rolled = roll_kernel(flat, shifts, {0});
        return rolled.reshape(self.sizes().vec());
    }
    TP_CHECK(self.dim() <= 8 && shifts.size() == dims.size(), "MUSA roll: invalid dims/shifts");
    Tensor x = contiguous_on_device(self);
    Tensor out = empty_on(x.sizes().vec(), x.dtype(), index);
    NdInfo info{};
    info.nd = static_cast<int>(x.dim());
    info.n = x.numel();
    for (int d = 0; d < info.nd; ++d) {
        info.out_sizes[d] = x.size(d);
        info.in_sizes[d] = x.size(d);
        info.in_strides[d] = x.stride(d);
    }
    for (size_t i = 0; i < dims.size(); ++i) {
        int64_t wd = wrap_dim(dims[i], x.dim());
        info.shifts[wd] += shifts[i];
    }
    const auto code = dtype_code(x.dtype());
    TP_CHECK(code.has_value(), "MUSA roll: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_flip_roll(x.data_ptr(), out.data_ptr(), *code, info, 1, stream(index)),
                 "roll");
    return out;
}

Tensor constant_pad_nd_kernel(const Tensor& self, const std::vector<int64_t>& pad,
                              const Scalar& value) {
    const int index = index_of(self.device());
    TP_CHECK(pad.size() % 2 == 0, "pad length must be even");
    const int64_t ndim = self.dim();
    TP_CHECK(ndim <= 8 && static_cast<int64_t>(pad.size() / 2) <= ndim,
             "MUSA constant_pad_nd: invalid pad size");
    Tensor x = contiguous_on_device(self);
    std::vector<int64_t> out_shape = x.sizes().vec();
    NdInfo info{};
    info.nd = static_cast<int>(ndim);
    for (int d = 0; d < info.nd; ++d) {
        info.in_sizes[d] = x.size(d);
        info.in_strides[d] = x.stride(d);
        info.pad_left[d] = 0;
    }
    const size_t pairs = pad.size() / 2;
    for (size_t i = 0; i < pairs; ++i) {
        int d = static_cast<int>(ndim - 1 - i);
        int64_t pl = pad[2 * i];
        int64_t pr = pad[2 * i + 1];
        info.pad_left[d] = pl;
        out_shape[static_cast<size_t>(d)] = x.size(d) + pl + pr;
        TP_CHECK(out_shape[static_cast<size_t>(d)] >= 0, "padded dimension cannot be negative");
    }
    Tensor out = empty_on(out_shape, x.dtype(), index);
    info.n = out.numel();
    for (int d = 0; d < info.nd; ++d) info.out_sizes[d] = out_shape[static_cast<size_t>(d)];
    if (info.n == 0) return out;
    const auto code = dtype_code(x.dtype());
    TP_CHECK(code.has_value(), "MUSA constant_pad_nd: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_constant_pad(x.data_ptr(), out.data_ptr(), *code, info,
                                      value.to<double>(), value.to<int64_t>(), stream(index)),
                 "constant_pad_nd");
    return out;
}

Tensor cat_kernel(const std::vector<Tensor>& tensors, int64_t dim) {
    TP_CHECK(!tensors.empty(), "cat expects a non-empty list of tensors");
    DType common = tensors[0].dtype();
    int index = -1;
    const Tensor* ref = nullptr;
    for (const auto& t : tensors) {
        common = promoteTypes(common, t.dtype());
        if (t.device().is_privateuse1() && index < 0) index = index_of(t.device());
        if (ref == nullptr && !(t.dim() == 1 && t.numel() == 0)) ref = &t;
    }
    if (ref == nullptr) ref = &tensors[0];
    if (index < 0) index = current_device();
    const int64_t ndim = ref->dim();
    const int64_t d = wrap_dim(dim, ndim);

    std::vector<int64_t> out_shape = ref->sizes().vec();
    int64_t total_dim = 0;
    for (const auto& t : tensors) {
        if (t.dim() == 1 && t.numel() == 0) continue;
        total_dim += t.size(d);
    }
    out_shape[static_cast<size_t>(d)] = total_dim;
    Tensor out = empty_on(out_shape, common, index);
    if (out.numel() == 0) return out;

    int64_t outer = 1, inner = 1;
    for (int64_t i = 0; i < d; ++i) outer *= out_shape[static_cast<size_t>(i)];
    for (int64_t i = d + 1; i < ndim; ++i) inner *= out_shape[static_cast<size_t>(i)];
    const int elem_size = static_cast<int>(elementSize(common));

    int64_t offset = 0;
    DeviceGuard guard(index);
    for (const auto& t : tensors) {
        if (t.dim() == 1 && t.numel() == 0) continue;
        const int64_t sd = t.size(d);
        if (sd == 0) continue;
        Tensor src = t.dtype() == common ? t : to_dtype(t, common);
        src = contiguous_on_device(src);
        check_launch(tp_musa_cat_slice(src.data_ptr(), out.data_ptr(), elem_size, outer, sd,
                                       total_dim, offset, inner, stream(index)),
                     "cat");
        offset += sd;
    }
    return out;
}

Tensor stack_kernel(const std::vector<Tensor>& tensors, int64_t dim) {
    TP_CHECK(!tensors.empty(), "stack expects a non-empty list of tensors");
    const int64_t d = wrap_dim(dim, tensors[0].dim() + 1);
    std::vector<Tensor> expanded;
    expanded.reserve(tensors.size());
    for (const auto& t : tensors) {
        expanded.push_back(t.unsqueeze(d));
    }
    return cat_kernel(expanded, d);
}

// ---------------------------------------------------------------------------
// Upsample Nearest 2D & Bilinear 2D
// ---------------------------------------------------------------------------

float compute_nearest_scale(int64_t in_size, int64_t out_size, std::optional<double> scale) {
    if (scale.has_value() && *scale > 0.0) return static_cast<float>(1.0 / (*scale));
    return static_cast<float>(in_size) / static_cast<float>(out_size);
}

float compute_bilinear_scale(int64_t in_size, int64_t out_size, bool align_corners,
                             std::optional<double> scale) {
    if (align_corners) {
        return out_size > 1 ? static_cast<float>(in_size - 1) / static_cast<float>(out_size - 1)
                            : 0.0f;
    }
    if (scale.has_value() && *scale > 0.0) return static_cast<float>(1.0 / (*scale));
    return static_cast<float>(in_size) / static_cast<float>(out_size);
}

Tensor upsample_nearest2d_kernel(const Tensor& self, const std::vector<int64_t>& output_size,
                                 std::optional<double> scales_h, std::optional<double> scales_w) {
    TP_CHECK(self.dim() == 4 && output_size.size() == 2, "upsample_nearest2d expects 4D input");
    const int index = index_of(self.device());
    Tensor x = contiguous_on_device(self);
    const int64_t n = x.size(0), c = x.size(1), ih = x.size(2), iw = x.size(3);
    const int64_t oh = output_size[0], ow = output_size[1];
    Tensor out = empty_on({n, c, oh, ow}, x.dtype(), index);
    if (out.numel() == 0) return out;
    const auto code = dtype_code(x.dtype());
    TP_CHECK(code.has_value(), "MUSA upsample_nearest2d: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_upsample_nearest2d(
                     x.data_ptr(), out.data_ptr(), *code, n * c, ih, iw, oh, ow,
                     compute_nearest_scale(ih, oh, scales_h),
                     compute_nearest_scale(iw, ow, scales_w), 0, stream(index)),
                 "upsample_nearest2d");
    return out;
}

Tensor upsample_nearest2d_backward_kernel(const Tensor& grad_output,
                                          const std::vector<int64_t>& output_size,
                                          const std::vector<int64_t>& input_size,
                                          std::optional<double> scales_h,
                                          std::optional<double> scales_w) {
    const int index = index_of(grad_output.device());
    Tensor dy = contiguous_on_device(grad_output);
    const int64_t n = input_size[0], c = input_size[1], ih = input_size[2], iw = input_size[3];
    const int64_t oh = output_size[0], ow = output_size[1];
    Tensor dx = empty_on(input_size, dy.dtype(), index);
    dx.zero_();
    if (dy.numel() == 0) return dx;
    const auto code = dtype_code(dy.dtype());
    TP_CHECK(code.has_value(), "MUSA upsample_nearest2d_backward: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_upsample_nearest2d(
                     dy.data_ptr(), dx.data_ptr(), *code, n * c, ih, iw, oh, ow,
                     compute_nearest_scale(ih, oh, scales_h),
                     compute_nearest_scale(iw, ow, scales_w), 1, stream(index)),
                 "upsample_nearest2d_backward");
    return dx;
}

Tensor upsample_bilinear2d_kernel(const Tensor& self, const std::vector<int64_t>& output_size,
                                  bool align_corners, std::optional<double> scales_h,
                                  std::optional<double> scales_w) {
    TP_CHECK(self.dim() == 4 && output_size.size() == 2, "upsample_bilinear2d expects 4D input");
    const int index = index_of(self.device());
    Tensor x = contiguous_on_device(self);
    const int64_t n = x.size(0), c = x.size(1), ih = x.size(2), iw = x.size(3);
    const int64_t oh = output_size[0], ow = output_size[1];
    Tensor out = empty_on({n, c, oh, ow}, x.dtype(), index);
    if (out.numel() == 0) return out;
    const auto code = dtype_code(x.dtype());
    TP_CHECK(code.has_value(), "MUSA upsample_bilinear2d: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_upsample_bilinear2d(
                     x.data_ptr(), out.data_ptr(), *code, n * c, ih, iw, oh, ow,
                     compute_bilinear_scale(ih, oh, align_corners, scales_h),
                     compute_bilinear_scale(iw, ow, align_corners, scales_w),
                     align_corners ? 1 : 0, 0, stream(index)),
                 "upsample_bilinear2d");
    return out;
}

Tensor upsample_bilinear2d_backward_kernel(const Tensor& grad_output,
                                           const std::vector<int64_t>& output_size,
                                           const std::vector<int64_t>& input_size,
                                           bool align_corners, std::optional<double> scales_h,
                                           std::optional<double> scales_w) {
    const int index = index_of(grad_output.device());
    Tensor dy = contiguous_on_device(grad_output);
    const int64_t n = input_size[0], c = input_size[1], ih = input_size[2], iw = input_size[3];
    const int64_t oh = output_size[0], ow = output_size[1];
    Tensor dx = empty_on(input_size, dy.dtype(), index);
    dx.zero_();
    if (dy.numel() == 0) return dx;
    const auto code = dtype_code(dy.dtype());
    TP_CHECK(code.has_value(), "MUSA upsample_bilinear2d_backward: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_upsample_bilinear2d(
                     dy.data_ptr(), dx.data_ptr(), *code, n * c, ih, iw, oh, ow,
                     compute_bilinear_scale(ih, oh, align_corners, scales_h),
                     compute_bilinear_scale(iw, ow, align_corners, scales_w),
                     align_corners ? 1 : 0, 1, stream(index)),
                 "upsample_bilinear2d_backward");
    return dx;
}

namespace sig = kernel_signatures;

Tensor& clamp__kernel(Tensor& self, const std::optional<Scalar>& min,
                     const std::optional<Scalar>& max) {
    if (self.device().is_privateuse1()) {
        if (auto code = dtype_code(self.dtype())) {
            const int index = index_of(self.device());
            Tensor x = contiguous_on_device(self);
            if (x.numel() > 0) {
                DeviceGuard guard(index);
                check_launch(tp_musa_clamp(x.data_ptr(), x.data_ptr(), *code, x.numel(),
                                           min.has_value() ? 1 : 0, min ? min->toDouble() : 0.0,
                                           min ? min->to<int64_t>() : 0, max.has_value() ? 1 : 0,
                                           max ? max->toDouble() : 0.0,
                                           max ? max->to<int64_t>() : 0,
                                           stream(index)),
                             "clamp_");
            }
            if (x.data_ptr() != self.data_ptr()) strided_copy(self, x);
            return self;
        }
    }
    return cpu_fallback::Kernel<"clamp_", sig::clamp_>::call(self, min, max);
}

Tensor& clamp_min__kernel(Tensor& self, const Scalar& min) {
    return clamp__kernel(self, min, std::nullopt);
}

Tensor& clamp_max__kernel(Tensor& self, const Scalar& max) {
    return clamp__kernel(self, std::nullopt, max);
}

std::optional<Tensor> act_bwd_native(const Tensor& dy, const Tensor& xy, int op, float p0 = 0.0f,
                                     float p1 = 0.0f, float p2 = 0.0f) {
    if (!dy.device().is_privateuse1() || !xy.device().is_privateuse1()) return std::nullopt;
    const auto code = dtype_code(xy.dtype());
    if (!code || !isFloatingType(xy.dtype())) return std::nullopt;
    const int index = index_of(xy.device());
    const Tensor dy_c = to_dtype(contiguous_on_device(dy), xy.dtype());
    const Tensor xy_c = contiguous_on_device(xy);
    Tensor dx = empty_on(xy_c.sizes().vec(), xy_c.dtype(), index);
    if (dx.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_act_bwd(dy_c.data_ptr(), xy_c.data_ptr(), dx.data_ptr(), *code,
                                     dx.numel(), op, p0, p1, p2, stream(index)),
                     "act_bwd");
    }
    return dx;
}

Tensor sigmoid_backward_kernel(const Tensor& grad_output, const Tensor& output) {
    if (auto r = act_bwd_native(grad_output, output, 0)) return *r;
    return cpu_fallback::Kernel<"sigmoid_backward", sig::sigmoid_backward>::call(grad_output,
                                                                                 output);
}

Tensor tanh_backward_kernel(const Tensor& grad_output, const Tensor& output) {
    if (auto r = act_bwd_native(grad_output, output, 1)) return *r;
    return cpu_fallback::Kernel<"tanh_backward", sig::tanh_backward>::call(grad_output, output);
}

Tensor leaky_relu_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                  const Scalar& negative_slope, bool self_is_result) {
    (void)self_is_result;
    if (auto r = act_bwd_native(grad_output, self, 2, static_cast<float>(negative_slope.toDouble())))
        return *r;
    return cpu_fallback::Kernel<"leaky_relu_backward", sig::leaky_relu_backward>::call(
        grad_output, self, negative_slope, self_is_result);
}

Tensor elu_backward_kernel(const Tensor& grad_output, const Scalar& alpha, const Scalar& scale,
                           const Scalar& input_scale, bool is_result,
                           const Tensor& self_or_result) {
    if (auto r = act_bwd_native(
            grad_output, self_or_result, is_result ? 9 : 3, static_cast<float>(alpha.toDouble()),
            static_cast<float>(scale.toDouble()), static_cast<float>(input_scale.toDouble())))
        return *r;
    return cpu_fallback::Kernel<"elu_backward", sig::elu_backward>::call(
        grad_output, alpha, scale, input_scale, is_result, self_or_result);
}

Tensor hardtanh_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                const Scalar& min_val, const Scalar& max_val) {
    if (auto r = act_bwd_native(grad_output, self, 4, static_cast<float>(min_val.toDouble()),
                                static_cast<float>(max_val.toDouble())))
        return *r;
    return cpu_fallback::Kernel<"hardtanh_backward", sig::hardtanh_backward>::call(
        grad_output, self, min_val, max_val);
}

Tensor hardsigmoid_backward_kernel(const Tensor& grad_output, const Tensor& self) {
    if (auto r = act_bwd_native(grad_output, self, 5)) return *r;
    return cpu_fallback::Kernel<"hardsigmoid_backward", sig::hardsigmoid_backward>::call(
        grad_output, self);
}

Tensor hardswish_backward_kernel(const Tensor& grad_output, const Tensor& self) {
    if (auto r = act_bwd_native(grad_output, self, 6)) return *r;
    return cpu_fallback::Kernel<"hardswish_backward", sig::hardswish_backward>::call(grad_output,
                                                                                     self);
}

Tensor mish_backward_kernel(const Tensor& grad_output, const Tensor& self) {
    if (auto r = act_bwd_native(grad_output, self, 7)) return *r;
    return cpu_fallback::Kernel<"mish_backward", sig::mish_backward>::call(grad_output, self);
}

Tensor softplus_backward_kernel(const Tensor& grad_output, const Tensor& self, const Scalar& beta,
                                const Scalar& threshold) {
    if (auto r = act_bwd_native(grad_output, self, 8, static_cast<float>(beta.toDouble()),
                                static_cast<float>(threshold.toDouble())))
        return *r;
    return cpu_fallback::Kernel<"softplus_backward", sig::softplus_backward>::call(
        grad_output, self, beta, threshold);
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
    return cpu_fallback::Kernel<"mse_loss", sig::mse_loss>::call(self, target, reduction);
}

Tensor mse_loss_backward_kernel(const Tensor& grad_output, const Tensor& self, const Tensor& target,
                                int64_t reduction) {
    if (auto r = loss_bwd_elem_native(grad_output, self, target, 0, 0.0f, reduction)) return *r;
    return cpu_fallback::Kernel<"mse_loss_backward", sig::mse_loss_backward>::call(
        grad_output, self, target, reduction);
}

Tensor l1_loss_kernel(const Tensor& self, const Tensor& target, int64_t reduction) {
    if (auto r = loss_elem_native(self, target, 1, 0.0f, reduction)) return *r;
    return cpu_fallback::Kernel<"l1_loss", sig::l1_loss>::call(self, target, reduction);
}

Tensor l1_loss_backward_kernel(const Tensor& grad_output, const Tensor& self, const Tensor& target,
                               int64_t reduction) {
    if (auto r = loss_bwd_elem_native(grad_output, self, target, 1, 0.0f, reduction)) return *r;
    return cpu_fallback::Kernel<"l1_loss_backward", sig::tp_l1_loss_backward>::call(
        grad_output, self, target, reduction);
}

Tensor smooth_l1_loss_kernel(const Tensor& self, const Tensor& target, int64_t reduction,
                             double beta) {
    if (auto r = loss_elem_native(self, target, 2, static_cast<float>(beta), reduction)) return *r;
    return cpu_fallback::Kernel<"smooth_l1_loss", sig::smooth_l1_loss>::call(self, target, reduction,
                                                                             beta);
}

Tensor smooth_l1_loss_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                      const Tensor& target, int64_t reduction, double beta) {
    if (auto r = loss_bwd_elem_native(grad_output, self, target, 2, static_cast<float>(beta),
                                      reduction))
        return *r;
    return cpu_fallback::Kernel<"smooth_l1_loss_backward", sig::smooth_l1_loss_backward>::call(
        grad_output, self, target, reduction, beta);
}

Tensor huber_loss_kernel(const Tensor& self, const Tensor& target, int64_t reduction,
                         double delta) {
    if (auto r = loss_elem_native(self, target, 3, static_cast<float>(delta), reduction)) return *r;
    return cpu_fallback::Kernel<"huber_loss", sig::huber_loss>::call(self, target, reduction,
                                                                     delta);
}

Tensor huber_loss_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                  const Tensor& target, int64_t reduction, double delta) {
    if (auto r = loss_bwd_elem_native(grad_output, self, target, 3, static_cast<float>(delta),
                                      reduction))
        return *r;
    return cpu_fallback::Kernel<"huber_loss_backward", sig::huber_loss_backward>::call(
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
    return cpu_fallback::Kernel<"binary_cross_entropy", sig::binary_cross_entropy>::call(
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
    return cpu_fallback::Kernel<"binary_cross_entropy_backward",
                                sig::binary_cross_entropy_backward>::call(grad_output, self,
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
    return cpu_fallback::Kernel<"binary_cross_entropy_with_logits",
                                sig::binary_cross_entropy_with_logits>::call(self, target, weight,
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
    return cpu_fallback::Kernel<"binary_cross_entropy_with_logits_backward",
                                sig::binary_cross_entropy_with_logits_backward>::call(
        grad_output, self, target, weight, pos_weight, reduction);
}

Tensor kl_div_kernel(const Tensor& self, const Tensor& target, int64_t reduction, bool log_target) {
    if (auto r = loss_elem_native(self, target, 6, log_target ? 1.0f : 0.0f, reduction)) return *r;
    return cpu_fallback::Kernel<"kl_div", sig::kl_div>::call(self, target, reduction, log_target);
}

Tensor tp_kl_div_backward_kernel(const Tensor& grad_output, const Tensor& input,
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
    return cpu_fallback::Kernel<"tp_kl_div_backward", sig::tp_kl_div_backward>::call(
        grad_output, input, target, reduction, log_target);
}

Tensor embedding_backward_kernel(const Tensor& grad, const Tensor& indices, int64_t num_weights,
                                 int64_t padding_idx, bool scale_grad_by_freq, bool sparse) {
    if (!sparse && grad.device().is_privateuse1() && indices.device().is_privateuse1()) {
        return embedding_dense_backward_kernel(grad, indices, num_weights, padding_idx,
                                               scale_grad_by_freq);
    }
    return cpu_fallback::Kernel<"embedding_backward", sig::embedding_backward>::call(
        grad, indices, num_weights, padding_idx, scale_grad_by_freq, sparse);
}

Tensor pixel_shuffle_kernel(const Tensor& self, int64_t upscale_factor) {
    if (self.device().is_privateuse1() && self.dim() >= 3 && upscale_factor > 0) {
        const int64_t nd = self.dim();
        const int64_t c = self.size(nd - 3);
        const int64_t h = self.size(nd - 2);
        const int64_t w = self.size(nd - 1);
        const int64_t r = upscale_factor;
        const int64_t r2 = r * r;
        if (c % r2 == 0) {
            std::vector<int64_t> lead(self.sizes().begin(), self.sizes().end() - 3);
            std::vector<int64_t> view1 = lead;
            view1.push_back(c / r2);
            view1.push_back(r);
            view1.push_back(r);
            view1.push_back(h);
            view1.push_back(w);
            Tensor x = self.reshape(view1);
            const int64_t b = static_cast<int64_t>(lead.size());
            std::vector<int64_t> perm;
            for (int64_t i = 0; i < b; ++i) perm.push_back(i);
            perm.push_back(b);     // c/r2
            perm.push_back(b + 3); // h
            perm.push_back(b + 1); // r
            perm.push_back(b + 4); // w
            perm.push_back(b + 2); // r
            x = x.permute(perm).contiguous();
            std::vector<int64_t> out_shape = lead;
            out_shape.push_back(c / r2);
            out_shape.push_back(h * r);
            out_shape.push_back(w * r);
            return x.reshape(out_shape);
        }
    }
    return cpu_fallback::Kernel<"pixel_shuffle", sig::pixel_shuffle>::call(self, upscale_factor);
}

Tensor grid_sampler_2d_kernel(const Tensor& input, const Tensor& grid, int64_t interpolation_mode,
                              int64_t padding_mode, bool align_corners) {
    if (input.device().is_privateuse1() && grid.device().is_privateuse1() && input.dim() == 4 &&
        grid.dim() == 4 && (interpolation_mode == 0 || interpolation_mode == 1) &&
        isFloatingType(input.dtype())) {
        if (auto code = dtype_code(input.dtype())) {
            const int index = index_of(input.device());
            Tensor inp = contiguous_on_device(input);
            Tensor grd = to_dtype(contiguous_on_device(grid), inp.dtype());
            const int64_t N = inp.size(0), C = inp.size(1), IH = inp.size(2), IW = inp.size(3);
            const int64_t OH = grd.size(1), OW = grd.size(2);
            Tensor out = empty_on({N, C, OH, OW}, inp.dtype(), index);
            if (out.numel() > 0) {
                DeviceGuard guard(index);
                check_launch(tp_musa_grid_sampler_2d_fwd(
                                 inp.data_ptr(), grd.data_ptr(), out.data_ptr(), *code, N, C, IH,
                                 IW, OH, OW, static_cast<int>(interpolation_mode),
                                 static_cast<int>(padding_mode), align_corners ? 1 : 0,
                                 stream(index)),
                             "grid_sampler_2d");
            }
            return out;
        }
    }
    return cpu_fallback::Kernel<"grid_sampler_2d", sig::grid_sampler_2d>::call(
        input, grid, interpolation_mode, padding_mode, align_corners);
}

std::tuple<Tensor, Tensor> grid_sampler_2d_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& grid, int64_t interpolation_mode,
    int64_t padding_mode, bool align_corners, const std::vector<bool>& output_mask) {
    if (grad_output.device().is_privateuse1() && input.device().is_privateuse1() &&
        grid.device().is_privateuse1() && input.dim() == 4 && grid.dim() == 4 &&
        (interpolation_mode == 0 || interpolation_mode == 1) && isFloatingType(input.dtype())) {
        const int index = index_of(input.device());
        const bool want_gi = output_mask.size() > 0 && output_mask[0];
        const bool want_gg = output_mask.size() > 1 && output_mask[1];
        Tensor go = to_dtype(contiguous_on_device(grad_output), DType::Float32);
        Tensor inp = to_dtype(contiguous_on_device(input), DType::Float32);
        Tensor grd = to_dtype(contiguous_on_device(grid), DType::Float32);
        const int64_t N = inp.size(0), C = inp.size(1), IH = inp.size(2), IW = inp.size(3);
        const int64_t OH = grd.size(1), OW = grd.size(2);
        Tensor gi = want_gi ? empty_on({N, C, IH, IW}, DType::Float32, index) : Tensor();
        if (want_gi) gi.fill_(Scalar(0.0));
        Tensor gg = want_gg ? empty_on({N, OH, OW, 2}, DType::Float32, index) : Tensor();
        if (N * OH * OW > 0 && (want_gi || want_gg)) {
            DeviceGuard guard(index);
            check_launch(tp_musa_grid_sampler_2d_bwd_f32(
                             static_cast<const float*>(go.data_ptr()),
                             static_cast<const float*>(inp.data_ptr()),
                             static_cast<const float*>(grd.data_ptr()),
                             want_gi ? static_cast<float*>(gi.data_ptr()) : nullptr,
                             want_gg ? static_cast<float*>(gg.data_ptr()) : nullptr, N, C, IH, IW,
                             OH, OW, static_cast<int>(interpolation_mode),
                             static_cast<int>(padding_mode), align_corners ? 1 : 0, want_gi ? 1 : 0,
                             want_gg ? 1 : 0, stream(index)),
                         "grid_sampler_2d_backward");
        }
        return std::make_tuple(want_gi ? to_dtype(gi, input.dtype()) : Tensor(),
                               want_gg ? to_dtype(gg, grid.dtype()) : Tensor());
    }
    return cpu_fallback::Kernel<"grid_sampler_2d_backward", sig::grid_sampler_2d_backward>::call(
        grad_output, input, grid, interpolation_mode, padding_mode, align_corners, output_mask);
}

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSANnKernels) {
    m.impl("embedding", static_cast<sig::embedding*>(&embedding_kernel));
    m.impl("embedding_dense_backward",
           static_cast<sig::embedding_dense_backward*>(&embedding_dense_backward_kernel));
    m.impl("nll_loss", static_cast<sig::nll_loss*>(&nll_loss_kernel));
    m.impl("nll_loss_backward", static_cast<sig::nll_loss_backward*>(&nll_loss_backward_kernel));
    m.impl("nll_loss2d", static_cast<sig::nll_loss2d*>(&nll_loss2d_kernel));
    m.impl("nll_loss2d_backward",
           static_cast<sig::nll_loss2d_backward*>(&nll_loss2d_backward_kernel));
    m.impl("silu_backward", static_cast<sig::silu_backward*>(&silu_backward_kernel));
    m.impl("gelu_backward", static_cast<sig::gelu_backward*>(&gelu_backward_kernel));
    m.impl("_softmax_backward_data",
           static_cast<sig::_softmax_backward_data*>(&softmax_backward_kernel));
    m.impl("_log_softmax_backward_data",
           static_cast<sig::_log_softmax_backward_data*>(&log_softmax_backward_kernel));
    m.impl("clamp", static_cast<sig::clamp*>(&clamp_kernel));
    m.impl("clamp_min", static_cast<sig::clamp_min*>(&clamp_min_kernel));
    m.impl("clamp_max", static_cast<sig::clamp_max*>(&clamp_max_kernel));
    m.impl("clamp_backward", static_cast<sig::clamp_backward*>(&clamp_backward_kernel));
    m.impl("pow.Tensor_Scalar", static_cast<sig::pow__Tensor_Scalar*>(&pow_scalar_kernel));
    m.impl("pow.Tensor_Tensor", static_cast<sig::pow__Tensor_Tensor*>(&pow_tensor_kernel));
    m.impl("tril", static_cast<sig::tril*>(&tril_kernel));
    m.impl("triu", static_cast<sig::triu*>(&triu_kernel));
    m.impl("flip", static_cast<sig::flip*>(&flip_kernel));
    m.impl("roll", static_cast<sig::roll*>(&roll_kernel));
    m.impl("constant_pad_nd", static_cast<sig::constant_pad_nd*>(&constant_pad_nd_kernel));
    m.impl("cat", static_cast<sig::cat*>(&cat_kernel));
    m.impl("stack", static_cast<sig::stack*>(&stack_kernel));
    m.impl("upsample_nearest2d", static_cast<sig::upsample_nearest2d*>(&upsample_nearest2d_kernel));
    m.impl("upsample_nearest2d_backward",
           static_cast<sig::upsample_nearest2d_backward*>(&upsample_nearest2d_backward_kernel));
    m.impl("upsample_bilinear2d",
           static_cast<sig::upsample_bilinear2d*>(&upsample_bilinear2d_kernel));
    m.impl("upsample_bilinear2d_backward",
           static_cast<sig::upsample_bilinear2d_backward*>(&upsample_bilinear2d_backward_kernel));
    m.impl("clamp_", static_cast<sig::clamp_*>(&clamp__kernel));
    m.impl("clamp_min_", static_cast<sig::clamp_min_*>(&clamp_min__kernel));
    m.impl("clamp_max_", static_cast<sig::clamp_max_*>(&clamp_max__kernel));
    m.impl("sigmoid_backward", static_cast<sig::sigmoid_backward*>(&sigmoid_backward_kernel));
    m.impl("tanh_backward", static_cast<sig::tanh_backward*>(&tanh_backward_kernel));
    m.impl("leaky_relu_backward",
           static_cast<sig::leaky_relu_backward*>(&leaky_relu_backward_kernel));
    m.impl("elu_backward", static_cast<sig::elu_backward*>(&elu_backward_kernel));
    m.impl("hardtanh_backward", static_cast<sig::hardtanh_backward*>(&hardtanh_backward_kernel));
    m.impl("hardsigmoid_backward",
           static_cast<sig::hardsigmoid_backward*>(&hardsigmoid_backward_kernel));
    m.impl("hardswish_backward", static_cast<sig::hardswish_backward*>(&hardswish_backward_kernel));
    m.impl("mish_backward", static_cast<sig::mish_backward*>(&mish_backward_kernel));
    m.impl("softplus_backward", static_cast<sig::softplus_backward*>(&softplus_backward_kernel));
    m.impl("mse_loss", static_cast<sig::mse_loss*>(&mse_loss_kernel));
    m.impl("mse_loss_backward", static_cast<sig::mse_loss_backward*>(&mse_loss_backward_kernel));
    m.impl("l1_loss", static_cast<sig::l1_loss*>(&l1_loss_kernel));
    m.impl("l1_loss_backward", static_cast<sig::tp_l1_loss_backward*>(&l1_loss_backward_kernel));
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
    m.impl("tp_kl_div", static_cast<sig::tp_kl_div*>(&kl_div_kernel));
    m.impl("tp_kl_div_backward", static_cast<sig::tp_kl_div_backward*>(&tp_kl_div_backward_kernel));
    m.impl("embedding_backward", static_cast<sig::embedding_backward*>(&embedding_backward_kernel));
    m.impl("pixel_shuffle", static_cast<sig::pixel_shuffle*>(&pixel_shuffle_kernel));
    m.impl("grid_sampler_2d", static_cast<sig::grid_sampler_2d*>(&grid_sampler_2d_kernel));
    m.impl("grid_sampler_2d_backward",
           static_cast<sig::grid_sampler_2d_backward*>(&grid_sampler_2d_backward_kernel));
}

} // namespace
} // namespace musa
} // namespace tensorplay
