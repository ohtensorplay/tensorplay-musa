// LLM kernels on MUSA: fused RMSNorm (forward + backward), RoPE, and
// Scaled Dot-Product Attention (muDNN FlashAttention fast path + on-device
// batched GEMM/softmax fallback).

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

#include <mudnn.h>
#include <mudnn_adv.h>

#include "Dispatcher.h"
#include "Mudnn.h"
#include "MusaKernels.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

namespace {

// ---------------------------------------------------------------------------
// Fused RMSNorm
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> fused_rms_norm_kernel(const Tensor& input,
                                                 const std::vector<int64_t>& normalized_shape,
                                                 const std::optional<Tensor>& weight,
                                                 std::optional<double> eps) {
    const int index = index_of(input.device());
    int64_t cols = 1;
    for (int64_t d : normalized_shape) cols *= d;
    const int64_t rows = cols > 0 ? input.numel() / cols : 0;

    std::vector<int64_t> rstd_shape;
    const int64_t lead = input.dim() - static_cast<int64_t>(normalized_shape.size());
    for (int64_t i = 0; i < lead; ++i) rstd_shape.push_back(input.size(i));
    for (size_t i = 0; i < normalized_shape.size(); ++i) rstd_shape.push_back(1);

    Tensor x = contiguous_on_device(input);
    Tensor y = empty_on(x.sizes().vec(), x.dtype(), index);
    Tensor rstd = empty_on(rstd_shape, DType::Float32, index);
    if (rows == 0 || cols == 0) return {y, rstd};

    Tensor w;
    if (weight.has_value() && weight->defined()) {
        w = contiguous_on_device(weight->dtype() == x.dtype() ? *weight
                                                              : to_dtype(*weight, x.dtype()));
    }
    const auto code = dtype_code(x.dtype());
    TP_CHECK(code.has_value(), "MUSA rms_norm: unsupported dtype");
    const float eps_f = static_cast<float>(eps.value_or(1e-6));
    DeviceGuard guard(index);
    check_launch(tp_musa_rms_norm_fwd(x.data_ptr(), w.defined() ? w.data_ptr() : nullptr,
                                      y.data_ptr(), rstd.data_ptr<float>(), *code, rows, cols,
                                      eps_f, stream(index)),
                 "rms_norm");
    return {y, rstd};
}

Tensor rms_norm_kernel(const Tensor& input, const std::vector<int64_t>& normalized_shape,
                       const std::optional<Tensor>& weight, std::optional<double> eps) {
    return std::get<0>(fused_rms_norm_kernel(input, normalized_shape, weight, eps));
}

std::tuple<Tensor, Tensor> fused_rms_norm_backward_kernel(
    const Tensor& grad_out, const Tensor& input, const std::vector<int64_t>& normalized_shape,
    const Tensor& rstd, const std::optional<Tensor>& weight,
    const std::vector<bool>& output_mask) {
    const int index = index_of(input.device());
    int64_t cols = 1;
    for (int64_t d : normalized_shape) cols *= d;
    const int64_t rows = cols > 0 ? input.numel() / cols : 0;

    const bool need_dx = output_mask.size() > 0 && output_mask[0];
    const bool need_dw =
        output_mask.size() > 1 && output_mask[1] && weight.has_value() && weight->defined();

    Tensor dy = contiguous_on_device(grad_out);
    Tensor x = contiguous_on_device(input);
    Tensor rs = contiguous_on_device(rstd.dtype() == DType::Float32 ? rstd
                                                                    : to_dtype(rstd, DType::Float32));
    Tensor w;
    if (weight.has_value() && weight->defined()) {
        w = contiguous_on_device(weight->dtype() == x.dtype() ? *weight
                                                              : to_dtype(*weight, x.dtype()));
    }

    Tensor dx = need_dx ? empty_on(x.sizes().vec(), x.dtype(), index) : Tensor();
    Tensor dw_f32 = need_dw ? empty_on(normalized_shape, DType::Float32, index) : Tensor();
    if (need_dw) dw_f32.zero_();

    if (rows > 0 && cols > 0 && (need_dx || need_dw)) {
        const auto code = dtype_code(x.dtype());
        TP_CHECK(code.has_value(), "MUSA rms_norm_backward: unsupported dtype");
        DeviceGuard guard(index);
        check_launch(tp_musa_rms_norm_bwd(
                         dy.data_ptr(), x.data_ptr(), w.defined() ? w.data_ptr() : nullptr,
                         rs.data_ptr<float>(), need_dx ? dx.data_ptr() : nullptr,
                         need_dw ? dw_f32.data_ptr<float>() : nullptr, *code, rows, cols,
                         need_dx ? 1 : 0, need_dw ? 1 : 0, stream(index)),
                     "_fused_rms_norm_backward");
    }

    Tensor dw;
    if (need_dw) {
        dw = (weight->dtype() == DType::Float32) ? dw_f32 : to_dtype(dw_f32, weight->dtype());
    }
    return {dx, dw};
}

// ---------------------------------------------------------------------------
// Fused RoPE
// ---------------------------------------------------------------------------

Tensor rotary_embedding_kernel(const Tensor& input, const Tensor& cos_t, const Tensor& sin_t,
                               int64_t position_offset) {
    TP_CHECK(input.dim() >= 1 && (input.size(-1) % 2 == 0),
             "rotary_embedding requires even last dimension");
    const int index = index_of(input.device());
    Tensor x = contiguous_on_device(input);
    Tensor c = contiguous_on_device(cos_t);
    Tensor s = contiguous_on_device(sin_t);
    Tensor out = empty_on(x.sizes().vec(), x.dtype(), index);
    if (x.numel() == 0) return out;

    const int64_t half_dim = x.size(-1) / 2;
    const int64_t tokens = x.dim() >= 2 ? x.size(x.dim() - 2) : 1;
    const int64_t table_rows = c.dim() >= 2 ? c.size(0) : 1;
    const int64_t pairs = x.numel() / 2;
    const auto xcode = dtype_code(x.dtype());
    const auto ccode = dtype_code(c.dtype());
    TP_CHECK(xcode.has_value() && ccode.has_value(), "MUSA rotary_embedding: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_rope(x.data_ptr(), c.data_ptr(), s.data_ptr(), out.data_ptr(), *xcode,
                              *ccode, pairs, tokens, half_dim, table_rows, position_offset,
                              stream(index)),
                 "rotary_embedding");
    return out;
}

// ---------------------------------------------------------------------------
// Fused SwiGLU: silu(gate) * up and silu_and_mul(input)
// ---------------------------------------------------------------------------

Tensor silu_mul_kernel(const Tensor& gate, const Tensor& up) {
    TP_CHECK(gate.sizes().vec() == up.sizes().vec(),
             "silu_mul: gate and up must have the same shape");
    const int index = index_of(gate.device());
    Tensor g = contiguous_on_device(gate);
    Tensor u = contiguous_on_device(up.dtype() == g.dtype() ? up : to_dtype(up, g.dtype()));
    Tensor out = empty_on(g.sizes().vec(), g.dtype(), index);
    if (g.numel() == 0) return out;
    const auto code = dtype_code(g.dtype());
    TP_CHECK(code.has_value(), "MUSA silu_mul: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_silu_mul(g.data_ptr(), u.data_ptr(), out.data_ptr(), *code, g.numel(),
                                  stream(index)),
                 "silu_mul");
    return out;
}

Tensor silu_and_mul_kernel(const Tensor& input) {
    TP_CHECK(input.dim() >= 1 && (input.size(-1) % 2 == 0),
             "silu_and_mul requires even last dimension");
    const int index = index_of(input.device());
    Tensor x = contiguous_on_device(input);
    std::vector<int64_t> out_shape = x.sizes().vec();
    const int64_t d = out_shape.back() / 2;
    out_shape.back() = d;
    Tensor out = empty_on(out_shape, x.dtype(), index);
    if (out.numel() == 0) return out;
    const int64_t rows = out.numel() / d;
    const auto code = dtype_code(x.dtype());
    TP_CHECK(code.has_value(), "MUSA silu_and_mul: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_silu_and_mul(x.data_ptr(), out.data_ptr(), *code, rows, d, stream(index)),
                 "silu_and_mul");
    return out;
}

// ---------------------------------------------------------------------------
// Scaled Dot-Product Attention (muDNN FlashAttention + on-device math fallback)
// ---------------------------------------------------------------------------

class EmptyMudnnDesc {
public:
    EmptyMudnnDesc() {
        if (!ok(mudnnCreateTensorDescriptor(&desc_))) desc_ = nullptr;
    }
    ~EmptyMudnnDesc() {
        if (desc_ != nullptr) mudnnDestroyTensorDescriptor(desc_);
    }
    mudnnTensorDescriptor_t get() const { return desc_; }
    bool valid() const { return desc_ != nullptr; }

private:
    mudnnTensorDescriptor_t desc_ = nullptr;
};

Tensor repeat_kv_for_gqa(const Tensor& kv, int64_t h_q) {
    const int64_t h_kv = kv.size(1);
    if (h_kv == h_q) return kv;
    TP_CHECK(h_q % h_kv == 0, "GQA requires num_q_heads divisible by num_kv_heads");
    const int64_t rep = h_q / h_kv;
    const int64_t b = kv.size(0), l = kv.size(2), d = kv.size(3);
    return contiguous_on_device(
        kv.unsqueeze(2).expand({b, h_kv, rep, l, d}).reshape({b, h_q, l, d}));
}

bool try_mudnn_flash_sdpa_fwd(const Tensor& q, const Tensor& k, const Tensor& v, double scale,
                              bool is_causal, bool is_training, Tensor* out, Tensor* lse) {
    if (q.dim() != 4 || k.dim() != 4 || v.dim() != 4) return false;
    if (q.dtype() != DType::Float16 && q.dtype() != DType::BFloat16) return false;
    if (k.dtype() != q.dtype() || v.dtype() != q.dtype()) return false;
    const int64_t b = q.size(0), h = q.size(1), lq = q.size(2), d = q.size(3);
    const int64_t lk = k.size(2);
    if (k.size(0) != b || k.size(1) != h || k.size(3) != d) return false;
    if (v.size(0) != b || v.size(1) != h || v.size(2) != lk || v.size(3) != d) return false;
    if (d > 256 || (d % 8) != 0 || b == 0 || h == 0 || lq == 0 || lk == 0) return false;

    const int index = index_of(q.device());
    mudnnHandle_t hdl = handle(index);
    if (hdl == nullptr) return false;

    Tensor qc = contiguous_on_device(q);
    Tensor kc = contiguous_on_device(k);
    Tensor vc = contiguous_on_device(v);
    Tensor out_t = empty_on({b, h, lq, d}, qc.dtype(), index);
    Tensor lse_t = empty_on({b, h, lq}, DType::Float32, index);

    TensorDesc qd(qc), kd(kc), vd(vc), od(out_t), lsed(lse_t);
    EmptyMudnnDesc empty_mask, empty_drop;
    if (!qd || !kd || !vd || !od || !lsed || !empty_mask.valid() || !empty_drop.valid()) return false;

    mudnnScaledDotProductAttentionDescriptor_t desc = nullptr;
    if (!ok(mudnnCreateScaledDotProductAttentionDescriptor(&desc))) return false;
    const mudnnStatus_t cfg = mudnnSetScaledDotProductAttentionDescriptor(
        desc, MUDNN_DEFAULT_MATH, static_cast<int>(h * d), static_cast<int>(b),
        static_cast<int>(h), scale, /*usePadMask=*/false, /*keyFormatBHDS=*/false, is_training,
        is_causal, /*isDeterministic=*/false);
    if (!ok(cfg)) {
        mudnnDestroyScaledDotProductAttentionDescriptor(desc);
        return false;
    }

    DeviceGuard guard(index);
    const mudnnStatus_t st = mudnnScaledDotProductAttentionFlashForward(
        hdl, lsed.get(), lse_t.data_ptr(), qd.get(), qc.data_ptr(), kd.get(), kc.data_ptr(),
        vd.get(), vc.data_ptr(), empty_mask.get(), nullptr, desc, empty_drop.get(), nullptr,
        od.get(), out_t.data_ptr());
    mudnnDestroyScaledDotProductAttentionDescriptor(desc);
    if (!ok(st)) return false;
    *out = std::move(out_t);
    *lse = std::move(lse_t);
    return true;
}

bool try_mudnn_flash_sdpa_bwd(const Tensor& dout, const Tensor& q, const Tensor& k,
                              const Tensor& v, const Tensor& out, const Tensor& lse, double scale,
                              bool is_causal, Tensor* dq, Tensor* dk, Tensor* dv) {
    if (q.dim() != 4 || (q.dtype() != DType::Float16 && q.dtype() != DType::BFloat16)) return false;
    const int64_t b = q.size(0), h = q.size(1), lq = q.size(2), d = q.size(3);
    const int64_t lk = k.size(2);
    if (d > 256 || (d % 8) != 0) return false;

    const int index = index_of(q.device());
    mudnnHandle_t hdl = handle(index);
    if (hdl == nullptr) return false;

    Tensor doc = contiguous_on_device(dout);
    Tensor qc = contiguous_on_device(q);
    Tensor kc = contiguous_on_device(k);
    Tensor vc = contiguous_on_device(v);
    Tensor oc = contiguous_on_device(out);
    Tensor lsec = contiguous_on_device(lse.dtype() == DType::Float32 ? lse
                                                                     : to_dtype(lse, DType::Float32));
    Tensor dq_t = empty_on({b, h, lq, d}, qc.dtype(), index);
    Tensor dk_t = empty_on({b, h, lk, d}, kc.dtype(), index);
    Tensor dv_t = empty_on({b, h, lk, d}, vc.dtype(), index);

    TensorDesc dod(doc), qd(qc), kd(kc), vd(vc), od(oc), lsed(lsec), dqd(dq_t), dkd(dk_t), dvd(dv_t);
    EmptyMudnnDesc empty_mask, empty_drop;
    if (!dod || !qd || !kd || !vd || !od || !lsed || !dqd || !dkd || !dvd ||
        !empty_mask.valid() || !empty_drop.valid()) {
        return false;
    }

    mudnnScaledDotProductAttentionDescriptor_t desc = nullptr;
    if (!ok(mudnnCreateScaledDotProductAttentionDescriptor(&desc))) return false;
    const mudnnStatus_t cfg = mudnnSetScaledDotProductAttentionDescriptor(
        desc, MUDNN_DEFAULT_MATH, static_cast<int>(h * d), static_cast<int>(b),
        static_cast<int>(h), scale, false, false, true, is_causal, false);
    if (!ok(cfg)) {
        mudnnDestroyScaledDotProductAttentionDescriptor(desc);
        return false;
    }

    size_t ws_bytes = 0;
    DeviceGuard guard(index);
    mudnnStatus_t ws_st = mudnnScaledDotProductAttentionFlashBackwardGetWorkspaceSize(
        hdl, desc, dod.get(), qd.get(), kd.get(), vd.get(), empty_mask.get(), od.get(), lsed.get(),
        empty_drop.get(), dqd.get(), dkd.get(), dvd.get(), &ws_bytes);
    if (!ok(ws_st)) {
        mudnnDestroyScaledDotProductAttentionDescriptor(desc);
        return false;
    }
    Workspace ws(std::max<size_t>(ws_bytes, 16), index);
    mudnnStatus_t st = mudnnScaledDotProductAttentionFlashBackward(
        hdl, dod.get(), doc.data_ptr(), qd.get(), qc.data_ptr(), kd.get(), kc.data_ptr(),
        vd.get(), vc.data_ptr(), empty_mask.get(), nullptr, od.get(), oc.data_ptr(), lsed.get(),
        lsec.data_ptr(), empty_drop.get(), nullptr, desc, dqd.get(), dq_t.data_ptr(), dkd.get(),
        dk_t.data_ptr(), dvd.get(), dv_t.data_ptr(), ws.get(), ws_bytes);
    mudnnDestroyScaledDotProductAttentionDescriptor(desc);
    if (!ok(st)) return false;
    *dq = std::move(dq_t);
    *dk = std::move(dk_t);
    *dv = std::move(dv_t);
    return true;
}

Tensor make_causal_bias(int64_t lq, int64_t lk, DType dtype, int index) {
    Tensor ones = empty_on({lq, lk}, DType::Float32, index);
    ones.fill_(Scalar(1.0));
    Tensor upper = ones.triu(1);
    Tensor bias = upper.mul(Scalar(-1e9));
    return dtype == DType::Float32 ? bias : to_dtype(bias, dtype);
}

Tensor math_sdpa_fwd(const Tensor& q, const Tensor& k, const Tensor& v,
                     const std::optional<Tensor>& attn_mask, double dropout_p, bool is_causal,
                     double scale, std::optional<double> softcap) {
    const int index = index_of(q.device());
    // Compute attention scores in float32 for numerical stability on fp16/bf16.
    const bool upcast = (q.dtype() == DType::Float16 || q.dtype() == DType::BFloat16);
    Tensor qf = upcast ? to_dtype(q, DType::Float32) : q;
    Tensor kf = upcast ? to_dtype(k, DType::Float32) : k;
    Tensor vf = upcast ? to_dtype(v, DType::Float32) : v;

    Tensor scores = qf.matmul(kf.transpose(-2, -1)).mul(Scalar(scale));
    if (softcap.has_value() && *softcap > 0.0) {
        const double sc = *softcap;
        scores = scores.div(Scalar(sc)).tanh().mul(Scalar(sc));
    }
    if (is_causal) {
        Tensor bias = make_causal_bias(q.size(-2), k.size(-2), scores.dtype(), index);
        scores = scores.add(bias);
    }
    if (attn_mask.has_value() && attn_mask->defined()) {
        Tensor m = *attn_mask;
        if (m.dtype() == DType::Bool) {
            Tensor zeros = empty_on(scores.sizes().vec(), scores.dtype(), index);
            zeros.zero_();
            Tensor neg_inf = empty_on(scores.sizes().vec(), scores.dtype(), index);
            neg_inf.fill_(Scalar(-1e9));
            Tensor bias = Tensor::where(m, zeros, neg_inf);
            scores = scores.add(bias);
        } else {
            if (m.dtype() != scores.dtype()) m = to_dtype(m, scores.dtype());
            scores = scores.add(m);
        }
    }
    Tensor probs = scores.softmax(-1);
    if (dropout_p > 0.0) {
        probs = Tensor::dropout(probs, dropout_p, true);
    }
    Tensor out = probs.matmul(vf);
    return upcast ? to_dtype(out, q.dtype()) : out;
}

Tensor sdpa_kernel(const Tensor& query, const Tensor& key, const Tensor& value,
                   const std::optional<Tensor>& attn_mask, double dropout_p, bool is_causal,
                   std::optional<double> scale, bool enable_gqa,
                   std::optional<double> softcap) {
    const double s = scale.value_or(1.0 / std::sqrt(static_cast<double>(query.size(-1))));
    Tensor k_eff = (enable_gqa && query.dim() == 4) ? repeat_kv_for_gqa(key, query.size(1)) : key;
    Tensor v_eff = (enable_gqa && query.dim() == 4) ? repeat_kv_for_gqa(value, query.size(1)) : value;

    const bool has_mask = attn_mask.has_value() && attn_mask->defined();
    const bool has_softcap = softcap.has_value() && *softcap > 0.0;
    if (!has_mask && !has_softcap && dropout_p == 0.0 &&
        (flash_sdp_enabled() || mem_efficient_sdp_enabled())) {
        Tensor out, lse;
        if (try_mudnn_flash_sdpa_fwd(query, k_eff, v_eff, s, is_causal, false, &out, &lse)) {
            return out;
        }
    }
    TP_CHECK(math_sdp_enabled(),
             "MUSA SDPA: FlashAttention was ineligible or disabled and math SDP is disabled");
    return math_sdpa_fwd(query, k_eff, v_eff, attn_mask, dropout_p, is_causal, s, softcap);
}

std::tuple<Tensor, Tensor, Tensor> sdpa_backward_kernel(
    const Tensor& grad_output, const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& attn_mask, double dropout_p, bool is_causal,
    std::optional<double> scale, bool enable_gqa, std::optional<double> softcap) {
    const double s = scale.value_or(1.0 / std::sqrt(static_cast<double>(query.size(-1))));
    const int64_t h_q = query.dim() == 4 ? query.size(1) : 1;
    const int64_t h_kv = key.dim() == 4 ? key.size(1) : 1;
    const bool gqa = enable_gqa && query.dim() == 4 && h_q != h_kv;
    Tensor k_eff = gqa ? repeat_kv_for_gqa(key, h_q) : key;
    Tensor v_eff = gqa ? repeat_kv_for_gqa(value, h_q) : value;

    const bool has_mask = attn_mask.has_value() && attn_mask->defined();
    const bool has_softcap = softcap.has_value() && *softcap > 0.0;
    Tensor dq, dk, dv;
    bool used_flash = false;
    if (!has_mask && !has_softcap && dropout_p == 0.0 &&
        (flash_sdp_enabled() || mem_efficient_sdp_enabled())) {
        Tensor out, lse;
        if (try_mudnn_flash_sdpa_fwd(query, k_eff, v_eff, s, is_causal, true, &out, &lse) &&
            try_mudnn_flash_sdpa_bwd(grad_output, query, k_eff, v_eff, out, lse, s, is_causal,
                                     &dq, &dk, &dv)) {
            used_flash = true;
        }
    }
    if (!used_flash) {
        TP_CHECK(math_sdp_enabled(),
                 "MUSA SDPA backward: FlashAttention ineligible/disabled and math SDP disabled");
        const int index = index_of(query.device());
        const bool upcast =
            (query.dtype() == DType::Float16 || query.dtype() == DType::BFloat16);
        Tensor qf = upcast ? to_dtype(query, DType::Float32) : query;
        Tensor kf = upcast ? to_dtype(k_eff, DType::Float32) : k_eff;
        Tensor vf = upcast ? to_dtype(v_eff, DType::Float32) : v_eff;
        Tensor dof = upcast ? to_dtype(grad_output, DType::Float32) : grad_output;

        Tensor scores = qf.matmul(kf.transpose(-2, -1)).mul(Scalar(s));
        Tensor tanh_val;
        if (has_softcap) {
            const double sc = *softcap;
            tanh_val = scores.div(Scalar(sc)).tanh();
            scores = tanh_val.mul(Scalar(sc));
        }
        if (is_causal) {
            scores = scores.add(make_causal_bias(query.size(-2), k_eff.size(-2), scores.dtype(), index));
        }
        if (has_mask) {
            Tensor m = *attn_mask;
            if (m.dtype() == DType::Bool) {
                Tensor zeros = empty_on(scores.sizes().vec(), scores.dtype(), index);
                zeros.zero_();
                Tensor neg_inf = empty_on(scores.sizes().vec(), scores.dtype(), index);
                neg_inf.fill_(Scalar(-1e9));
                scores = scores.add(Tensor::where(m, zeros, neg_inf));
            } else {
                scores = scores.add(m.dtype() == scores.dtype() ? m : to_dtype(m, scores.dtype()));
            }
        }
        Tensor probs = scores.softmax(-1);
        Tensor dvf = probs.transpose(-2, -1).matmul(dof);
        Tensor dprobs = dof.matmul(vf.transpose(-2, -1));
        // Softmax backward: dscores = probs * (dprobs - sum(dprobs * probs, dim=-1, keepdim=True))
        Tensor sum_dp = dprobs.mul(probs).sum({-1}, true);
        Tensor dscores = probs.mul(dprobs.sub(sum_dp));
        if (has_softcap) {
            Tensor one_minus_t2 = tanh_val.mul(tanh_val).neg().add(Scalar(1.0));
            dscores = dscores.mul(one_minus_t2);
        }
        dscores = dscores.mul(Scalar(s));
        Tensor dqf = dscores.matmul(kf);
        Tensor dkf = dscores.transpose(-2, -1).matmul(qf);
        dq = upcast ? to_dtype(dqf, query.dtype()) : dqf;
        dk = upcast ? to_dtype(dkf, key.dtype()) : dkf;
        dv = upcast ? to_dtype(dvf, value.dtype()) : dvf;
    }

    if (gqa) {
        const int64_t rep = h_q / h_kv;
        const int64_t b = key.size(0), lk = key.size(2), d = key.size(3);
        dk = dk.reshape({b, h_kv, rep, lk, d}).sum({2}, false);
        dv = dv.reshape({b, h_kv, rep, lk, d}).sum({2}, false);
    }
    return {dq, dk, dv};
}

std::tuple<Tensor, Tensor> sdpa_with_lse_kernel(const Tensor& query, const Tensor& key,
                                                const Tensor& value, bool is_causal, int64_t impl) {
    (void)impl;
    const double s = 1.0 / std::sqrt(static_cast<double>(query.size(-1)));
    Tensor out, lse;
    if ((flash_sdp_enabled() || mem_efficient_sdp_enabled()) &&
        try_mudnn_flash_sdpa_fwd(query, key, value, s, is_causal, true, &out, &lse)) {
        return {out, lse};
    }
    TP_CHECK(math_sdp_enabled(),
             "MUSA SDPA (with lse): FlashAttention ineligible/disabled and math SDP disabled");
    const int index = index_of(query.device());
    const bool upcast = (query.dtype() == DType::Float16 || query.dtype() == DType::BFloat16);
    Tensor qf = upcast ? to_dtype(query, DType::Float32) : query;
    Tensor kf = upcast ? to_dtype(key, DType::Float32) : key;
    Tensor vf = upcast ? to_dtype(value, DType::Float32) : value;
    Tensor scores = qf.matmul(kf.transpose(-2, -1)).mul(Scalar(s));
    if (is_causal) {
        scores = scores.add(make_causal_bias(query.size(-2), key.size(-2), scores.dtype(), index));
    }
    Tensor max_s = Tensor::amax(scores, {-1}, true);
    Tensor shifted = scores.sub(max_s);
    Tensor exp_s = shifted.exp();
    Tensor sum_exp = exp_s.sum({-1}, true);
    Tensor lse_f = max_s.add(sum_exp.log()).squeeze(-1);
    Tensor probs = exp_s.div(sum_exp);
    Tensor out_f = probs.matmul(vf);
    return {upcast ? to_dtype(out_f, query.dtype()) : out_f,
            lse_f.dtype() == DType::Float32 ? lse_f : to_dtype(lse_f, DType::Float32)};
}

std::tuple<Tensor, Tensor, Tensor> sdpa_backward_with_lse_kernel(
    const Tensor& grad_output, const Tensor& query, const Tensor& key, const Tensor& value,
    const Tensor& output, const Tensor& logsumexp, bool is_causal, int64_t impl) {
    (void)impl;
    const double s = 1.0 / std::sqrt(static_cast<double>(query.size(-1)));
    Tensor dq, dk, dv;
    if ((flash_sdp_enabled() || mem_efficient_sdp_enabled()) &&
        try_mudnn_flash_sdpa_bwd(grad_output, query, key, value, output, logsumexp, s, is_causal,
                                 &dq, &dk, &dv)) {
        return {dq, dk, dv};
    }
    return sdpa_backward_kernel(grad_output, query, key, value, std::nullopt, 0.0, is_causal, s,
                                false, std::nullopt);
}

namespace sig = kernel_signatures;

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSALlmKernels) {
    m.impl("rms_norm", static_cast<sig::rms_norm*>(&rms_norm_kernel));
    m.impl("_fused_rms_norm", static_cast<sig::_fused_rms_norm*>(&fused_rms_norm_kernel));
    m.impl("_fused_rms_norm_backward",
           static_cast<sig::_fused_rms_norm_backward*>(&fused_rms_norm_backward_kernel));
    m.impl("rotary_embedding", static_cast<sig::rotary_embedding*>(&rotary_embedding_kernel));
    m.impl("silu_mul", static_cast<sig::silu_mul*>(&silu_mul_kernel));
    m.impl("silu_and_mul", static_cast<sig::silu_and_mul*>(&silu_and_mul_kernel));
    m.impl("scaled_dot_product_attention",
           static_cast<sig::scaled_dot_product_attention*>(&sdpa_kernel));
    m.impl("scaled_dot_product_attention_backward",
           static_cast<sig::scaled_dot_product_attention_backward*>(&sdpa_backward_kernel));
    m.impl("_scaled_dot_product_attention_with_lse",
           static_cast<sig::_scaled_dot_product_attention_with_lse*>(&sdpa_with_lse_kernel));
    m.impl("_scaled_dot_product_attention_backward_with_lse",
           static_cast<sig::_scaled_dot_product_attention_backward_with_lse*>(
               &sdpa_backward_with_lse_kernel));
}

} // namespace
} // namespace musa
} // namespace tensorplay

extern "C" {

// Variable-length FlashAttention forward via muDNN FlashVarlen:
//   q: [total_q, H, D], k: [total_k, H, D], v: [total_k, H, D]
//   cu_seqlens_q / cu_seqlens_k: [B + 1] int32
//   out: [total_q, H, D], lse: [B, H, max_seqlen_q] float32 (or [H, total_q])
int tp_musa_flash_attn_varlen_fwd(int device, int dtype_code, int64_t total_q, int64_t total_k,
                                  int64_t batch_size, int64_t num_heads, int64_t head_dim,
                                  int64_t max_seqlen_q, int64_t max_seqlen_k, double scale,
                                  int is_causal, int is_training, uintptr_t q_ptr, uintptr_t k_ptr,
                                  uintptr_t v_ptr, uintptr_t cu_q_ptr, uintptr_t cu_k_ptr,
                                  uintptr_t out_ptr, uintptr_t lse_ptr) {
    using namespace tensorplay::musa;
    const tensorplay::DType dt = (dtype_code == 2)   ? tensorplay::DType::Float16
                                 : (dtype_code == 3) ? tensorplay::DType::BFloat16
                                                     : tensorplay::DType::Float32;
    if (dt != tensorplay::DType::Float16 && dt != tensorplay::DType::BFloat16) return -1;
    mudnnHandle_t hdl = handle(device);
    if (hdl == nullptr) return -1;

    TensorDesc qd({total_q, num_heads, head_dim}, dt);
    TensorDesc kd({total_k, num_heads, head_dim}, dt);
    TensorDesc vd({total_k, num_heads, head_dim}, dt);
    TensorDesc od({total_q, num_heads, head_dim}, dt);
    TensorDesc lsed({batch_size, num_heads, max_seqlen_q}, tensorplay::DType::Float32);
    TensorDesc cuqd({batch_size + 1}, tensorplay::DType::Int32);
    TensorDesc cukd({batch_size + 1}, tensorplay::DType::Int32);
    EmptyMudnnDesc empty_mask, empty_drop;
    if (!qd || !kd || !vd || !od || !lsed || !cuqd || !cukd || !empty_mask.valid() ||
        !empty_drop.valid()) {
        return -1;
    }

    mudnnScaledDotProductAttentionDescriptor_t desc = nullptr;
    if (!ok(mudnnCreateScaledDotProductAttentionDescriptor(&desc))) return -1;
    const mudnnStatus_t cfg = mudnnSetScaledDotProductAttentionVarlenDescriptor(
        desc, MUDNN_DEFAULT_MATH, static_cast<int>(num_heads * head_dim),
        static_cast<int>(batch_size), static_cast<int>(num_heads), scale, /*usePadMask=*/false,
        is_training != 0, is_causal != 0, /*isDeterministic=*/false,
        static_cast<int>(max_seqlen_q), static_cast<int>(max_seqlen_k));
    if (!ok(cfg)) {
        mudnnDestroyScaledDotProductAttentionDescriptor(desc);
        return -1;
    }

    DeviceGuard guard(device);
    const mudnnStatus_t st = mudnnScaledDotProductAttentionFlashVarlenForward(
        hdl, lsed.get(), reinterpret_cast<const void*>(lse_ptr), qd.get(),
        reinterpret_cast<const void*>(q_ptr), kd.get(), reinterpret_cast<const void*>(k_ptr),
        vd.get(), reinterpret_cast<const void*>(v_ptr), empty_mask.get(), nullptr, cuqd.get(),
        reinterpret_cast<const void*>(cu_q_ptr), cukd.get(),
        reinterpret_cast<const void*>(cu_k_ptr), desc, empty_drop.get(), nullptr, od.get(),
        reinterpret_cast<void*>(out_ptr));
    mudnnDestroyScaledDotProductAttentionDescriptor(desc);
    return ok(st) ? 0 : -1;
}

int tp_musa_flash_attn_varlen_bwd(int device, int dtype_code, int64_t total_q, int64_t total_k,
                                  int64_t batch_size, int64_t num_heads, int64_t head_dim,
                                  int64_t max_seqlen_q, int64_t max_seqlen_k, double scale,
                                  int is_causal, uintptr_t dout_ptr, uintptr_t q_ptr,
                                  uintptr_t k_ptr, uintptr_t v_ptr, uintptr_t out_ptr,
                                  uintptr_t lse_ptr, uintptr_t cu_q_ptr, uintptr_t cu_k_ptr,
                                  uintptr_t dq_ptr, uintptr_t dk_ptr, uintptr_t dv_ptr) {
    using namespace tensorplay::musa;
    const tensorplay::DType dt = (dtype_code == 2)   ? tensorplay::DType::Float16
                                 : (dtype_code == 3) ? tensorplay::DType::BFloat16
                                                     : tensorplay::DType::Float32;
    if (dt != tensorplay::DType::Float16 && dt != tensorplay::DType::BFloat16) return -1;
    mudnnHandle_t hdl = handle(device);
    if (hdl == nullptr) return -1;

    TensorDesc dod({total_q, num_heads, head_dim}, dt);
    TensorDesc qd({total_q, num_heads, head_dim}, dt);
    TensorDesc kd({total_k, num_heads, head_dim}, dt);
    TensorDesc vd({total_k, num_heads, head_dim}, dt);
    TensorDesc od({total_q, num_heads, head_dim}, dt);
    TensorDesc lsed({batch_size, num_heads, max_seqlen_q}, tensorplay::DType::Float32);
    TensorDesc cuqd({batch_size + 1}, tensorplay::DType::Int32);
    TensorDesc cukd({batch_size + 1}, tensorplay::DType::Int32);
    TensorDesc dqd({total_q, num_heads, head_dim}, dt);
    TensorDesc dkd({total_k, num_heads, head_dim}, dt);
    TensorDesc dvd({total_k, num_heads, head_dim}, dt);
    EmptyMudnnDesc empty_mask, empty_drop;
    if (!dod || !qd || !kd || !vd || !od || !lsed || !cuqd || !cukd || !dqd || !dkd || !dvd ||
        !empty_mask.valid() || !empty_drop.valid()) {
        return -1;
    }

    mudnnScaledDotProductAttentionDescriptor_t desc = nullptr;
    if (!ok(mudnnCreateScaledDotProductAttentionDescriptor(&desc))) return -1;
    const mudnnStatus_t cfg = mudnnSetScaledDotProductAttentionVarlenDescriptor(
        desc, MUDNN_DEFAULT_MATH, static_cast<int>(num_heads * head_dim),
        static_cast<int>(batch_size), static_cast<int>(num_heads), scale, /*usePadMask=*/false,
        /*isTraining=*/true, is_causal != 0, /*isDeterministic=*/false,
        static_cast<int>(max_seqlen_q), static_cast<int>(max_seqlen_k));
    if (!ok(cfg)) {
        mudnnDestroyScaledDotProductAttentionDescriptor(desc);
        return -1;
    }

    DeviceGuard guard(device);
    size_t ws_bytes = 0;
    const mudnnStatus_t wst = mudnnScaledDotProductAttentionFlashVarlenBackwardGetWorkspaceSize(
        hdl, desc, dod.get(), qd.get(), kd.get(), vd.get(), empty_mask.get(), od.get(), lsed.get(),
        empty_drop.get(), cuqd.get(), cukd.get(), dqd.get(), dkd.get(), dvd.get(), &ws_bytes);
    if (!ok(wst)) {
        mudnnDestroyScaledDotProductAttentionDescriptor(desc);
        return -1;
    }
    Workspace ws(std::max<size_t>(ws_bytes, 16), device);
    const mudnnStatus_t st = mudnnScaledDotProductAttentionFlashVarlenBackward(
        hdl, dod.get(), reinterpret_cast<const void*>(dout_ptr), qd.get(),
        reinterpret_cast<const void*>(q_ptr), kd.get(), reinterpret_cast<const void*>(k_ptr),
        vd.get(), reinterpret_cast<const void*>(v_ptr), empty_mask.get(), nullptr, od.get(),
        reinterpret_cast<const void*>(out_ptr), lsed.get(),
        reinterpret_cast<const void*>(lse_ptr), empty_drop.get(), nullptr, cuqd.get(),
        reinterpret_cast<const void*>(cu_q_ptr), cukd.get(),
        reinterpret_cast<const void*>(cu_k_ptr), desc, dqd.get(),
        reinterpret_cast<void*>(dq_ptr), dkd.get(), reinterpret_cast<void*>(dk_ptr), dvd.get(),
        reinterpret_cast<void*>(dv_ptr), ws.get(), ws.size());
    mudnnDestroyScaledDotProductAttentionDescriptor(desc);
    return ok(st) ? 0 : -1;
}

} // extern "C"
