// LLM kernels on MUSA: fused RMSNorm (forward + backward), RoPE, and
// Scaled Dot-Product Attention (muDNN FlashAttention fast path + on-device
// batched GEMM/softmax fallback).

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

#include <mudnn.h>
#include <mudnn_adv.h>

#include "Dispatcher.h"
#include "GradMode.h"
#include "Mudnn.h"
#include "MusaKernels.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

namespace {

// ---------------------------------------------------------------------------
// Fused RMSNorm
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> run_rms_norm_fwd(const Tensor& input,
                                            const std::vector<int64_t>& normalized_shape,
                                            const std::optional<Tensor>& weight,
                                            std::optional<double> eps, bool need_rstd) {
    const int index = index_of(input.device());
    int64_t cols = 1;
    for (int64_t d : normalized_shape) cols *= d;
    const int64_t rows = cols > 0 ? input.numel() / cols : 0;

    Tensor x = contiguous_on_device(input);
    Tensor y = empty_on(x.sizes().vec(), x.dtype(), index);
    Tensor rstd;
    if (need_rstd) {
        std::vector<int64_t> rstd_shape;
        const int64_t lead = input.dim() - static_cast<int64_t>(normalized_shape.size());
        rstd_shape.reserve(static_cast<size_t>(input.dim()));
        for (int64_t i = 0; i < lead; ++i) rstd_shape.push_back(input.size(i));
        for (size_t i = 0; i < normalized_shape.size(); ++i) rstd_shape.push_back(1);
        rstd = empty_on(rstd_shape, DType::Float32, index);
    }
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
                                      y.data_ptr(), need_rstd ? rstd.data_ptr<float>() : nullptr,
                                      *code, rows, cols, eps_f, stream(index)),
                 "rms_norm");
    return {y, rstd};
}

std::tuple<Tensor, Tensor> fused_rms_norm_kernel(const Tensor& input,
                                                 const std::vector<int64_t>& normalized_shape,
                                                 const std::optional<Tensor>& weight,
                                                 std::optional<double> eps) {
    return run_rms_norm_fwd(input, normalized_shape, weight, eps, /*need_rstd=*/true);
}

Tensor rms_norm_kernel(const Tensor& input, const std::vector<int64_t>& normalized_shape,
                       const std::optional<Tensor>& weight, std::optional<double> eps) {
    return std::get<0>(run_rms_norm_fwd(input, normalized_shape, weight, eps, /*need_rstd=*/false));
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

std::tuple<Tensor, Tensor> fused_rope_kernel(const Tensor& query, const Tensor& key,
                                             const Tensor& cos_t, const Tensor& sin_t,
                                             int64_t position_offset) {
    return {rotary_embedding_kernel(query, cos_t, sin_t, position_offset),
            rotary_embedding_kernel(key, cos_t, sin_t, position_offset)};
}

Tensor run_rope_neox(const Tensor& input, const Tensor& cos_t, const Tensor& sin_t,
                     bool negate_sin, const char* op_name) {
    TP_CHECK(input.dim() == 4, op_name, ": input must be 4D [batch, heads, tokens, width]");
    TP_CHECK((input.size(3) % 2) == 0, op_name, ": head width must be even");
    const int index = index_of(input.device());
    Tensor x = contiguous_on_device(input);
    Tensor c = contiguous_on_device(cos_t);
    Tensor s = contiguous_on_device(sin_t);
    const int64_t B = x.size(0), H = x.size(1), T = x.size(2), half_dim = x.size(3) / 2;
    TP_CHECK(c.dim() == 3 && s.dim() == 3 && c.size(0) == B && c.size(1) == T &&
                 c.size(2) == half_dim && s.sizes().vec() == c.sizes().vec(),
             op_name, ": cos and sin must have shape [batch, tokens, width/2]");
    Tensor out = empty_on(x.sizes().vec(), x.dtype(), index);
    if (out.numel() == 0) return out;
    const auto xcode = dtype_code(x.dtype());
    const auto ccode = dtype_code(c.dtype());
    TP_CHECK(xcode.has_value() && ccode.has_value(), op_name, ": unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_rope_neox(x.data_ptr(), c.data_ptr(), s.data_ptr(), out.data_ptr(),
                                   *xcode, *ccode, B, H, T, half_dim, negate_sin ? 1 : 0,
                                   stream(index)),
                 op_name);
    return out;
}

Tensor fused_rope_neox_kernel(const Tensor& input, const Tensor& cos_t, const Tensor& sin_t) {
    return run_rope_neox(input, cos_t, sin_t, false, "_fused_rope_neox");
}

Tensor fused_rope_neox_backward_kernel(const Tensor& grad_out, const Tensor& input,
                                       const Tensor& cos_t, const Tensor& sin_t) {
    (void)input;
    return run_rope_neox(grad_out, cos_t, sin_t, true, "_fused_rope_neox_backward");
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

std::tuple<Tensor, Tensor> silu_mul_backward_kernel(const Tensor& grad, const Tensor& gate,
                                                    const Tensor& up) {
    TP_CHECK(gate.sizes().vec() == up.sizes().vec() && grad.sizes().vec() == gate.sizes().vec(),
             "silu_mul_backward: grad, gate, and up must have the same shape");
    const int index = index_of(gate.device());
    Tensor g = contiguous_on_device(gate);
    Tensor u = contiguous_on_device(up.dtype() == g.dtype() ? up : to_dtype(up, g.dtype()));
    Tensor dy = contiguous_on_device(grad.dtype() == g.dtype() ? grad : to_dtype(grad, g.dtype()));
    Tensor dg = empty_on(g.sizes().vec(), g.dtype(), index);
    Tensor du = empty_on(g.sizes().vec(), g.dtype(), index);
    if (dg.numel() == 0) return {dg, du};
    const auto code = dtype_code(g.dtype());
    TP_CHECK(code.has_value(), "MUSA silu_mul_backward: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_swiglu_bwd(dy.data_ptr(), g.data_ptr(), u.data_ptr(), dg.data_ptr(),
                                    du.data_ptr(), *code, dg.numel(), stream(index)),
                 "silu_mul_backward");
    return {dg, du};
}

Tensor silu_and_mul_backward_kernel(const Tensor& grad, const Tensor& input) {
    TP_CHECK(input.dim() >= 1 && (input.size(-1) % 2 == 0),
             "silu_and_mul_backward requires even last dimension");
    const int index = index_of(input.device());
    Tensor x = contiguous_on_device(input);
    Tensor dy = contiguous_on_device(grad.dtype() == x.dtype() ? grad : to_dtype(grad, x.dtype()));
    Tensor grad_in = empty_on(x.sizes().vec(), x.dtype(), index);
    if (grad_in.numel() == 0) return grad_in;
    const int64_t d = x.size(-1) / 2;
    const int64_t rows = grad_in.numel() / (2 * d);
    const auto code = dtype_code(x.dtype());
    TP_CHECK(code.has_value(), "MUSA silu_and_mul_backward: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_silu_and_mul_bwd(dy.data_ptr(), x.data_ptr(), grad_in.data_ptr(), *code,
                                          rows, d, stream(index)),
                 "silu_and_mul_backward");
    return grad_in;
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

// Per-device cache for whether muDNN FlashAttention natively accepts H_kv != H_q
// (0 = unknown, 1 = yes, -1 = no).
constexpr int kMaxSdpDevices = 64;
std::array<std::atomic<int>, kMaxSdpDevices> g_mudnn_gqa_supported{};

// Lightweight 4-slot thread-local cache handing (out, lse) from sdpa_kernel to
// the immediately following sdpa_backward_kernel when GradMode is active and
// inputs require grad.  Entries are popped on backward and cleared on
// empty_cache(), so no GPU memory is leaked or held during inference.
struct SdpaSavedEntry {
    int device = -1;
    const void* q_ptr = nullptr;
    const void* k_ptr = nullptr;
    const void* v_ptr = nullptr;
    uint32_t q_ver = 0;
    uint32_t k_ver = 0;
    uint32_t v_ver = 0;
    int64_t b = 0, hq = 0, hkv = 0, lq = 0, lk = 0, d = 0;
    DType dtype = DType::Undefined;
    double scale = 0.0;
    bool is_causal = false;
    bool enable_gqa = false;
    Tensor out;
    Tensor lse;
};

struct SdpaLseRing {
    static constexpr size_t kSlots = 4;
    std::array<SdpaSavedEntry, kSlots> slots{};
    size_t next = 0;
};

SdpaLseRing& sdpa_lse_ring() {
    thread_local SdpaLseRing ring;
    return ring;
}

void save_sdpa_for_bwd(int device, const Tensor& q, const Tensor& k, const Tensor& v,
                       double scale, bool is_causal, bool enable_gqa, const Tensor& out,
                       const Tensor& lse) {
    auto& ring = sdpa_lse_ring();
    auto& slot = ring.slots[ring.next % SdpaLseRing::kSlots];
    ring.next = (ring.next + 1) % SdpaLseRing::kSlots;
    slot.device = device;
    slot.q_ptr = q.data_ptr();
    slot.k_ptr = k.data_ptr();
    slot.v_ptr = v.data_ptr();
    slot.q_ver = q._version();
    slot.k_ver = k._version();
    slot.v_ver = v._version();
    slot.b = q.size(0);
    slot.hq = q.size(1);
    slot.hkv = k.size(1);
    slot.lq = q.size(2);
    slot.lk = k.size(2);
    slot.d = q.size(3);
    slot.dtype = q.dtype();
    slot.scale = scale;
    slot.is_causal = is_causal;
    slot.enable_gqa = enable_gqa;
    slot.out = out;
    slot.lse = lse;
}

bool pop_sdpa_for_bwd(int device, const Tensor& q, const Tensor& k, const Tensor& v, double scale,
                      bool is_causal, bool enable_gqa, Tensor* out, Tensor* lse) {
    auto& ring = sdpa_lse_ring();
    const void* qp = q.data_ptr();
    const void* kp = k.data_ptr();
    const void* vp = v.data_ptr();
    const uint32_t qv = q._version();
    const uint32_t kv = k._version();
    const uint32_t vv = v._version();
    for (auto& slot : ring.slots) {
        if (slot.out.defined() && slot.device == device && slot.q_ptr == qp && slot.k_ptr == kp &&
            slot.v_ptr == vp && slot.q_ver == qv && slot.k_ver == kv && slot.v_ver == vv &&
            slot.b == q.size(0) && slot.hq == q.size(1) && slot.hkv == k.size(1) &&
            slot.lq == q.size(2) && slot.lk == k.size(2) && slot.d == q.size(3) &&
            slot.dtype == q.dtype() && slot.scale == scale && slot.is_causal == is_causal &&
            slot.enable_gqa == enable_gqa) {
            *out = std::move(slot.out);
            *lse = std::move(slot.lse);
            slot = SdpaSavedEntry{};
            return true;
        }
    }
    return false;
}

Tensor repeat_kv_for_gqa(const Tensor& kv, int64_t h_q) {
    const int64_t h_kv = kv.size(1);
    if (h_kv == h_q) return kv;
    TP_CHECK(h_q % h_kv == 0, "GQA requires num_q_heads divisible by num_kv_heads");
    const int64_t rep = h_q / h_kv;
    const int64_t b = kv.size(0), l = kv.size(2), d = kv.size(3);
    const int index = index_of(kv.device());
    const auto code = dtype_code(kv.dtype());
    if (code && (kv.dtype() == DType::Float32 || kv.dtype() == DType::Float16 ||
                 kv.dtype() == DType::BFloat16 || kv.dtype() == DType::Float64)) {
        Tensor src = contiguous_on_device(kv);
        Tensor out = empty_on({b, h_q, l, d}, kv.dtype(), index);
        if (out.numel() > 0) {
            DeviceGuard guard(index);
            check_launch(tp_musa_repeat_kv(src.data_ptr(), out.data_ptr(), *code, b, h_kv, rep, l,
                                           d, stream(index)),
                         "repeat_kv");
        }
        return out;
    }
    return contiguous_on_device(
        kv.unsqueeze(2).expand({b, h_kv, rep, l, d}).reshape({b, h_q, l, d}));
}

std::optional<Tensor> try_gqa_decode_attn(const Tensor& q, const Tensor& k, const Tensor& v,
                                          double scale) {
    if (q.dim() != 4 || k.dim() != 4 || v.dim() != 4) return std::nullopt;
    if (q.size(2) != 1) return std::nullopt;
    const DType dt = q.dtype();
    if (dt != DType::Float16 && dt != DType::BFloat16 && dt != DType::Float32) return std::nullopt;
    if (k.dtype() != dt || v.dtype() != dt) return std::nullopt;
    const int64_t b = q.size(0), h_q = q.size(1), d = q.size(3);
    const int64_t h_kv = k.size(1), skv = k.size(2);
    if (k.size(0) != b || k.size(3) != d || v.size(0) != b || v.size(1) != h_kv ||
        v.size(2) != skv || v.size(3) != d) {
        return std::nullopt;
    }
    if (b <= 0 || h_q <= 0 || h_kv <= 0 || skv <= 0 || (h_q % h_kv) != 0) return std::nullopt;
    if (d <= 0 || d > 256 || (d % 8) != 0) return std::nullopt;
    const auto code = dtype_code(dt);
    if (!code) return std::nullopt;

    const int index = index_of(q.device());
    Tensor qc = contiguous_on_device(q);
    Tensor kc = contiguous_on_device(k);
    Tensor vc = contiguous_on_device(v);
    Tensor out = empty_on({b, h_q, 1, d}, dt, index);

    int num_splits = 1;
    if (skv >= 128) {
        const int max_by_len = static_cast<int>(skv / 64);
        const int target = static_cast<int>((1024 + b * h_kv - 1) / (b * h_kv));
        num_splits = std::max(1, std::min(std::min(target, max_by_len), 32));
    }
    const int64_t slots = b * h_q * num_splits;
    const int64_t o_floats = slots * d;
    const int64_t total_floats = o_floats + 2 * slots;
    Tensor ws = empty_on({total_floats}, DType::Float32, index);
    float* ws_base = ws.data_ptr<float>();
    float* partial_m = ws_base + o_floats;
    float* partial_l = partial_m + slots;

    DeviceGuard guard(index);
    const int rc = tp_musa_gqa_decode_attn(
        qc.data_ptr(), kc.data_ptr(), vc.data_ptr(), out.data_ptr(), ws_base, partial_m, partial_l,
        *code, b, h_q, h_kv, skv, d, num_splits, static_cast<float>(scale), stream(index));
    if (rc != 0) return std::nullopt;
    return out;
}

bool try_mudnn_flash_sdpa_fwd(const Tensor& q, const Tensor& k, const Tensor& v, double scale,
                              bool is_causal, bool is_training, Tensor* out, Tensor* lse) {
    if (q.dim() != 4 || k.dim() != 4 || v.dim() != 4) return false;
    if (q.dtype() != DType::Float16 && q.dtype() != DType::BFloat16) return false;
    if (k.dtype() != q.dtype() || v.dtype() != q.dtype()) return false;
    const int64_t b = q.size(0), h = q.size(1), lq = q.size(2), d = q.size(3);
    const int64_t h_kv = k.size(1), lk = k.size(2);
    if (k.size(0) != b || h_kv <= 0 || (h % h_kv) != 0 || k.size(3) != d) return false;
    if (v.size(0) != b || v.size(1) != h_kv || v.size(2) != lk || v.size(3) != d) return false;
    if (d > 256 || (d % 8) != 0 || b == 0 || h == 0 || lq == 0 || lk == 0) return false;

    const int index = index_of(q.device());
    if (h_kv != h && index >= 0 && index < kMaxSdpDevices &&
        g_mudnn_gqa_supported[static_cast<size_t>(index)].load(std::memory_order_relaxed) < 0) {
        return false;
    }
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
    if (!ok(st)) {
        if (h_kv != h && index >= 0 && index < kMaxSdpDevices) {
            g_mudnn_gqa_supported[static_cast<size_t>(index)].store(-1, std::memory_order_relaxed);
        }
        return false;
    }
    if (h_kv != h && index >= 0 && index < kMaxSdpDevices) {
        g_mudnn_gqa_supported[static_cast<size_t>(index)].store(1, std::memory_order_relaxed);
    }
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
    const bool has_mask = attn_mask.has_value() && attn_mask->defined();
    const bool has_softcap = softcap.has_value() && *softcap > 0.0;
    const bool gqa_needed =
        enable_gqa && query.dim() == 4 && key.dim() == 4 && query.size(1) != key.size(1);
    const bool save_for_bwd =
        GradMode::is_enabled() && (query.requires_grad() || key.requires_grad() ||
                                   value.requires_grad());

    if (!has_mask && !has_softcap && dropout_p == 0.0 &&
        (flash_sdp_enabled() || mem_efficient_sdp_enabled())) {
        // Fast Split-KV GQA-grouped FlashDecoding path for single-token decode (Lq == 1).
        if (!is_causal && !save_for_bwd && query.dim() == 4 && query.size(2) == 1 &&
            (enable_gqa || query.size(1) == key.size(1))) {
            if (auto dec = try_gqa_decode_attn(query, key, value, s)) {
                return *dec;
            }
        }
        // Try native muDNN FlashAttention directly (supports GQA natively when driver allows).
        if (!gqa_needed || !save_for_bwd) {
            Tensor out, lse;
            if (try_mudnn_flash_sdpa_fwd(query, key, value, s, is_causal, save_for_bwd, &out,
                                         &lse)) {
                if (save_for_bwd) {
                    save_sdpa_for_bwd(index_of(query.device()), query, key, value, s, is_causal,
                                      enable_gqa, out, lse);
                }
                return out;
            }
        }
        // Fallback for GQA when muDNN requires H_kv == H_q: 128-bit coalesced repeat_kv + Flash.
        if (gqa_needed) {
            Tensor k_eff = repeat_kv_for_gqa(key, query.size(1));
            Tensor v_eff = repeat_kv_for_gqa(value, query.size(1));
            Tensor out, lse;
            if (try_mudnn_flash_sdpa_fwd(query, k_eff, v_eff, s, is_causal, save_for_bwd, &out,
                                         &lse)) {
                if (save_for_bwd) {
                    save_sdpa_for_bwd(index_of(query.device()), query, key, value, s, is_causal,
                                      enable_gqa, out, lse);
                }
                return out;
            }
            TP_CHECK(math_sdp_enabled(),
                     "MUSA SDPA: FlashAttention was ineligible or disabled and math SDP is disabled");
            return math_sdpa_fwd(query, k_eff, v_eff, attn_mask, dropout_p, is_causal, s, softcap);
        }
    }
    Tensor k_eff = gqa_needed ? repeat_kv_for_gqa(key, query.size(1)) : key;
    Tensor v_eff = gqa_needed ? repeat_kv_for_gqa(value, query.size(1)) : value;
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
        const bool have_cached =
            pop_sdpa_for_bwd(index_of(query.device()), query, key, value, s, is_causal, enable_gqa,
                             &out, &lse);
        if ((have_cached ||
             try_mudnn_flash_sdpa_fwd(query, k_eff, v_eff, s, is_causal, true, &out, &lse)) &&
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
    m.impl("fused_rope", static_cast<sig::fused_rope*>(&fused_rope_kernel));
    m.impl("_fused_rope_neox", static_cast<sig::_fused_rope_neox*>(&fused_rope_neox_kernel));
    m.impl("_fused_rope_neox_backward",
           static_cast<sig::_fused_rope_neox_backward*>(&fused_rope_neox_backward_kernel));
    m.impl("silu_mul", static_cast<sig::silu_mul*>(&silu_mul_kernel));
    m.impl("silu_mul_backward", static_cast<sig::silu_mul_backward*>(&silu_mul_backward_kernel));
    m.impl("silu_and_mul", static_cast<sig::silu_and_mul*>(&silu_and_mul_kernel));
    m.impl("silu_and_mul_backward",
           static_cast<sig::silu_and_mul_backward*>(&silu_and_mul_backward_kernel));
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

// Non-owning device tensor view over a raw GPU pointer (zero copy, zero free).
Tensor wrap_device_view(uintptr_t ptr, const std::vector<int64_t>& sizes, DType dtype,
                        int device) {
    int64_t numel = 1;
    for (int64_t d : sizes) numel *= d;
    const size_t nbytes = static_cast<size_t>(numel) * elementSize(dtype);
    DataPtr dp(reinterpret_cast<void*>(ptr), nullptr, &deleteNothing,
               Device(DeviceType::PrivateUse1, device));
    Storage st(std::move(dp), nbytes, allocator(), /*resizable=*/false);
    return Tensor(std::move(st), sizes, dtype);
}

// Per-device cache for whether muDNN FlashVarlen is supported (0 = unknown, 1 = yes, -1 = no).
constexpr int kMaxVarlenDevices = 64;
std::array<std::atomic<int>, kMaxVarlenDevices> g_mudnn_varlen_supported{};

// On-GPU per-sequence FlashAttention forward fallback when muDNN FlashVarlen
// returns NOT_SUPPORTED (e.g. muDNN 3.4 on MTT S4000 mp_22).  All compute runs
// natively on GPU via muDNN FlashAttention / on-GPU SDPA — zero host fallback.
int varlen_per_seq_fwd_gpu(int device, DType dt, int64_t total_q, int64_t total_k,
                           int64_t batch_size, int64_t num_heads, int64_t head_dim,
                           int64_t max_seqlen_q, double scale, bool is_causal, bool is_training,
                           uintptr_t q_ptr, uintptr_t k_ptr, uintptr_t v_ptr, uintptr_t cu_q_ptr,
                           uintptr_t cu_k_ptr, uintptr_t out_ptr, uintptr_t lse_ptr) {
    try {
        if (batch_size <= 0 || total_q <= 0) return 0;
        std::vector<int32_t> h_cu_q(static_cast<size_t>(batch_size + 1), 0);
        std::vector<int32_t> h_cu_k(static_cast<size_t>(batch_size + 1), 0);
        copy_to_host(h_cu_q.data(), reinterpret_cast<const void*>(cu_q_ptr),
                     h_cu_q.size() * sizeof(int32_t), device, false);
        copy_to_host(h_cu_k.data(), reinterpret_cast<const void*>(cu_k_ptr),
                     h_cu_k.size() * sizeof(int32_t), device, false);

        Tensor q_view = wrap_device_view(q_ptr, {total_q, num_heads, head_dim}, dt, device);
        Tensor k_view = wrap_device_view(k_ptr, {total_k, num_heads, head_dim}, dt, device);
        Tensor v_view = wrap_device_view(v_ptr, {total_k, num_heads, head_dim}, dt, device);
        Tensor out_view = wrap_device_view(out_ptr, {total_q, num_heads, head_dim}, dt, device);
        Tensor lse_view =
            lse_ptr ? wrap_device_view(lse_ptr, {batch_size, num_heads, max_seqlen_q},
                                       DType::Float32, device)
                    : Tensor();

        for (int64_t b = 0; b < batch_size; ++b) {
            const int64_t qs = h_cu_q[static_cast<size_t>(b)];
            const int64_t qe = h_cu_q[static_cast<size_t>(b + 1)];
            const int64_t ks = h_cu_k[static_cast<size_t>(b)];
            const int64_t ke = h_cu_k[static_cast<size_t>(b + 1)];
            const int64_t lq = qe - qs;
            const int64_t lk = ke - ks;
            if (lq <= 0) continue;
            Tensor out_slice = out_view.narrow(0, qs, lq);
            if (lk <= 0) {
                out_slice.zero_();
                continue;
            }
            Tensor qb = q_view.narrow(0, qs, lq).transpose(0, 1).unsqueeze(0);
            Tensor kb = k_view.narrow(0, ks, lk).transpose(0, 1).unsqueeze(0);
            Tensor vb = v_view.narrow(0, ks, lk).transpose(0, 1).unsqueeze(0);

            Tensor ob, lseb;
            bool ok_flash =
                (flash_sdp_enabled() || mem_efficient_sdp_enabled()) &&
                try_mudnn_flash_sdpa_fwd(qb, kb, vb, scale, is_causal, is_training, &ob, &lseb);
            if (!ok_flash) {
                const bool upcast = (dt == DType::Float16 || dt == DType::BFloat16);
                Tensor qf = upcast ? to_dtype(qb, DType::Float32) : qb;
                Tensor kf = upcast ? to_dtype(kb, DType::Float32) : kb;
                Tensor vf = upcast ? to_dtype(vb, DType::Float32) : vb;
                Tensor scores = qf.matmul(kf.transpose(-2, -1)).mul(Scalar(scale));
                if (is_causal) {
                    scores = scores.add(make_causal_bias(lq, lk, scores.dtype(), device));
                }
                Tensor max_s = Tensor::amax(scores, {-1}, true);
                Tensor exp_s = scores.sub(max_s).exp();
                Tensor sum_exp = exp_s.sum({-1}, true);
                lseb = max_s.add(sum_exp.log()).squeeze(-1);
                Tensor probs = exp_s.div(sum_exp);
                Tensor out_f = probs.matmul(vf);
                ob = upcast ? to_dtype(out_f, dt) : out_f;
            }
            strided_copy(out_slice, ob.squeeze(0).transpose(0, 1));
            if (lse_view.defined() && lseb.defined()) {
                Tensor lse_dst = lse_view.select(0, b).narrow(1, 0, lq);
                Tensor lse_src = lseb.squeeze(0);
                if (lse_src.dtype() != DType::Float32) lse_src = to_dtype(lse_src, DType::Float32);
                strided_copy(lse_dst, lse_src);
            }
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

int varlen_per_seq_bwd_gpu(int device, DType dt, int64_t total_q, int64_t total_k,
                           int64_t batch_size, int64_t num_heads, int64_t head_dim,
                           int64_t max_seqlen_q, double scale, bool is_causal, uintptr_t dout_ptr,
                           uintptr_t q_ptr, uintptr_t k_ptr, uintptr_t v_ptr, uintptr_t out_ptr,
                           uintptr_t lse_ptr, uintptr_t cu_q_ptr, uintptr_t cu_k_ptr,
                           uintptr_t dq_ptr, uintptr_t dk_ptr, uintptr_t dv_ptr) {
    try {
        if (batch_size <= 0 || total_q <= 0) return 0;
        std::vector<int32_t> h_cu_q(static_cast<size_t>(batch_size + 1), 0);
        std::vector<int32_t> h_cu_k(static_cast<size_t>(batch_size + 1), 0);
        copy_to_host(h_cu_q.data(), reinterpret_cast<const void*>(cu_q_ptr),
                     h_cu_q.size() * sizeof(int32_t), device, false);
        copy_to_host(h_cu_k.data(), reinterpret_cast<const void*>(cu_k_ptr),
                     h_cu_k.size() * sizeof(int32_t), device, false);

        Tensor do_view = wrap_device_view(dout_ptr, {total_q, num_heads, head_dim}, dt, device);
        Tensor q_view = wrap_device_view(q_ptr, {total_q, num_heads, head_dim}, dt, device);
        Tensor k_view = wrap_device_view(k_ptr, {total_k, num_heads, head_dim}, dt, device);
        Tensor v_view = wrap_device_view(v_ptr, {total_k, num_heads, head_dim}, dt, device);
        Tensor out_view = wrap_device_view(out_ptr, {total_q, num_heads, head_dim}, dt, device);
        Tensor lse_view = wrap_device_view(lse_ptr, {batch_size, num_heads, max_seqlen_q},
                                           DType::Float32, device);
        Tensor dq_view = wrap_device_view(dq_ptr, {total_q, num_heads, head_dim}, dt, device);
        Tensor dk_view = wrap_device_view(dk_ptr, {total_k, num_heads, head_dim}, dt, device);
        Tensor dv_view = wrap_device_view(dv_ptr, {total_k, num_heads, head_dim}, dt, device);
        dq_view.zero_();
        dk_view.zero_();
        dv_view.zero_();

        for (int64_t b = 0; b < batch_size; ++b) {
            const int64_t qs = h_cu_q[static_cast<size_t>(b)];
            const int64_t qe = h_cu_q[static_cast<size_t>(b + 1)];
            const int64_t ks = h_cu_k[static_cast<size_t>(b)];
            const int64_t ke = h_cu_k[static_cast<size_t>(b + 1)];
            const int64_t lq = qe - qs;
            const int64_t lk = ke - ks;
            if (lq <= 0 || lk <= 0) continue;

            Tensor dob = do_view.narrow(0, qs, lq).transpose(0, 1).unsqueeze(0);
            Tensor qb = q_view.narrow(0, qs, lq).transpose(0, 1).unsqueeze(0);
            Tensor kb = k_view.narrow(0, ks, lk).transpose(0, 1).unsqueeze(0);
            Tensor vb = v_view.narrow(0, ks, lk).transpose(0, 1).unsqueeze(0);
            Tensor ob = out_view.narrow(0, qs, lq).transpose(0, 1).unsqueeze(0);
            Tensor lseb = lse_view.select(0, b).narrow(1, 0, lq).unsqueeze(0);

            Tensor dqb, dkb, dvb;
            bool ok_flash = (flash_sdp_enabled() || mem_efficient_sdp_enabled()) &&
                            try_mudnn_flash_sdpa_bwd(dob, qb, kb, vb, ob, lseb, scale, is_causal,
                                                     &dqb, &dkb, &dvb);
            if (!ok_flash) {
                std::tie(dqb, dkb, dvb) =
                    sdpa_backward_kernel(dob, qb, kb, vb, std::nullopt, 0.0, is_causal, scale,
                                         false, std::nullopt);
            }
            strided_copy(dq_view.narrow(0, qs, lq), dqb.squeeze(0).transpose(0, 1));
            strided_copy(dk_view.narrow(0, ks, lk), dkb.squeeze(0).transpose(0, 1));
            strided_copy(dv_view.narrow(0, ks, lk), dvb.squeeze(0).transpose(0, 1));
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

} // namespace

void clear_sdpa_lse_cache() {
    auto& ring = sdpa_lse_ring();
    for (auto& slot : ring.slots) slot = SdpaSavedEntry{};
    ring.next = 0;
}

} // namespace musa
} // namespace tensorplay

extern "C" {

// Variable-length FlashAttention forward: tries muDNN FlashVarlen first and
// falls back seamlessly to native on-GPU per-sequence FlashAttention when
// muDNN reports NOT_SUPPORTED on the card (e.g. muDNN 3.4 on MTT S4000).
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

    const bool try_native =
        (device >= 0 && device < kMaxVarlenDevices)
            ? (g_mudnn_varlen_supported[static_cast<size_t>(device)].load(
                   std::memory_order_relaxed) >= 0)
            : true;

    if (try_native) {
        mudnnHandle_t hdl = handle(device);
        if (hdl != nullptr) {
            TensorDesc qd({total_q, num_heads, head_dim}, dt);
            TensorDesc kd({total_k, num_heads, head_dim}, dt);
            TensorDesc vd({total_k, num_heads, head_dim}, dt);
            TensorDesc od({total_q, num_heads, head_dim}, dt);
            TensorDesc lsed({batch_size, num_heads, max_seqlen_q}, tensorplay::DType::Float32);
            TensorDesc cuqd({batch_size + 1}, tensorplay::DType::Int32);
            TensorDesc cukd({batch_size + 1}, tensorplay::DType::Int32);
            EmptyMudnnDesc empty_mask, empty_drop;
            if (qd && kd && vd && od && lsed && cuqd && cukd && empty_mask.valid() &&
                empty_drop.valid()) {
                mudnnScaledDotProductAttentionDescriptor_t desc = nullptr;
                if (ok(mudnnCreateScaledDotProductAttentionDescriptor(&desc))) {
                    const mudnnStatus_t cfg = mudnnSetScaledDotProductAttentionVarlenDescriptor(
                        desc, MUDNN_DEFAULT_MATH, static_cast<int>(num_heads * head_dim),
                        static_cast<int>(batch_size), static_cast<int>(num_heads), scale,
                        /*usePadMask=*/false, is_training != 0, is_causal != 0,
                        /*isDeterministic=*/false, static_cast<int>(max_seqlen_q),
                        static_cast<int>(max_seqlen_k));
                    if (ok(cfg)) {
                        DeviceGuard guard(device);
                        const mudnnStatus_t st = mudnnScaledDotProductAttentionFlashVarlenForward(
                            hdl, lsed.get(), reinterpret_cast<const void*>(lse_ptr), qd.get(),
                            reinterpret_cast<const void*>(q_ptr), kd.get(),
                            reinterpret_cast<const void*>(k_ptr), vd.get(),
                            reinterpret_cast<const void*>(v_ptr), empty_mask.get(), nullptr,
                            cuqd.get(), reinterpret_cast<const void*>(cu_q_ptr), cukd.get(),
                            reinterpret_cast<const void*>(cu_k_ptr), desc, empty_drop.get(),
                            nullptr, od.get(), reinterpret_cast<void*>(out_ptr));
                        mudnnDestroyScaledDotProductAttentionDescriptor(desc);
                        if (ok(st)) {
                            if (device >= 0 && device < kMaxVarlenDevices) {
                                g_mudnn_varlen_supported[static_cast<size_t>(device)].store(
                                    1, std::memory_order_relaxed);
                            }
                            return 0;
                        }
                        if (!ok(st) && device >= 0 && device < kMaxVarlenDevices) {
                            g_mudnn_varlen_supported[static_cast<size_t>(device)].store(
                                -1, std::memory_order_relaxed);
                        }
                    } else {
                        mudnnDestroyScaledDotProductAttentionDescriptor(desc);
                    }
                }
            }
        }
    }

    return varlen_per_seq_fwd_gpu(device, dt, total_q, total_k, batch_size, num_heads, head_dim,
                                  max_seqlen_q, scale, is_causal != 0, is_training != 0, q_ptr,
                                  k_ptr, v_ptr, cu_q_ptr, cu_k_ptr, out_ptr, lse_ptr);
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

    const bool try_native =
        (device >= 0 && device < kMaxVarlenDevices)
            ? (g_mudnn_varlen_supported[static_cast<size_t>(device)].load(
                   std::memory_order_relaxed) >= 0)
            : true;

    if (try_native) {
        mudnnHandle_t hdl = handle(device);
        if (hdl != nullptr) {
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
            if (dod && qd && kd && vd && od && lsed && cuqd && cukd && dqd && dkd && dvd &&
                empty_mask.valid() && empty_drop.valid()) {
                mudnnScaledDotProductAttentionDescriptor_t desc = nullptr;
                if (ok(mudnnCreateScaledDotProductAttentionDescriptor(&desc))) {
                    const mudnnStatus_t cfg = mudnnSetScaledDotProductAttentionVarlenDescriptor(
                        desc, MUDNN_DEFAULT_MATH, static_cast<int>(num_heads * head_dim),
                        static_cast<int>(batch_size), static_cast<int>(num_heads), scale,
                        /*usePadMask=*/false, /*isTraining=*/true, is_causal != 0,
                        /*isDeterministic=*/false, static_cast<int>(max_seqlen_q),
                        static_cast<int>(max_seqlen_k));
                    if (ok(cfg)) {
                        DeviceGuard guard(device);
                        size_t ws_bytes = 0;
                        const mudnnStatus_t wst =
                            mudnnScaledDotProductAttentionFlashVarlenBackwardGetWorkspaceSize(
                                hdl, desc, dod.get(), qd.get(), kd.get(), vd.get(),
                                empty_mask.get(), od.get(), lsed.get(), empty_drop.get(),
                                cuqd.get(), cukd.get(), dqd.get(), dkd.get(), dvd.get(), &ws_bytes);
                        if (ok(wst)) {
                            Workspace ws(std::max<size_t>(ws_bytes, 16), device);
                            const mudnnStatus_t st =
                                mudnnScaledDotProductAttentionFlashVarlenBackward(
                                    hdl, dod.get(), reinterpret_cast<const void*>(dout_ptr),
                                    qd.get(), reinterpret_cast<const void*>(q_ptr), kd.get(),
                                    reinterpret_cast<const void*>(k_ptr), vd.get(),
                                    reinterpret_cast<const void*>(v_ptr), empty_mask.get(), nullptr,
                                    od.get(), reinterpret_cast<const void*>(out_ptr), lsed.get(),
                                    reinterpret_cast<const void*>(lse_ptr), empty_drop.get(),
                                    nullptr, cuqd.get(), reinterpret_cast<const void*>(cu_q_ptr),
                                    cukd.get(), reinterpret_cast<const void*>(cu_k_ptr), desc,
                                    dqd.get(), reinterpret_cast<void*>(dq_ptr), dkd.get(),
                                    reinterpret_cast<void*>(dk_ptr), dvd.get(),
                                    reinterpret_cast<void*>(dv_ptr), ws.get(), ws.size());
                            mudnnDestroyScaledDotProductAttentionDescriptor(desc);
                            if (ok(st)) return 0;
                            if (!ok(st) && device >= 0 && device < kMaxVarlenDevices) {
                                g_mudnn_varlen_supported[static_cast<size_t>(device)].store(
                                    -1, std::memory_order_relaxed);
                            }
                        } else {
                            mudnnDestroyScaledDotProductAttentionDescriptor(desc);
                            if (!ok(wst) && device >= 0 && device < kMaxVarlenDevices) {
                                g_mudnn_varlen_supported[static_cast<size_t>(device)].store(
                                    -1, std::memory_order_relaxed);
                            }
                        }
                    } else {
                        mudnnDestroyScaledDotProductAttentionDescriptor(desc);
                    }
                }
            }
        }
    }

    return varlen_per_seq_bwd_gpu(device, dt, total_q, total_k, batch_size, num_heads, head_dim,
                                  max_seqlen_q, scale, is_causal != 0, dout_ptr, q_ptr, k_ptr,
                                  v_ptr, out_ptr, lse_ptr, cu_q_ptr, cu_k_ptr, dq_ptr, dk_ptr,
                                  dv_ptr);
}

} // extern "C"
