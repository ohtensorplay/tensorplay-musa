#pragma once

// Host-side helpers shared by the kernel translation units: dtype mapping,
// allocation on a MUSA device, strided copies, and the SINGLE SOURCE OF TRUTH
// for all extern "C" device kernel launcher declarations (`.mu` <-> host C++).

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "MusaAllocator.h"
#include "MusaFallbackAudit.h"
#include "MusaRuntime.h"
#include "Tensor.h"

namespace tensorplay {
namespace musa {

constexpr int kMaxMusaDims = 8;

// Dtype codes the device kernels switch on; keep in sync with kernels/device.h.
enum DCode : int {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    I32 = 3,
    I64 = 4,
    BOOL = 5,
    F64 = 6,
    I16 = 7,
    U8 = 8,
    I8 = 9,
};

// Strided operand geometry, layout-compatible with the device struct.
struct Geo {
    int nd = 1;
    int64_t n = 0;
    int64_t sizes[kMaxMusaDims] = {};
    int64_t a_stride[kMaxMusaDims] = {};
    int64_t b_stride[kMaxMusaDims] = {};
    int64_t c_stride[kMaxMusaDims] = {};
    int64_t d_stride[kMaxMusaDims] = {};
};

// Scatter geometry, layout-compatible with the device struct.
struct Scatter {
    int64_t n = 0;
    int64_t outer = 1;
    int64_t dim = 0;
    int64_t inner = 1;
    int64_t self_dim = 0;
    int64_t self_inner = 1;
    int src_scalar = 0;
};

// Pooling window geometry, layout-compatible with the device struct in
// kernels/pool.mu.  Up to three spatial axes; hidden axes carry in=out=k=1.
struct Pool {
    int sp = 2;
    int64_t n = 0;
    int64_t c = 0;
    int64_t in[3] = {1, 1, 1};
    int64_t out[3] = {1, 1, 1};
    int k[3] = {1, 1, 1};
    int s[3] = {1, 1, 1};
    int pad[3] = {0, 0, 0};
    int d[3] = {1, 1, 1};
    int mode = 0;         // 0 = maximum, 1 = average
    int adaptive = 0;
    int include_pad = 1;
    int64_t divisor = 0;  // average only; 0 means derive it
};

// N-D flip/roll/pad descriptor, layout-compatible with kernels/nn_*.mu.
struct NdInfo {
    int nd = 0;
    int64_t n = 0;
    int64_t out_sizes[kMaxMusaDims] = {};
    int64_t in_sizes[kMaxMusaDims] = {};
    int64_t in_strides[kMaxMusaDims] = {};
    int64_t pad_left[kMaxMusaDims] = {};
    int64_t shifts[kMaxMusaDims] = {};
    int flip_mask = 0;
};

// Compact shape descriptor for nonzero scatter, layout-compatible with kernels/selection.mu.
struct Shape8 {
    int nd = 0;
    int64_t sizes[kMaxMusaDims] = {};
};

std::optional<int> dtype_code(DType dtype);

// Whether the backend computes this dtype natively on device ``index``.
bool native_dtype(DType dtype, int index);

// The floating types arithmetic runs in (F32, F16, F64, and BF16 when supported).
bool native_float(DType dtype, int index);

// Allocate an uninitialised contiguous tensor on device ``index``.
Tensor empty_on(const std::vector<int64_t>& sizes, DType dtype, int index);

// Allocate an uninitialised tensor on device ``index`` with requested memory format.
Tensor empty_on_format(const std::vector<int64_t>& sizes, DType dtype, int index,
                       MemoryFormat fmt);

// ``t`` itself when contiguous, otherwise a contiguous copy on its device.
Tensor contiguous_on_device(const Tensor& t);

// Copy ``src`` into ``dst`` on one device (same dtype; either may be strided
// or broadcast in the source; supports arbitrary rank via dim coalescing).
void strided_copy(const Tensor& dst, const Tensor& src);

// ``t`` converted to ``dtype`` on its device; ``t`` itself when it already has
// that dtype.
Tensor to_dtype(const Tensor& t, DType dtype);

// True if ``t`` is densely packed in NHWC/NDHWC channels-last layout [0..numel-1].
bool is_dense_channels_last(const Tensor& t);

// Allocate a tensor with ``sizes`` and ``dtype`` on ``index``, preserving
// channels-last layout when ``ref`` is dense channels-last and sizes match.
Tensor empty_like_layout_on(const Tensor& ref, const std::vector<int64_t>& sizes, DType dtype,
                            int index);

// Broadcast shape of two operands.
std::vector<int64_t> broadcast_shape(const std::vector<int64_t>& a,
                                     const std::vector<int64_t>& b);

// Geometry for a launch whose result has ``out``'s shape; source strides are
// zero on broadcast axes.
Geo make_geo(const Tensor& a, const Tensor& b, const Tensor& out);
Geo make_cond_geo(const Tensor& cond, const Tensor& a, const Tensor& b, const Tensor& out);

// Geometry for a unary launch.
Geo make_geo(const Tensor& a, const Tensor& out);

// Broadcast geometry for a two-operand launch on a given result shape: the
// values go in ``a_stride`` and the mask/condition in ``d_stride``.
Geo make_broadcast_geo(const Tensor& values, const Tensor& mask,
                       const std::vector<int64_t>& shape);

// Check the status a kernel launcher returned.
void check_launch(int status, const char* name);

// Release any thread-local cached SDPA (out, lse) entries (called on empty_cache).
void clear_sdpa_lse_cache();

extern "C" {
// Copy / Fill / Cast (kernels/copy.mu)
int tp_musa_fill(void* dst, int dtype, double f, int64_t i, int64_t n, musaStream_t s);
int tp_musa_arange(void* dst, int dtype, double start_f, double step_f, int64_t start_i,
                   int64_t step_i, int64_t n, musaStream_t s);
int tp_musa_copy_strided(void* dst, const void* src, int dtype, Geo g, musaStream_t s);
int tp_musa_copy_bytes(void* dst, const void* src, int elem_size, Geo g, musaStream_t s);
int tp_musa_cast(void* dst, int dst_dtype, const void* src, int src_dtype, Geo g,
                 musaStream_t s);

// Elementwise Unary & Binary (kernels/elementwise_unary.mu, kernels/elementwise_binary.mu)
int tp_musa_unary(void* dst, const void* src, int dtype, int op, int64_t n, float p0, float p1,
                  musaStream_t s);
int tp_musa_binary(void* dst, const void* a, const void* b, int dtype, int op, Geo g,
                   musaStream_t s);
int tp_musa_binary_contig(void* dst, const void* a, const void* b, int dtype, int op, int64_t n,
                          musaStream_t s);
int tp_musa_binary_row_broadcast(void* dst, const void* a, const void* b, int dtype, int op,
                                 int64_t rows, int64_t cols, musaStream_t s);
int tp_musa_binary_col_broadcast(void* dst, const void* a, const void* b, int dtype, int op,
                                 int64_t rows, int64_t cols, musaStream_t s);
int tp_musa_binary_scalar(void* dst, const void* a, int dtype, int op, double sval, int64_t ival,
                          int64_t n, musaStream_t s);
int tp_musa_bitwise(void* dst, const void* a, const void* b, int dtype, int op, Geo g,
                    musaStream_t s);
int tp_musa_bitwise_scalar(void* dst, const void* a, int dtype, int op, int64_t sval, int64_t n,
                           musaStream_t s);
int tp_musa_bitwise_not(void* dst, const void* src, int dtype, int64_t n, musaStream_t s);
int tp_musa_ternary(void* dst, const void* self_ptr, const void* a, const void* b, int dtype,
                    int op, double val, Geo g, musaStream_t s);
int tp_musa_is_special(void* dst, const void* src, int dtype, int kind, int64_t n, musaStream_t s);
int tp_musa_nan_to_num(void* dst, const void* src, int dtype, double nan_v, double pos_v,
                       double neg_v, int64_t n, musaStream_t s);
int tp_musa_swiglu_fwd(const void* gate, const void* up, void* out, int dtype, int64_t n,
                       musaStream_t s);
int tp_musa_swiglu_bwd(const void* grad, const void* gate, const void* up, void* dgate, void* dup,
                       int dtype, int64_t n, musaStream_t s);
int tp_musa_logit_bwd(const void* dy, const void* x, void* dx, int dtype, int64_t n, float eps,
                      musaStream_t s);
int tp_musa_affine(void* dst, const void* src, int dtype, double alpha, double beta, int64_t n,
                   musaStream_t s);
int tp_musa_compare(void* dst, const void* a, const void* b, int dtype, int op, Geo g,
                    musaStream_t s);
int tp_musa_compare_scalar(void* dst, const void* src, int dtype, int op, double value,
                           int64_t ivalue, int64_t n, musaStream_t s);
int tp_musa_logical(void* dst, const void* a, const void* b, int dtype, int op, Geo g,
                    musaStream_t s);
int tp_musa_where(void* dst, const void* cond, const void* a, const void* b, int dtype, Geo g,
                  musaStream_t s);
int tp_musa_index_select(void* dst, const void* src, const void* index, int dtype,
                         int idx_dtype, int dim, int64_t wrap, Geo g, musaStream_t s);
int tp_musa_gather(void* dst, const void* src, const void* index, int dtype, int idx_dtype,
                   int dim, Geo g, musaStream_t s);
int tp_musa_masked_count(const void* mask, Geo g, void* counts, void* offsets, void* total,
                         musaStream_t s);
int tp_musa_masked_select(void* dst, const void* src, const void* mask, int dtype, Geo g,
                          const void* offsets, musaStream_t s);
int tp_musa_masked_scatter(void* dst, const void* src, const void* mask, int dtype, Geo g,
                           const void* offsets, musaStream_t s);

// Scatter / Index (kernels/scatter.mu)
int tp_musa_scatter(void* dst, const void* src, const void* index, int dtype, int idx_dtype,
                    int add, Scatter sc, musaStream_t s);
int tp_musa_index_dim(void* dst, const void* src, const void* index, int dtype, int idx_dtype,
                      int mode, Scatter sc, double f, int64_t iv, musaStream_t s);

// Reductions & Norms (kernels/reduce.mu)
int tp_musa_reduce_all(const void* src, void* dst, void* workspace, int dtype, int acc,
                       int64_t n, int op, musaStream_t s);
int tp_musa_reduce_dim(const void* src, void* dst, int dtype, int acc, int64_t outer,
                       int64_t reduce, int64_t inner, int op, musaStream_t s);
int tp_musa_reduce_all_int(const void* src, void* dst, void* workspace, int src_dtype,
                           int dst_dtype, int64_t n, int op, musaStream_t s);
int tp_musa_reduce_dim_int(const void* src, void* dst, int src_dtype, int dst_dtype, int64_t outer,
                           int64_t reduce, int64_t inner, int op, musaStream_t s);
int tp_musa_row_stats(const void* src, void* mean, void* invstd, void* var, int dtype,
                      int64_t rows, int64_t count, float eps, musaStream_t s);
int tp_musa_layer_norm_fwd(const void* x, const void* w, const void* b, void* y, float* mean,
                           float* rstd, int dtype, int param_dtype, int64_t rows, int64_t cols,
                           float eps, musaStream_t s);
int tp_musa_layer_norm_bwd(const void* dy, const void* x, const float* mean, const float* rstd,
                           const void* w, void* dx, float* dw_f32, float* db_f32, int dtype,
                           int param_dtype, int64_t rows, int64_t cols, int need_dx, int need_dw,
                           int need_db, musaStream_t s);
int tp_musa_channel_stats(const void* src, void* mean, void* invstd, void* var, int dtype,
                          int64_t n, int64_t c, int64_t spatial, float eps, musaStream_t st);
int tp_musa_channel_sums(const void* dy, const void* x, const float* mean, void* sum_dy,
                         void* sum_dyx, int dtype, int64_t n, int64_t c, int64_t spatial,
                         musaStream_t st);
int tp_musa_softmax(const void* src, void* dst, int dtype, int64_t rows, int64_t cols, int log,
                    musaStream_t s);
int tp_musa_softmax_dim(const void* src, void* dst, int dtype, int64_t outer, int64_t dim_sz,
                        int64_t inner, int log, musaStream_t s);

// Complex (kernels/complex.mu)
int tp_musa_make_complex(const void* re, const void* im, void* out, int is_double, int64_t n,
                         musaStream_t s);
int tp_musa_polar(const void* r, const void* a, void* out, int is_double, int64_t n,
                  musaStream_t s);
int tp_musa_complex_part(const void* in, void* out, int is_double, int64_t n, int part,
                         musaStream_t s);
int tp_musa_complex_unary(const void* in, void* out, int is_double, int64_t n, int op,
                          double scale_val, musaStream_t s);
int tp_musa_complex_binary(void* dst, const void* lhs, const void* rhs, int is_double, int op,
                           double alpha, Geo g, musaStream_t s);

// Pooling (kernels/pool.mu)
int tp_musa_pool_forward(const void* src, void* dst, int64_t* idx, int dtype, Pool p,
                         musaStream_t s);
int tp_musa_pool_backward(const void* grad_out, const void* src, void* grad_in, int dtype,
                          Pool p, musaStream_t s);
int tp_musa_pool_backward_indices(const void* grad_out, const void* indices, void* grad_in,
                                  int dtype, int64_t total, int64_t out_spatial, int64_t in_plane,
                                  musaStream_t s);

// LLM (kernels/llm.mu)
int tp_musa_rms_norm_fwd(const void* x, const void* w, void* y, float* rstd, int dtype,
                         int64_t rows, int64_t cols, float eps, musaStream_t s);
int tp_musa_rms_norm_bwd(const void* dy, const void* x, const void* w, const float* rstd, void* dx,
                         float* dw_f32, int dtype, int64_t rows, int64_t cols, int need_dx,
                         int need_dw, musaStream_t s);
int tp_musa_rope(const void* input, const void* cos_t, const void* sin_t, void* output,
                 int dtype, int table_dtype, int64_t pairs, int64_t tokens, int64_t half_dim,
                 int64_t table_rows, int64_t position_offset, musaStream_t s);
int tp_musa_rope_neox(const void* input, const void* cos_t, const void* sin_t, void* output,
                      int dtype, int table_dtype, int64_t batch, int64_t heads, int64_t tokens,
                      int64_t half_dim, int negate_sin, musaStream_t s);
int tp_musa_silu_mul(const void* gate, const void* up, void* out, int dtype, int64_t n,
                     musaStream_t s);
int tp_musa_silu_and_mul(const void* input, void* out, int dtype, int64_t rows, int64_t d,
                         musaStream_t s);
int tp_musa_silu_and_mul_bwd(const void* grad, const void* input, void* grad_in, int dtype,
                             int64_t rows, int64_t d, musaStream_t s);
int tp_musa_repeat_kv(const void* src, void* dst, int dtype, int64_t b, int64_t h_kv, int64_t rep,
                      int64_t seq_len, int64_t head_dim, musaStream_t s);
int tp_musa_gqa_decode_attn(const void* q, const void* k, const void* v, void* out, void* partial_o,
                            float* partial_m, float* partial_l, int dtype, int64_t b, int64_t h_q,
                            int64_t h_kv, int64_t skv, int64_t head_dim, int num_splits,
                            float scale, musaStream_t s);

// NN Activations, Losses & Spatial (kernels/nn_act.mu, kernels/nn_ops.mu)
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

// Optimizers & AMP (kernels/optimizer.mu)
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

// Quantization (kernels/quant.mu)
int tp_musa_quant_fp8(const void* src, void* dst, const float* scale, int src_dtype, int is_e5m2,
                      int64_t n, musaStream_t s);
int tp_musa_dequant_fp8(const void* src, void* dst, const float* scale, int dst_dtype, int is_e5m2,
                        int64_t n, musaStream_t s);
int tp_musa_quant_per_tensor(const void* src, void* dst, int src_dtype, int dst_dtype,
                             float inv_scale, int64_t zp, int64_t qmin, int64_t qmax, int64_t n,
                             musaStream_t s);
int tp_musa_quant_per_channel(const void* src, void* dst, const float* scales, const int64_t* zps,
                              int src_dtype, int dst_dtype, int64_t outer, int64_t ch,
                              int64_t inner, int64_t qmin, int64_t qmax, musaStream_t s);
int tp_musa_int_mm(const int8_t* A, const int8_t* B, int32_t* C, int64_t M, int64_t N, int64_t K,
                   musaStream_t s);
int tp_musa_weight_int8pack_mm(const void* A, const int8_t* B, const void* scales, void* C,
                               int dtype, int64_t M, int64_t N, int64_t K, musaStream_t s);

// Random (kernels/random.mu)
int tp_musa_uniform(void* dst, int dtype, double from, double to, int64_t n, uint64_t seed,
                    uint64_t offset, musaStream_t s);
int tp_musa_normal(void* dst, int dtype, double mean, double std, int64_t n, uint64_t seed,
                   uint64_t offset, musaStream_t s);
int tp_musa_randint(void* dst, int dtype, int64_t low, int64_t high, int64_t n, uint64_t seed,
                    uint64_t offset, musaStream_t s);
int tp_musa_bernoulli_p(void* dst, int dtype, double p, int64_t n, uint64_t seed,
                        uint64_t offset, musaStream_t s);
int tp_musa_bernoulli_tensor(void* dst, const void* probs, int dtype, int probs_dtype,
                             int64_t n, uint64_t seed, uint64_t offset, musaStream_t s);
int tp_musa_dropout_fwd(const void* src, void* dst, void* mask, int dtype, double p, int64_t n,
                        uint64_t seed, uint64_t offset, musaStream_t s);
int tp_musa_dropout_bwd(const void* grad, const void* mask, void* out, int dtype, double scale,
                        int64_t n, musaStream_t s);
int tp_musa_randperm(void* dst, int dtype, int64_t n, uint64_t seed, uint64_t offset,
                     void* scratch, size_t* scratch_bytes, musaStream_t s);

// Selection / Sorting (kernels/selection.mu)
int tp_musa_arg_reduce(const void* src, int64_t* dst, int dtype, int64_t outer, int64_t dim_sz,
                       int64_t inner, int is_min, musaStream_t s);
int tp_musa_cum(const void* src, void* dst, int dtype, int64_t outer, int64_t dim_sz,
                int64_t inner, int is_prod, musaStream_t s);
int tp_musa_sort_small(const void* src, void* dst_val, int64_t* dst_idx, int dtype, int64_t rows,
                       int64_t cols, int descending, musaStream_t s);
int tp_musa_sort_row_cub(const void* src, void* dst_val, int64_t* dst_idx, int dtype, int64_t n,
                         int descending, void* scratch, size_t* scratch_bytes, musaStream_t s);
int tp_musa_nonzero_scan(const void* src, int dtype, int64_t n, int64_t* flags, int64_t* offsets,
                         void* temp, size_t* temp_bytes, musaStream_t s);
int tp_musa_nonzero_scatter(const int64_t* flags, const int64_t* offsets, int64_t* out, int64_t n,
                            Shape8 shape, musaStream_t s);
int tp_musa_unique_flags_scan(const void* sorted, int dtype, int64_t n, int64_t* flags,
                              int64_t* scan, void* temp, size_t* temp_bytes, musaStream_t s);
int tp_musa_unique_scatter(const void* sorted, const int64_t* orig_idx, const int64_t* flags,
                           const int64_t* scan, void* uniques, int64_t* head_pos,
                           int64_t* inverse, int64_t* counts, int dtype, int64_t n,
                           int64_t num_unique, musaStream_t s);
int tp_musa_searchsorted(const void* seq, const void* vals, void* out, int dtype,
                         int64_t num_rows, int64_t seq_len, int64_t val_len, int seq_broadcast_1d,
                         int right, int out_int32, musaStream_t s);
int tp_musa_bincount_int(const void* self, int64_t* out, int dtype, int64_t n, int64_t bins,
                         musaStream_t s);
}

} // namespace musa
} // namespace tensorplay
