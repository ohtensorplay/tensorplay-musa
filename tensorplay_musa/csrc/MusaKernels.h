#pragma once

// Host-side helpers shared by the kernel translation units: dtype mapping,
// allocation on a MUSA device, strided copies and the launch descriptors for
// the device kernels.

#include <cstdint>
#include <optional>
#include <vector>

#include "MusaAllocator.h"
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
    int mode = 0;       // 0 = maximum, 1 = average
    int adaptive = 0;
    int include_pad = 1;
    int64_t divisor = 0;  // average only; 0 means derive it
};

std::optional<int> dtype_code(DType dtype);

// Whether the backend computes this dtype natively on device ``index``.
bool native_dtype(DType dtype, int index);

// The floating types arithmetic runs in; a half or bfloat16 operand computes
// in float32 and is rounded back.
bool native_float(DType dtype, int index);

// Allocate an uninitialised contiguous tensor on device ``index``.
Tensor empty_on(const std::vector<int64_t>& sizes, DType dtype, int index);

// ``t`` itself when contiguous, otherwise a contiguous copy on its device.
Tensor contiguous_on_device(const Tensor& t);

// Copy ``src`` into ``dst`` on one device (same dtype; either may be strided
// or broadcast in the source).
void strided_copy(const Tensor& dst, const Tensor& src);

// ``t`` converted to ``dtype`` on its device; ``t`` itself when it already has
// that dtype.
Tensor to_dtype(const Tensor& t, DType dtype);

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

extern "C" {
int tp_musa_fill(void* dst, int dtype, double f, int64_t i, int64_t n, musaStream_t s);
int tp_musa_copy_strided(void* dst, const void* src, int dtype, Geo g, musaStream_t s);
int tp_musa_cast(void* dst, int dst_dtype, const void* src, int src_dtype, Geo g,
                 musaStream_t s);
int tp_musa_unary(void* dst, const void* src, int dtype, int op, int64_t n, float p0, float p1,
                  musaStream_t s);
int tp_musa_binary(void* dst, const void* a, const void* b, int dtype, int op, Geo g,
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
int tp_musa_scatter(void* dst, const void* src, const void* index, int dtype, int idx_dtype,
                    int add, Scatter sc, musaStream_t s);
int tp_musa_index_dim(void* dst, const void* src, const void* index, int dtype, int idx_dtype,
                      int mode, Scatter sc, double f, int64_t iv, musaStream_t s);
int tp_musa_reduce_all(const void* src, void* dst, void* workspace, int dtype, int acc,
                       int64_t n, int op, musaStream_t s);
int tp_musa_reduce_dim(const void* src, void* dst, int dtype, int acc, int64_t outer,
                       int64_t reduce, int64_t inner, int op, musaStream_t s);
int tp_musa_row_stats(const void* src, void* mean, void* invstd, void* var, int dtype,
                      int64_t rows, int64_t count, float eps, musaStream_t s);
int tp_musa_channel_stats(const void* src, void* mean, void* invstd, void* var, int dtype,
                          int64_t n, int64_t c, int64_t spatial, float eps, musaStream_t st);
int tp_musa_channel_sums(const void* dy, const void* x, const float* mean, void* sum_dy,
                         void* sum_dyx, int dtype, int64_t n, int64_t c, int64_t spatial,
                         musaStream_t st);
int tp_musa_softmax(const void* src, void* dst, int dtype, int64_t rows, int64_t cols, int log,
                    musaStream_t s);
int tp_musa_pool_forward(const void* src, void* dst, int64_t* idx, int dtype, Pool p,
                         musaStream_t s);
int tp_musa_pool_backward(const void* grad_out, const void* src, void* grad_in, int dtype,
                          Pool p, musaStream_t s);
int tp_musa_pool_backward_indices(const void* grad_out, const void* indices, void* grad_in,
                                  int dtype, int64_t total, int64_t out_spatial, int64_t in_plane,
                                  musaStream_t s);
}

} // namespace musa
} // namespace tensorplay