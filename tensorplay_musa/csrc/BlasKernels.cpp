// Matrix products on muBLAS: mm, bmm, matmul and addmm.

#include <algorithm>
#include <optional>
#include <vector>

#include "CpuFallback.h"
#include "Dispatcher.h"
#include "MusaBlas.h"
#include "MusaKernels.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

namespace {

namespace sig = kernel_signatures;

// A matrix operand as muBLAS sees it: a column-major buffer addressed with a
// leading dimension, optionally transposed, plus the element distance between
// consecutive matrices of a batch.
struct Operand {
    Tensor storage;
    bool transposed = false;
    int64_t batch = 1;
    int64_t lda = 1;
    int64_t batch_stride = 0;  // in elements
};

bool dense_view(const Tensor& t) {
    const auto sizes = t.sizes().vec();
    const auto strides = t.strides();
    if (sizes.size() != strides.size()) return false;
    std::vector<size_t> order(sizes.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return strides[a] < strides[b]; });
    int64_t expected = 1;
    for (size_t i : order) {
        if (sizes[i] == 1) continue;
        if (strides[i] != expected) return false;
        expected *= sizes[i];
    }
    return true;
}

// A matrix whose last two axes are a plain row- or column-major layout can be
// handed to muBLAS without copying; anything else is made contiguous first.
std::optional<Operand> as_operand(const Tensor& t) {
    const int64_t nd = t.dim();
    if (nd < 2) return std::nullopt;
    const auto sizes = t.sizes().vec();
    const auto strides = t.strides();
    const int64_t r = sizes[nd - 2], c = sizes[nd - 1];
    int64_t batch = 1;
    for (int64_t i = 0; i < nd - 2; ++i) batch *= sizes[i];

    const bool row_major = (strides[nd - 1] == 1 && (strides[nd - 2] == c || r == 1));
    const bool col_major = (strides[nd - 2] == 1 && (strides[nd - 1] == r || c == 1));
    if (nd == 2 && (row_major || col_major) && dense_view(t)) {
        // Row-major memory is the transpose of what BLAS calls a column-major
        // matrix of the same logical shape; a column-major tensor is read
        // directly.
        if (row_major) return Operand{t, false, batch, c, r * c};
        return Operand{t, true, batch, r, r * c};
    }
    Tensor dense = contiguous_on_device(t);
    const auto ds = dense.strides();
    const auto dsz = dense.sizes().vec();
    const int64_t dr = dsz[dsz.size() - 2], dc = dsz[dsz.size() - 1];
    return Operand{dense, false, batch, dc, dr * dc};
}

std::optional<Tensor> matmul_native(const Tensor& a, const Tensor& b, double alpha) {
    if (!a.device().is_privateuse1() || !b.device().is_privateuse1()) return std::nullopt;
    if (a.dtype() != b.dtype()) return std::nullopt;
    const int index = index_of(a.device());
    if (index_of(b.device()) != index) return std::nullopt;
    const DType dtype = a.dtype();
    if (dtype != DType::Float32 && dtype != DType::Float16 && dtype != DType::BFloat16)
        return std::nullopt;

    const int64_t a_nd = a.dim(), b_nd = b.dim();
    if (a_nd == 0 || b_nd == 0) return std::nullopt;

    // 1-d operands are promoted to a row or column for the product.
    Tensor lhs = a, rhs = b;
    bool lhs_vec = false, rhs_vec = false;
    if (a_nd == 1) {
        lhs = a.reshape({1, a.numel()});
        lhs_vec = true;
    }
    if (b_nd == 1) {
        rhs = b.reshape({b.numel(), 1});
        rhs_vec = true;
    }

    // The product's logical shape comes from the tensors, not from how the
    // operand happens to be laid out.
    const int64_t m = lhs.sizes()[lhs.dim() - 2];
    const int64_t k = lhs.sizes()[lhs.dim() - 1];
    const int64_t k2 = rhs.sizes()[rhs.dim() - 2];
    const int64_t n = rhs.sizes()[rhs.dim() - 1];
    if (k != k2) return std::nullopt;

    auto left = as_operand(lhs);
    auto right = as_operand(rhs);
    if (!left || !right) return std::nullopt;
    const int64_t batch = left->batch;
    if (batch != right->batch) return std::nullopt;

    std::vector<int64_t> out_shape;
    if (lhs.dim() > 2) out_shape.push_back(batch);
    out_shape.push_back(m);
    out_shape.push_back(n);
    Tensor out = empty_on(out_shape, dtype, index);

    const int64_t stride_c = m * n;
    const float af = static_cast<float>(alpha);
    for (int64_t bi = 0; bi < batch; ++bi) {
        const char* lp = static_cast<const char*>(left->storage.data_ptr()) +
                         bi * left->batch_stride * elementSize(dtype);
        const char* rp = static_cast<const char*>(right->storage.data_ptr()) +
                         bi * right->batch_stride * elementSize(dtype);
        void* cp = static_cast<char*>(out.data_ptr()) + bi * stride_c * elementSize(dtype);
        if (!gemm(dtype, right->transposed, left->transposed, n, m, k, af, rp, right->lda, lp,
                  left->lda, 0.0f, cp, n, index))
            return std::nullopt;
    }

    if (lhs_vec && rhs_vec) return out.reshape({});
    // Dropping the axis promoted for a vector operand leaves the batch axes
    // followed by the surviving matrix dimension.
    if (lhs_vec || rhs_vec) {
        std::vector<int64_t> shape(out_shape.begin(),
                                   out_shape.begin() + static_cast<int64_t>(out_shape.size()) - 2);
        shape.push_back(lhs_vec ? n : m);
        return out.reshape(shape);
    }
    return out;
}

Tensor mm_kernel(const Tensor& self, const Tensor& mat2) {
    if (auto r = matmul_native(self, mat2, 1.0)) return *r;
    return cpu_fallback::Kernel<"mm", sig::mm>::call(self, mat2);
}

Tensor bmm_kernel(const Tensor& self, const Tensor& mat2) {
    if (auto r = matmul_native(self, mat2, 1.0)) return *r;
    return cpu_fallback::Kernel<"bmm", sig::bmm>::call(self, mat2);
}

Tensor matmul_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = matmul_native(self, other, 1.0)) return *r;
    return cpu_fallback::Kernel<"matmul", sig::matmul>::call(self, other);
}

Tensor addmm_kernel(const Tensor& self, const Tensor& mat1, const Tensor& mat2,
                    const Scalar& beta, const Scalar& alpha) {
    if (auto r = matmul_native(mat1, mat2, alpha.toDouble())) {
        Tensor out = *r;
        if (beta.toDouble() != 0.0) out.add_(self, beta);
        return out;
    }
    return cpu_fallback::Kernel<"addmm", sig::addmm>::call(self, mat1, mat2, beta, alpha);
}

Tensor linear_kernel(const Tensor& input, const Tensor& weight,
                     const std::optional<Tensor>& bias) {
    const Tensor wt = weight.t();
    if (auto r = matmul_native(input, wt, 1.0)) {
        Tensor out = *r;
        if (bias.has_value() && bias->defined()) out.add_(*bias);
        return out;
    }
    return cpu_fallback::Kernel<"linear", sig::linear>::call(input, weight, bias);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSABlasKernels) {
    m.impl("mm", static_cast<sig::mm*>(&mm_kernel));
    m.impl("bmm", static_cast<sig::bmm*>(&bmm_kernel));
    m.impl("matmul", static_cast<sig::matmul*>(&matmul_kernel));
    m.impl("addmm", static_cast<sig::addmm*>(&addmm_kernel));
    m.impl("linear", static_cast<sig::linear*>(&linear_kernel));
}

} // namespace musa
} // namespace tensorplay