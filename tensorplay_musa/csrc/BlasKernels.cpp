// Matrix & vector products on muBLAS and muBLASLt:
//   mm, bmm, matmul, addmm, linear, baddbmm, baddbmm_, mv, dot, outer,
//   addmv, addmv_, addr, addr_.

#include <algorithm>
#include <optional>
#include <vector>

#include "Dispatcher.h"
#include "MusaBlas.h"
#include "MusaKernels.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

namespace {

namespace sig = kernel_signatures;

bool blas_dtype_ok(DType dt) {
    return dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16 ||
           dt == DType::Float64 || dt == DType::ComplexFloat || dt == DType::ComplexDouble;
}

// A 2D or strided-batched matrix operand in muBLAS column-major convention.
struct MatrixOperand {
    Tensor storage;
    bool transposed = false;
    int64_t lda = 1;
    int64_t batch_stride = 0; // in elements
};

// Prepare a 2D tensor for BLAS without copying when already row- or col-major.
MatrixOperand as_matrix_2d(const Tensor& t) {
    const int64_t r = t.size(0);
    const int64_t c = t.size(1);
    const auto strides = t.strides();
    const bool row_major = (strides[1] == 1 && (strides[0] >= c || r <= 1));
    if (row_major) {
        return MatrixOperand{t, false, std::max<int64_t>(1, r <= 1 ? c : strides[0]), 0};
    }
    const bool col_major = (strides[0] == 1 && (strides[1] >= r || c <= 1));
    if (col_major) {
        return MatrixOperand{t, true, std::max<int64_t>(1, c <= 1 ? r : strides[1]), 0};
    }
    Tensor dense = contiguous_on_device(t);
    return MatrixOperand{dense, false, std::max<int64_t>(1, c), 0};
}

// Prepare a 3D (B, R, C) tensor for strided batched BLAS without copying when
// the inner 2D slices are row- or col-major with uniform batch stride.
MatrixOperand as_batched_3d(const Tensor& t) {
    const int64_t b = t.size(0);
    const int64_t r = t.size(1);
    const int64_t c = t.size(2);
    const auto strides = t.strides();
    const int64_t bstride = (b <= 1) ? 0 : strides[0];
    const bool row_major = (strides[2] == 1 && (strides[1] >= c || r <= 1));
    if (row_major) {
        return MatrixOperand{t, false, std::max<int64_t>(1, r <= 1 ? c : strides[1]), bstride};
    }
    const bool col_major = (strides[1] == 1 && (strides[2] >= r || c <= 1));
    if (col_major) {
        return MatrixOperand{t, true, std::max<int64_t>(1, c <= 1 ? r : strides[2]), bstride};
    }
    Tensor dense = contiguous_on_device(t);
    return MatrixOperand{dense, false, std::max<int64_t>(1, c), r * c};
}

bool broadcast_batch_shapes(const std::vector<int64_t>& a, const std::vector<int64_t>& b,
                            std::vector<int64_t>* out) {
    const size_t n = std::max(a.size(), b.size());
    out->assign(n, 1);
    for (size_t i = 0; i < n; ++i) {
        const int64_t da = (i < n - a.size()) ? 1 : a[i - (n - a.size())];
        const int64_t db = (i < n - b.size()) ? 1 : b[i - (n - b.size())];
        if (da != db && da != 1 && db != 1) return false;
        (*out)[i] = std::max(da, db);
    }
    return true;
}

int64_t product_of(const std::vector<int64_t>& dims) {
    int64_t p = 1;
    for (int64_t d : dims) p *= d;
    return p;
}

// Compute out = alpha * (a @ b) supporting 1D, 2D, 3D, and arbitrary N-D with
// full batch broadcasting.  When ``bias`` is provided (1D of length n) and the
// product collapses to a single 2D GEMM, uses muBLASLt fused bias epilogue.
std::optional<Tensor> matmul_native(const Tensor& a, const Tensor& b, double alpha,
                                    const Tensor* bias = nullptr) {
    if (!a.device().is_privateuse1() || !b.device().is_privateuse1()) return std::nullopt;
    if (a.dtype() != b.dtype()) return std::nullopt;
    const int index = index_of(a.device());
    if (index_of(b.device()) != index) return std::nullopt;
    const DType dtype = a.dtype();
    if (!blas_dtype_ok(dtype)) return std::nullopt;

    const int64_t a_nd = a.dim(), b_nd = b.dim();
    if (a_nd == 0 || b_nd == 0) return std::nullopt;

    // 1D @ 1D -> scalar dot product via 1xK @ Kx1 GEMM.
    if (a_nd == 1 && b_nd == 1) {
        const int64_t k = a.numel();
        if (k != b.numel()) return std::nullopt;
        Tensor out = empty_on({}, dtype, index);
        if (k == 0) {
            out.zero_();
            return out;
        }
        Tensor ac = contiguous_on_device(a);
        Tensor bc = contiguous_on_device(b);
        if (!gemm(dtype, false, false, 1, 1, k, alpha, bc.data_ptr(), 1, ac.data_ptr(), k, 0.0,
                  out.data_ptr(), 1, index)) {
            return std::nullopt;
        }
        return out;
    }

    // Fast path 1: (..., M, K) @ (K, N) -> collapse leading dims into M_total
    // so Transformer nn.Linear (B, S, D) @ (D, Out) runs as a SINGLE 2D GEMM!
    if (a_nd >= 2 && b_nd == 2) {
        const int64_t k = a.size(a_nd - 1);
        if (k != b.size(0)) return std::nullopt;
        const int64_t n = b.size(1);
        int64_t m_total = 1;
        std::vector<int64_t> out_shape;
        out_shape.reserve(static_cast<size_t>(a_nd));
        for (int64_t i = 0; i < a_nd - 1; ++i) {
            m_total *= a.size(i);
            out_shape.push_back(a.size(i));
        }
        out_shape.push_back(n);

        Tensor out = empty_on(out_shape, dtype, index);
        if (m_total == 0 || n == 0) return out;
        if (k == 0) {
            out.zero_();
            if (bias != nullptr && bias->defined()) out.add_(*bias);
            return out;
        }

        Tensor a2d = (a_nd == 2) ? a : contiguous_on_device(a).reshape({m_total, k});
        MatrixOperand lhs = as_matrix_2d(a2d);
        MatrixOperand rhs = as_matrix_2d(b);

        // Execute GEMM via muBLAS GemmEx (peak Tensor Core kernel on S4000/S5000)
        // followed by a 128-bit vectorized row-broadcast bias add when 1D bias is
        // provided, avoiding muBLASLt epilogue heuristic overhead and workspace allocs.
        if (!gemm(dtype, rhs.transposed, lhs.transposed, n, m_total, k, alpha,
                  rhs.storage.data_ptr(), rhs.lda, lhs.storage.data_ptr(), lhs.lda, 0.0,
                  out.data_ptr(), n, index)) {
            return std::nullopt;
        }
        if (bias != nullptr && bias->defined()) {
            const auto code = dtype_code(dtype);
            if (code && bias->dim() == 1 && bias->size(0) == n && bias->dtype() == dtype &&
                bias->device().is_privateuse1() && index_of(bias->device()) == index) {
                Tensor bc = contiguous_on_device(*bias);
                DeviceGuard guard(index);
                check_launch(tp_musa_binary_row_broadcast(out.data_ptr(), out.data_ptr(),
                                                          bc.data_ptr(), *code, /*BIN_ADD=*/0,
                                                          m_total, n, stream(index)),
                             "linear_bias_add");
            } else {
                out.add_(*bias);
            }
        }
        return out;
    }

    // Fast path 2: (..., M, K) @ (K,) -> collapse to (M_total, K) @ (K, 1)
    if (a_nd >= 2 && b_nd == 1) {
        const int64_t k = a.size(a_nd - 1);
        if (k != b.size(0)) return std::nullopt;
        auto res = matmul_native(a, b.reshape({k, 1}), alpha, nullptr);
        if (!res) return std::nullopt;
        std::vector<int64_t> shape = a.sizes().vec();
        shape.pop_back();
        Tensor out = res->reshape(shape);
        if (bias != nullptr && bias->defined()) out.add_(*bias);
        return out;
    }

    // Fast path 3: (K,) @ (..., K, N) -> unsqueeze lhs to (1, K), run batched, squeeze -2
    bool lhs_vec = false, rhs_vec = false;
    Tensor lhs_t = a, rhs_t = b;
    if (a_nd == 1) {
        lhs_t = a.reshape({1, a.size(0)});
        lhs_vec = true;
    }
    if (b_nd == 1) {
        rhs_t = b.reshape({b.size(0), 1});
        rhs_vec = true;
    }

    const int64_t m = lhs_t.size(lhs_t.dim() - 2);
    const int64_t k = lhs_t.size(lhs_t.dim() - 1);
    const int64_t k2 = rhs_t.size(rhs_t.dim() - 2);
    const int64_t n = rhs_t.size(rhs_t.dim() - 1);
    if (k != k2) return std::nullopt;

    std::vector<int64_t> a_batch(lhs_t.sizes().begin(), lhs_t.sizes().end() - 2);
    std::vector<int64_t> b_batch(rhs_t.sizes().begin(), rhs_t.sizes().end() - 2);
    std::vector<int64_t> out_batch;
    if (!broadcast_batch_shapes(a_batch, b_batch, &out_batch)) return std::nullopt;

    const int64_t batch_count = product_of(out_batch);
    std::vector<int64_t> full_out_shape = out_batch;
    full_out_shape.push_back(m);
    full_out_shape.push_back(n);
    Tensor out = empty_on(full_out_shape, dtype, index);

    if (batch_count == 0 || m == 0 || n == 0) {
        // Skip launch on empty output.
    } else if (k == 0) {
        out.zero_();
    } else {
        // Prepare 3D views (batch_count, m, k) and (batch_count, k, n) using
        // zero-stride broadcast when a batch dimension is 1, or expanding only
        // when non-trivial broadcasting requires materialization.
        auto make_3d = [&](const Tensor& t, const std::vector<int64_t>& t_batch, int64_t rows,
                           int64_t cols) -> MatrixOperand {
            if (product_of(t_batch) == 1) {
                Tensor t2 = contiguous_on_device(t).reshape({rows, cols});
                MatrixOperand op = as_matrix_2d(t2);
                op.batch_stride = 0; // broadcast single matrix across all batches!
                return op;
            }
            if (t_batch == out_batch) {
                if (t.dim() == 3) {
                    return as_batched_3d(t);
                }
                // Check if leading batch dims are already flat-contiguous so we can
                // preserve transposed last-2 dims without copying (common in SDPA K^T!).
                const int64_t nd = t.dim();
                const auto st = t.strides();
                bool batch_contig = true;
                int64_t expected = st[nd - 3];
                for (int64_t d = nd - 3; d > 0; --d) {
                    if (t.size(d) > 1) {
                        if (st[d - 1] != expected * t.size(d)) {
                            batch_contig = false;
                            break;
                        }
                        expected = st[d - 1];
                    }
                }
                const bool inner_rm = (st[nd - 1] == 1 && (st[nd - 2] >= cols || rows <= 1));
                const bool inner_cm = (st[nd - 2] == 1 && (st[nd - 1] >= rows || cols <= 1));
                if (batch_contig && (inner_rm || inner_cm)) {
                    const int64_t bstride = st[nd - 3];
                    if (inner_rm) {
                        return MatrixOperand{t, false,
                                             std::max<int64_t>(1, rows <= 1 ? cols : st[nd - 2]),
                                             bstride};
                    }
                    return MatrixOperand{t, true,
                                         std::max<int64_t>(1, cols <= 1 ? rows : st[nd - 1]),
                                         bstride};
                }
                Tensor dense = contiguous_on_device(t).reshape({batch_count, rows, cols});
                return as_batched_3d(dense);
            }
            // General broadcast: expand to out_batch + (rows, cols) and materialize.
            std::vector<int64_t> target = out_batch;
            target.push_back(rows);
            target.push_back(cols);
            Tensor expanded = contiguous_on_device(t.expand(target)).reshape({batch_count, rows, cols});
            return as_batched_3d(expanded);
        };

        MatrixOperand lhs = make_3d(lhs_t, a_batch, m, k);
        MatrixOperand rhs = make_3d(rhs_t, b_batch, k, n);
        const int64_t stride_c = m * n;
        if (!gemm_strided_batched(dtype, rhs.transposed, lhs.transposed, n, m, k, alpha,
                                  rhs.storage.data_ptr(), rhs.lda, rhs.batch_stride,
                                  lhs.storage.data_ptr(), lhs.lda, lhs.batch_stride, 0.0,
                                  out.data_ptr(), n, stride_c, batch_count, index)) {
            return std::nullopt;
        }
    }

    if (lhs_vec || rhs_vec) {
        std::vector<int64_t> shape = out_batch;
        shape.push_back(lhs_vec ? n : m);
        out = out.reshape(shape);
    }
    if (bias != nullptr && bias->defined()) out.add_(*bias);
    return out;
}

Tensor mm_kernel(const Tensor& self, const Tensor& mat2) {
    if (auto r = matmul_native(self, mat2, 1.0)) return *r;
    return audited_host_fallback<"mm", sig::mm>(self, mat2);
}

Tensor bmm_kernel(const Tensor& self, const Tensor& mat2) {
    if (self.dim() == 3 && mat2.dim() == 3 && self.device().is_privateuse1() &&
        mat2.device().is_privateuse1() && self.dtype() == mat2.dtype() &&
        blas_dtype_ok(self.dtype())) {
        const int index = index_of(self.device());
        const int64_t b = self.size(0);
        const int64_t m = self.size(1);
        const int64_t k = self.size(2);
        const int64_t n = mat2.size(2);
        if (index_of(mat2.device()) == index && mat2.size(0) == b && mat2.size(1) == k) {
            Tensor out = empty_on({b, m, n}, self.dtype(), index);
            if (b == 0 || m == 0 || n == 0) return out;
            if (k == 0) {
                out.zero_();
                return out;
            }
            MatrixOperand lhs = as_batched_3d(self);
            MatrixOperand rhs = as_batched_3d(mat2);
            if (gemm_strided_batched(self.dtype(), rhs.transposed, lhs.transposed, n, m, k, 1.0,
                                     rhs.storage.data_ptr(), rhs.lda, rhs.batch_stride,
                                     lhs.storage.data_ptr(), lhs.lda, lhs.batch_stride, 0.0,
                                     out.data_ptr(), n, m * n, b, index)) {
                return out;
            }
        }
    }
    if (auto r = matmul_native(self, mat2, 1.0)) return *r;
    return audited_host_fallback<"bmm", sig::bmm>(self, mat2);
}

Tensor matmul_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = matmul_native(self, other, 1.0)) return *r;
    return audited_host_fallback<"matmul", sig::matmul>(self, other);
}

Tensor addmm_kernel(const Tensor& self, const Tensor& mat1, const Tensor& mat2,
                    const Scalar& beta, const Scalar& alpha) {
    const double bval = beta.toDouble();
    const double aval = alpha.toDouble();
    // Fused muBLASLt bias epilogue when self is 1D bias vector and beta == 1.
    if (bval == 1.0 && self.dim() == 1 && mat1.dim() == 2 && mat2.dim() == 2 &&
        self.size(0) == mat2.size(1)) {
        if (auto r = matmul_native(mat1, mat2, aval, &self)) return *r;
    }
    if (auto r = matmul_native(mat1, mat2, aval)) {
        Tensor out = *r;
        if (bval != 0.0) out.add_(self, beta);
        return out;
    }
    return audited_host_fallback<"addmm", sig::addmm>(self, mat1, mat2, beta, alpha);
}

Tensor linear_kernel(const Tensor& input, const Tensor& weight,
                     const std::optional<Tensor>& bias) {
    const Tensor wt = weight.t();
    const Tensor* bptr = (bias.has_value() && bias->defined()) ? &(*bias) : nullptr;
    if (auto r = matmul_native(input, wt, 1.0, bptr)) return *r;
    return audited_host_fallback<"linear", sig::linear>(input, weight, bias);
}

Tensor baddbmm_kernel(const Tensor& self, const Tensor& batch1, const Tensor& batch2,
                      const Scalar& beta, const Scalar& alpha) {
    if (auto r = matmul_native(batch1, batch2, alpha.toDouble())) {
        Tensor out = *r;
        if (beta.toDouble() != 0.0) out.add_(self, beta);
        return out;
    }
    return audited_host_fallback<"baddbmm", sig::baddbmm>(self, batch1, batch2, beta, alpha);
}

Tensor& baddbmm_inplace_kernel(Tensor& self, const Tensor& batch1, const Tensor& batch2,
                               const Scalar& beta, const Scalar& alpha) {
    if (auto r = matmul_native(batch1, batch2, alpha.toDouble())) {
        if (beta.toDouble() == 0.0) {
            self.copy_(*r);
        } else {
            self.mul_(beta).add_(*r);
        }
        return self;
    }
    return audited_host_fallback<"baddbmm_", sig::baddbmm_>(self, batch1, batch2, beta, alpha);
}

Tensor mv_kernel(const Tensor& self, const Tensor& vec) {
    if (self.dim() == 2 && vec.dim() == 1) {
        if (auto r = matmul_native(self, vec, 1.0)) return *r;
    }
    return audited_host_fallback<"mv", sig::mv>(self, vec);
}

Tensor dot_kernel(const Tensor& self, const Tensor& tensor) {
    if (self.dim() == 1 && tensor.dim() == 1) {
        if (auto r = matmul_native(self, tensor, 1.0)) return *r;
    }
    return audited_host_fallback<"dot", sig::dot>(self, tensor);
}

Tensor outer_kernel(const Tensor& self, const Tensor& vec2) {
    if (self.dim() == 1 && vec2.dim() == 1) {
        if (auto r = matmul_native(self.reshape({self.size(0), 1}),
                                   vec2.reshape({1, vec2.size(0)}), 1.0)) {
            return *r;
        }
    }
    return audited_host_fallback<"outer", sig::outer>(self, vec2);
}

Tensor addmv_kernel(const Tensor& self, const Tensor& mat, const Tensor& vec,
                    const Scalar& beta, const Scalar& alpha) {
    if (mat.dim() == 2 && vec.dim() == 1) {
        if (auto r = matmul_native(mat, vec, alpha.toDouble())) {
            Tensor out = *r;
            if (beta.toDouble() != 0.0) out.add_(self, beta);
            return out;
        }
    }
    return audited_host_fallback<"addmv", sig::addmv>(self, mat, vec, beta, alpha);
}

Tensor& addmv_inplace_kernel(Tensor& self, const Tensor& mat, const Tensor& vec,
                             const Scalar& beta, const Scalar& alpha) {
    if (mat.dim() == 2 && vec.dim() == 1) {
        if (auto r = matmul_native(mat, vec, alpha.toDouble())) {
            if (beta.toDouble() == 0.0) self.copy_(*r);
            else self.mul_(beta).add_(*r);
            return self;
        }
    }
    return audited_host_fallback<"addmv_", sig::addmv_>(self, mat, vec, beta, alpha);
}

Tensor addr_kernel(const Tensor& self, const Tensor& vec1, const Tensor& vec2,
                   const Scalar& beta, const Scalar& alpha) {
    if (vec1.dim() == 1 && vec2.dim() == 1) {
        if (auto r = matmul_native(vec1.reshape({vec1.size(0), 1}),
                                   vec2.reshape({1, vec2.size(0)}), alpha.toDouble())) {
            Tensor out = *r;
            if (beta.toDouble() != 0.0) out.add_(self, beta);
            return out;
        }
    }
    return audited_host_fallback<"addr", sig::addr>(self, vec1, vec2, beta, alpha);
}

Tensor& addr_inplace_kernel(Tensor& self, const Tensor& vec1, const Tensor& vec2,
                            const Scalar& beta, const Scalar& alpha) {
    if (vec1.dim() == 1 && vec2.dim() == 1) {
        if (auto r = matmul_native(vec1.reshape({vec1.size(0), 1}),
                                   vec2.reshape({1, vec2.size(0)}), alpha.toDouble())) {
            if (beta.toDouble() == 0.0) self.copy_(*r);
            else self.mul_(beta).add_(*r);
            return self;
        }
    }
    return audited_host_fallback<"addr_", sig::addr_>(self, vec1, vec2, beta, alpha);
}

// ---------------------------------------------------------------------------
// MoE Grouped GEMM: grouped_mm / _grouped_mm / _scaled_grouped_mm
// ---------------------------------------------------------------------------

// Supports all 4 standard MoE layouts:
//   (a) self: [total_m, k] (2D), mat2: [G, k, n] (3D), offs: [G] -> [total_m, n]
//   (b) self: [G, m, k] (3D), mat2: [k, total_n] (2D), offs: [G] -> [m, total_n]
//   (c) self: [total_k, m]^T (2D) x [total_k, n] (2D), offs: [G] -> [G, m, n]
//   (d) self: [G, m, k] (3D), mat2: [G, k, n] (3D), offs: None   -> [G, m, n]
Tensor grouped_mm_impl(const Tensor& self, const Tensor& mat2,
                       const std::optional<Tensor>& offs, const std::optional<Tensor>& bias,
                       std::optional<DType> out_dtype) {
    const DType dst_dt = out_dtype.value_or(self.dtype());
    const int index = index_of(self.device());
    Tensor a = (self.dtype() == dst_dt) ? self : to_dtype(self, dst_dt);
    Tensor b = (mat2.dtype() == dst_dt) ? mat2 : to_dtype(mat2, dst_dt);

    // Case (d): 3D x 3D without offsets -> single batched strided GEMM!
    if (a.dim() == 3 && b.dim() == 3 && (!offs.has_value() || !offs->defined())) {
        Tensor out = matmul_kernel(a, b);
        if (bias.has_value() && bias->defined()) {
            Tensor bi = (bias->dtype() == dst_dt) ? *bias : to_dtype(*bias, dst_dt);
            out = out.add(bi.unsqueeze(1));
        }
        return out;
    }

    TP_CHECK(offs.has_value() && offs->defined() && offs->dim() == 1,
             "grouped_mm: offs must be a 1-D tensor");
    const int64_t G = offs->size(0);
    Tensor offs_i32 = contiguous_on_device(
        offs->dtype() == DType::Int32 ? *offs : to_dtype(*offs, DType::Int32));
    std::vector<int32_t> h_offs(static_cast<size_t>(G));
    if (G > 0) {
        copy_to_host(h_offs.data(), offs_i32.data_ptr(), h_offs.size() * sizeof(int32_t), index,
                     false);
    }

    // Case (a): [total_m, k] x [G, k, n] -> [total_m, n] (standard MoE forward)
    if (a.dim() == 2 && b.dim() == 3) {
        const int64_t total_m = a.size(0);
        const int64_t n = b.size(2);
        Tensor out = empty_on({total_m, n}, dst_dt, index);
        int64_t start = 0;
        for (int64_t g = 0; g < G; ++g) {
            const int64_t end = static_cast<int64_t>(h_offs[static_cast<size_t>(g)]);
            const int64_t rows = end - start;
            if (rows > 0) {
                Tensor a_g = a.narrow(0, start, rows);
                Tensor b_g = b.select(0, g);
                Tensor out_g = out.narrow(0, start, rows);
                Tensor prod = matmul_kernel(a_g, b_g);
                if (bias.has_value() && bias->defined()) {
                    Tensor bi = bias->select(0, g);
                    if (bi.dtype() != dst_dt) bi = to_dtype(bi, dst_dt);
                    prod = prod.add(bi);
                }
                out_g.copy_(prod);
            }
            start = end;
        }
        return out;
    }

    // Case (b): [G, m, k] x [k, total_n] -> [m, total_n]
    if (a.dim() == 3 && b.dim() == 2) {
        const int64_t m = a.size(1);
        const int64_t total_n = b.size(1);
        Tensor out = empty_on({m, total_n}, dst_dt, index);
        int64_t start = 0;
        for (int64_t g = 0; g < G; ++g) {
            const int64_t end = static_cast<int64_t>(h_offs[static_cast<size_t>(g)]);
            const int64_t cols = end - start;
            if (cols > 0) {
                Tensor a_g = a.select(0, g);
                Tensor b_g = b.narrow(1, start, cols);
                Tensor out_g = out.narrow(1, start, cols);
                Tensor prod = matmul_kernel(a_g, b_g);
                out_g.copy_(prod);
            }
            start = end;
        }
        return out;
    }

    // Case (c): [m, total_k] x [total_k, n] -> [G, m, n] (standard MoE weight gradient)
    if (a.dim() == 2 && b.dim() == 2) {
        const int64_t m = a.size(0);
        const int64_t n = b.size(1);
        Tensor out = empty_on({G, m, n}, dst_dt, index);
        out.zero_();
        int64_t start = 0;
        for (int64_t g = 0; g < G; ++g) {
            const int64_t end = static_cast<int64_t>(h_offs[static_cast<size_t>(g)]);
            const int64_t kk = end - start;
            if (kk > 0) {
                Tensor a_g = a.narrow(1, start, kk);
                Tensor b_g = b.narrow(0, start, kk);
                Tensor prod = matmul_kernel(a_g, b_g);
                out.select(0, g).copy_(prod);
            }
            start = end;
        }
        return out;
    }

    TP_THROW(RuntimeError, "grouped_mm: unsupported operand ranks (", a.dim(), ", ", b.dim(), ")");
}

Tensor grouped_mm_kernel(const Tensor& self, const Tensor& mat2, const Tensor& offs) {
    return grouped_mm_impl(self, mat2, offs, std::nullopt, std::nullopt);
}

Tensor _grouped_mm_kernel(const Tensor& self, const Tensor& mat2,
                          const std::optional<Tensor>& offs, const std::optional<Tensor>& bias,
                          std::optional<DType> out_dtype) {
    return grouped_mm_impl(self, mat2, offs, bias, out_dtype);
}

Tensor _scaled_grouped_mm_kernel(const Tensor& self, const Tensor& mat2, const Tensor& scale_a,
                                 const Tensor& scale_b, const std::optional<Tensor>& offs,
                                 const std::optional<Tensor>& bias,
                                 const std::optional<Tensor>& scale_result,
                                 std::optional<DType> out_dtype, bool use_fast_accum) {
    (void)use_fast_accum;
    const DType dst_dt = out_dtype.value_or(DType::BFloat16);
    const DType compute_dt = (dst_dt == DType::Float32) ? DType::Float32
                             : (dst_dt == DType::Float16) ? DType::Float16
                                                          : DType::BFloat16;
    auto deq = [&](const Tensor& t, const Tensor& sc) -> Tensor {
        Tensor f = (t.dtype() == compute_dt) ? t : to_dtype(t, compute_dt);
        Tensor s = sc.device().is_privateuse1() ? sc : sc.to(t.device());
        if (s.dtype() != compute_dt) s = to_dtype(s, compute_dt);
        return f.mul(s);
    };
    Tensor out = grouped_mm_impl(deq(self, scale_a), deq(mat2, scale_b), offs, bias, compute_dt);
    if (scale_result.has_value() && scale_result->defined()) {
        Tensor sr = scale_result->device().is_privateuse1() ? *scale_result
                                                            : scale_result->to(out.device());
        out = out.mul(to_dtype(sr, compute_dt));
    }
    return (out.dtype() == dst_dt) ? out : to_dtype(out, dst_dt);
}

Tensor addbmm_kernel(const Tensor& self, const Tensor& batch1, const Tensor& batch2,
                     const Scalar& beta, const Scalar& alpha) {
    if (self.device().is_privateuse1() && batch1.device().is_privateuse1() &&
        batch2.device().is_privateuse1() && batch1.dim() == 3 && batch2.dim() == 3) {
        Tensor prod = bmm_kernel(batch1, batch2).sum({0}, false, self.dtype());
        const double a = alpha.toDouble();
        const double b = beta.toDouble();
        if (a != 1.0) prod = prod.mul(Scalar(a));
        if (b == 0.0) return prod;
        Tensor base = (b == 1.0) ? self : self.mul(Scalar(b));
        return base.add(prod);
    }
    return audited_host_fallback<"addbmm", sig::addbmm>(self, batch1, batch2, beta, alpha);
}

Tensor& addbmm_inplace_kernel(Tensor& self, const Tensor& batch1, const Tensor& batch2,
                              const Scalar& beta, const Scalar& alpha) {
    if (self.device().is_privateuse1() && batch1.device().is_privateuse1() &&
        batch2.device().is_privateuse1() && batch1.dim() == 3 && batch2.dim() == 3) {
        Tensor r = addbmm_kernel(self, batch1, batch2, beta, alpha);
        strided_copy(self, r);
        return self;
    }
    return audited_host_fallback<"addbmm_", sig::addbmm_>(self, batch1, batch2, beta, alpha);
}

Tensor vdot_kernel(const Tensor& self, const Tensor& other) {
    if (self.device().is_privateuse1() && other.device().is_privateuse1() && self.dim() == 1 &&
        other.dim() == 1 && isFloatingType(self.dtype()) && self.dtype() == other.dtype()) {
        return dot_kernel(self, other);
    }
    return audited_host_fallback<"vdot", sig::vdot>(self, other);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSABlasKernels) {
    m.impl("mm", static_cast<sig::mm*>(&mm_kernel));
    m.impl("bmm", static_cast<sig::bmm*>(&bmm_kernel));
    m.impl("matmul", static_cast<sig::matmul*>(&matmul_kernel));
    m.impl("addmm", static_cast<sig::addmm*>(&addmm_kernel));
    m.impl("linear", static_cast<sig::linear*>(&linear_kernel));
    m.impl("baddbmm", static_cast<sig::baddbmm*>(&baddbmm_kernel));
    m.impl("baddbmm_", static_cast<sig::baddbmm_*>(&baddbmm_inplace_kernel));
    m.impl("addbmm", static_cast<sig::addbmm*>(&addbmm_kernel));
    m.impl("addbmm_", static_cast<sig::addbmm_*>(&addbmm_inplace_kernel));
    m.impl("mv", static_cast<sig::mv*>(&mv_kernel));
    m.impl("dot", static_cast<sig::dot*>(&dot_kernel));
    m.impl("vdot", static_cast<sig::vdot*>(&vdot_kernel));
    m.impl("outer", static_cast<sig::outer*>(&outer_kernel));
    m.impl("addmv", static_cast<sig::addmv*>(&addmv_kernel));
    m.impl("addmv_", static_cast<sig::addmv_*>(&addmv_inplace_kernel));
    m.impl("addr", static_cast<sig::addr*>(&addr_kernel));
    m.impl("addr_", static_cast<sig::addr_*>(&addr_inplace_kernel));
    m.impl("grouped_mm", static_cast<sig::grouped_mm*>(&grouped_mm_kernel));
    m.impl("_grouped_mm", static_cast<sig::_grouped_mm*>(&_grouped_mm_kernel));
    m.impl("_scaled_grouped_mm",
           static_cast<sig::_scaled_grouped_mm*>(&_scaled_grouped_mm_kernel));
}

} // namespace musa
} // namespace tensorplay
