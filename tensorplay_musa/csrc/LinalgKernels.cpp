// Dense linear algebra kernels on MUSA via muSOLVER + muBLAS:
//   linalg_cholesky / linalg_cholesky_ex
//   linalg_lu_factor / linalg_lu_factor_ex / linalg_lu_solve
//   linalg_solve / linalg_solve_ex / linalg_solve_triangular
//   linalg_inv / linalg_inv_ex
//   linalg_det / linalg_slogdet
//   linalg_qr
//   linalg_svd / linalg_svdvals
//   linalg_eigh / linalg_eigvalsh

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <musolverDn.h>

#include "CpuFallback.h"
#include "Dispatcher.h"
#include "MusaBlas.h"
#include "MusaKernels.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

namespace {

namespace sig = kernel_signatures;

constexpr int kMaxDevices = 64;

#define TP_MUSOLVER_CHECK(expr)                                                          \
    do {                                                                                 \
        const musolverStatus_t _st = (expr);                                             \
        TP_CHECK(_st == MUSOLVER_STATUS_SUCCESS, "muSOLVER error ",                      \
                 static_cast<int>(_st), " (", #expr, ")");                               \
    } while (0)

#define TP_MUBLAS_CHECK(expr)                                                            \
    do {                                                                                 \
        const mublasStatus_t _st = (expr);                                               \
        TP_CHECK(_st == MUBLAS_STATUS_SUCCESS, "muBLAS error ",                          \
                 static_cast<int>(_st), " (", #expr, ")");                               \
    } while (0)

musolverDnHandle_t solver_handle(int index) {
    struct Handles {
        std::array<musolverDnHandle_t, kMaxDevices> h{};
    };
    thread_local Handles* local = new Handles();
    if (index < 0 || index >= kMaxDevices) return nullptr;
    musolverDnHandle_t& h = local->h[index];
    if (h == nullptr) {
        DeviceGuard guard(index);
        TP_MUSOLVER_CHECK(musolverDnCreate(&h));
    }
    TP_MUSOLVER_CHECK(musolverDnSetStream(h, stream(index)));
    return h;
}

// muSOLVER routines may internally touch the legacy default stream or host
// helpers even when bound to a non-blocking stream.  Drain our non-blocking
// stream before entering muSOLVER, and drain both streams afterwards before
// releasing workspaces or running subsequent kernels on ``stream(index)``.
void solver_sync_before(int index) {
    TP_MUSA_CHECK(musaStreamSynchronize(stream(index)));
}

void solver_sync_after(int index) {
    TP_MUSA_CHECK(musaStreamSynchronize(stream(index)));
    TP_MUSA_CHECK(musaStreamSynchronize(nullptr));
}

bool linalg_real_ok(DType dt) { return dt == DType::Float32 || dt == DType::Float64; }

std::vector<int64_t> batch_dims(const Tensor& t) {
    return std::vector<int64_t>(t.sizes().begin(), t.sizes().end() - 2);
}

int64_t batch_count_of(const Tensor& t) {
    const int64_t plane = t.size(-2) * t.size(-1);
    return plane == 0 ? 0 : t.numel() / plane;
}

// Physically pack each matrix slice into column-major storage:
// [..., M, N] -> transpose(-2, -1) -> contiguous [..., N, M] (col-major for M x N).
Tensor to_col_major(const Tensor& a) {
    return contiguous_on_device(a.transpose(-2, -1));
}

// Convert contiguous col-major [..., N, M] back to row-major contiguous [..., M, N].
Tensor from_col_major(const Tensor& cm) {
    return contiguous_on_device(cm.transpose(-2, -1));
}

// ---------------------------------------------------------------------------
// Cholesky: linalg_cholesky / linalg_cholesky_ex
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> cholesky_ex_kernel(const Tensor& A, bool upper, bool check_errors) {
    if (!linalg_real_ok(A.dtype()) || A.dim() < 2 || A.size(-1) != A.size(-2)) {
        return cpu_fallback::Kernel<"linalg_cholesky_ex", sig::linalg_cholesky_ex>::call(
            A, upper, check_errors);
    }
    const int index = index_of(A.device());
    const int64_t n = A.size(-1);
    const auto bdims = batch_dims(A);
    const int64_t batches = batch_count_of(A);
    Tensor info = empty_on(bdims, DType::Int32, index);
    info.zero_();
    if (n == 0 || batches == 0) {
        return {empty_on(A.sizes().vec(), A.dtype(), index), info};
    }

    Tensor cm = to_col_major(A);
    musolverDnHandle_t h = solver_handle(index);
    const mublasFillMode_t uplo = upper ? MUBLAS_FILL_MODE_UPPER : MUBLAS_FILL_MODE_LOWER;
    DeviceGuard guard(index);
    solver_sync_before(index);

    if (A.dtype() == DType::Float32) {
        float* base = cm.data_ptr<float>();
        int* info_ptr = info.data_ptr<int>();
        if (batches == 1) {
            int lwork = 0;
            TP_MUSOLVER_CHECK(musolverDnSpotrf_bufferSize(h, uplo, static_cast<int>(n), base,
                                                          static_cast<int>(n), &lwork));
            DataPtr work = allocator()->allocate(std::max(lwork, 1) * sizeof(float),
                                                 Device(DeviceType::PrivateUse1, index));
            TP_MUSOLVER_CHECK(musolverDnSpotrf(h, uplo, static_cast<int>(n), base,
                                               static_cast<int>(n),
                                               static_cast<float*>(work.get()), lwork, info_ptr));
            solver_sync_after(index);
        } else {
            std::vector<float*> h_ptrs(static_cast<size_t>(batches));
            for (int64_t b = 0; b < batches; ++b) h_ptrs[static_cast<size_t>(b)] = base + b * n * n;
            DataPtr d_ptrs = allocator()->allocate(h_ptrs.size() * sizeof(float*),
                                                   Device(DeviceType::PrivateUse1, index));
            copy_to_device(d_ptrs.get(), h_ptrs.data(), h_ptrs.size() * sizeof(float*), index,
                           false);
            TP_MUSOLVER_CHECK(musolverDnSpotrfBatched(h, uplo, static_cast<int>(n),
                                                      static_cast<float**>(d_ptrs.get()),
                                                      static_cast<int>(n), info_ptr,
                                                      static_cast<int>(batches)));
            solver_sync_after(index);
        }
    } else {
        double* base = cm.data_ptr<double>();
        int* info_ptr = info.data_ptr<int>();
        if (batches == 1) {
            int lwork = 0;
            TP_MUSOLVER_CHECK(musolverDnDpotrf_bufferSize(h, uplo, static_cast<int>(n), base,
                                                          static_cast<int>(n), &lwork));
            DataPtr work = allocator()->allocate(std::max(lwork, 1) * sizeof(double),
                                                 Device(DeviceType::PrivateUse1, index));
            TP_MUSOLVER_CHECK(musolverDnDpotrf(h, uplo, static_cast<int>(n), base,
                                               static_cast<int>(n),
                                               static_cast<double*>(work.get()), lwork, info_ptr));
            solver_sync_after(index);
        } else {
            std::vector<double*> h_ptrs(static_cast<size_t>(batches));
            for (int64_t b = 0; b < batches; ++b) h_ptrs[static_cast<size_t>(b)] = base + b * n * n;
            DataPtr d_ptrs = allocator()->allocate(h_ptrs.size() * sizeof(double*),
                                                   Device(DeviceType::PrivateUse1, index));
            copy_to_device(d_ptrs.get(), h_ptrs.data(), h_ptrs.size() * sizeof(double*), index,
                           false);
            TP_MUSOLVER_CHECK(musolverDnDpotrfBatched(h, uplo, static_cast<int>(n),
                                                      static_cast<double**>(d_ptrs.get()),
                                                      static_cast<int>(n), info_ptr,
                                                      static_cast<int>(batches)));
            solver_sync_after(index);
        }
    }

    if (check_errors) {
        std::vector<int> h_info(static_cast<size_t>(batches));
        copy_to_host(h_info.data(), info.data_ptr(), h_info.size() * sizeof(int), index, false);
        for (int v : h_info) {
            TP_CHECK(v == 0, "linalg.cholesky: matrix is not positive-definite (info=", v, ")");
        }
    }

    Tensor res = from_col_major(cm);
    res = upper ? Tensor::triu(res, 0) : Tensor::tril(res, 0);
    return {res, info};
}

Tensor cholesky_kernel(const Tensor& A, bool upper) {
    return std::get<0>(cholesky_ex_kernel(A, upper, true));
}

// ---------------------------------------------------------------------------
// LU Factorization & Solve: linalg_lu_factor / linalg_lu_factor_ex / linalg_lu_solve
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor, Tensor> lu_factor_ex_kernel(const Tensor& A, bool pivot,
                                                       bool check_errors) {
    if (!pivot || !linalg_real_ok(A.dtype()) || A.dim() < 2) {
        return cpu_fallback::Kernel<"linalg_lu_factor_ex", sig::linalg_lu_factor_ex>::call(
            A, pivot, check_errors);
    }
    const int index = index_of(A.device());
    const int64_t m = A.size(-2), n = A.size(-1), k = std::min(m, n);
    const auto bdims = batch_dims(A);
    const int64_t batches = batch_count_of(A);
    std::vector<int64_t> piv_shape = bdims;
    piv_shape.push_back(k);

    Tensor pivots = empty_on(piv_shape, DType::Int32, index);
    Tensor info = empty_on(bdims, DType::Int32, index);
    info.zero_();
    if (batches == 0 || k == 0) {
        return {empty_on(A.sizes().vec(), A.dtype(), index), pivots, info};
    }

    Tensor cm = to_col_major(A);
    musolverDnHandle_t h = solver_handle(index);
    DeviceGuard guard(index);
    solver_sync_before(index);

    if (A.dtype() == DType::Float32) {
        int lwork = 0;
        TP_MUSOLVER_CHECK(musolverDnSgetrf_bufferSize(h, static_cast<int>(m), static_cast<int>(n),
                                                      cm.data_ptr<float>(), static_cast<int>(m),
                                                      &lwork));
        DataPtr work = allocator()->allocate(std::max(lwork, 1) * sizeof(float),
                                             Device(DeviceType::PrivateUse1, index));
        float* base = cm.data_ptr<float>();
        int* piv_ptr = pivots.data_ptr<int>();
        int* info_ptr = info.data_ptr<int>();
        for (int64_t b = 0; b < batches; ++b) {
            TP_MUSOLVER_CHECK(musolverDnSgetrf(h, static_cast<int>(m), static_cast<int>(n),
                                               base + b * m * n, static_cast<int>(m),
                                               static_cast<float*>(work.get()), piv_ptr + b * k,
                                               info_ptr + b));
        }
        solver_sync_after(index);
    } else {
        int lwork = 0;
        TP_MUSOLVER_CHECK(musolverDnDgetrf_bufferSize(h, static_cast<int>(m), static_cast<int>(n),
                                                      cm.data_ptr<double>(), static_cast<int>(m),
                                                      &lwork));
        DataPtr work = allocator()->allocate(std::max(lwork, 1) * sizeof(double),
                                             Device(DeviceType::PrivateUse1, index));
        double* base = cm.data_ptr<double>();
        int* piv_ptr = pivots.data_ptr<int>();
        int* info_ptr = info.data_ptr<int>();
        for (int64_t b = 0; b < batches; ++b) {
            TP_MUSOLVER_CHECK(musolverDnDgetrf(h, static_cast<int>(m), static_cast<int>(n),
                                               base + b * m * n, static_cast<int>(m),
                                               static_cast<double*>(work.get()), piv_ptr + b * k,
                                               info_ptr + b));
        }
        solver_sync_after(index);
    }

    if (check_errors) {
        std::vector<int> h_info(static_cast<size_t>(batches));
        copy_to_host(h_info.data(), info.data_ptr(), h_info.size() * sizeof(int), index, false);
        for (int v : h_info) {
            TP_CHECK(v == 0, "linalg.lu_factor: matrix is singular (info=", v, ")");
        }
    }
    return {from_col_major(cm), pivots, info};
}

std::tuple<Tensor, Tensor> lu_factor_kernel(const Tensor& A, bool pivot) {
    auto [lu, piv, info] = lu_factor_ex_kernel(A, pivot, false);
    (void)info;
    return {lu, piv};
}

Tensor lu_solve_kernel(const Tensor& LU, const Tensor& pivots, const Tensor& B, bool left,
                       bool adjoint) {
    if (!linalg_real_ok(LU.dtype()) || LU.dtype() != B.dtype() || LU.dim() < 2 || B.dim() < 2 ||
        LU.size(-1) != LU.size(-2)) {
        return cpu_fallback::Kernel<"linalg_lu_solve", sig::linalg_lu_solve>::call(
            LU, pivots, B, left, adjoint);
    }
    if (!left) {
        // X @ A = B  <=>  A^T @ X^T = B^T
        return lu_solve_kernel(LU, pivots, B.transpose(-2, -1), true, !adjoint)
            .transpose(-2, -1)
            .contiguous();
    }
    const int index = index_of(LU.device());
    const int64_t n = LU.size(-1);
    const int64_t nrhs = B.size(-1);
    if (B.size(-2) != n || batch_dims(LU) != batch_dims(B)) {
        return cpu_fallback::Kernel<"linalg_lu_solve", sig::linalg_lu_solve>::call(
            LU, pivots, B, left, adjoint);
    }
    const int64_t batches = batch_count_of(LU);
    if (batches == 0 || n == 0 || nrhs == 0) {
        return empty_on(B.sizes().vec(), B.dtype(), index);
    }

    Tensor lu_cm = to_col_major(LU);
    Tensor b_cm = to_col_major(B);
    Tensor piv_c = contiguous_on_device(
        pivots.dtype() == DType::Int32 ? pivots : to_dtype(pivots, DType::Int32));
    Tensor info = empty_on({batches}, DType::Int32, index);

    musolverDnHandle_t h = solver_handle(index);
    const mublasOperation_t trans = adjoint ? MUBLAS_OP_T : MUBLAS_OP_N;
    DeviceGuard guard(index);
    solver_sync_before(index);

    if (LU.dtype() == DType::Float32) {
        const float* lu_base = lu_cm.data_ptr<float>();
        float* b_base = b_cm.data_ptr<float>();
        const int* piv_base = piv_c.data_ptr<int>();
        int* info_ptr = info.data_ptr<int>();
        for (int64_t b = 0; b < batches; ++b) {
            TP_MUSOLVER_CHECK(musolverDnSgetrs(h, trans, static_cast<int>(n),
                                               static_cast<int>(nrhs), lu_base + b * n * n,
                                               static_cast<int>(n), piv_base + b * n,
                                               b_base + b * n * nrhs, static_cast<int>(n),
                                               info_ptr + b));
        }
    } else {
        const double* lu_base = lu_cm.data_ptr<double>();
        double* b_base = b_cm.data_ptr<double>();
        const int* piv_base = piv_c.data_ptr<int>();
        int* info_ptr = info.data_ptr<int>();
        for (int64_t b = 0; b < batches; ++b) {
            TP_MUSOLVER_CHECK(musolverDnDgetrs(h, trans, static_cast<int>(n),
                                               static_cast<int>(nrhs), lu_base + b * n * n,
                                               static_cast<int>(n), piv_base + b * n,
                                               b_base + b * n * nrhs, static_cast<int>(n),
                                               info_ptr + b));
        }
    }
    solver_sync_after(index);
    return from_col_major(b_cm);
}

// ---------------------------------------------------------------------------
// Solve / Inverse / Det / Slogdet (built on muSOLVER LU)
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> solve_ex_kernel(const Tensor& A, const Tensor& B, bool left,
                                           bool check_errors) {
    if (!linalg_real_ok(A.dtype()) || A.dtype() != B.dtype() || A.dim() < 2 ||
        A.size(-1) != A.size(-2)) {
        return cpu_fallback::Kernel<"linalg_solve_ex", sig::linalg_solve_ex>::call(
            A, B, left, check_errors);
    }
    const bool b_is_vec = (B.dim() == A.dim() - 1);
    Tensor b_mat = b_is_vec ? B.unsqueeze(-1) : B;
    if (batch_dims(A) != batch_dims(b_mat)) {
        return cpu_fallback::Kernel<"linalg_solve_ex", sig::linalg_solve_ex>::call(
            A, B, left, check_errors);
    }
    auto [lu, piv, info] = lu_factor_ex_kernel(A, true, check_errors);
    Tensor x = lu_solve_kernel(lu, piv, b_mat, left, false);
    if (b_is_vec) x = x.squeeze(-1);
    return {x, info};
}

Tensor solve_kernel(const Tensor& A, const Tensor& B, bool left) {
    return std::get<0>(solve_ex_kernel(A, B, left, true));
}

std::tuple<Tensor, Tensor> inv_ex_kernel(const Tensor& A, bool check_errors) {
    if (!linalg_real_ok(A.dtype()) || A.dim() < 2 || A.size(-1) != A.size(-2)) {
        return cpu_fallback::Kernel<"linalg_inv_ex", sig::linalg_inv_ex>::call(A, check_errors);
    }
    const int index = index_of(A.device());
    const int64_t n = A.size(-1);
    auto [lu, piv, info] = lu_factor_ex_kernel(A, true, check_errors);
    // Build batched identity matrix on device.
    Tensor eye_cpu = Tensor::eye(n, n, A.dtype(), Device(DeviceType::CPU));
    Tensor eye_dev = empty_on({n, n}, A.dtype(), index);
    copy_to_device(eye_dev.data_ptr(), eye_cpu.data_ptr(),
                   static_cast<size_t>(eye_cpu.numel()) * elementSize(A.dtype()), index, false);
    Tensor rhs = contiguous_on_device(eye_dev.expand(A.sizes().vec()));
    Tensor inv = lu_solve_kernel(lu, piv, rhs, true, false);
    return {inv, info};
}

Tensor inv_kernel(const Tensor& A) { return std::get<0>(inv_ex_kernel(A, true)); }

std::tuple<Tensor, Tensor> slogdet_kernel(const Tensor& A) {
    if (!linalg_real_ok(A.dtype()) || A.dim() < 2 || A.size(-1) != A.size(-2)) {
        return cpu_fallback::Kernel<"linalg_slogdet", sig::linalg_slogdet>::call(A);
    }
    const int index = index_of(A.device());
    const int64_t n = A.size(-1);
    const auto bdims = batch_dims(A);
    const int64_t batches = batch_count_of(A);
    if (n == 0 || batches == 0) {
        Tensor sign = empty_on(bdims, A.dtype(), index);
        Tensor logabs = empty_on(bdims, A.dtype(), index);
        sign.fill_(Scalar(1.0));
        logabs.zero_();
        return {sign, logabs};
    }
    auto [lu, piv, info] = lu_factor_ex_kernel(A, true, false);
    (void)info;
    // Extract diagonal of U and pivot parity on host (tiny O(B*N) vector) for exact sign & logabsdet.
    Tensor diag = lu.diagonal(0, -2, -1).contiguous();
    Tensor diag_f64 = diag.dtype() == DType::Float64 ? diag : to_dtype(diag, DType::Float64);
    std::vector<double> h_diag(static_cast<size_t>(batches * n));
    std::vector<int> h_piv(static_cast<size_t>(batches * n));
    copy_to_host(h_diag.data(), diag_f64.data_ptr(), h_diag.size() * sizeof(double), index, false);
    copy_to_host(h_piv.data(), piv.data_ptr(), h_piv.size() * sizeof(int), index, false);

    std::vector<double> h_sign(static_cast<size_t>(batches));
    std::vector<double> h_logabs(static_cast<size_t>(batches));
    for (int64_t b = 0; b < batches; ++b) {
        double sgn = 1.0;
        double logabs = 0.0;
        bool zero = false;
        for (int64_t i = 0; i < n; ++i) {
            if (h_piv[static_cast<size_t>(b * n + i)] != static_cast<int>(i + 1)) sgn = -sgn;
            const double v = h_diag[static_cast<size_t>(b * n + i)];
            if (v == 0.0) {
                zero = true;
            } else {
                if (v < 0.0) sgn = -sgn;
                logabs += std::log(std::abs(v));
            }
        }
        h_sign[static_cast<size_t>(b)] = zero ? 0.0 : sgn;
        h_logabs[static_cast<size_t>(b)] = zero ? -std::numeric_limits<double>::infinity() : logabs;
    }

    Tensor sign_f64 = empty_on(bdims, DType::Float64, index);
    Tensor logabs_f64 = empty_on(bdims, DType::Float64, index);
    copy_to_device(sign_f64.data_ptr(), h_sign.data(), h_sign.size() * sizeof(double), index, false);
    copy_to_device(logabs_f64.data_ptr(), h_logabs.data(), h_logabs.size() * sizeof(double), index,
                   false);
    if (A.dtype() == DType::Float64) return {sign_f64, logabs_f64};
    return {to_dtype(sign_f64, A.dtype()), to_dtype(logabs_f64, A.dtype())};
}

Tensor det_kernel(const Tensor& A) {
    if (!linalg_real_ok(A.dtype()) || A.dim() < 2 || A.size(-1) != A.size(-2)) {
        return cpu_fallback::Kernel<"linalg_det", sig::linalg_det>::call(A);
    }
    auto [sign, logabs] = slogdet_kernel(A);
    return sign.mul(logabs.exp());
}

// ---------------------------------------------------------------------------
// Triangular Solve: linalg_solve_triangular (muBLAS TRSM)
// ---------------------------------------------------------------------------

Tensor solve_triangular_kernel(const Tensor& A, const Tensor& B, bool upper, bool left,
                               bool unitriangular) {
    if (!linalg_real_ok(A.dtype()) || A.dtype() != B.dtype() || A.dim() < 2 || B.dim() < 2 ||
        A.size(-1) != A.size(-2) || batch_dims(A) != batch_dims(B)) {
        return cpu_fallback::Kernel<"linalg_solve_triangular", sig::linalg_solve_triangular>::call(
            A, B, upper, left, unitriangular);
    }
    const int index = index_of(A.device());
    const int64_t m = B.size(-2), n = B.size(-1), k = A.size(-1);
    const int64_t batches = batch_count_of(B);
    if (batches == 0 || m == 0 || n == 0) return empty_on(B.sizes().vec(), B.dtype(), index);

    Tensor a_cm = to_col_major(A);
    Tensor b_cm = to_col_major(B);
    mublasHandle_t h = blas_handle(index);
    const mublasSideMode_t side = left ? MUBLAS_SIDE_LEFT : MUBLAS_SIDE_RIGHT;
    const mublasFillMode_t uplo = upper ? MUBLAS_FILL_MODE_UPPER : MUBLAS_FILL_MODE_LOWER;
    const mublasDiagType_t diag = unitriangular ? MUBLAS_DIAG_UNIT : MUBLAS_DIAG_NON_UNIT;
    DeviceGuard guard(index);

    if (A.dtype() == DType::Float32) {
        const float alpha = 1.0f;
        const float* a_base = a_cm.data_ptr<float>();
        float* b_base = b_cm.data_ptr<float>();
        for (int64_t b = 0; b < batches; ++b) {
            TP_MUBLAS_CHECK(mublasStrsm(h, side, uplo, MUBLAS_OP_N, diag, static_cast<int>(m),
                                        static_cast<int>(n), &alpha, a_base + b * k * k,
                                        static_cast<int>(k), b_base + b * m * n,
                                        static_cast<int>(m)));
        }
    } else {
        const double alpha = 1.0;
        const double* a_base = a_cm.data_ptr<double>();
        double* b_base = b_cm.data_ptr<double>();
        for (int64_t b = 0; b < batches; ++b) {
            TP_MUBLAS_CHECK(mublasDtrsm(h, side, uplo, MUBLAS_OP_N, diag, static_cast<int>(m),
                                        static_cast<int>(n), &alpha, a_base + b * k * k,
                                        static_cast<int>(k), b_base + b * m * n,
                                        static_cast<int>(m)));
        }
    }
    return from_col_major(b_cm);
}

// ---------------------------------------------------------------------------
// QR Decomposition: linalg_qr (muSOLVER geqrf + orgqr)
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> qr_kernel(const Tensor& A, const std::string& mode) {
    if (!linalg_real_ok(A.dtype()) || A.dim() < 2 ||
        (mode != "reduced" && mode != "complete" && mode != "r")) {
        return cpu_fallback::Kernel<"linalg_qr", sig::linalg_qr>::call(A, mode);
    }
    const int index = index_of(A.device());
    const int64_t m = A.size(-2), n = A.size(-1), k = std::min(m, n);
    const auto bdims = batch_dims(A);
    const int64_t batches = batch_count_of(A);
    const int64_t q_cols = (mode == "complete") ? m : k;
    const int64_t r_rows = (mode == "complete") ? m : k;

    std::vector<int64_t> q_shape = bdims;
    q_shape.push_back(m);
    q_shape.push_back(q_cols);
    std::vector<int64_t> r_shape = bdims;
    r_shape.push_back(r_rows);
    r_shape.push_back(n);

    if (batches == 0 || k == 0) {
        Tensor q = (mode == "r") ? empty_on({0}, A.dtype(), index)
                                 : empty_on(q_shape, A.dtype(), index);
        Tensor r = empty_on(r_shape, A.dtype(), index);
        return {q, r};
    }

    Tensor cm = to_col_major(A);
    Tensor tau = empty_on({batches, k}, A.dtype(), index);
    Tensor info = empty_on({batches}, DType::Int32, index);
    musolverDnHandle_t h = solver_handle(index);
    DeviceGuard guard(index);
    solver_sync_before(index);

    if (A.dtype() == DType::Float32) {
        int lwork = 0;
        TP_MUSOLVER_CHECK(musolverDnSgeqrf_bufferSize(h, static_cast<int>(m), static_cast<int>(n),
                                                      cm.data_ptr<float>(), static_cast<int>(m),
                                                      &lwork));
        DataPtr work = allocator()->allocate(std::max(lwork, 1) * sizeof(float),
                                             Device(DeviceType::PrivateUse1, index));
        float* base = cm.data_ptr<float>();
        float* tau_base = tau.data_ptr<float>();
        int* info_ptr = info.data_ptr<int>();
        for (int64_t b = 0; b < batches; ++b) {
            TP_MUSOLVER_CHECK(musolverDnSgeqrf(h, static_cast<int>(m), static_cast<int>(n),
                                               base + b * m * n, static_cast<int>(m),
                                               tau_base + b * k, static_cast<float*>(work.get()),
                                               lwork, info_ptr + b));
        }
        solver_sync_after(index);
    } else {
        int lwork = 0;
        TP_MUSOLVER_CHECK(musolverDnDgeqrf_bufferSize(h, static_cast<int>(m), static_cast<int>(n),
                                                      cm.data_ptr<double>(), static_cast<int>(m),
                                                      &lwork));
        DataPtr work = allocator()->allocate(std::max(lwork, 1) * sizeof(double),
                                             Device(DeviceType::PrivateUse1, index));
        double* base = cm.data_ptr<double>();
        double* tau_base = tau.data_ptr<double>();
        int* info_ptr = info.data_ptr<int>();
        for (int64_t b = 0; b < batches; ++b) {
            TP_MUSOLVER_CHECK(musolverDnDgeqrf(h, static_cast<int>(m), static_cast<int>(n),
                                               base + b * m * n, static_cast<int>(m),
                                               tau_base + b * k, static_cast<double*>(work.get()),
                                               lwork, info_ptr + b));
        }
        solver_sync_after(index);
    }

    Tensor rm = from_col_major(cm);
    Tensor R = Tensor::triu(rm.narrow(-2, 0, r_rows).contiguous(), 0);
    if (mode == "r") {
        return {empty_on({0}, A.dtype(), index), R};
    }

    // Build Q in col-major buffer of shape (..., q_cols, m).
    std::vector<int64_t> qcm_shape = bdims;
    qcm_shape.push_back(q_cols);
    qcm_shape.push_back(m);
    Tensor q_cm = empty_on(qcm_shape, A.dtype(), index);
    q_cm.zero_();
    strided_copy(q_cm.narrow(-2, 0, k), cm.narrow(-2, 0, k));
    solver_sync_before(index);

    if (A.dtype() == DType::Float32) {
        int lwork = 0;
        TP_MUSOLVER_CHECK(musolverDnSorgqr_bufferSize(
            h, static_cast<int>(m), static_cast<int>(q_cols), static_cast<int>(k),
            q_cm.data_ptr<float>(), static_cast<int>(m), tau.data_ptr<float>(), &lwork));
        DataPtr work = allocator()->allocate(std::max(lwork, 1) * sizeof(float),
                                             Device(DeviceType::PrivateUse1, index));
        float* base = q_cm.data_ptr<float>();
        float* tau_base = tau.data_ptr<float>();
        int* info_ptr = info.data_ptr<int>();
        for (int64_t b = 0; b < batches; ++b) {
            TP_MUSOLVER_CHECK(musolverDnSorgqr(h, static_cast<int>(m), static_cast<int>(q_cols),
                                               static_cast<int>(k), base + b * m * q_cols,
                                               static_cast<int>(m), tau_base + b * k,
                                               static_cast<float*>(work.get()), lwork,
                                               info_ptr + b));
        }
        solver_sync_after(index);
    } else {
        int lwork = 0;
        TP_MUSOLVER_CHECK(musolverDnDorgqr_bufferSize(
            h, static_cast<int>(m), static_cast<int>(q_cols), static_cast<int>(k),
            q_cm.data_ptr<double>(), static_cast<int>(m), tau.data_ptr<double>(), &lwork));
        DataPtr work = allocator()->allocate(std::max(lwork, 1) * sizeof(double),
                                             Device(DeviceType::PrivateUse1, index));
        double* base = q_cm.data_ptr<double>();
        double* tau_base = tau.data_ptr<double>();
        int* info_ptr = info.data_ptr<int>();
        for (int64_t b = 0; b < batches; ++b) {
            TP_MUSOLVER_CHECK(musolverDnDorgqr(h, static_cast<int>(m), static_cast<int>(q_cols),
                                               static_cast<int>(k), base + b * m * q_cols,
                                               static_cast<int>(m), tau_base + b * k,
                                               static_cast<double*>(work.get()), lwork,
                                               info_ptr + b));
        }
        solver_sync_after(index);
    }
    return {from_col_major(q_cm), R};
}

// ---------------------------------------------------------------------------
// SVD: linalg_svd / linalg_svdvals (muSOLVER gesvd)
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor, Tensor> svd_kernel(const Tensor& A, bool full_matrices,
                                              const std::optional<std::string>& driver) {
    (void)driver;
    if (!linalg_real_ok(A.dtype()) || A.dim() < 2) {
        return cpu_fallback::Kernel<"linalg_svd", sig::linalg_svd>::call(A, full_matrices, driver);
    }
    const int64_t m = A.size(-2), n = A.size(-1);
    // muSOLVER gesvd requires m >= n; for wide matrices (m < n), run on A^T!
    if (m < n) {
        auto [Ut, S, Vht] = svd_kernel(A.transpose(-2, -1).contiguous(), full_matrices, driver);
        return {Vht.transpose(-2, -1).contiguous(), S, Ut.transpose(-2, -1).contiguous()};
    }

    const int index = index_of(A.device());
    const int64_t k = n;
    const auto bdims = batch_dims(A);
    const int64_t batches = batch_count_of(A);
    const int64_t u_cols = full_matrices ? m : k;

    std::vector<int64_t> s_shape = bdims;
    s_shape.push_back(k);
    std::vector<int64_t> ucm_shape = bdims;
    ucm_shape.push_back(u_cols);
    ucm_shape.push_back(m);
    std::vector<int64_t> vtcm_shape = bdims;
    vtcm_shape.push_back(n);
    vtcm_shape.push_back(n);

    Tensor S = empty_on(s_shape, A.dtype(), index);
    Tensor U_cm = empty_on(ucm_shape, A.dtype(), index);
    Tensor VT_cm = empty_on(vtcm_shape, A.dtype(), index);
    if (batches == 0 || k == 0) {
        return {from_col_major(U_cm), S, from_col_major(VT_cm)};
    }

    Tensor A_cm = to_col_major(A);
    Tensor info = empty_on({batches}, DType::Int32, index);
    musolverDnHandle_t h = solver_handle(index);
    const signed char jobu = full_matrices ? 'A' : 'S';
    const signed char jobvt = 'A';
    DeviceGuard guard(index);
    solver_sync_before(index);

    if (A.dtype() == DType::Float32) {
        int lwork = 0;
        TP_MUSOLVER_CHECK(
            musolverDnSgesvd_bufferSize(h, static_cast<int>(m), static_cast<int>(n), &lwork));
        DataPtr work = allocator()->allocate(std::max(lwork, 1) * sizeof(float),
                                             Device(DeviceType::PrivateUse1, index));
        DataPtr rwork = allocator()->allocate(std::max<int64_t>(k, 1) * sizeof(float),
                                              Device(DeviceType::PrivateUse1, index));
        float* a_base = A_cm.data_ptr<float>();
        float* s_base = S.data_ptr<float>();
        float* u_base = U_cm.data_ptr<float>();
        float* vt_base = VT_cm.data_ptr<float>();
        int* info_ptr = info.data_ptr<int>();
        for (int64_t b = 0; b < batches; ++b) {
            TP_MUSOLVER_CHECK(musolverDnSgesvd(
                h, jobu, jobvt, static_cast<int>(m), static_cast<int>(n), a_base + b * m * n,
                static_cast<int>(m), s_base + b * k, u_base + b * m * u_cols, static_cast<int>(m),
                vt_base + b * n * n, static_cast<int>(n), static_cast<float*>(work.get()), lwork,
                static_cast<float*>(rwork.get()), info_ptr + b));
        }
        solver_sync_after(index);
    } else {
        int lwork = 0;
        TP_MUSOLVER_CHECK(
            musolverDnDgesvd_bufferSize(h, static_cast<int>(m), static_cast<int>(n), &lwork));
        DataPtr work = allocator()->allocate(std::max(lwork, 1) * sizeof(double),
                                             Device(DeviceType::PrivateUse1, index));
        DataPtr rwork = allocator()->allocate(std::max<int64_t>(k, 1) * sizeof(double),
                                              Device(DeviceType::PrivateUse1, index));
        double* a_base = A_cm.data_ptr<double>();
        double* s_base = S.data_ptr<double>();
        double* u_base = U_cm.data_ptr<double>();
        double* vt_base = VT_cm.data_ptr<double>();
        int* info_ptr = info.data_ptr<int>();
        for (int64_t b = 0; b < batches; ++b) {
            TP_MUSOLVER_CHECK(musolverDnDgesvd(
                h, jobu, jobvt, static_cast<int>(m), static_cast<int>(n), a_base + b * m * n,
                static_cast<int>(m), s_base + b * k, u_base + b * m * u_cols, static_cast<int>(m),
                vt_base + b * n * n, static_cast<int>(n), static_cast<double*>(work.get()), lwork,
                static_cast<double*>(rwork.get()), info_ptr + b));
        }
        solver_sync_after(index);
    }
    return {from_col_major(U_cm), S, from_col_major(VT_cm)};
}

Tensor svdvals_kernel(const Tensor& A, const std::optional<std::string>& driver) {
    return std::get<1>(svd_kernel(A, false, driver));
}

// ---------------------------------------------------------------------------
// Symmetric Eigendecomposition: linalg_eigh / linalg_eigvalsh (muSOLVER syevd)
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> eigh_impl(const Tensor& A, const std::string& UPLO, bool vectors) {
    if (!linalg_real_ok(A.dtype()) || A.dim() < 2 || A.size(-1) != A.size(-2)) {
        if (vectors) {
            return cpu_fallback::Kernel<"linalg_eigh", sig::linalg_eigh>::call(A, UPLO);
        }
        return {cpu_fallback::Kernel<"linalg_eigvalsh", sig::linalg_eigvalsh>::call(A, UPLO),
                Tensor()};
    }
    const int index = index_of(A.device());
    const int64_t n = A.size(-1);
    const auto bdims = batch_dims(A);
    const int64_t batches = batch_count_of(A);
    std::vector<int64_t> w_shape = bdims;
    w_shape.push_back(n);

    Tensor W = empty_on(w_shape, A.dtype(), index);
    if (batches == 0 || n == 0) {
        return {W, vectors ? empty_on(A.sizes().vec(), A.dtype(), index) : Tensor()};
    }

    Tensor A_cm = to_col_major(A);
    Tensor info = empty_on({batches}, DType::Int32, index);
    musolverDnHandle_t h = solver_handle(index);
    const musolverEigMode_t jobz =
        vectors ? MUSOLVER_EIG_MODE_VECTOR : MUSOLVER_EIG_MODE_NOVECTOR;
    const mublasFillMode_t uplo =
        (!UPLO.empty() && (UPLO[0] == 'U' || UPLO[0] == 'u')) ? MUBLAS_FILL_MODE_UPPER
                                                              : MUBLAS_FILL_MODE_LOWER;
    DeviceGuard guard(index);
    solver_sync_before(index);

    if (A.dtype() == DType::Float32) {
        int lwork = 0;
        TP_MUSOLVER_CHECK(musolverDnSsyevd_bufferSize(
            h, jobz, uplo, static_cast<int>(n), A_cm.data_ptr<float>(), static_cast<int>(n),
            W.data_ptr<float>(), &lwork));
        DataPtr work = allocator()->allocate(std::max(lwork, 1) * sizeof(float),
                                             Device(DeviceType::PrivateUse1, index));
        float* a_base = A_cm.data_ptr<float>();
        float* w_base = W.data_ptr<float>();
        int* info_ptr = info.data_ptr<int>();
        for (int64_t b = 0; b < batches; ++b) {
            TP_MUSOLVER_CHECK(musolverDnSsyevd(h, jobz, uplo, static_cast<int>(n),
                                               a_base + b * n * n, static_cast<int>(n),
                                               w_base + b * n, static_cast<float*>(work.get()),
                                               lwork, info_ptr + b));
        }
        solver_sync_after(index);
    } else {
        int lwork = 0;
        TP_MUSOLVER_CHECK(musolverDnDsyevd_bufferSize(
            h, jobz, uplo, static_cast<int>(n), A_cm.data_ptr<double>(), static_cast<int>(n),
            W.data_ptr<double>(), &lwork));
        DataPtr work = allocator()->allocate(std::max(lwork, 1) * sizeof(double),
                                             Device(DeviceType::PrivateUse1, index));
        double* a_base = A_cm.data_ptr<double>();
        double* w_base = W.data_ptr<double>();
        int* info_ptr = info.data_ptr<int>();
        for (int64_t b = 0; b < batches; ++b) {
            TP_MUSOLVER_CHECK(musolverDnDsyevd(h, jobz, uplo, static_cast<int>(n),
                                               a_base + b * n * n, static_cast<int>(n),
                                               w_base + b * n, static_cast<double*>(work.get()),
                                               lwork, info_ptr + b));
        }
        solver_sync_after(index);
    }
    return {W, vectors ? from_col_major(A_cm) : Tensor()};
}

std::tuple<Tensor, Tensor> eigh_kernel(const Tensor& A, const std::string& UPLO) {
    return eigh_impl(A, UPLO, true);
}

Tensor eigvalsh_kernel(const Tensor& A, const std::string& UPLO) {
    return std::get<0>(eigh_impl(A, UPLO, false));
}

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSALinalgKernels) {
    m.impl("linalg_cholesky", static_cast<sig::linalg_cholesky*>(&cholesky_kernel));
    m.impl("linalg_cholesky_ex", static_cast<sig::linalg_cholesky_ex*>(&cholesky_ex_kernel));
    m.impl("linalg_lu_factor", static_cast<sig::linalg_lu_factor*>(&lu_factor_kernel));
    m.impl("linalg_lu_factor_ex", static_cast<sig::linalg_lu_factor_ex*>(&lu_factor_ex_kernel));
    m.impl("linalg_lu_solve", static_cast<sig::linalg_lu_solve*>(&lu_solve_kernel));
    m.impl("linalg_solve", static_cast<sig::linalg_solve*>(&solve_kernel));
    m.impl("linalg_solve_ex", static_cast<sig::linalg_solve_ex*>(&solve_ex_kernel));
    m.impl("linalg_solve_triangular",
           static_cast<sig::linalg_solve_triangular*>(&solve_triangular_kernel));
    m.impl("linalg_inv", static_cast<sig::linalg_inv*>(&inv_kernel));
    m.impl("linalg_inv_ex", static_cast<sig::linalg_inv_ex*>(&inv_ex_kernel));
    m.impl("linalg_det", static_cast<sig::linalg_det*>(&det_kernel));
    m.impl("linalg_slogdet", static_cast<sig::linalg_slogdet*>(&slogdet_kernel));
    m.impl("linalg_qr", static_cast<sig::linalg_qr*>(&qr_kernel));
    m.impl("linalg_svd", static_cast<sig::linalg_svd*>(&svd_kernel));
    m.impl("linalg_svdvals", static_cast<sig::linalg_svdvals*>(&svdvals_kernel));
    m.impl("linalg_eigh", static_cast<sig::linalg_eigh*>(&eigh_kernel));
    m.impl("linalg_eigvalsh", static_cast<sig::linalg_eigvalsh*>(&eigvalsh_kernel));
}

} // namespace
} // namespace musa
} // namespace tensorplay
