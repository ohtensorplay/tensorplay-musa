#include "MusaBlas.h"

#include <array>
#include <complex>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "MusaAllocator.h"
#include "MusaRuntime.h"

namespace tensorplay {
namespace musa {

namespace {

constexpr int kMaxDevices = 64;
constexpr size_t kLtWorkspaceBytes = 32ULL * 1024ULL * 1024ULL; // 32 MiB

struct Handles {
    std::array<mublasHandle_t, kMaxDevices> blas{};
    std::array<musaStream_t, kMaxDevices> blas_stream{};
    std::array<mublasLtHandle_t, kMaxDevices> lt{};
};

Handles* thread_handles() {
    // Leaked on purpose: destroying handles during interpreter teardown can
    // race the runtime's own shutdown.
    thread_local Handles* local = new Handles();
    return local;
}

mublasLtHandle_t lt_handle(int index) {
    if (index < 0 || index >= kMaxDevices) return nullptr;
    Handles* local = thread_handles();
    mublasLtHandle_t& h = local->lt[index];
    if (h == nullptr) {
        DeviceGuard guard(index);
        if (mublasLtCreate(&h) != MUBLAS_STATUS_SUCCESS) return nullptr;
    }
    return h;
}

uint16_t float_to_f16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = static_cast<int>((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t r = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) ++r;
        return static_cast<uint16_t>(sign | r);
    }
    if (exp >= 31) {
        if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>(sign | 0x7e00u);
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    uint32_t h = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    if (mant & 0x1000u) ++h;
    return static_cast<uint16_t>(h);
}

struct AlphaBeta {
    union {
        uint16_t f16;
        float f32;
        double f64;
        std::complex<float> c64;
        std::complex<double> c128;
    } alpha, beta;
    const void* alpha_ptr = nullptr;
    const void* beta_ptr = nullptr;
    musaDataType_t scale_type = MUSA_R_32F;
};

bool resolve_types(DType dtype, musaDataType_t* data_type, mublasComputeType_t* compute_type,
                   double alpha_val, double beta_val, AlphaBeta* ab) {
    const bool use_tf32 = allow_tf32_blas();
    switch (dtype) {
        case DType::Float32:
            *data_type = MUSA_R_32F;
            *compute_type = use_tf32 ? MUBLAS_COMPUTE_32F_FAST_TF32 : MUBLAS_COMPUTE_32F;
            ab->alpha.f32 = static_cast<float>(alpha_val);
            ab->beta.f32 = static_cast<float>(beta_val);
            ab->alpha_ptr = &ab->alpha.f32;
            ab->beta_ptr = &ab->beta.f32;
            ab->scale_type = MUSA_R_32F;
            return true;
        case DType::Float16:
            // muBLAS / muBLASLt require MUBLAS_COMPUTE_16F + MUSA_R_16F scale
            // when A, B, and C are all MUSA_R_16F; MUBLAS_COMPUTE_32F returns
            // MUBLAS_STATUS_NOT_SUPPORTED on MUSA SDK 5.x.
            *data_type = MUSA_R_16F;
            *compute_type = MUBLAS_COMPUTE_16F;
            ab->alpha.f16 = float_to_f16_bits(static_cast<float>(alpha_val));
            ab->beta.f16 = float_to_f16_bits(static_cast<float>(beta_val));
            ab->alpha_ptr = &ab->alpha.f16;
            ab->beta_ptr = &ab->beta.f16;
            ab->scale_type = MUSA_R_16F;
            return true;
        case DType::BFloat16:
            *data_type = MUSA_R_16BF;
            *compute_type = MUBLAS_COMPUTE_32F;
            ab->alpha.f32 = static_cast<float>(alpha_val);
            ab->beta.f32 = static_cast<float>(beta_val);
            ab->alpha_ptr = &ab->alpha.f32;
            ab->beta_ptr = &ab->beta.f32;
            ab->scale_type = MUSA_R_32F;
            return true;
        case DType::Float64:
            *data_type = MUSA_R_64F;
            *compute_type = MUBLAS_COMPUTE_64F;
            ab->alpha.f64 = alpha_val;
            ab->beta.f64 = beta_val;
            ab->alpha_ptr = &ab->alpha.f64;
            ab->beta_ptr = &ab->beta.f64;
            ab->scale_type = MUSA_R_64F;
            return true;
        case DType::ComplexFloat:
            *data_type = MUSA_C_32F;
            *compute_type = MUBLAS_COMPUTE_32F;
            ab->alpha.c64 = std::complex<float>(static_cast<float>(alpha_val), 0.0f);
            ab->beta.c64 = std::complex<float>(static_cast<float>(beta_val), 0.0f);
            ab->alpha_ptr = &ab->alpha.c64;
            ab->beta_ptr = &ab->beta.c64;
            ab->scale_type = MUSA_C_32F;
            return true;
        case DType::ComplexDouble:
            *data_type = MUSA_C_64F;
            *compute_type = MUBLAS_COMPUTE_64F;
            ab->alpha.c128 = std::complex<double>(alpha_val, 0.0);
            ab->beta.c128 = std::complex<double>(beta_val, 0.0);
            ab->alpha_ptr = &ab->alpha.c128;
            ab->beta_ptr = &ab->beta.c128;
            ab->scale_type = MUSA_C_64F;
            return true;
        default:
            return false;
    }
}

// Heuristic cache for muBLASLt matmul algorithms keyed by shape/layout/dtype/epilogue.
struct LtKey {
    int device;
    int a_dtype;
    int b_dtype;
    int d_dtype;
    int tf32;
    int ta;
    int tb;
    int epilogue;
    int64_t m, n, k, lda, ldb, ldc;

    bool operator==(const LtKey& o) const {
        return device == o.device && a_dtype == o.a_dtype && b_dtype == o.b_dtype &&
               d_dtype == o.d_dtype && tf32 == o.tf32 && ta == o.ta && tb == o.tb &&
               epilogue == o.epilogue && m == o.m && n == o.n && k == o.k && lda == o.lda &&
               ldb == o.ldb && ldc == o.ldc;
    }
};

struct LtKeyHash {
    size_t operator()(const LtKey& x) const {
        size_t h = static_cast<size_t>(x.device) * 1315423911ULL;
        auto mix = [&](int64_t v) {
            h ^= static_cast<size_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(x.a_dtype);
        mix(x.b_dtype);
        mix(x.d_dtype);
        mix(x.tf32);
        mix(x.ta);
        mix(x.tb);
        mix(x.epilogue);
        mix(x.m);
        mix(x.n);
        mix(x.k);
        mix(x.lda);
        mix(x.ldb);
        mix(x.ldc);
        return h;
    }
};

mublasLtEpilogue_t to_mublas_epilogue(LtEpilogue ep, bool has_bias) {
    switch (ep) {
        case LtEpilogue::Default:
            return MUBLASLT_EPILOGUE_DEFAULT;
        case LtEpilogue::Bias:
            return has_bias ? MUBLASLT_EPILOGUE_BIAS : MUBLASLT_EPILOGUE_DEFAULT;
        case LtEpilogue::Relu:
            return MUBLASLT_EPILOGUE_RELU;
        case LtEpilogue::ReluBias:
            return has_bias ? MUBLASLT_EPILOGUE_RELU_BIAS : MUBLASLT_EPILOGUE_RELU;
        case LtEpilogue::Gelu:
            return MUBLASLT_EPILOGUE_GELU;
        case LtEpilogue::GeluBias:
            return has_bias ? MUBLASLT_EPILOGUE_GELU_BIAS : MUBLASLT_EPILOGUE_GELU;
    }
    return MUBLASLT_EPILOGUE_DEFAULT;
}

bool to_musa_data_type(DType dt, musaDataType_t* out) {
    switch (dt) {
        case DType::Float32:
            *out = MUSA_R_32F;
            return true;
        case DType::Float16:
            *out = MUSA_R_16F;
            return true;
        case DType::BFloat16:
            *out = MUSA_R_16BF;
            return true;
        case DType::Float8_e4m3fn:
            *out = MUSA_R_8F_E4M3;
            return true;
        case DType::Float8_e5m2:
            *out = MUSA_R_8F_E5M2;
            return true;
        default:
            return false;
    }
}

struct LtCacheEntry {
    bool supported = false;
    mublasLtMatmulAlgo_t algo{};
    size_t workspace_size = 0;
};

std::mutex g_lt_cache_mu;
std::unordered_map<LtKey, LtCacheEntry, LtKeyHash> g_lt_cache;

} // namespace

mublasHandle_t blas_handle(int index) {
    if (index < 0 || index >= kMaxDevices) return nullptr;
    Handles* local = thread_handles();
    mublasHandle_t& h = local->blas[index];
    if (h == nullptr) {
        DeviceGuard guard(index);
        if (mublasCreate(&h) != MUBLAS_STATUS_SUCCESS) return nullptr;
        local->blas_stream[index] = nullptr;
    }
    const musaStream_t s = stream(index);
    if (local->blas_stream[index] != s) {
        if (mublasSetStream(h, s) != MUBLAS_STATUS_SUCCESS) return nullptr;
        local->blas_stream[index] = s;
    }
    return h;
}

void blas_unbind_stream(int index, musaStream_t s) {
    if (index < 0 || index >= kMaxDevices || s == nullptr) return;
    Handles* local = thread_handles();
    mublasHandle_t h = local->blas[index];
    if (h != nullptr) {
        musaStream_t cur = local->blas_stream[index];
        if (cur == s || (cur == nullptr && mublasGetStream(h, &cur) == MUBLAS_STATUS_SUCCESS &&
                         cur == s)) {
            const musaStream_t def = default_stream(index);
            mublasSetStream(h, def);
            local->blas_stream[index] = def;
        }
    }
}

bool gemm(DType dtype, bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k, double alpha,
          const void* a, int64_t lda, const void* b, int64_t ldb, double beta, void* c,
          int64_t ldc, int index) {
    if (m == 0 || n == 0) return true;
    mublasHandle_t h = blas_handle(index);
    if (h == nullptr) return false;
    const mublasOperation_t ta = trans_a ? MUBLAS_OP_T : MUBLAS_OP_N;
    const mublasOperation_t tb = trans_b ? MUBLAS_OP_T : MUBLAS_OP_N;
    musaDataType_t data_type = MUSA_R_32F;
    mublasComputeType_t compute = MUBLAS_COMPUTE_32F;
    AlphaBeta ab{};
    if (!resolve_types(dtype, &data_type, &compute, alpha, beta, &ab)) return false;
    DeviceGuard guard(index);
    mublasStatus_t st = mublasGemmEx(
        h, ta, tb, static_cast<int>(m), static_cast<int>(n), static_cast<int>(k), ab.alpha_ptr, a,
        data_type, static_cast<int>(lda), b, data_type, static_cast<int>(ldb), ab.beta_ptr, c,
        data_type, static_cast<int>(ldc), compute, MUBLAS_GEMM_DEFAULT);
    // If TF32 fast compute mode is rejected on an older card, retry with standard FP32.
    if (st != MUBLAS_STATUS_SUCCESS && compute == MUBLAS_COMPUTE_32F_FAST_TF32) {
        st = mublasGemmEx(h, ta, tb, static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
                          ab.alpha_ptr, a, data_type, static_cast<int>(lda), b, data_type,
                          static_cast<int>(ldb), ab.beta_ptr, c, data_type, static_cast<int>(ldc),
                          MUBLAS_COMPUTE_32F, MUBLAS_GEMM_DEFAULT);
    }
    return st == MUBLAS_STATUS_SUCCESS;
}

bool gemm_strided_batched(DType dtype, bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
                          double alpha, const void* a, int64_t lda, int64_t stride_a, const void* b,
                          int64_t ldb, int64_t stride_b, double beta, void* c, int64_t ldc,
                          int64_t stride_c, int64_t batch_count, int index) {
    if (m == 0 || n == 0 || batch_count == 0) return true;
    if (batch_count == 1) {
        return gemm(dtype, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, index);
    }
    mublasHandle_t h = blas_handle(index);
    if (h == nullptr) return false;
    const mublasOperation_t ta = trans_a ? MUBLAS_OP_T : MUBLAS_OP_N;
    const mublasOperation_t tb = trans_b ? MUBLAS_OP_T : MUBLAS_OP_N;
    musaDataType_t data_type = MUSA_R_32F;
    mublasComputeType_t compute = MUBLAS_COMPUTE_32F;
    AlphaBeta ab{};
    if (!resolve_types(dtype, &data_type, &compute, alpha, beta, &ab)) return false;
    DeviceGuard guard(index);
    mublasStatus_t st = mublasGemmStridedBatchedEx(
        h, ta, tb, static_cast<int>(m), static_cast<int>(n), static_cast<int>(k), ab.alpha_ptr, a,
        data_type, static_cast<int>(lda), static_cast<long long int>(stride_a), b, data_type,
        static_cast<int>(ldb), static_cast<long long int>(stride_b), ab.beta_ptr, c, data_type,
        static_cast<int>(ldc), static_cast<long long int>(stride_c), static_cast<int>(batch_count),
        compute, MUBLAS_GEMM_DEFAULT);
    if (st != MUBLAS_STATUS_SUCCESS && compute == MUBLAS_COMPUTE_32F_FAST_TF32) {
        st = mublasGemmStridedBatchedEx(
            h, ta, tb, static_cast<int>(m), static_cast<int>(n), static_cast<int>(k), ab.alpha_ptr,
            a, data_type, static_cast<int>(lda), static_cast<long long int>(stride_a), b,
            data_type, static_cast<int>(ldb), static_cast<long long int>(stride_b), ab.beta_ptr, c,
            data_type, static_cast<int>(ldc), static_cast<long long int>(stride_c),
            static_cast<int>(batch_count), MUBLAS_COMPUTE_32F, MUBLAS_GEMM_DEFAULT);
    }
    return st == MUBLAS_STATUS_SUCCESS;
}

bool gemm_lt_epilogue(DType dtype, bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
                      double alpha, const void* a, int64_t lda, const void* b, int64_t ldb,
                      double beta, const void* c, int64_t ldc, void* d, int64_t ldd,
                      const void* bias, LtEpilogue epilogue_kind, int index) {
    if (m == 0 || n == 0) return true;
    if (dtype != DType::Float32 && dtype != DType::Float16 && dtype != DType::BFloat16) {
        return false;
    }
    mublasLtHandle_t lt = lt_handle(index);
    if (lt == nullptr) return false;

    musaDataType_t data_type = MUSA_R_32F;
    mublasComputeType_t compute = MUBLAS_COMPUTE_32F;
    AlphaBeta ab{};
    if (!resolve_types(dtype, &data_type, &compute, alpha, beta, &ab)) return false;

    const mublasOperation_t ta = trans_a ? MUBLAS_OP_T : MUBLAS_OP_N;
    const mublasOperation_t tb = trans_b ? MUBLAS_OP_T : MUBLAS_OP_N;
    const mublasLtEpilogue_t epilogue = to_mublas_epilogue(epilogue_kind, bias != nullptr);

    mublasLtMatmulDesc_t desc = nullptr;
    mublasLtMatrixLayout_t a_layout = nullptr;
    mublasLtMatrixLayout_t b_layout = nullptr;
    mublasLtMatrixLayout_t c_layout = nullptr;
    mublasLtMatrixLayout_t d_layout = nullptr;
    auto cleanup = [&]() {
        if (d_layout) mublasLtMatrixLayoutDestroy(d_layout);
        if (c_layout) mublasLtMatrixLayoutDestroy(c_layout);
        if (b_layout) mublasLtMatrixLayoutDestroy(b_layout);
        if (a_layout) mublasLtMatrixLayoutDestroy(a_layout);
        if (desc) mublasLtMatmulDescDestroy(desc);
    };

    if (mublasLtMatmulDescCreate(&desc, compute, ab.scale_type) != MUBLAS_STATUS_SUCCESS) {
        cleanup();
        return false;
    }
    mublasLtMatmulDescSetAttribute(desc, MUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    mublasLtMatmulDescSetAttribute(desc, MUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
    if (epilogue != MUBLASLT_EPILOGUE_DEFAULT) {
        mublasLtMatmulDescSetAttribute(desc, MUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue,
                                       sizeof(epilogue));
    }
    if (bias != nullptr &&
        (epilogue == MUBLASLT_EPILOGUE_BIAS || epilogue == MUBLASLT_EPILOGUE_RELU_BIAS ||
         epilogue == MUBLASLT_EPILOGUE_GELU_BIAS)) {
        mublasLtMatmulDescSetAttribute(desc, MUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias,
                                       sizeof(bias));
    }

    const uint64_t a_rows = static_cast<uint64_t>(trans_a ? k : m);
    const uint64_t a_cols = static_cast<uint64_t>(trans_a ? m : k);
    const uint64_t b_rows = static_cast<uint64_t>(trans_b ? n : k);
    const uint64_t b_cols = static_cast<uint64_t>(trans_b ? k : n);
    if (mublasLtMatrixLayoutCreate(&a_layout, data_type, a_rows, a_cols, lda) !=
            MUBLAS_STATUS_SUCCESS ||
        mublasLtMatrixLayoutCreate(&b_layout, data_type, b_rows, b_cols, ldb) !=
            MUBLAS_STATUS_SUCCESS ||
        mublasLtMatrixLayoutCreate(&c_layout, data_type, static_cast<uint64_t>(m),
                                   static_cast<uint64_t>(n), ldc) != MUBLAS_STATUS_SUCCESS ||
        mublasLtMatrixLayoutCreate(&d_layout, data_type, static_cast<uint64_t>(m),
                                   static_cast<uint64_t>(n), ldd) != MUBLAS_STATUS_SUCCESS) {
        cleanup();
        return false;
    }

    const int dt_i = static_cast<int>(dtype);
    const LtKey key{index,   dt_i,  dt_i, dt_i, allow_tf32_blas() ? 1 : 0,
                    trans_a ? 1 : 0, trans_b ? 1 : 0, static_cast<int>(epilogue),
                    m,       n,     k,    lda,  ldb, ldc};
    LtCacheEntry entry{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lock(g_lt_cache_mu);
        auto it = g_lt_cache.find(key);
        if (it != g_lt_cache.end()) {
            entry = it->second;
            found = true;
        }
    }

    if (!found) {
        mublasLtMatmulPreference_t pref = nullptr;
        if (mublasLtMatmulPreferenceCreate(&pref) == MUBLAS_STATUS_SUCCESS) {
            size_t max_ws = kLtWorkspaceBytes;
            mublasLtMatmulPreferenceSetAttribute(pref, MUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &max_ws, sizeof(max_ws));
            mublasLtMatmulHeuristicResult_t res{};
            int returned = 0;
            mublasStatus_t hst = mublasLtMatmulAlgoGetHeuristic(
                lt, desc, a_layout, b_layout, c_layout, d_layout, pref, 1, &res, &returned);
            if (hst == MUBLAS_STATUS_SUCCESS && returned > 0 &&
                res.state == MUBLAS_STATUS_SUCCESS) {
                entry.supported = true;
                entry.algo = res.algo;
                entry.workspace_size = res.workspaceSize;
            }
            mublasLtMatmulPreferenceDestroy(pref);
        }
        std::lock_guard<std::mutex> lock(g_lt_cache_mu);
        if (g_lt_cache.size() > 4096) g_lt_cache.clear();
        g_lt_cache.emplace(key, entry);
    }

    if (!entry.supported) {
        cleanup();
        return false;
    }

    DataPtr ws;
    if (entry.workspace_size > 0) {
        ws = allocator()->allocate(entry.workspace_size, Device(DeviceType::PrivateUse1, index));
    }
    DeviceGuard guard(index);
    const mublasStatus_t st = mublasLtMatmul(
        lt, desc, ab.alpha_ptr, a, a_layout, b, b_layout, ab.beta_ptr, c, c_layout, d, d_layout,
        &entry.algo, ws.get(), entry.workspace_size, stream(index));
    cleanup();
    return st == MUBLAS_STATUS_SUCCESS;
}

bool gemm_lt_bias(DType dtype, bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
                  double alpha, const void* a, int64_t lda, const void* b, int64_t ldb, double beta,
                  const void* c, int64_t ldc, void* d, int64_t ldd, const void* bias, int index) {
    return gemm_lt_epilogue(dtype, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
                            d, ldd, bias, bias != nullptr ? LtEpilogue::Bias : LtEpilogue::Default,
                            index);
}

bool gemm_lt_fp8(DType a_dtype, DType b_dtype, DType d_dtype, bool trans_a, bool trans_b,
                 int64_t m, int64_t n, int64_t k, const void* a, int64_t lda, const void* b,
                 int64_t ldb, void* d, int64_t ldd, const float* scale_a, const float* scale_b,
                 const float* scale_d, const void* bias, bool fast_accum, int index) {
    if (m == 0 || n == 0) return true;
    musaDataType_t at = MUSA_R_8F_E4M3, bt = MUSA_R_8F_E4M3, dt = MUSA_R_16BF;
    if (!to_musa_data_type(a_dtype, &at) || !to_musa_data_type(b_dtype, &bt) ||
        !to_musa_data_type(d_dtype, &dt)) {
        return false;
    }
    mublasLtHandle_t lt = lt_handle(index);
    if (lt == nullptr) return false;

    const mublasOperation_t ta = trans_a ? MUBLAS_OP_T : MUBLAS_OP_N;
    const mublasOperation_t tb = trans_b ? MUBLAS_OP_T : MUBLAS_OP_N;
    const mublasLtEpilogue_t epilogue =
        bias != nullptr ? MUBLASLT_EPILOGUE_BIAS : MUBLASLT_EPILOGUE_DEFAULT;

    const LtKey key{index,
                    static_cast<int>(a_dtype),
                    static_cast<int>(b_dtype),
                    static_cast<int>(d_dtype),
                    fast_accum ? 1 : 0,
                    trans_a ? 1 : 0,
                    trans_b ? 1 : 0,
                    static_cast<int>(epilogue) | 0x100,
                    m,
                    n,
                    k,
                    lda,
                    ldb,
                    ldd};
    LtCacheEntry entry{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lock(g_lt_cache_mu);
        auto it = g_lt_cache.find(key);
        if (it != g_lt_cache.end()) {
            entry = it->second;
            found = true;
        }
    }
    if (found && !entry.supported) return false;

    mublasLtMatmulDesc_t desc = nullptr;
    mublasLtMatrixLayout_t a_layout = nullptr;
    mublasLtMatrixLayout_t b_layout = nullptr;
    mublasLtMatrixLayout_t d_layout = nullptr;
    auto cleanup = [&]() {
        if (d_layout) mublasLtMatrixLayoutDestroy(d_layout);
        if (b_layout) mublasLtMatrixLayoutDestroy(b_layout);
        if (a_layout) mublasLtMatrixLayoutDestroy(a_layout);
        if (desc) mublasLtMatmulDescDestroy(desc);
    };

    if (mublasLtMatmulDescCreate(&desc, MUBLAS_COMPUTE_32F, MUSA_R_32F) != MUBLAS_STATUS_SUCCESS) {
        cleanup();
        return false;
    }
    mublasLtMatmulDescSetAttribute(desc, MUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    mublasLtMatmulDescSetAttribute(desc, MUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
    int8_t fa = fast_accum ? 1 : 0;
    mublasLtMatmulDescSetAttribute(desc, MUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa));
    if (scale_a != nullptr) {
        mublasLtMatmulDescSetAttribute(desc, MUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_a,
                                       sizeof(scale_a));
    }
    if (scale_b != nullptr) {
        mublasLtMatmulDescSetAttribute(desc, MUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale_b,
                                       sizeof(scale_b));
    }
    if (scale_d != nullptr) {
        mublasLtMatmulDescSetAttribute(desc, MUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &scale_d,
                                       sizeof(scale_d));
    }
    if (bias != nullptr) {
        mublasLtMatmulDescSetAttribute(desc, MUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue,
                                       sizeof(epilogue));
        mublasLtMatmulDescSetAttribute(desc, MUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias,
                                       sizeof(bias));
    }

    const uint64_t a_rows = static_cast<uint64_t>(trans_a ? k : m);
    const uint64_t a_cols = static_cast<uint64_t>(trans_a ? m : k);
    const uint64_t b_rows = static_cast<uint64_t>(trans_b ? n : k);
    const uint64_t b_cols = static_cast<uint64_t>(trans_b ? k : n);
    if (mublasLtMatrixLayoutCreate(&a_layout, at, a_rows, a_cols, lda) != MUBLAS_STATUS_SUCCESS ||
        mublasLtMatrixLayoutCreate(&b_layout, bt, b_rows, b_cols, ldb) != MUBLAS_STATUS_SUCCESS ||
        mublasLtMatrixLayoutCreate(&d_layout, dt, static_cast<uint64_t>(m),
                                   static_cast<uint64_t>(n), ldd) != MUBLAS_STATUS_SUCCESS) {
        cleanup();
        return false;
    }

    if (!found) {
        mublasLtMatmulPreference_t pref = nullptr;
        if (mublasLtMatmulPreferenceCreate(&pref) == MUBLAS_STATUS_SUCCESS) {
            size_t max_ws = kLtWorkspaceBytes;
            mublasLtMatmulPreferenceSetAttribute(pref, MUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &max_ws, sizeof(max_ws));
            mublasLtMatmulHeuristicResult_t res{};
            int returned = 0;
            mublasStatus_t hst = mublasLtMatmulAlgoGetHeuristic(
                lt, desc, a_layout, b_layout, d_layout, d_layout, pref, 1, &res, &returned);
            if (hst == MUBLAS_STATUS_SUCCESS && returned > 0 &&
                res.state == MUBLAS_STATUS_SUCCESS) {
                entry.supported = true;
                entry.algo = res.algo;
                entry.workspace_size = res.workspaceSize;
            }
            mublasLtMatmulPreferenceDestroy(pref);
        }
        std::lock_guard<std::mutex> lock(g_lt_cache_mu);
        if (g_lt_cache.size() > 4096) g_lt_cache.clear();
        g_lt_cache.emplace(key, entry);
    }

    if (!entry.supported) {
        cleanup();
        return false;
    }

    DataPtr ws;
    if (entry.workspace_size > 0) {
        ws = allocator()->allocate(entry.workspace_size, Device(DeviceType::PrivateUse1, index));
    }
    const float alpha_f = 1.0f, beta_f = 0.0f;
    DeviceGuard guard(index);
    const mublasStatus_t st = mublasLtMatmul(
        lt, desc, &alpha_f, a, a_layout, b, b_layout, &beta_f, d, d_layout, d, d_layout,
        &entry.algo, ws.get(), entry.workspace_size, stream(index));
    if (st != MUBLAS_STATUS_SUCCESS) {
        // Cache negative result so subsequent calls on cards without native FP8 TC
        // immediately take the fast dequant + Tensor Core BF16/FP16 path.
        std::lock_guard<std::mutex> lock(g_lt_cache_mu);
        g_lt_cache[key].supported = false;
    }
    cleanup();
    return st == MUBLAS_STATUS_SUCCESS;
}

} // namespace musa
} // namespace tensorplay
