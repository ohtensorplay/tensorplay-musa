// Spectral (FFT) kernels on MUSA via muFFT with a per-device LRU plan cache:
//   fft_fft, fft_ifft, fft_rfft, fft_irfft,
//   fft_fft2, fft_ifft2, fft_rfft2, fft_irfft2,
//   fft_fftn, fft_ifftn, fft_rfftn, fft_irfftn,
//   and all 1D/2D backward passes.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <list>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <mufft.h>

#include "CpuFallback.h"
#include "Dispatcher.h"
#include "MusaKernels.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

namespace {

namespace sig = kernel_signatures;

#define TP_MUFFT_CHECK(expr)                                                        \
    do {                                                                            \
        const mufftResult _st = (expr);                                             \
        TP_CHECK(_st == MUFFT_SUCCESS, "muFFT error code ", static_cast<int>(_st),  \
                 " (", #expr, ")");                                                 \
    } while (0)

// ---------------------------------------------------------------------------
// Thread-safe LRU plan cache (64 plans across devices)
// ---------------------------------------------------------------------------

struct PlanKey {
    int device = 0;
    int rank = 1;
    int n[3] = {0, 0, 0};
    int type = 0;
    int batch = 1;

    bool operator==(const PlanKey& o) const {
        return device == o.device && rank == o.rank && n[0] == o.n[0] && n[1] == o.n[1] &&
               n[2] == o.n[2] && type == o.type && batch == o.batch;
    }
};

struct PlanKeyHash {
    size_t operator()(const PlanKey& k) const {
        size_t h = static_cast<size_t>(k.device) * 2654435761ULL;
        auto mix = [&](int v) {
            h ^= static_cast<size_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(k.rank);
        mix(k.n[0]);
        mix(k.n[1]);
        mix(k.n[2]);
        mix(k.type);
        mix(k.batch);
        return h;
    }
};

class PlanCache {
public:
    static PlanCache& instance() {
        static PlanCache* cache = new PlanCache();
        return *cache;
    }

    mufftHandle get(int device, int rank, const int* dims, mufftType type, int batch) {
        PlanKey key{};
        key.device = device;
        key.rank = rank;
        for (int i = 0; i < rank && i < 3; ++i) key.n[i] = dims[i];
        key.type = static_cast<int>(type);
        key.batch = batch;

        std::lock_guard<std::mutex> lock(mu_);
        auto it = map_.find(key);
        if (it != map_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second);
            return it->second->second;
        }

        DeviceGuard guard(device);
        mufftHandle plan = 0;
        int n_copy[3] = {key.n[0], key.n[1], key.n[2]};
        TP_MUFFT_CHECK(mufftPlanMany(&plan, rank, n_copy, nullptr, 1, 0, nullptr, 1, 0, type,
                                     batch));

        if (lru_.size() >= 64) {
            auto& back = lru_.back();
            mufftDestroy(back.second);
            map_.erase(back.first);
            lru_.pop_back();
        }
        lru_.emplace_front(key, plan);
        map_[key] = lru_.begin();
        return plan;
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto& kv : lru_) {
            if (kv.second != 0) mufftDestroy(kv.second);
        }
        lru_.clear();
        map_.clear();
    }

private:
    std::mutex mu_;
    std::list<std::pair<PlanKey, mufftHandle>> lru_;
    std::unordered_map<PlanKey, std::list<std::pair<PlanKey, mufftHandle>>::iterator, PlanKeyHash>
        map_;
};

// ---------------------------------------------------------------------------
// Helpers: wrapping, padding/cropping, normalization
// ---------------------------------------------------------------------------

int64_t wrap_dim(int64_t d, int64_t ndim) {
    if (d < 0) d += ndim;
    TP_CHECK(d >= 0 && d < ndim, "FFT dimension out of range: ", d, " for ndim=", ndim);
    return d;
}

double norm_scale(const std::string& norm, bool forward, double total_len) {
    if (total_len <= 0.0) return 1.0;
    if (norm.empty() || norm == "backward") return forward ? 1.0 : (1.0 / total_len);
    if (norm == "forward") return forward ? (1.0 / total_len) : 1.0;
    if (norm == "ortho") return 1.0 / std::sqrt(total_len);
    TP_THROW(RuntimeError, "Invalid FFT normalization mode: ", norm);
}

Tensor scale_tensor(Tensor t, double factor) {
    if (factor == 1.0 || t.numel() == 0) return t;
    const int index = index_of(t.device());
    if (t.dtype() == DType::ComplexFloat || t.dtype() == DType::ComplexDouble) {
        Tensor x = contiguous_on_device(t);
        DeviceGuard guard(index);
        check_launch(tp_musa_complex_unary(x.data_ptr(), x.data_ptr(),
                                           x.dtype() == DType::ComplexDouble ? 1 : 0, x.numel(), 7,
                                           factor, stream(index)),
                     "fft_scale_complex");
        return x;
    }
    return t.mul(Scalar(factor));
}

// Resize the last dimension of ``x`` to ``target`` (slice if larger, zero-pad if smaller).
Tensor resize_last_dim(const Tensor& x, int64_t target) {
    const int64_t cur = x.size(-1);
    if (cur == target) return contiguous_on_device(x);
    if (cur > target) return contiguous_on_device(x.narrow(-1, 0, target));
    std::vector<int64_t> shape = x.sizes().vec();
    shape.back() = target;
    Tensor padded = empty_on(shape, x.dtype(), index_of(x.device()));
    if (padded.dtype() == DType::ComplexFloat || padded.dtype() == DType::ComplexDouble) {
        const int index = index_of(x.device());
        DeviceGuard guard(index);
        TP_MUSA_CHECK(musaMemsetAsync(
            padded.data_ptr(), 0, static_cast<size_t>(padded.numel()) * elementSize(padded.dtype()),
            stream(index)));
    } else {
        padded.zero_();
    }
    strided_copy(padded.narrow(-1, 0, cur), x);
    return padded;
}

// Move ``dim`` to the last axis (returns view + whether moved).
Tensor move_to_last(const Tensor& x, int64_t d) {
    const int64_t nd = x.dim();
    if (d == nd - 1) return x;
    std::vector<int64_t> perm;
    perm.reserve(static_cast<size_t>(nd));
    for (int64_t i = 0; i < nd; ++i) {
        if (i != d) perm.push_back(i);
    }
    perm.push_back(d);
    return x.permute(perm);
}

Tensor move_from_last(const Tensor& x, int64_t d) {
    const int64_t nd = x.dim();
    if (d == nd - 1) return x;
    std::vector<int64_t> perm;
    perm.reserve(static_cast<size_t>(nd));
    for (int64_t i = 0; i < d; ++i) perm.push_back(i);
    perm.push_back(nd - 1);
    for (int64_t i = d; i < nd - 1; ++i) perm.push_back(i);
    return contiguous_on_device(x.permute(perm));
}

// Promote real/integer input to complex for C2C transforms.
Tensor ensure_complex(const Tensor& x) {
    if (x.dtype() == DType::ComplexFloat || x.dtype() == DType::ComplexDouble) return x;
    const DType real_dt = (x.dtype() == DType::Float64) ? DType::Float64 : DType::Float32;
    Tensor re = contiguous_on_device(x.dtype() == real_dt ? x : to_dtype(x, real_dt));
    Tensor im = empty_on(re.sizes().vec(), real_dt, index_of(re.device()));
    im.zero_();
    return Tensor::complex(re, im);
}

Tensor ensure_real_fp(const Tensor& x) {
    if (x.dtype() == DType::Float32 || x.dtype() == DType::Float64) return x;
    return to_dtype(x, DType::Float32);
}

// ---------------------------------------------------------------------------
// 1D FFT core (C2C, R2C, C2R)
// ---------------------------------------------------------------------------

Tensor fft_c2c_1d(const Tensor& self, int64_t n_req, int64_t dim, const std::string& norm,
                  bool forward) {
    const int index = index_of(self.device());
    const int64_t d = wrap_dim(dim, self.dim());
    Tensor cx = ensure_complex(self);
    Tensor moved = move_to_last(cx, d);
    const int64_t n = (n_req > 0) ? n_req : moved.size(-1);
    Tensor in = resize_last_dim(moved, n);

    Tensor out = empty_on(in.sizes().vec(), in.dtype(), index);
    if (out.numel() > 0) {
        const int64_t batch = in.numel() / n;
        const bool is_double = (in.dtype() == DType::ComplexDouble);
        const int dims[1] = {static_cast<int>(n)};
        mufftHandle plan = PlanCache::instance().get(
            index, 1, dims, is_double ? MUFFT_Z2Z : MUFFT_C2C, static_cast<int>(batch));
        DeviceGuard guard(index);
        TP_MUFFT_CHECK(mufftSetStream(plan, stream(index)));
        const int dir = forward ? MUFFT_FORWARD : MUFFT_INVERSE;
        if (is_double) {
            TP_MUFFT_CHECK(mufftExecZ2Z(plan, static_cast<mufftDoubleComplex*>(in.data_ptr()),
                                        static_cast<mufftDoubleComplex*>(out.data_ptr()), dir));
        } else {
            TP_MUFFT_CHECK(mufftExecC2C(plan, static_cast<mufftComplex*>(in.data_ptr()),
                                        static_cast<mufftComplex*>(out.data_ptr()), dir));
        }
        out = scale_tensor(out, norm_scale(norm, forward, static_cast<double>(n)));
    }
    return move_from_last(out, d);
}

Tensor fft_r2c_1d(const Tensor& self, int64_t n_req, int64_t dim, const std::string& norm) {
    const int index = index_of(self.device());
    const int64_t d = wrap_dim(dim, self.dim());
    Tensor rx = ensure_real_fp(self);
    Tensor moved = move_to_last(rx, d);
    const int64_t n = (n_req > 0) ? n_req : moved.size(-1);
    Tensor in = resize_last_dim(moved, n);

    const bool is_double = (in.dtype() == DType::Float64);
    std::vector<int64_t> out_shape = in.sizes().vec();
    out_shape.back() = n / 2 + 1;
    Tensor out = empty_on(out_shape, is_double ? DType::ComplexDouble : DType::ComplexFloat, index);
    if (out.numel() > 0) {
        const int64_t batch = in.numel() / n;
        const int dims[1] = {static_cast<int>(n)};
        mufftHandle plan = PlanCache::instance().get(
            index, 1, dims, is_double ? MUFFT_D2Z : MUFFT_R2C, static_cast<int>(batch));
        DeviceGuard guard(index);
        TP_MUFFT_CHECK(mufftSetStream(plan, stream(index)));
        if (is_double) {
            TP_MUFFT_CHECK(mufftExecD2Z(plan, static_cast<mufftDoubleReal*>(in.data_ptr()),
                                        static_cast<mufftDoubleComplex*>(out.data_ptr())));
        } else {
            TP_MUFFT_CHECK(mufftExecR2C(plan, static_cast<mufftReal*>(in.data_ptr()),
                                        static_cast<mufftComplex*>(out.data_ptr())));
        }
        out = scale_tensor(out, norm_scale(norm, true, static_cast<double>(n)));
    }
    return move_from_last(out, d);
}

Tensor fft_c2r_1d(const Tensor& self, int64_t n_req, int64_t dim, const std::string& norm) {
    const int index = index_of(self.device());
    const int64_t d = wrap_dim(dim, self.dim());
    Tensor cx = ensure_complex(self);
    Tensor moved = move_to_last(cx, d);
    const int64_t n = (n_req > 0) ? n_req : std::max<int64_t>(1, 2 * (moved.size(-1) - 1));
    const int64_t freq_n = n / 2 + 1;
    Tensor in = resize_last_dim(moved, freq_n);
    // muFFT C2R can overwrite its input buffer; clone if aliased.
    if (in.data_ptr() == self.data_ptr()) in = in.clone();

    const bool is_double = (in.dtype() == DType::ComplexDouble);
    std::vector<int64_t> out_shape = in.sizes().vec();
    out_shape.back() = n;
    Tensor out = empty_on(out_shape, is_double ? DType::Float64 : DType::Float32, index);
    if (out.numel() > 0) {
        const int64_t batch = out.numel() / n;
        const int dims[1] = {static_cast<int>(n)};
        mufftHandle plan = PlanCache::instance().get(
            index, 1, dims, is_double ? MUFFT_Z2D : MUFFT_C2R, static_cast<int>(batch));
        DeviceGuard guard(index);
        TP_MUFFT_CHECK(mufftSetStream(plan, stream(index)));
        if (is_double) {
            TP_MUFFT_CHECK(mufftExecZ2D(plan, static_cast<mufftDoubleComplex*>(in.data_ptr()),
                                        static_cast<mufftDoubleReal*>(out.data_ptr())));
        } else {
            TP_MUFFT_CHECK(mufftExecC2R(plan, static_cast<mufftComplex*>(in.data_ptr()),
                                        static_cast<mufftReal*>(out.data_ptr())));
        }
        out = scale_tensor(out, norm_scale(norm, false, static_cast<double>(n)));
    }
    return move_from_last(out, d);
}

// ---------------------------------------------------------------------------
// 1D / 2D / ND kernels + backward passes
// ---------------------------------------------------------------------------

Tensor fft_fft_kernel(const Tensor& self, int64_t n, int64_t dim, const std::string& norm) {
    return fft_c2c_1d(self, n, dim, norm, true);
}

Tensor fft_ifft_kernel(const Tensor& self, int64_t n, int64_t dim, const std::string& norm) {
    return fft_c2c_1d(self, n, dim, norm, false);
}

Tensor fft_rfft_kernel(const Tensor& self, int64_t n, int64_t dim, const std::string& norm) {
    return fft_r2c_1d(self, n, dim, norm);
}

Tensor fft_irfft_kernel(const Tensor& self, int64_t n, int64_t dim, const std::string& norm) {
    return fft_c2r_1d(self, n, dim, norm);
}

std::vector<int64_t> resolve_nd_dims(const Tensor& self,
                                     const std::optional<std::vector<int64_t>>& s,
                                     const std::optional<std::vector<int64_t>>& dim) {
    const int64_t nd = self.dim();
    if (dim.has_value() && !dim->empty()) {
        std::vector<int64_t> out;
        out.reserve(dim->size());
        for (int64_t d : *dim) out.push_back(wrap_dim(d, nd));
        return out;
    }
    const int64_t k = (s.has_value() && !s->empty()) ? static_cast<int64_t>(s->size()) : nd;
    std::vector<int64_t> out;
    for (int64_t i = nd - k; i < nd; ++i) out.push_back(i);
    return out;
}

Tensor fft_nd_c2c(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                  const std::optional<std::vector<int64_t>>& dim, const std::string& norm,
                  bool forward) {
    const auto dims = resolve_nd_dims(self, s, dim);
    if (dims.empty()) return ensure_complex(self).clone();
    Tensor cur = ensure_complex(self);
    for (size_t i = 0; i < dims.size(); ++i) {
        const int64_t n_req = (s.has_value() && i < s->size()) ? (*s)[i] : -1;
        cur = fft_c2c_1d(cur, n_req, dims[i], norm, forward);
    }
    return cur;
}

Tensor fft_nd_r2c(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                  const std::optional<std::vector<int64_t>>& dim, const std::string& norm) {
    const auto dims = resolve_nd_dims(self, s, dim);
    if (dims.empty()) return ensure_complex(self).clone();
    const size_t last = dims.size() - 1;
    const int64_t last_n = (s.has_value() && last < s->size()) ? (*s)[last] : -1;
    Tensor cur = fft_r2c_1d(self, last_n, dims[last], norm);
    for (size_t i = 0; i < last; ++i) {
        const int64_t n_req = (s.has_value() && i < s->size()) ? (*s)[i] : -1;
        cur = fft_c2c_1d(cur, n_req, dims[i], norm, true);
    }
    return cur;
}

Tensor fft_nd_c2r(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                  const std::optional<std::vector<int64_t>>& dim, const std::string& norm) {
    const auto dims = resolve_nd_dims(self, s, dim);
    if (dims.empty()) return ensure_real_fp(self).clone();
    const size_t last = dims.size() - 1;
    Tensor cur = ensure_complex(self);
    for (size_t i = 0; i < last; ++i) {
        const int64_t n_req = (s.has_value() && i < s->size()) ? (*s)[i] : -1;
        cur = fft_c2c_1d(cur, n_req, dims[i], norm, false);
    }
    const int64_t last_n = (s.has_value() && last < s->size()) ? (*s)[last] : -1;
    return fft_c2r_1d(cur, last_n, dims[last], norm);
}

Tensor fft_fft2_kernel(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                       const std::vector<int64_t>& dim, const std::string& norm) {
    return fft_nd_c2c(self, s, dim, norm, true);
}

Tensor fft_ifft2_kernel(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                        const std::vector<int64_t>& dim, const std::string& norm) {
    return fft_nd_c2c(self, s, dim, norm, false);
}

Tensor fft_rfft2_kernel(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                        const std::vector<int64_t>& dim, const std::string& norm) {
    return fft_nd_r2c(self, s, dim, norm);
}

Tensor fft_irfft2_kernel(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                         const std::vector<int64_t>& dim, const std::string& norm) {
    return fft_nd_c2r(self, s, dim, norm);
}

Tensor fft_fftn_kernel(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                       const std::optional<std::vector<int64_t>>& dim,
                       const std::optional<std::string>& norm) {
    return fft_nd_c2c(self, s, dim, norm.value_or("backward"), true);
}

Tensor fft_ifftn_kernel(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                        const std::optional<std::vector<int64_t>>& dim,
                        const std::optional<std::string>& norm) {
    return fft_nd_c2c(self, s, dim, norm.value_or("backward"), false);
}

Tensor fft_rfftn_kernel(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                        const std::optional<std::vector<int64_t>>& dim,
                        const std::optional<std::string>& norm) {
    return fft_nd_r2c(self, s, dim, norm.value_or("backward"));
}

Tensor fft_irfftn_kernel(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                         const std::optional<std::vector<int64_t>>& dim,
                         const std::optional<std::string>& norm) {
    return fft_nd_c2r(self, s, dim, norm.value_or("backward"));
}

std::string flip_norm(const std::string& norm) {
    if (norm == "forward") return "backward";
    if (norm == "backward" || norm.empty()) return "forward";
    return "ortho";
}

// Wirtinger adjoint of FFT:
//   d/dx_real Re<g, F(x)> = F^H(g) = IFFT_flipped(g)
Tensor fft_fft_backward_kernel(const Tensor& grad_output, const Tensor& self, int64_t dim,
                               const std::string& norm) {
    const int64_t d = wrap_dim(dim, self.dim());
    Tensor gx = fft_c2c_1d(grad_output, -1, d, flip_norm(norm), false);
    if (gx.size(d) != self.size(d)) {
        gx = move_from_last(resize_last_dim(move_to_last(gx, d), self.size(d)), d);
    }
    return isComplexType(self.dtype()) ? gx : Tensor::real(gx);
}

Tensor fft_ifft_backward_kernel(const Tensor& grad_output, const Tensor& self, int64_t dim,
                                const std::string& norm) {
    const int64_t d = wrap_dim(dim, self.dim());
    Tensor gx = fft_c2c_1d(grad_output, -1, d, flip_norm(norm), true);
    if (gx.size(d) != self.size(d)) {
        gx = move_from_last(resize_last_dim(move_to_last(gx, d), self.size(d)), d);
    }
    return isComplexType(self.dtype()) ? gx : Tensor::real(gx);
}

Tensor fft_rfft_backward_kernel(const Tensor& grad_output, const Tensor& self, int64_t dim,
                                const std::string& norm, int64_t n) {
    const int64_t d = wrap_dim(dim, self.dim());
    const int64_t eff_n = (n > 0) ? n : self.size(d);
    // Adjoint of one-sided rfft: interior frequencies appear twice in Hermitian
    // symmetry, so scale bins [1 .. floor((n-1)/2)] by 0.5 before c2r with scale * n,
    // equivalently multiply c2r(grad) with standard normalization:
    // Actually: c2r computes sum_{k=0}^{n-1} G[k] exp(2pi i k m / n) with conjugate mirror,
    // which counts interior bins TWICE; so for rfft backward (whose forward only emits
    // k=0..n/2), multiplying interior bins by 0.5 before c2r gives exact Wirtinger adjoint!
    Tensor gm = contiguous_on_device(move_to_last(ensure_complex(grad_output), d)).clone();
    const int64_t freq_n = gm.size(-1);
    const int64_t interior_end = (eff_n % 2 == 0) ? (freq_n - 1) : freq_n;
    if (interior_end > 1) {
        Tensor slice = gm.narrow(-1, 1, interior_end - 1);
        Tensor scaled = scale_tensor(slice, 0.5);
        strided_copy(slice, scaled);
    }
    Tensor gx = fft_c2r_1d(move_from_last(gm, d), eff_n, d, flip_norm(norm));
    if (gx.size(d) != self.size(d)) {
        gx = move_from_last(resize_last_dim(move_to_last(gx, d), self.size(d)), d);
    }
    return gx;
}

Tensor fft_irfft_backward_kernel(const Tensor& grad_output, const Tensor& self, int64_t dim,
                                 const std::string& norm) {
    const int64_t d = wrap_dim(dim, self.dim());
    const int64_t out_n = grad_output.size(d);
    Tensor gx = fft_r2c_1d(grad_output, out_n, d, flip_norm(norm));
    // Inverse of rfft backward: interior bins contribute 2x in c2r forward.
    Tensor gm = contiguous_on_device(move_to_last(gx, d)).clone();
    const int64_t freq_n = gm.size(-1);
    const int64_t interior_end = (out_n % 2 == 0) ? (freq_n - 1) : freq_n;
    if (interior_end > 1) {
        Tensor slice = gm.narrow(-1, 1, interior_end - 1);
        Tensor scaled = scale_tensor(slice, 2.0);
        strided_copy(slice, scaled);
    }
    if (gm.size(-1) != self.size(d)) gm = resize_last_dim(gm, self.size(d));
    Tensor res = move_from_last(gm, d);
    return isComplexType(self.dtype()) ? res : Tensor::real(res);
}

Tensor fft_fft2_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                const std::optional<std::vector<int64_t>>& s,
                                const std::vector<int64_t>& dim, const std::string& norm) {
    (void)s;
    Tensor cur = grad_output;
    for (int64_t d : dim) cur = fft_fft_backward_kernel(cur, self, d, norm);
    return cur;
}

Tensor fft_ifft2_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                 const std::optional<std::vector<int64_t>>& s,
                                 const std::vector<int64_t>& dim, const std::string& norm) {
    (void)s;
    Tensor cur = grad_output;
    for (int64_t d : dim) cur = fft_ifft_backward_kernel(cur, self, d, norm);
    return cur;
}

Tensor fft_rfft2_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                 const std::optional<std::vector<int64_t>>& s,
                                 const std::vector<int64_t>& dim, const std::string& norm) {
    Tensor cur = grad_output;
    for (size_t i = 0; i + 1 < dim.size(); ++i) {
        cur = fft_fft_backward_kernel(cur, self, dim[i], norm);
    }
    const int64_t last_n = (s.has_value() && !s->empty()) ? s->back() : self.size(wrap_dim(dim.back(), self.dim()));
    return fft_rfft_backward_kernel(cur, self, dim.back(), norm, last_n);
}

Tensor fft_irfft2_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                  const std::optional<std::vector<int64_t>>& s,
                                  const std::vector<int64_t>& dim, const std::string& norm) {
    (void)s;
    Tensor cur = fft_irfft_backward_kernel(grad_output, self, dim.back(), norm);
    for (size_t i = 0; i + 1 < dim.size(); ++i) {
        cur = fft_ifft_backward_kernel(cur, self, dim[i], norm);
    }
    return cur;
}

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSAFftKernels) {
    m.impl("fft_fft", static_cast<sig::fft_fft*>(&fft_fft_kernel));
    m.impl("fft_ifft", static_cast<sig::fft_ifft*>(&fft_ifft_kernel));
    m.impl("fft_rfft", static_cast<sig::fft_rfft*>(&fft_rfft_kernel));
    m.impl("fft_irfft", static_cast<sig::fft_irfft*>(&fft_irfft_kernel));
    m.impl("fft_fft2", static_cast<sig::fft_fft2*>(&fft_fft2_kernel));
    m.impl("fft_ifft2", static_cast<sig::fft_ifft2*>(&fft_ifft2_kernel));
    m.impl("fft_rfft2", static_cast<sig::fft_rfft2*>(&fft_rfft2_kernel));
    m.impl("fft_irfft2", static_cast<sig::fft_irfft2*>(&fft_irfft2_kernel));
    m.impl("fft_fftn", static_cast<sig::fft_fftn*>(&fft_fftn_kernel));
    m.impl("fft_ifftn", static_cast<sig::fft_ifftn*>(&fft_ifftn_kernel));
    m.impl("fft_rfftn", static_cast<sig::fft_rfftn*>(&fft_rfftn_kernel));
    m.impl("fft_irfftn", static_cast<sig::fft_irfftn*>(&fft_irfftn_kernel));
    m.impl("fft_fft_backward", static_cast<sig::fft_fft_backward*>(&fft_fft_backward_kernel));
    m.impl("fft_ifft_backward", static_cast<sig::fft_ifft_backward*>(&fft_ifft_backward_kernel));
    m.impl("fft_rfft_backward", static_cast<sig::fft_rfft_backward*>(&fft_rfft_backward_kernel));
    m.impl("fft_irfft_backward", static_cast<sig::fft_irfft_backward*>(&fft_irfft_backward_kernel));
    m.impl("fft_fft2_backward", static_cast<sig::fft_fft2_backward*>(&fft_fft2_backward_kernel));
    m.impl("fft_ifft2_backward", static_cast<sig::fft_ifft2_backward*>(&fft_ifft2_backward_kernel));
    m.impl("fft_rfft2_backward", static_cast<sig::fft_rfft2_backward*>(&fft_rfft2_backward_kernel));
    m.impl("fft_irfft2_backward",
           static_cast<sig::fft_irfft2_backward*>(&fft_irfft2_backward_kernel));
}

} // namespace
} // namespace musa
} // namespace tensorplay

extern "C" void tp_musa_fft_shutdown() {
    tensorplay::musa::PlanCache::instance().clear();
}
