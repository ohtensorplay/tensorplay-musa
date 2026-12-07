// Device-side RNG state management and native random / dropout kernels.

#include "MusaRandom.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <tuple>
#include <vector>

#include "Dispatcher.h"
#include "Generator.h"
#include "MusaKernels.h"
#include "CpuFallback.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

extern "C" {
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
}

namespace {

constexpr int kMaxDevices = 64;
constexpr uint64_t kDefaultSeed = 67280421310721ULL;

struct RngState {
    std::mutex mutex;
    uint64_t seed = kDefaultSeed;
    uint64_t offset = 0;
};

std::array<RngState, kMaxDevices>& rng_states() {
    static auto* states = new std::array<RngState, kMaxDevices>();
    return *states;
}

uint64_t steps_for(int64_t numel, int per_step = 4) {
    if (numel <= 0) return 0;
    return static_cast<uint64_t>((numel + per_step - 1) / per_step);
}

int resolve_device(const std::optional<Device>& device) {
    if (!device.has_value()) return current_device();
    return index_of(*device);
}

Tensor& uniform_kernel(Tensor& self, double from, double to, std::optional<Generator> gen) {
    (void)gen;
    if (self.numel() == 0) return self;
    const int index = index_of(self.device());
    const auto code = dtype_code(self.dtype());
    TP_CHECK(code.has_value() && isFloatingType(self.dtype()),
             "MUSA uniform_: requires floating-point tensor");
    Tensor dense = self.is_contiguous() ? self : empty_on(self.sizes().vec(), self.dtype(), index);
    auto [seed, offset] = philox_engine_inputs(
        index, steps_for(dense.numel(), self.dtype() == DType::Float64 ? 2 : 4));
    DeviceGuard guard(index);
    check_launch(tp_musa_uniform(dense.data_ptr(), *code, from, to, dense.numel(), seed, offset,
                                 stream(index)),
                 "uniform_");
    if (!self.is_contiguous()) strided_copy(self, dense);
    return self;
}

Tensor& normal_kernel(Tensor& self, double mean, double std, std::optional<Generator> gen) {
    (void)gen;
    TP_CHECK(std >= 0.0, "normal_ expects std >= 0.0, got ", std);
    if (self.numel() == 0) return self;
    const int index = index_of(self.device());
    const auto code = dtype_code(self.dtype());
    TP_CHECK(code.has_value() && isFloatingType(self.dtype()),
             "MUSA normal_: requires floating-point tensor");
    Tensor dense = self.is_contiguous() ? self : empty_on(self.sizes().vec(), self.dtype(), index);
    auto [seed, offset] = philox_engine_inputs(
        index, steps_for(dense.numel(), self.dtype() == DType::Float64 ? 2 : 4));
    DeviceGuard guard(index);
    check_launch(tp_musa_normal(dense.data_ptr(), *code, mean, std, dense.numel(), seed, offset,
                                stream(index)),
                 "normal_");
    if (!self.is_contiguous()) strided_copy(self, dense);
    return self;
}

Tensor rand_kernel(const std::vector<int64_t>& size, std::optional<DType> dtype,
                   std::optional<Device> device) {
    const int index = resolve_device(device);
    Tensor out = empty_on(size, dtype.value_or(DType::Float32), index);
    uniform_kernel(out, 0.0, 1.0, std::nullopt);
    return out;
}

Tensor rand_like_kernel(const Tensor& self, DType dtype, std::optional<Device> device) {
    const DType dt = dtype == DType::Undefined ? self.dtype() : dtype;
    const int index = device ? index_of(*device) : index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), dt, index);
    uniform_kernel(out, 0.0, 1.0, std::nullopt);
    return out;
}

Tensor randn_kernel(const std::vector<int64_t>& size, std::optional<DType> dtype,
                    std::optional<Device> device) {
    const int index = resolve_device(device);
    Tensor out = empty_on(size, dtype.value_or(DType::Float32), index);
    normal_kernel(out, 0.0, 1.0, std::nullopt);
    return out;
}

Tensor randn_like_kernel(const Tensor& self, DType dtype, std::optional<Device> device) {
    const DType dt = dtype == DType::Undefined ? self.dtype() : dtype;
    const int index = device ? index_of(*device) : index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), dt, index);
    normal_kernel(out, 0.0, 1.0, std::nullopt);
    return out;
}

Tensor randint_kernel(int64_t low, int64_t high, const std::vector<int64_t>& size, DType dtype,
                      std::optional<Device> device) {
    TP_CHECK(low < high, "randint requires low < high");
    const int index = resolve_device(device);
    const DType dt = dtype == DType::Undefined ? DType::Int64 : dtype;
    Tensor out = empty_on(size, dt, index);
    if (out.numel() == 0) return out;
    const auto code = dtype_code(dt);
    TP_CHECK(code.has_value(), "MUSA randint: unsupported dtype ", toString(dt));
    auto [seed, offset] = philox_engine_inputs(index, steps_for(out.numel(), 2));
    DeviceGuard guard(index);
    check_launch(tp_musa_randint(out.data_ptr(), *code, low, high, out.numel(), seed, offset,
                                 stream(index)),
                 "randint");
    return out;
}

Tensor randint_like_kernel(const Tensor& self, int64_t low, int64_t high, DType dtype,
                           std::optional<Device> device) {
    const DType dt = dtype == DType::Undefined ? self.dtype() : dtype;
    const Device dev = device.value_or(self.device());
    return randint_kernel(low, high, self.sizes().vec(), dt, dev);
}

Tensor randperm_kernel(int64_t n, DType dtype, std::optional<Device> device) {
    TP_CHECK(n >= 0, "randperm requires n >= 0");
    const int index = resolve_device(device);
    const DType dt = dtype == DType::Undefined ? DType::Int64 : dtype;
    const bool native_idx = (dt == DType::Int64 || dt == DType::Int32);
    Tensor work = empty_on({n}, native_idx ? dt : DType::Int64, index);
    if (n > 0) {
        const auto code = dtype_code(work.dtype());
        auto [seed, offset] = philox_engine_inputs(index, steps_for(n, 4));
        size_t scratch_bytes = 0;
        DeviceGuard guard(index);
        check_launch(tp_musa_randperm(work.data_ptr(), *code, n, seed, offset, nullptr,
                                      &scratch_bytes, stream(index)),
                     "randperm_query");
        DataPtr scratch =
            allocator()->allocate(scratch_bytes, Device(DeviceType::PrivateUse1, index));
        check_launch(tp_musa_randperm(work.data_ptr(), *code, n, seed, offset, scratch.get(),
                                      &scratch_bytes, stream(index)),
                     "randperm");
    }
    return native_idx ? work : to_dtype(work, dt);
}

Tensor& bernoulli_float_inplace(Tensor& self, double p, std::optional<Generator> gen) {
    (void)gen;
    TP_CHECK(p >= 0.0 && p <= 1.0, "bernoulli_ expects p in [0, 1], got ", p);
    if (self.numel() == 0) return self;
    const int index = index_of(self.device());
    const auto code = dtype_code(self.dtype());
    TP_CHECK(code.has_value(), "MUSA bernoulli_: unsupported dtype");
    Tensor dense = self.is_contiguous() ? self : empty_on(self.sizes().vec(), self.dtype(), index);
    auto [seed, offset] = philox_engine_inputs(index, steps_for(dense.numel(), 4));
    DeviceGuard guard(index);
    check_launch(tp_musa_bernoulli_p(dense.data_ptr(), *code, p, dense.numel(), seed, offset,
                                     stream(index)),
                 "bernoulli_");
    if (!self.is_contiguous()) strided_copy(self, dense);
    return self;
}

Tensor& bernoulli_tensor_inplace(Tensor& self, const Tensor& p, std::optional<Generator> gen) {
    (void)gen;
    if (self.numel() == 0) return self;
    const int index = index_of(self.device());
    Tensor p_dense = contiguous_on_device(
        p.sizes().vec() == self.sizes().vec() ? p : p.expand(self.sizes().vec()));
    Tensor dense = self.is_contiguous() ? self : empty_on(self.sizes().vec(), self.dtype(), index);
    const auto code = dtype_code(dense.dtype());
    const auto pcode = dtype_code(p_dense.dtype());
    TP_CHECK(code.has_value() && pcode.has_value(), "MUSA bernoulli_: unsupported dtype");
    auto [seed, offset] = philox_engine_inputs(index, steps_for(dense.numel(), 4));
    DeviceGuard guard(index);
    check_launch(tp_musa_bernoulli_tensor(dense.data_ptr(), p_dense.data_ptr(), *code, *pcode,
                                          dense.numel(), seed, offset, stream(index)),
                 "bernoulli_tensor");
    if (!self.is_contiguous()) strided_copy(self, dense);
    return self;
}

Tensor bernoulli_kernel(const Tensor& self, std::optional<Generator> gen) {
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index_of(self.device()));
    bernoulli_tensor_inplace(out, self, gen);
    return out;
}

Tensor bernoulli_p_kernel(const Tensor& self, double p, std::optional<Generator> gen) {
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index_of(self.device()));
    bernoulli_float_inplace(out, p, gen);
    return out;
}

std::tuple<Tensor, Tensor> native_dropout_kernel(const Tensor& input, double p,
                                                 std::optional<bool> train) {
    TP_CHECK(p >= 0.0 && p <= 1.0, "dropout probability has to be between 0 and 1, got ", p);
    const int index = index_of(input.device());
    const bool training = train.value_or(true);
    if (!training || p == 0.0 || input.numel() == 0) {
        Tensor mask = empty_on(input.sizes().vec(), DType::Bool, index);
        if (mask.numel() > 0) mask.fill_(Scalar(true));
        return {input.clone(), mask};
    }
    if (p == 1.0) {
        Tensor out = empty_on(input.sizes().vec(), input.dtype(), index);
        Tensor mask = empty_on(input.sizes().vec(), DType::Bool, index);
        out.zero_();
        mask.zero_();
        return {out, mask};
    }
    Tensor dense = contiguous_on_device(input);
    Tensor out = empty_on(dense.sizes().vec(), dense.dtype(), index);
    Tensor mask = empty_on(dense.sizes().vec(), DType::Bool, index);
    const auto code = dtype_code(dense.dtype());
    TP_CHECK(code.has_value(), "MUSA native_dropout: unsupported dtype");
    auto [seed, offset] = philox_engine_inputs(index, steps_for(dense.numel(), 4));
    DeviceGuard guard(index);
    check_launch(tp_musa_dropout_fwd(dense.data_ptr(), out.data_ptr(), mask.data_ptr(), *code, p,
                                     dense.numel(), seed, offset, stream(index)),
                 "native_dropout");
    return {out, mask};
}

Tensor native_dropout_backward_kernel(const Tensor& grad_output, const Tensor& mask,
                                      double scale) {
    const int index = index_of(grad_output.device());
    if (grad_output.numel() == 0) {
        return empty_on(grad_output.sizes().vec(), grad_output.dtype(), index);
    }
    Tensor gd = contiguous_on_device(grad_output);
    Tensor md = contiguous_on_device(mask.dtype() == DType::Bool ? mask : to_dtype(mask, DType::Bool));
    Tensor out = empty_on(gd.sizes().vec(), gd.dtype(), index);
    const auto code = dtype_code(gd.dtype());
    TP_CHECK(code.has_value(), "MUSA native_dropout_backward: unsupported dtype");
    DeviceGuard guard(index);
    check_launch(tp_musa_dropout_bwd(gd.data_ptr(), md.data_ptr(), out.data_ptr(), *code, scale,
                                     gd.numel(), stream(index)),
                 "native_dropout_backward");
    return out;
}

Tensor dropout_kernel(const Tensor& input, double p, bool train) {
    return std::get<0>(native_dropout_kernel(input, p, train));
}

Tensor& dropout_inplace_kernel(Tensor& self, double p, bool train) {
    if (!train || p == 0.0 || self.numel() == 0) return self;
    Tensor out = std::get<0>(native_dropout_kernel(self, p, train));
    strided_copy(self, out);
    return self;
}

Tensor& exponential__kernel(Tensor& self, double lambd, std::optional<Generator> gen) {
    TP_CHECK(lambd > 0.0, "exponential_ expects lambd > 0");
    if (self.numel() == 0) return self;
    uniform_kernel(self, 1e-7, 1.0, gen);
    Tensor out = self.log().mul(Scalar(-1.0 / lambd));
    strided_copy(self, out);
    return self;
}

Tensor& log_normal__kernel(Tensor& self, double mean, double std, std::optional<Generator> gen) {
    if (self.numel() == 0) return self;
    normal_kernel(self, mean, std, gen);
    Tensor out = self.exp();
    strided_copy(self, out);
    return self;
}

Tensor& cauchy__kernel(Tensor& self, double median, double sigma, std::optional<Generator> gen) {
    if (self.numel() == 0) return self;
    uniform_kernel(self, 1e-7, 1.0 - 1e-7, gen);
    Tensor out = self.sub(Scalar(0.5))
                     .mul(Scalar(3.14159265358979323846))
                     .tan()
                     .mul(Scalar(sigma))
                     .add(Scalar(median));
    strided_copy(self, out);
    return self;
}

Tensor& geometric__kernel(Tensor& self, double p, std::optional<Generator> gen) {
    TP_CHECK(p > 0.0 && p <= 1.0, "geometric_ expects p in (0, 1]");
    if (self.numel() == 0) return self;
    if (p >= 1.0) {
        self.fill_(Scalar(1));
        return self;
    }
    const int index = index_of(self.device());
    Tensor u = empty_on(self.sizes().vec(), DType::Float32, index);
    uniform_kernel(u, 1e-7, 1.0, gen);
    Tensor g = u.log().div(Scalar(std::log(1.0 - p))).floor().add(Scalar(1.0));
    strided_copy(self, to_dtype(g, self.dtype()));
    return self;
}

Tensor multinomial_kernel(const Tensor& self, int64_t num_samples, bool replacement,
                          std::optional<Generator> gen) {
    TP_CHECK(self.dim() == 1 || self.dim() == 2, "multinomial expects 1D or 2D tensor");
    TP_CHECK(num_samples > 0, "multinomial expects num_samples > 0");
    const bool is_1d = (self.dim() == 1);
    const int index = index_of(self.device());
    Tensor probs = to_dtype(contiguous_on_device(is_1d ? self.unsqueeze(0) : self), DType::Float32);
    const int64_t rows = probs.size(0);
    const int64_t cols = probs.size(1);
    Tensor out_idx;
    if (!replacement) {
        TP_CHECK(num_samples <= cols, "cannot sample n_sample > prob_dist.size(-1) without replacement");
        Tensor u = empty_on({rows, cols}, DType::Float32, index);
        uniform_kernel(u, 1e-7, 1.0 - 1e-7, gen);
        // Exact Plackett-Luce / exponential race sampling without replacement:
        // argmax_i (p_i / Exp(1)_i) has exact without-replacement multinomial distribution.
        Tensor exp1 = u.log().neg();
        Tensor keys = probs.div(exp1);
        Tensor zero_mask = probs.le(Scalar(0.0));
        keys = Tensor::where(zero_mask, Tensor::full({1}, Scalar(-1.0), DType::Float32, self.device()), keys);
        out_idx = std::get<1>(Tensor::topk(keys, num_samples, -1, true, true));
    } else {
        Tensor cdf = probs.cumsum(-1);
        Tensor totals = cdf.narrow(-1, cols - 1, 1);
        cdf = cdf.div(totals);
        Tensor u = empty_on({rows, num_samples}, DType::Float32, index);
        uniform_kernel(u, 0.0, 1.0 - 1e-7, gen);
        out_idx = empty_on({rows, num_samples}, DType::Int64, index);
        DeviceGuard guard(index);
        check_launch(tp_musa_searchsorted(cdf.data_ptr(), u.data_ptr(), out_idx.data_ptr(), F32,
                                          rows, cols, num_samples, 0, 1, 0, stream(index)),
                     "multinomial_searchsorted");
        out_idx = out_idx.clamp(Scalar(int64_t(0)), Scalar(cols - 1));
    }
    return is_1d ? out_idx.squeeze(0) : out_idx;
}

namespace sig = kernel_signatures;

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSARandomKernels) {
    m.impl("uniform_", static_cast<sig::uniform_*>(&uniform_kernel));
    m.impl("normal_", static_cast<sig::normal_*>(&normal_kernel));
    m.impl("rand", static_cast<sig::rand*>(&rand_kernel));
    m.impl("rand_like", static_cast<sig::rand_like*>(&rand_like_kernel));
    m.impl("randn", static_cast<sig::randn*>(&randn_kernel));
    m.impl("randn_like", static_cast<sig::randn_like*>(&randn_like_kernel));
    m.impl("randint", static_cast<sig::randint*>(&randint_kernel));
    m.impl("randint_like", static_cast<sig::randint_like*>(&randint_like_kernel));
    m.impl("randperm", static_cast<sig::randperm*>(&randperm_kernel));
    m.impl("bernoulli", static_cast<sig::bernoulli*>(&bernoulli_kernel));
    m.impl("bernoulli.p", static_cast<sig::bernoulli__p*>(&bernoulli_p_kernel));
    m.impl("bernoulli_.float", static_cast<sig::bernoulli___float*>(&bernoulli_float_inplace));
    m.impl("bernoulli_.Tensor", static_cast<sig::bernoulli___Tensor*>(&bernoulli_tensor_inplace));
    m.impl("native_dropout", static_cast<sig::native_dropout*>(&native_dropout_kernel));
    m.impl("native_dropout_backward",
           static_cast<sig::native_dropout_backward*>(&native_dropout_backward_kernel));
    m.impl("dropout", static_cast<sig::dropout*>(&dropout_kernel));
    m.impl("dropout_", static_cast<sig::dropout_*>(&dropout_inplace_kernel));
    m.impl("exponential_", static_cast<sig::exponential_*>(&exponential__kernel));
    m.impl("log_normal_", static_cast<sig::log_normal_*>(&log_normal__kernel));
    m.impl("cauchy_", static_cast<sig::cauchy_*>(&cauchy__kernel));
    m.impl("geometric_", static_cast<sig::geometric_*>(&geometric__kernel));
    m.impl("multinomial", static_cast<sig::multinomial*>(&multinomial_kernel));
}

} // namespace

std::pair<uint64_t, uint64_t> philox_engine_inputs(int index, uint64_t increment) {
    auto& st = rng_states().at(index);
    std::lock_guard<std::mutex> lock(st.mutex);
    const uint64_t off = st.offset;
    st.offset += increment;
    return {st.seed, off};
}

void manual_seed(int index, uint64_t seed) {
    auto& st = rng_states().at(index);
    std::lock_guard<std::mutex> lock(st.mutex);
    st.seed = seed;
    st.offset = 0;
}

void manual_seed_all(uint64_t seed) {
    const int n = device_count();
    for (int i = 0; i < n; ++i) manual_seed(i, seed);
}

uint64_t initial_seed(int index) {
    auto& st = rng_states().at(index);
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.seed;
}

void get_rng_state(int index, uint64_t* seed_out, uint64_t* offset_out) {
    auto& st = rng_states().at(index);
    std::lock_guard<std::mutex> lock(st.mutex);
    *seed_out = st.seed;
    *offset_out = st.offset;
}

void set_rng_state(int index, uint64_t seed, uint64_t offset) {
    auto& st = rng_states().at(index);
    std::lock_guard<std::mutex> lock(st.mutex);
    st.seed = seed;
    st.offset = offset;
}

} // namespace musa
} // namespace tensorplay

extern "C" {

void tp_musa_manual_seed(int index, uint64_t seed) {
    tensorplay::musa::manual_seed(index, seed);
}

void tp_musa_manual_seed_all(uint64_t seed) { tensorplay::musa::manual_seed_all(seed); }

uint64_t tp_musa_initial_seed(int index) { return tensorplay::musa::initial_seed(index); }

void tp_musa_get_rng_state(int index, uint64_t* out) {
    tensorplay::musa::get_rng_state(index, &out[0], &out[1]);
}

void tp_musa_set_rng_state(int index, uint64_t seed, uint64_t offset) {
    tensorplay::musa::set_rng_state(index, seed, offset);
}

} // extern "C"
