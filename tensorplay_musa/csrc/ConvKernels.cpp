// Convolutions on muDNN: the direct form, its three gradients, and the
// transposed form, which is the direct form's backward-data with the operands
// exchanged.  The card runs 4-D and 5-D convolutions, so a 1-D convolution is
// lifted to the 2-D one with a unit third axis.  Every operand is made
// contiguous channel-first; every kernel returns nothing when the shape, the
// type or the device leaves it without a muDNN kernel, and the operator then
// runs on the host.
//
// The backward routes follow from the adjoint of the forward convolution:
// with ``y = conv(x, w)`` the gradient of the input is the backward-data pass
// ``BwdData(filter=w, diff_y=dy)``, the gradient of the filter is
// ``BwdFilter(x=x, diff_y=dy)``, and the gradient of the bias is ``dy`` summed
// over every axis but the channel one.  The transposed convolution is
// ``BwdData(filter=w, diff_y=x)``; its input gradient is the forward pass on
// the output gradient with the same weight, and its filter gradient is the
// backward-filter pass with the two data operands exchanged.

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

#include <mudnncxx/mudnn.h>

#include "CpuFallback.h"
#include "Dispatcher.h"
#include "Mudnn.h"
#include "MusaKernels.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

namespace {

namespace sig = kernel_signatures;

// ================================================================ geometry

// A convolution's geometry once its spatial parameters are expanded to one
// entry per spatial dimension.
struct Geometry {
    int dim = 4;  // 4 for a 2-D convolution, 5 for a 3-D one
    std::vector<int> stride;
    std::vector<int> padding;
    std::vector<int> dilation;
    std::vector<int> output_padding;  // transposed form only
    int64_t groups = 1;

    int spatial() const { return dim - 2; }
};

// Validates an operator call's tensors and parameters and returns the
// normalized geometry, or nothing when the card cannot run the call.
std::optional<Geometry> prepare(const Tensor& input, const Tensor& weight, int64_t groups,
                                const std::vector<int64_t>& stride,
                                const std::vector<int64_t>& padding,
                                const std::vector<int64_t>& dilation,
                                const std::vector<int64_t>& output_padding, bool transposed) {
    if (!input.device().is_privateuse1() || !weight.device().is_privateuse1()) {
        return std::nullopt;
    }
    if (input.dim() != weight.dim() || input.dim() < 4 || input.dim() > 5) return std::nullopt;
    const int index = index_of(input.device());
    if (index_of(weight.device()) != index || weight.dtype() != input.dtype()) {
        return std::nullopt;
    }
    if (!mudnn_float(input.dtype())) return std::nullopt;

    const int n = static_cast<int>(input.dim()) - 2;
    Geometry g;
    g.dim = static_cast<int>(input.dim());
    g.groups = groups;
    auto s = spread(stride, n, 1);
    auto p = spread(padding, n, 0);
    auto d = spread(dilation, n, 1);
    auto op = spread(output_padding, n, 0);
    if (!s || !p || !d || !op || groups < 1) return std::nullopt;
    g.stride = *s;
    g.padding = *p;
    g.dilation = *d;
    g.output_padding = *op;

    for (int i = 0; i < n; ++i) {
        const size_t u = static_cast<size_t>(i);
        if (g.stride[u] < 1 || g.padding[u] < 0 || g.dilation[u] < 1 || g.output_padding[u] < 0) {
            return std::nullopt;
        }
        // A transposed convolution widens its result by less than one stride;
        // the direct form has no output padding at all.
        const int limit = transposed ? g.stride[u] : 1;
        if (g.output_padding[u] >= limit) return std::nullopt;
    }

    const int64_t in_channels = input.size(1);
    if (input.size(0) <= 0 || in_channels <= 0 || weight.size(0) <= 0 || weight.size(1) <= 0) {
        return std::nullopt;
    }
    if (transposed) {
        // weight = (input channels, output channels per group, kernel...)
        if (weight.size(0) != in_channels || in_channels % groups != 0 ||
            weight.size(1) % groups != 0) {
            return std::nullopt;
        }
    } else {
        // weight = (output channels, input channels per group, kernel...)
        if (weight.size(1) * groups != in_channels || weight.size(0) % groups != 0) {
            return std::nullopt;
        }
    }
    for (int i = 0; i < n; ++i) {
        if (input.size(2 + i) <= 0 || weight.size(2 + i) <= 0) return std::nullopt;
    }
    return g;
}

// ================================================================ muDNN glue

// ``t`` reduced to its leading region of shape ``sizes`` (output padding can
// make a derived shape one step too wide for the operator's own shape).
Tensor leading_region(const Tensor& t, const std::vector<int64_t>& sizes) {
    if (t.sizes().vec() == sizes) return t;
    Tensor out = t;
    for (size_t d = 0; d < sizes.size(); ++d) {
        if (out.size(static_cast<int64_t>(d)) != sizes[d]) {
            out = out.slice(static_cast<int64_t>(d), 0, sizes[d]);
        }
    }
    return out.contiguous();
}

// Owning convolution descriptor.
class ConvOpDesc {
public:
    ConvOpDesc() = default;
    ConvOpDesc(const ConvOpDesc&) = delete;
    ConvOpDesc& operator=(const ConvOpDesc&) = delete;
    ~ConvOpDesc() {
        if (desc_ != nullptr) mudnnDestroyConvolutionDescriptor(desc_);
    }

    // False when the card declines the geometry.
    bool build(const Geometry& g) {
        if (!ok(mudnnCreateConvolutionDescriptor(&desc_))) return false;
        const int n = g.spatial();
        if (!ok(mudnnSetConvolutionNdDescriptor(desc_, n, g.padding.data(), g.stride.data(),
                                                g.dilation.data(), MUDNN_CROSS_CORRELATION,
                                                MUDNN_DATA_FLOAT))) {
            return false;
        }
        if (!ok(mudnnSetConvolutionGroupCount(desc_, static_cast<int>(g.groups)))) return false;
        // Honor global TF32 control: TensorOp when enabled, strict FMA when disabled.
        mudnnSetConvolutionMathType(desc_,
                                    allow_tf32_dnn() ? MUDNN_TENSOR_OP_MATH : MUDNN_FMA_MATH);
        return true;
    }

    mudnnConvolutionDescriptor_t get() const { return desc_; }

private:
    mudnnConvolutionDescriptor_t desc_ = nullptr;
};

// Heuristic cache for muDNN convolution algorithms keyed by shape/geometry/dtype/tf32.
struct ConvAlgoKey {
    int kind; // 0 = fwd, 1 = bwd_data, 2 = bwd_filter
    int device;
    int dtype;
    int tf32;
    int is_nhwc;
    int groups;
    int nd;
    int64_t x[5]{};
    int64_t w[5]{};
    int stride[3]{};
    int pad[3]{};
    int dil[3]{};

    bool operator==(const ConvAlgoKey& o) const {
        if (kind != o.kind || device != o.device || dtype != o.dtype || tf32 != o.tf32 ||
            is_nhwc != o.is_nhwc || groups != o.groups || nd != o.nd) {
            return false;
        }
        for (int i = 0; i < 5; ++i) {
            if (x[i] != o.x[i] || w[i] != o.w[i]) return false;
        }
        for (int i = 0; i < 3; ++i) {
            if (stride[i] != o.stride[i] || pad[i] != o.pad[i] || dil[i] != o.dil[i]) return false;
        }
        return true;
    }
};

struct ConvAlgoKeyHash {
    size_t operator()(const ConvAlgoKey& k) const {
        size_t h = static_cast<size_t>(k.kind) * 2654435761ULL;
        auto mix = [&](int64_t v) {
            h ^= static_cast<size_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(k.device);
        mix(k.dtype);
        mix(k.tf32);
        mix(k.is_nhwc);
        mix(k.groups);
        mix(k.nd);
        for (int i = 0; i < 5; ++i) {
            mix(k.x[i]);
            mix(k.w[i]);
        }
        for (int i = 0; i < 3; ++i) {
            mix(k.stride[i]);
            mix(k.pad[i]);
            mix(k.dil[i]);
        }
        return h;
    }
};

ConvAlgoKey make_conv_key(int kind, int device, DType dt, const Tensor& x, const Tensor& w,
                          const Geometry& g, bool is_nhwc) {
    ConvAlgoKey k{};
    k.kind = kind;
    k.device = device;
    k.dtype = static_cast<int>(dt);
    k.tf32 = allow_tf32_dnn() ? 1 : 0;
    k.is_nhwc = is_nhwc ? 1 : 0;
    k.groups = static_cast<int>(g.groups);
    k.nd = g.dim;
    for (int i = 0; i < g.dim && i < 5; ++i) {
        k.x[i] = x.size(i);
        k.w[i] = w.size(i);
    }
    for (int i = 0; i < g.spatial() && i < 3; ++i) {
        k.stride[i] = g.stride[static_cast<size_t>(i)];
        k.pad[i] = g.padding[static_cast<size_t>(i)];
        k.dil[i] = g.dilation[static_cast<size_t>(i)];
    }
    return k;
}

std::mutex g_conv_cache_mu;
std::unordered_map<ConvAlgoKey, int, ConvAlgoKeyHash> g_conv_algo_cache;

// out += bias, broadcast over every axis but the channel one.
void add_channel_bias(Tensor& out, const Tensor& bias) {
    if (out.numel() == 0) return;
    std::vector<int64_t> shape(static_cast<size_t>(out.dim()), 1);
    shape[1] = bias.numel();
    out.add_(bias.reshape(shape));
}

// y = convolution of ``x`` with ``w``; supports both NCHW/NCDHW and native NHWC/NDHWC.
bool launch_forward(const Tensor& x, const Tensor& w, const Geometry& g, const Tensor& y,
                    bool is_nhwc = false) {
    const int index = index_of(y.device());
    DeviceGuard guard(index);
    mudnnHandle_t h = handle(index);
    if (h == nullptr) return false;
    TensorDesc x_desc(x), y_desc(y);
    FilterDesc w_desc(w, is_nhwc);
    if (!x_desc.valid() || !y_desc.valid() || !w_desc.valid()) return false;
    ConvOpDesc conv;
    if (!conv.build(g)) return false;

    const ConvAlgoKey key = make_conv_key(0, index, x.dtype(), x, w, g, is_nhwc);
    mudnnConvolutionFwdAlgo_t algo = MUDNN_CONVOLUTION_FWD_ALGO_GEMM;
    bool cached = false;
    {
        std::lock_guard<std::mutex> lock(g_conv_cache_mu);
        auto it = g_conv_algo_cache.find(key);
        if (it != g_conv_algo_cache.end()) {
            algo = static_cast<mudnnConvolutionFwdAlgo_t>(it->second);
            cached = true;
        }
    }
    if (!cached) {
        mudnnConvolutionFwdAlgoPerf_t perf[4]{};
        int returned = 0;
        if (ok(mudnnGetConvolutionForwardAlgorithm_v7(h, x_desc.get(), w_desc.get(), conv.get(),
                                                      y_desc.get(), 4, &returned, perf)) &&
            returned > 0) {
            for (int i = 0; i < returned; ++i) {
                if (perf[i].status == MUDNN_STATUS_SUCCESS) {
                    algo = perf[i].algo;
                    break;
                }
            }
        }
        std::lock_guard<std::mutex> lock(g_conv_cache_mu);
        if (g_conv_algo_cache.size() > 4096) g_conv_algo_cache.clear();
        g_conv_algo_cache.emplace(key, static_cast<int>(algo));
    }

    size_t ws_size = 0;
    if (!ok(mudnnGetConvolutionForwardWorkspaceSize(h, x_desc.get(), w_desc.get(), conv.get(),
                                                    y_desc.get(), algo, &ws_size))) {
        algo = MUDNN_CONVOLUTION_FWD_ALGO_GEMM;
        if (!ok(mudnnGetConvolutionForwardWorkspaceSize(h, x_desc.get(), w_desc.get(), conv.get(),
                                                        y_desc.get(), algo, &ws_size))) {
            return false;
        }
    }
    Workspace ws(ws_size, index);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    if (ok(mudnnConvolutionForward(h, &alpha, x_desc.get(), x.data_ptr(), w_desc.get(),
                                   w.data_ptr(), conv.get(), algo, ws.get(), ws.size(), &beta,
                                   y_desc.get(), y.data_ptr()))) {
        return true;
    }
    if (algo != MUDNN_CONVOLUTION_FWD_ALGO_GEMM) {
        algo = MUDNN_CONVOLUTION_FWD_ALGO_GEMM;
        if (ok(mudnnGetConvolutionForwardWorkspaceSize(h, x_desc.get(), w_desc.get(), conv.get(),
                                                       y_desc.get(), algo, &ws_size))) {
            Workspace ws2(ws_size, index);
            return ok(mudnnConvolutionForward(h, &alpha, x_desc.get(), x.data_ptr(), w_desc.get(),
                                              w.data_ptr(), conv.get(), algo, ws2.get(), ws2.size(),
                                              &beta, y_desc.get(), y.data_ptr()));
        }
    }
    return false;
}

// diff_x = backward-data(filter, diff_y): the gradient of a convolution's
// input, and equally the transposed convolution's forward result.
bool launch_bwd_data(const Tensor& filter, const Tensor& diff_y, const Geometry& g,
                     const Tensor& diff_x, bool is_nhwc = false) {
    const int index = index_of(diff_x.device());
    DeviceGuard guard(index);
    mudnnHandle_t h = handle(index);
    if (h == nullptr) return false;
    FilterDesc f_desc(filter, is_nhwc);
    TensorDesc dy_desc(diff_y), dx_desc(diff_x);
    if (!f_desc.valid() || !dy_desc.valid() || !dx_desc.valid()) return false;
    ConvOpDesc conv;
    if (!conv.build(g)) return false;

    const ConvAlgoKey key = make_conv_key(1, index, diff_x.dtype(), diff_x, filter, g, is_nhwc);
    mudnnConvolutionBwdDataAlgo_t algo = MUDNN_CONVOLUTION_BWD_DATA_ALGO_GEMM;
    bool cached = false;
    {
        std::lock_guard<std::mutex> lock(g_conv_cache_mu);
        auto it = g_conv_algo_cache.find(key);
        if (it != g_conv_algo_cache.end()) {
            algo = static_cast<mudnnConvolutionBwdDataAlgo_t>(it->second);
            cached = true;
        }
    }
    if (!cached) {
        mudnnConvolutionBwdDataAlgoPerf_t perf[4]{};
        int returned = 0;
        if (ok(mudnnGetConvolutionBackwardDataAlgorithm_v7(h, f_desc.get(), dy_desc.get(),
                                                           conv.get(), dx_desc.get(), 4, &returned,
                                                           perf)) &&
            returned > 0) {
            for (int i = 0; i < returned; ++i) {
                if (perf[i].status == MUDNN_STATUS_SUCCESS) {
                    algo = perf[i].algo;
                    break;
                }
            }
        }
        std::lock_guard<std::mutex> lock(g_conv_cache_mu);
        if (g_conv_algo_cache.size() > 4096) g_conv_algo_cache.clear();
        g_conv_algo_cache.emplace(key, static_cast<int>(algo));
    }

    size_t ws_size = 0;
    if (!ok(mudnnGetConvolutionBackwardDataWorkspaceSize(h, f_desc.get(), dy_desc.get(),
                                                         conv.get(), dx_desc.get(), algo,
                                                         &ws_size))) {
        algo = MUDNN_CONVOLUTION_BWD_DATA_ALGO_GEMM;
        if (!ok(mudnnGetConvolutionBackwardDataWorkspaceSize(h, f_desc.get(), dy_desc.get(),
                                                             conv.get(), dx_desc.get(), algo,
                                                             &ws_size))) {
            return false;
        }
    }
    Workspace ws(ws_size, index);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    if (ok(mudnnConvolutionBackwardData(h, &alpha, f_desc.get(), filter.data_ptr(), dy_desc.get(),
                                        diff_y.data_ptr(), conv.get(), algo, ws.get(), ws.size(),
                                        &beta, dx_desc.get(), diff_x.data_ptr()))) {
        return true;
    }
    if (algo != MUDNN_CONVOLUTION_BWD_DATA_ALGO_GEMM) {
        algo = MUDNN_CONVOLUTION_BWD_DATA_ALGO_GEMM;
        if (ok(mudnnGetConvolutionBackwardDataWorkspaceSize(h, f_desc.get(), dy_desc.get(),
                                                            conv.get(), dx_desc.get(), algo,
                                                            &ws_size))) {
            Workspace ws2(ws_size, index);
            return ok(mudnnConvolutionBackwardData(
                h, &alpha, f_desc.get(), filter.data_ptr(), dy_desc.get(), diff_y.data_ptr(),
                conv.get(), algo, ws2.get(), ws2.size(), &beta, dx_desc.get(), diff_x.data_ptr()));
        }
    }
    return false;
}

// diff_w = backward-filter(x, diff_y): the gradient of a convolution's filter.
bool launch_bwd_filter(const Tensor& x, const Tensor& diff_y, const Geometry& g,
                       const Tensor& diff_w, bool is_nhwc = false) {
    const int index = index_of(diff_w.device());
    DeviceGuard guard(index);
    mudnnHandle_t h = handle(index);
    if (h == nullptr) return false;
    TensorDesc x_desc(x), dy_desc(diff_y);
    FilterDesc dw_desc(diff_w, is_nhwc);
    if (!x_desc.valid() || !dy_desc.valid() || !dw_desc.valid()) return false;
    ConvOpDesc conv;
    if (!conv.build(g)) return false;

    const ConvAlgoKey key = make_conv_key(2, index, diff_w.dtype(), x, diff_w, g, is_nhwc);
    mudnnConvolutionBwdFilterAlgo_t algo = MUDNN_CONVOLUTION_BWD_FILTER_ALGO_GEMM;
    bool cached = false;
    {
        std::lock_guard<std::mutex> lock(g_conv_cache_mu);
        auto it = g_conv_algo_cache.find(key);
        if (it != g_conv_algo_cache.end()) {
            algo = static_cast<mudnnConvolutionBwdFilterAlgo_t>(it->second);
            cached = true;
        }
    }
    if (!cached) {
        mudnnConvolutionBwdFilterAlgoPerf_t perf[4]{};
        int returned = 0;
        if (ok(mudnnGetConvolutionBackwardFilterAlgorithm_v7(h, x_desc.get(), dy_desc.get(),
                                                             conv.get(), dw_desc.get(), 4,
                                                             &returned, perf)) &&
            returned > 0) {
            for (int i = 0; i < returned; ++i) {
                if (perf[i].status == MUDNN_STATUS_SUCCESS) {
                    algo = perf[i].algo;
                    break;
                }
            }
        }
        std::lock_guard<std::mutex> lock(g_conv_cache_mu);
        if (g_conv_algo_cache.size() > 4096) g_conv_algo_cache.clear();
        g_conv_algo_cache.emplace(key, static_cast<int>(algo));
    }

    size_t ws_size = 0;
    if (!ok(mudnnGetConvolutionBackwardFilterWorkspaceSize(h, x_desc.get(), dy_desc.get(),
                                                           conv.get(), dw_desc.get(), algo,
                                                           &ws_size))) {
        algo = MUDNN_CONVOLUTION_BWD_FILTER_ALGO_GEMM;
        if (!ok(mudnnGetConvolutionBackwardFilterWorkspaceSize(h, x_desc.get(), dy_desc.get(),
                                                               conv.get(), dw_desc.get(), algo,
                                                               &ws_size))) {
            return false;
        }
    }
    Workspace ws(ws_size, index);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    if (ok(mudnnConvolutionBackwardFilter(h, &alpha, x_desc.get(), x.data_ptr(), dy_desc.get(),
                                          diff_y.data_ptr(), conv.get(), algo, ws.get(), ws.size(),
                                          &beta, dw_desc.get(), diff_w.data_ptr()))) {
        return true;
    }
    if (algo != MUDNN_CONVOLUTION_BWD_FILTER_ALGO_GEMM) {
        algo = MUDNN_CONVOLUTION_BWD_FILTER_ALGO_GEMM;
        if (ok(mudnnGetConvolutionBackwardFilterWorkspaceSize(h, x_desc.get(), dy_desc.get(),
                                                              conv.get(), dw_desc.get(), algo,
                                                              &ws_size))) {
            Workspace ws2(ws_size, index);
            return ok(mudnnConvolutionBackwardFilter(
                h, &alpha, x_desc.get(), x.data_ptr(), dy_desc.get(), diff_y.data_ptr(), conv.get(),
                algo, ws2.get(), ws2.size(), &beta, dw_desc.get(), diff_w.data_ptr()));
        }
    }
    return false;
}

// =================================================================== cores

// Native NHWC / NDHWC Convolution via muDNN C++ API (::musa::dnn::Convolution).
namespace cxx_nhwc {

constexpr int kMaxDevices = 64;

::musa::dnn::Handle* cxx_handle(int index) {
    struct Handles {
        std::array<::musa::dnn::Handle*, kMaxDevices> h{};
    };
    thread_local Handles* local = new Handles();
    if (index < 0 || index >= kMaxDevices) return nullptr;
    auto*& h = local->h[index];
    if (h == nullptr) {
        DeviceGuard guard(index);
        h = new ::musa::dnn::Handle(index);
    }
    h->SetStream(stream(index));
    return h;
}

bool to_cxx_type(DType dt, ::musa::dnn::Tensor::Type* out) {
    switch (dt) {
        case DType::Float32:
            *out = ::musa::dnn::Tensor::Type::FLOAT;
            return true;
        case DType::Float16:
            *out = ::musa::dnn::Tensor::Type::HALF;
            return true;
        case DType::BFloat16:
            *out = ::musa::dnn::Tensor::Type::BFLOAT16;
            return true;
        default:
            return false;
    }
}

bool make_nhwc_tensor(const Tensor& t, ::musa::dnn::Tensor* out) {
    ::musa::dnn::Tensor::Type ty{};
    if (!to_cxx_type(t.dtype(), &ty)) return false;
    out->SetType(ty);
    if (t.dim() == 4) {
        out->SetFormat(::musa::dnn::Tensor::Format::NHWC);
        out->SetNdInfo({t.size(0), t.size(2), t.size(3), t.size(1)});
    } else if (t.dim() == 5) {
        out->SetFormat(::musa::dnn::Tensor::Format::NDHWC);
        out->SetNdInfo({t.size(0), t.size(2), t.size(3), t.size(4), t.size(1)});
    } else {
        return false;
    }
    out->SetAddr(const_cast<void*>(t.data_ptr()));
    return true;
}

::musa::dnn::MemoryMaintainer make_maintainer(int index) {
    return [index](size_t nbytes) -> ::musa::dnn::MemoryHandler {
        if (nbytes == 0) return ::musa::dnn::MemoryHandler(nullptr, [](void*) {});
        auto* holder = new DataPtr(
            allocator()->allocate(nbytes, Device(DeviceType::PrivateUse1, index)));
        return ::musa::dnn::MemoryHandler(holder->get(), [holder](void*) { delete holder; });
    };
}

bool configure_conv(const Geometry& g, DType dtype, ::musa::dnn::Convolution* conv) {
    if (conv->SetNdInfo(g.spatial(), g.padding.data(), g.stride.data(), g.dilation.data()) !=
        ::musa::dnn::Status::SUCCESS) {
        return false;
    }
    if (conv->SetGroups(static_cast<int>(g.groups)) != ::musa::dnn::Status::SUCCESS) {
        return false;
    }
    // FP16 / BF16 always require Tensor Core mode in muDNN; allow_tf32_dnn only gates FP32.
    const bool use_tensor = (dtype != DType::Float32) || allow_tf32_dnn();
    conv->SetComputeMode(use_tensor ? ::musa::dnn::Convolution::ComputeMode::TENSOR
                                    : ::musa::dnn::Convolution::ComputeMode::SCALAR);
    return true;
}

bool launch_fwd(const Tensor& x, const Tensor& w, const Geometry& g, const Tensor& y) {
    const int index = index_of(y.device());
    DeviceGuard guard(index);
    auto* h = cxx_handle(index);
    if (!h) return false;
    ::musa::dnn::Tensor xt, wt, yt;
    if (!make_nhwc_tensor(x, &xt) || !make_nhwc_tensor(w, &wt) || !make_nhwc_tensor(y, &yt)) {
        return false;
    }
    ::musa::dnn::Convolution conv;
    if (!configure_conv(g, x.dtype(), &conv)) return false;
    ::musa::dnn::Convolution::Algorithm algo = ::musa::dnn::Convolution::Algorithm::IMPLICIT_GEMM;
    conv.GetRecommendForwardAlgorithm(*h, algo, yt, xt, wt);
    auto st = conv.Run(*h, yt, xt, wt, algo, make_maintainer(index));
    return st == ::musa::dnn::Status::SUCCESS;
}

bool launch_bwd_data(const Tensor& w, const Tensor& dy, const Geometry& g, const Tensor& dx) {
    const int index = index_of(dx.device());
    DeviceGuard guard(index);
    auto* h = cxx_handle(index);
    if (!h) return false;
    ::musa::dnn::Tensor dxt, dyt, wt;
    if (!make_nhwc_tensor(dx, &dxt) || !make_nhwc_tensor(dy, &dyt) || !make_nhwc_tensor(w, &wt)) {
        return false;
    }
    ::musa::dnn::Convolution conv;
    if (!configure_conv(g, dx.dtype(), &conv)) return false;
    ::musa::dnn::Convolution::AlgorithmBwdData algo =
        ::musa::dnn::Convolution::AlgorithmBwdData::IMPLICIT_GEMM;
    conv.GetRecommendBackwardDataAlgorithm(*h, algo, dxt, dyt, wt);
    auto st = conv.RunBwdData(*h, dxt, dyt, wt, algo, make_maintainer(index));
    return st == ::musa::dnn::Status::SUCCESS;
}

bool launch_bwd_filter(const Tensor& x, const Tensor& dy, const Geometry& g, const Tensor& dw) {
    const int index = index_of(dw.device());
    DeviceGuard guard(index);
    auto* h = cxx_handle(index);
    if (!h) return false;
    ::musa::dnn::Tensor dwt, xt, dyt;
    if (!make_nhwc_tensor(dw, &dwt) || !make_nhwc_tensor(x, &xt) || !make_nhwc_tensor(dy, &dyt)) {
        return false;
    }
    ::musa::dnn::Convolution conv;
    if (!configure_conv(g, dw.dtype(), &conv)) return false;
    ::musa::dnn::Convolution::AlgorithmBwdFilter algo =
        ::musa::dnn::Convolution::AlgorithmBwdFilter::IMPLICIT_GEMM;
    conv.GetRecommendBackwardFilterAlgorithm(*h, algo, dwt, xt, dyt);
    auto st = conv.RunBwdFilter(*h, dwt, xt, dyt, algo, make_maintainer(index));
    return st == ::musa::dnn::Status::SUCCESS;
}

} // namespace cxx_nhwc

// Whether the card can add ``bias`` to a result with ``channels`` channels.
bool bias_matches(const Tensor* bias, int64_t channels, const Tensor& like) {
    if (bias == nullptr) return true;
    return bias->defined() && bias->numel() == channels && bias->dtype() == like.dtype() &&
           index_of(bias->device()) == index_of(like.device());
}

std::optional<Tensor> conv_forward_core(const Tensor& input, const Tensor& weight,
                                        const Tensor* bias, const Geometry& g) {
    const int index = index_of(input.device());
    const int n = g.spatial();
    const int64_t nd = g.dim;

    std::vector<int64_t> y_sizes(static_cast<size_t>(nd));
    y_sizes[0] = input.size(0);
    y_sizes[1] = weight.size(0);
    for (int i = 0; i < n; ++i) {
        const size_t u = static_cast<size_t>(i);
        const int64_t in = input.size(2 + i);
        const int64_t kernel = weight.size(2 + i);
        const int64_t numerator = in + 2 * g.padding[u] -
                                  static_cast<int64_t>(g.dilation[u]) * (kernel - 1) - 1;
        if (numerator < 0) return std::nullopt;
        const int64_t out = numerator / g.stride[u] + 1;
        if (out <= 0) return std::nullopt;
        y_sizes[u + 2] = out;
    }
    if (!bias_matches(bias, y_sizes[1], input)) return std::nullopt;

    const bool use_nhwc = is_channels_last(input);
    if (use_nhwc) {
        Tensor y = empty_channels_last_on(y_sizes, input.dtype(), index);
        if (y.numel() == 0) return y;
        Tensor w_nhwc = to_channels_last_on_device(weight);
        if (cxx_nhwc::launch_fwd(input, w_nhwc, g, y)) {
            if (bias != nullptr) add_channel_bias(y, contiguous_on_device(*bias));
            return y;
        }
    }

    Tensor y = empty_on(y_sizes, input.dtype(), index);
    if (y.numel() > 0) {
        if (!launch_forward(contiguous_on_device(input), contiguous_on_device(weight), g, y,
                            /*is_nhwc=*/false)) {
            return std::nullopt;
        }
        if (bias != nullptr) add_channel_bias(y, contiguous_on_device(*bias));
    }
    return y;
}

std::optional<Tensor> grad_input_core(const Tensor& grad_output, const Tensor& input,
                                      const Tensor& weight, const Geometry& g) {
    const int index = index_of(input.device());
    const bool use_nhwc = is_channels_last(input) || is_channels_last(grad_output);
    if (use_nhwc) {
        Tensor dx = empty_channels_last_on(input.sizes().vec(), input.dtype(), index);
        if (dx.numel() == 0) return dx;
        dx.zero_();
        Tensor dy_nhwc = to_channels_last_on_device(grad_output);
        Tensor w_nhwc = to_channels_last_on_device(weight);
        if (cxx_nhwc::launch_bwd_data(w_nhwc, dy_nhwc, g, dx)) {
            return dx;
        }
    }
    Tensor dx = empty_on(input.sizes().vec(), input.dtype(), index);
    if (dx.numel() == 0) return dx;
    dx.zero_();
    if (!launch_bwd_data(contiguous_on_device(weight), contiguous_on_device(grad_output), g, dx,
                         /*is_nhwc=*/false)) {
        return std::nullopt;
    }
    return dx;
}

std::optional<Tensor> grad_weight_core(const Tensor& grad_output, const Tensor& input,
                                       const Tensor& weight, const Geometry& g) {
    const int index = index_of(input.device());
    const bool use_nhwc = is_channels_last(input) || is_channels_last(grad_output);
    if (use_nhwc) {
        Tensor dw = empty_channels_last_on(weight.sizes().vec(), input.dtype(), index);
        if (dw.numel() == 0) return dw;
        dw.zero_();
        Tensor x_nhwc = to_channels_last_on_device(input);
        Tensor dy_nhwc = to_channels_last_on_device(grad_output);
        if (cxx_nhwc::launch_bwd_filter(x_nhwc, dy_nhwc, g, dw)) {
            return is_channels_last(weight) ? dw : contiguous_on_device(dw);
        }
    }
    Tensor dw = empty_on(weight.sizes().vec(), input.dtype(), index);
    if (dw.numel() == 0) return dw;
    dw.zero_();
    if (!launch_bwd_filter(contiguous_on_device(input), contiguous_on_device(grad_output), g, dw,
                           /*is_nhwc=*/false)) {
        return std::nullopt;
    }
    return dw;
}

std::optional<Tensor> transpose_core(const Tensor& input, const Tensor& weight, const Tensor* bias,
                                     const Geometry& g) {
    const int index = index_of(input.device());
    const int n = g.spatial();
    const int64_t nd = g.dim;
    const int64_t channels = weight.size(1) * g.groups;

    // The transposed form's result is the backward-data pass over an input of
    // the whole output size; ``output_padding`` widens that size.
    std::vector<int64_t> out_sizes(static_cast<size_t>(nd));
    out_sizes[0] = input.size(0);
    out_sizes[1] = channels;
    for (int i = 0; i < n; ++i) {
        const size_t u = static_cast<size_t>(i);
        const int64_t in = input.size(2 + i);
        const int64_t kernel = weight.size(2 + i);
        const int64_t out = (in - 1) * g.stride[u] - 2 * g.padding[u] +
                            static_cast<int64_t>(g.dilation[u]) * (kernel - 1) +
                            g.output_padding[u] + 1;
        if (out <= 0) return std::nullopt;
        out_sizes[u + 2] = out;
    }
    if (!bias_matches(bias, channels, input)) return std::nullopt;

    Tensor out = empty_on(out_sizes, input.dtype(), index);
    if (out.numel() > 0) {
        out.zero_();
        if (!launch_bwd_data(contiguous_on_device(weight), contiguous_on_device(input), g, out)) {
            return std::nullopt;
        }
        if (bias != nullptr) add_channel_bias(out, contiguous_on_device(*bias));
    }
    return out;
}

std::optional<Tensor> transpose_grad_weight_core(const Tensor& grad_output, const Tensor& input,
                                                 const Tensor& weight, const Geometry& g) {
    const int index = index_of(input.device());
    Tensor dw = empty_on(weight.sizes().vec(), input.dtype(), index);
    if (dw.numel() == 0) return dw;
    dw.zero_();
    if (!launch_bwd_filter(contiguous_on_device(grad_output), contiguous_on_device(input), g,
                           dw)) {
        return std::nullopt;
    }
    return dw;
}

// The bias gradient is the output gradient summed over every axis but the
// channel one.
std::optional<Tensor> grad_bias_core(const Tensor& grad_output, int64_t channels) {
    const int index = index_of(grad_output.device());
    if (!grad_output.device().is_privateuse1() || grad_output.dim() < 3 ||
        grad_output.dim() > 5 || grad_output.size(1) != channels) {
        return std::nullopt;
    }
    if (!mudnn_float(grad_output.dtype())) return std::nullopt;
    std::vector<int64_t> dims;
    for (int64_t i = 0; i < grad_output.dim(); ++i) {
        if (i != 1) dims.push_back(i);
    }
    Tensor out = grad_output.sum(dims, false);
    if (out.dim() != 1 || out.size(0) != channels) return std::nullopt;
    return out;
}

// ================================================================== entries

std::optional<Tensor> forward_entry(const Tensor& input, const Tensor& weight, const Tensor* bias,
                                    const std::vector<int64_t>& stride,
                                    const std::vector<int64_t>& padding,
                                    const std::vector<int64_t>& dilation, int64_t groups) {
    const UnitAxis axis(input.dim() == 3);
    const Tensor x = axis.lift(input);
    const Tensor w = axis.lift(weight);
    const auto g = prepare(x, w, groups, axis.lift(stride, 1), axis.lift(padding, 0),
                           axis.lift(dilation, 1),
                           {}, false);
    if (!g) return std::nullopt;
    const Tensor* b = bias != nullptr ? bias : nullptr;
    auto r = conv_forward_core(x, w, b, *g);
    if (!r) return std::nullopt;
    return axis.lower(*r);
}

std::optional<Tensor> grad_input_entry(const Tensor& grad_output, const Tensor& input,
                                       const Tensor& weight, const std::vector<int64_t>& stride,
                                       const std::vector<int64_t>& padding,
                                       const std::vector<int64_t>& dilation, int64_t groups) {
    const UnitAxis axis(input.dim() == 3);
    const Tensor x = axis.lift(input);
    const Tensor w = axis.lift(weight);
    const auto g = prepare(x, w, groups, axis.lift(stride, 1), axis.lift(padding, 0),
                           axis.lift(dilation, 1),
                           {}, false);
    if (!g) return std::nullopt;
    auto r = grad_input_core(axis.lift(grad_output), x, w, *g);
    if (!r) return std::nullopt;
    return axis.lower(*r);
}

std::optional<Tensor> grad_weight_entry(const Tensor& grad_output, const Tensor& input,
                                        const Tensor& weight, const std::vector<int64_t>& stride,
                                        const std::vector<int64_t>& padding,
                                        const std::vector<int64_t>& dilation, int64_t groups) {
    const UnitAxis axis(input.dim() == 3);
    const Tensor x = axis.lift(input);
    const Tensor w = axis.lift(weight);
    const auto g = prepare(x, w, groups, axis.lift(stride, 1), axis.lift(padding, 0),
                           axis.lift(dilation, 1),
                           {}, false);
    if (!g) return std::nullopt;
    auto r = grad_weight_core(axis.lift(grad_output), x, w, *g);
    if (!r) return std::nullopt;
    return axis.lower(*r);
}

std::optional<Tensor> transpose_entry(const Tensor& input, const Tensor& weight, const Tensor* bias,
                                      const std::vector<int64_t>& stride,
                                      const std::vector<int64_t>& padding,
                                      const std::vector<int64_t>& output_padding, int64_t groups,
                                      const std::vector<int64_t>& dilation) {
    const UnitAxis axis(input.dim() == 3);
    const Tensor x = axis.lift(input);
    const Tensor w = axis.lift(weight);
    const auto g = prepare(x, w, groups, axis.lift(stride, 1), axis.lift(padding, 0),
                           axis.lift(dilation, 1), axis.lift(output_padding, 0), true);
    if (!g) return std::nullopt;
    auto r = transpose_core(x, w, bias, *g);
    if (!r) return std::nullopt;
    return axis.lower(*r);
}

std::optional<Tensor> transpose_grad_input_entry(const Tensor& grad_output, const Tensor& input,
                                                 const Tensor& weight,
                                                 const std::vector<int64_t>& stride,
                                                 const std::vector<int64_t>& padding,
                                                 const std::vector<int64_t>& output_padding,
                                                 int64_t groups,
                                                 const std::vector<int64_t>& dilation) {
    const UnitAxis axis(input.dim() == 3);
    const Tensor x = axis.lift(input);
    const Tensor w = axis.lift(weight);
    const auto g = prepare(x, w, groups, axis.lift(stride, 1), axis.lift(padding, 0),
                           axis.lift(dilation, 1), axis.lift(output_padding, 0), true);
    if (!g) return std::nullopt;
    // The gradient of the input of a transposed convolution is the forward
    // pass on the output gradient, with the same weight.
    auto r = conv_forward_core(axis.lift(grad_output), w, nullptr, *g);
    if (!r) return std::nullopt;
    const std::vector<int64_t> want = x.sizes().vec();
    const std::vector<int64_t> got = r->sizes().vec();
    for (size_t d = 0; d < want.size(); ++d) {
        if (got[d] < want[d]) return std::nullopt;
    }
    return axis.lower(leading_region(*r, want));
}

std::optional<Tensor> transpose_grad_weight_entry(const Tensor& grad_output, const Tensor& input,
                                                  const Tensor& weight,
                                                  const std::vector<int64_t>& stride,
                                                  const std::vector<int64_t>& padding,
                                                  const std::vector<int64_t>& output_padding,
                                                  int64_t groups,
                                                  const std::vector<int64_t>& dilation) {
    const UnitAxis axis(input.dim() == 3);
    const Tensor x = axis.lift(input);
    const Tensor w = axis.lift(weight);
    const auto g = prepare(x, w, groups, axis.lift(stride, 1), axis.lift(padding, 0),
                           axis.lift(dilation, 1), axis.lift(output_padding, 0), true);
    if (!g) return std::nullopt;
    auto r = transpose_grad_weight_core(axis.lift(grad_output), x, w, *g);
    if (!r) return std::nullopt;
    return axis.lower(*r);
}

const Tensor* bias_or_null(const Tensor& bias) { return bias.defined() ? &bias : nullptr; }

const Tensor* bias_or_null(const std::optional<Tensor>& bias) {
    return bias.has_value() && bias->defined() ? &*bias : nullptr;
}

// ================================================================= kernels

Tensor conv1d_kernel(const Tensor& input, const Tensor& weight, const Tensor& bias,
                     const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = forward_entry(input, weight, bias_or_null(bias), stride, padding, dilation,
                               groups)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv1d", sig::conv1d>::call(input, weight, bias, stride, padding,
                                                             dilation, groups);
}

Tensor conv2d_kernel(const Tensor& input, const Tensor& weight, const Tensor& bias,
                     const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = forward_entry(input, weight, bias_or_null(bias), stride, padding, dilation,
                               groups)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv2d", sig::conv2d>::call(input, weight, bias, stride, padding,
                                                             dilation, groups);
}

Tensor conv3d_kernel(const Tensor& input, const Tensor& weight, const Tensor& bias,
                     const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = forward_entry(input, weight, bias_or_null(bias), stride, padding, dilation,
                               groups)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv3d", sig::conv3d>::call(input, weight, bias, stride, padding,
                                                             dilation, groups);
}

Tensor conv1d_grad_input_kernel(const Tensor& grad_output, const Tensor& input,
                                const Tensor& weight, const std::vector<int64_t>& stride,
                                const std::vector<int64_t>& padding,
                                const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_input_entry(grad_output, input, weight, stride, padding, dilation, groups)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv1d_grad_input", sig::conv1d_grad_input>::call(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv2d_grad_input_kernel(const Tensor& grad_output, const Tensor& input,
                                const Tensor& weight, const std::vector<int64_t>& stride,
                                const std::vector<int64_t>& padding,
                                const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_input_entry(grad_output, input, weight, stride, padding, dilation, groups)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv2d_grad_input", sig::conv2d_grad_input>::call(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv3d_grad_input_kernel(const Tensor& grad_output, const Tensor& input,
                                const Tensor& weight, const std::vector<int64_t>& stride,
                                const std::vector<int64_t>& padding,
                                const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_input_entry(grad_output, input, weight, stride, padding, dilation, groups)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv3d_grad_input", sig::conv3d_grad_input>::call(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv1d_grad_weight_kernel(const Tensor& grad_output, const Tensor& input,
                                 const Tensor& weight, const std::vector<int64_t>& stride,
                                 const std::vector<int64_t>& padding,
                                 const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_weight_entry(grad_output, input, weight, stride, padding, dilation, groups)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv1d_grad_weight", sig::conv1d_grad_weight>::call(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv2d_grad_weight_kernel(const Tensor& grad_output, const Tensor& input,
                                 const Tensor& weight, const std::vector<int64_t>& stride,
                                 const std::vector<int64_t>& padding,
                                 const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_weight_entry(grad_output, input, weight, stride, padding, dilation, groups)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv2d_grad_weight", sig::conv2d_grad_weight>::call(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv3d_grad_weight_kernel(const Tensor& grad_output, const Tensor& input,
                                 const Tensor& weight, const std::vector<int64_t>& stride,
                                 const std::vector<int64_t>& padding,
                                 const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_weight_entry(grad_output, input, weight, stride, padding, dilation, groups)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv3d_grad_weight", sig::conv3d_grad_weight>::call(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv1d_grad_bias_kernel(const Tensor& grad_output, const Tensor& input,
                               const Tensor& weight, const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_bias_core(grad_output, weight.size(0))) return *r;
    return cpu_fallback::Kernel<"conv1d_grad_bias", sig::conv1d_grad_bias>::call(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv2d_grad_bias_kernel(const Tensor& grad_output, const Tensor& input,
                               const Tensor& weight, const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_bias_core(grad_output, weight.size(0))) return *r;
    return cpu_fallback::Kernel<"conv2d_grad_bias", sig::conv2d_grad_bias>::call(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv3d_grad_bias_kernel(const Tensor& grad_output, const Tensor& input,
                               const Tensor& weight, const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& dilation, int64_t groups) {
    if (auto r = grad_bias_core(grad_output, weight.size(0))) return *r;
    return cpu_fallback::Kernel<"conv3d_grad_bias", sig::conv3d_grad_bias>::call(
        grad_output, input, weight, stride, padding, dilation, groups);
}

Tensor conv_transpose1d_kernel(const Tensor& input, const Tensor& weight, const Tensor& bias,
                               const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& output_padding, int64_t groups,
                               const std::vector<int64_t>& dilation) {
    if (auto r = transpose_entry(input, weight, bias_or_null(bias), stride, padding, output_padding,
                                 groups, dilation)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv_transpose1d", sig::conv_transpose1d>::call(
        input, weight, bias, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose2d_kernel(const Tensor& input, const Tensor& weight, const Tensor& bias,
                               const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& output_padding, int64_t groups,
                               const std::vector<int64_t>& dilation) {
    if (auto r = transpose_entry(input, weight, bias_or_null(bias), stride, padding, output_padding,
                                 groups, dilation)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv_transpose2d", sig::conv_transpose2d>::call(
        input, weight, bias, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose3d_kernel(const Tensor& input, const Tensor& weight, const Tensor& bias,
                               const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& output_padding, int64_t groups,
                               const std::vector<int64_t>& dilation) {
    if (auto r = transpose_entry(input, weight, bias_or_null(bias), stride, padding, output_padding,
                                 groups, dilation)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv_transpose3d", sig::conv_transpose3d>::call(
        input, weight, bias, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose1d_grad_input_kernel(const Tensor& grad_output, const Tensor& input,
                                          const Tensor& weight, const std::vector<int64_t>& stride,
                                          const std::vector<int64_t>& padding,
                                          const std::vector<int64_t>& output_padding,
                                          int64_t groups, const std::vector<int64_t>& dilation) {
    if (auto r = transpose_grad_input_entry(grad_output, input, weight, stride, padding,
                                            output_padding, groups, dilation)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv_transpose1d_grad_input",
                                sig::conv_transpose1d_grad_input>::call(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose2d_grad_input_kernel(const Tensor& grad_output, const Tensor& input,
                                          const Tensor& weight, const std::vector<int64_t>& stride,
                                          const std::vector<int64_t>& padding,
                                          const std::vector<int64_t>& output_padding,
                                          int64_t groups, const std::vector<int64_t>& dilation) {
    if (auto r = transpose_grad_input_entry(grad_output, input, weight, stride, padding,
                                            output_padding, groups, dilation)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv_transpose2d_grad_input",
                                sig::conv_transpose2d_grad_input>::call(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose3d_grad_input_kernel(const Tensor& grad_output, const Tensor& input,
                                          const Tensor& weight, const std::vector<int64_t>& stride,
                                          const std::vector<int64_t>& padding,
                                          const std::vector<int64_t>& output_padding,
                                          int64_t groups, const std::vector<int64_t>& dilation) {
    if (auto r = transpose_grad_input_entry(grad_output, input, weight, stride, padding,
                                            output_padding, groups, dilation)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv_transpose3d_grad_input",
                                sig::conv_transpose3d_grad_input>::call(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose1d_grad_weight_kernel(const Tensor& grad_output, const Tensor& input,
                                           const Tensor& weight,
                                           const std::vector<int64_t>& stride,
                                           const std::vector<int64_t>& padding,
                                           const std::vector<int64_t>& output_padding,
                                           int64_t groups, const std::vector<int64_t>& dilation) {
    if (auto r = transpose_grad_weight_entry(grad_output, input, weight, stride, padding,
                                             output_padding, groups, dilation)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv_transpose1d_grad_weight",
                                sig::conv_transpose1d_grad_weight>::call(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose2d_grad_weight_kernel(const Tensor& grad_output, const Tensor& input,
                                           const Tensor& weight,
                                           const std::vector<int64_t>& stride,
                                           const std::vector<int64_t>& padding,
                                           const std::vector<int64_t>& output_padding,
                                           int64_t groups, const std::vector<int64_t>& dilation) {
    if (auto r = transpose_grad_weight_entry(grad_output, input, weight, stride, padding,
                                             output_padding, groups, dilation)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv_transpose2d_grad_weight",
                                sig::conv_transpose2d_grad_weight>::call(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose3d_grad_weight_kernel(const Tensor& grad_output, const Tensor& input,
                                           const Tensor& weight,
                                           const std::vector<int64_t>& stride,
                                           const std::vector<int64_t>& padding,
                                           const std::vector<int64_t>& output_padding,
                                           int64_t groups, const std::vector<int64_t>& dilation) {
    if (auto r = transpose_grad_weight_entry(grad_output, input, weight, stride, padding,
                                             output_padding, groups, dilation)) {
        return *r;
    }
    return cpu_fallback::Kernel<"conv_transpose3d_grad_weight",
                                sig::conv_transpose3d_grad_weight>::call(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose1d_grad_bias_kernel(const Tensor& grad_output, const Tensor& input,
                                         const Tensor& weight, const std::vector<int64_t>& stride,
                                         const std::vector<int64_t>& padding,
                                         const std::vector<int64_t>& output_padding, int64_t groups,
                                         const std::vector<int64_t>& dilation) {
    if (auto r = grad_bias_core(grad_output, weight.size(1) * groups)) return *r;
    return cpu_fallback::Kernel<"conv_transpose1d_grad_bias",
                                sig::conv_transpose1d_grad_bias>::call(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose2d_grad_bias_kernel(const Tensor& grad_output, const Tensor& input,
                                         const Tensor& weight, const std::vector<int64_t>& stride,
                                         const std::vector<int64_t>& padding,
                                         const std::vector<int64_t>& output_padding, int64_t groups,
                                         const std::vector<int64_t>& dilation) {
    if (auto r = grad_bias_core(grad_output, weight.size(1) * groups)) return *r;
    return cpu_fallback::Kernel<"conv_transpose2d_grad_bias",
                                sig::conv_transpose2d_grad_bias>::call(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

Tensor conv_transpose3d_grad_bias_kernel(const Tensor& grad_output, const Tensor& input,
                                         const Tensor& weight, const std::vector<int64_t>& stride,
                                         const std::vector<int64_t>& padding,
                                         const std::vector<int64_t>& output_padding, int64_t groups,
                                         const std::vector<int64_t>& dilation) {
    if (auto r = grad_bias_core(grad_output, weight.size(1) * groups)) return *r;
    return cpu_fallback::Kernel<"conv_transpose3d_grad_bias",
                                sig::conv_transpose3d_grad_bias>::call(
        grad_output, input, weight, stride, padding, output_padding, groups, dilation);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSADnnKernels) {
    m.impl("conv1d", static_cast<sig::conv1d*>(&conv1d_kernel));
    m.impl("conv2d", static_cast<sig::conv2d*>(&conv2d_kernel));
    m.impl("conv3d", static_cast<sig::conv3d*>(&conv3d_kernel));
    m.impl("conv1d_grad_input", static_cast<sig::conv1d_grad_input*>(&conv1d_grad_input_kernel));
    m.impl("conv2d_grad_input", static_cast<sig::conv2d_grad_input*>(&conv2d_grad_input_kernel));
    m.impl("conv3d_grad_input", static_cast<sig::conv3d_grad_input*>(&conv3d_grad_input_kernel));
    m.impl("conv1d_grad_weight", static_cast<sig::conv1d_grad_weight*>(&conv1d_grad_weight_kernel));
    m.impl("conv2d_grad_weight", static_cast<sig::conv2d_grad_weight*>(&conv2d_grad_weight_kernel));
    m.impl("conv3d_grad_weight", static_cast<sig::conv3d_grad_weight*>(&conv3d_grad_weight_kernel));
    m.impl("conv1d_grad_bias", static_cast<sig::conv1d_grad_bias*>(&conv1d_grad_bias_kernel));
    m.impl("conv2d_grad_bias", static_cast<sig::conv2d_grad_bias*>(&conv2d_grad_bias_kernel));
    m.impl("conv3d_grad_bias", static_cast<sig::conv3d_grad_bias*>(&conv3d_grad_bias_kernel));
    m.impl("conv_transpose1d", static_cast<sig::conv_transpose1d*>(&conv_transpose1d_kernel));
    m.impl("conv_transpose2d", static_cast<sig::conv_transpose2d*>(&conv_transpose2d_kernel));
    m.impl("conv_transpose3d", static_cast<sig::conv_transpose3d*>(&conv_transpose3d_kernel));
    m.impl("conv_transpose1d_grad_input",
           static_cast<sig::conv_transpose1d_grad_input*>(&conv_transpose1d_grad_input_kernel));
    m.impl("conv_transpose2d_grad_input",
           static_cast<sig::conv_transpose2d_grad_input*>(&conv_transpose2d_grad_input_kernel));
    m.impl("conv_transpose3d_grad_input",
           static_cast<sig::conv_transpose3d_grad_input*>(&conv_transpose3d_grad_input_kernel));
    m.impl("conv_transpose1d_grad_weight",
           static_cast<sig::conv_transpose1d_grad_weight*>(&conv_transpose1d_grad_weight_kernel));
    m.impl("conv_transpose2d_grad_weight",
           static_cast<sig::conv_transpose2d_grad_weight*>(&conv_transpose2d_grad_weight_kernel));
    m.impl("conv_transpose3d_grad_weight",
           static_cast<sig::conv_transpose3d_grad_weight*>(&conv_transpose3d_grad_weight_kernel));
    m.impl("conv_transpose1d_grad_bias",
           static_cast<sig::conv_transpose1d_grad_bias*>(&conv_transpose1d_grad_bias_kernel));
    m.impl("conv_transpose2d_grad_bias",
           static_cast<sig::conv_transpose2d_grad_bias*>(&conv_transpose2d_grad_bias_kernel));
    m.impl("conv_transpose3d_grad_bias",
           static_cast<sig::conv_transpose3d_grad_bias*>(&conv_transpose3d_grad_bias_kernel));
}

extern "C" int tp_musa_conv2d_fused_algo(
    int device_index, int dtype_code, int is_nhwc, int algo_id, int act_mode, double act_alpha,
    int64_t n, int64_t c_in, int64_t h_in, int64_t w_in, int64_t c_out, int64_t kh, int64_t kw,
    int64_t h_out, int64_t w_out, int pad_h, int pad_w, int str_h, int str_w, int dil_h, int dil_w,
    int groups, uintptr_t x_ptr, uintptr_t w_ptr, uintptr_t bias_ptr, uintptr_t add_ptr,
    uintptr_t y_ptr) {
    if (n <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || c_out <= 0 || h_out <= 0 || w_out <= 0) {
        return 0;
    }
    ::musa::dnn::Tensor::Type ty{};
    DType tp_dt = DType::Float32;
    if (dtype_code == 0) {
        ty = ::musa::dnn::Tensor::Type::FLOAT;
        tp_dt = DType::Float32;
    } else if (dtype_code == 1) {
        ty = ::musa::dnn::Tensor::Type::HALF;
        tp_dt = DType::Float16;
    } else if (dtype_code == 2) {
        ty = ::musa::dnn::Tensor::Type::BFLOAT16;
        tp_dt = DType::BFloat16;
    } else {
        return -1;
    }

    DeviceGuard guard(device_index);
    auto* h = cxx_nhwc::cxx_handle(device_index);
    if (!h) return -1;

    const auto fmt = is_nhwc ? ::musa::dnn::Tensor::Format::NHWC
                             : ::musa::dnn::Tensor::Format::NCHW;
    ::musa::dnn::Tensor xt, wt, yt, bt, addt;
    xt.SetType(ty);
    wt.SetType(ty);
    yt.SetType(ty);
    xt.SetFormat(fmt);
    wt.SetFormat(fmt);
    yt.SetFormat(fmt);
    if (is_nhwc) {
        xt.SetNdInfo({n, h_in, w_in, c_in});
        wt.SetNdInfo({c_out, kh, kw, c_in / groups});
        yt.SetNdInfo({n, h_out, w_out, c_out});
    } else {
        xt.SetNdInfo({n, c_in, h_in, w_in});
        wt.SetNdInfo({c_out, c_in / groups, kh, kw});
        yt.SetNdInfo({n, c_out, h_out, w_out});
    }
    xt.SetAddr(reinterpret_cast<void*>(x_ptr));
    wt.SetAddr(reinterpret_cast<void*>(w_ptr));
    yt.SetAddr(reinterpret_cast<void*>(y_ptr));

    ::musa::dnn::Convolution conv;
    int pads[2] = {pad_h, pad_w};
    int strs[2] = {str_h, str_w};
    int dils[2] = {dil_h, dil_w};
    if (conv.SetNdInfo(2, pads, strs, dils) != ::musa::dnn::Status::SUCCESS) return -1;
    if (conv.SetGroups(groups) != ::musa::dnn::Status::SUCCESS) return -1;
    const bool use_tensor = (tp_dt != DType::Float32) || allow_tf32_dnn();
    conv.SetComputeMode(use_tensor ? ::musa::dnn::Convolution::ComputeMode::TENSOR
                                   : ::musa::dnn::Convolution::ComputeMode::SCALAR);

    ::musa::dnn::Convolution::Algorithm algo = ::musa::dnn::Convolution::Algorithm::IMPLICIT_GEMM;
    if (algo_id < 0) {
        conv.GetRecommendForwardAlgorithm(*h, algo, yt, xt, wt);
    } else if (algo_id >= 0 && algo_id <= 3) {
        algo = static_cast<::musa::dnn::Convolution::Algorithm>(algo_id);
    } else {
        return -1;
    }

    auto maintainer = cxx_nhwc::make_maintainer(device_index);
    if (bias_ptr == 0 && add_ptr == 0 && act_mode == 0) {
        auto st = conv.Run(*h, yt, xt, wt, algo, maintainer);
        return st == ::musa::dnn::Status::SUCCESS ? 0 : -1;
    }

    if (bias_ptr != 0) {
        bt.SetType(ty);
        bt.SetNdInfo({c_out});
        bt.SetAddr(reinterpret_cast<void*>(bias_ptr));
    }
    if (add_ptr != 0) {
        addt.SetType(ty);
        addt.SetFormat(fmt);
        if (is_nhwc) {
            addt.SetNdInfo({n, h_out, w_out, c_out});
        } else {
            addt.SetNdInfo({n, c_out, h_out, w_out});
        }
        addt.SetAddr(reinterpret_cast<void*>(add_ptr));
    }

    ::musa::dnn::Convolution::FusedActivationDesc act;
    using Mode = ::musa::dnn::Convolution::FusedActivationDesc::Mode;
    switch (act_mode) {
        case 0: act.SetMode(Mode::IDENTITY); break;
        case 1: act.SetMode(Mode::RELU); break;
        case 2: act.SetMode(Mode::SIGMOID); break;
        case 3: act.SetMode(Mode::TANH); break;
        case 4:
            act.SetMode(Mode::ELU);
            act.SetCoef(act_alpha, 0.0, 0.0);
            break;
        case 5: act.SetMode(Mode::HARD_SWISH); break;
        case 6: act.SetMode(Mode::SILU); break;
        case 7:
            act.SetMode(Mode::LEAKY_RELU);
            act.SetCoef(act_alpha, 0.0, 0.0);
            break;
        default: return -1;
    }
    auto st = conv.RunFusion(*h, yt, xt, wt, bt, addt, act, algo, maintainer);
    return st == ::musa::dnn::Status::SUCCESS ? 0 : -1;
}

} // namespace musa
} // namespace tensorplay