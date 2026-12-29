#include "Mudnn.h"
#include "MusaKernels.h"

#include <algorithm>
#include <array>
#include <limits>

namespace tensorplay {
namespace musa {

namespace {

constexpr int kMaxDevices = 64;

// Checked conversion to muDNN's int-sized dimensions.
bool to_int_dims(const std::vector<int64_t>& values, std::vector<int>* out) {
    if (values.size() > static_cast<size_t>(kMaxMudnnDims)) return false;
    out->resize(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        if (values[i] < std::numeric_limits<int>::min() ||
            values[i] > std::numeric_limits<int>::max()) {
            return false;
        }
        (*out)[i] = static_cast<int>(values[i]);
    }
    return true;
}

} // namespace

std::optional<mudnnDataType_t> mudnn_dtype(DType dtype) {
    switch (dtype) {
        case DType::Float32: return MUDNN_DATA_FLOAT;
        case DType::Float64: return MUDNN_DATA_DOUBLE;
        case DType::Float16: return MUDNN_DATA_HALF;
        case DType::BFloat16: return MUDNN_DATA_BFLOAT16;
        case DType::Int8: return MUDNN_DATA_INT8;
        case DType::Int16: return MUDNN_DATA_INT16;
        case DType::Int32: return MUDNN_DATA_INT32;
        case DType::Int64: return MUDNN_DATA_INT64;
        case DType::UInt8: return MUDNN_DATA_UINT8;
        case DType::UInt16: return MUDNN_DATA_UINT16;
        case DType::UInt32: return MUDNN_DATA_UINT32;
        case DType::UInt64: return MUDNN_DATA_UINT64;
        case DType::Bool: return MUDNN_DATA_BOOLEAN;
        default: return std::nullopt;
    }
}

namespace {
struct MudnnThreadHandles {
    std::array<mudnnHandle_t, kMaxDevices> handles{};
    std::array<musaStream_t, kMaxDevices> streams{};
};
MudnnThreadHandles* mudnn_thread_handles() {
    // Leaked on purpose: destroying a handle during interpreter teardown can
    // race the runtime's own shutdown.
    thread_local MudnnThreadHandles* local = new MudnnThreadHandles();
    return local;
}
} // namespace

mudnnHandle_t handle(int index) {
    if (index < 0 || index >= kMaxDevices) return nullptr;
    MudnnThreadHandles* local = mudnn_thread_handles();
    mudnnHandle_t& h = local->handles[index];
    if (h == nullptr) {
        DeviceGuard guard(index);
        if (!ok(mudnnCreate(&h))) return nullptr;
        local->streams[index] = nullptr;
    }
    const musaStream_t s = stream(index);
    if (local->streams[index] != s) {
        if (!ok(mudnnSetStream(h, s))) return nullptr;
        local->streams[index] = s;
    }
    return h;
}

void mudnn_unbind_stream(int index, musaStream_t s) {
    if (index < 0 || index >= kMaxDevices || s == nullptr) return;
    MudnnThreadHandles* local = mudnn_thread_handles();
    mudnnHandle_t h = local->handles[index];
    if (h != nullptr && local->streams[index] == s) {
        const musaStream_t def = default_stream(index);
        (void)mudnnSetStream(h, def);
        local->streams[index] = def;
    }
}

Workspace::Workspace(size_t nbytes, int index)
    : data_(nbytes == 0 ? DataPtr()
                        : allocator()->allocate(nbytes, Device(DeviceType::PrivateUse1, index))),
      size_(nbytes) {}

bool is_channels_last_2d(const Tensor& t) {
    if (t.dim() != 4) return false;
    const int64_t n = t.size(0), c = t.size(1), h = t.size(2), w = t.size(3);
    if (c <= 1 && h * w <= 1) return false;
    const auto st = t.strides();
    if (st[1] != 1) return false;
    if (w > 1 && st[3] != c) return false;
    if (h > 1 && st[2] != w * c) return false;
    if (n > 1 && st[0] != h * w * c) return false;
    return !(h == 1 && w == 1 && st[1] == 1 && st[2] == 1 && st[3] == 1);
}

bool is_channels_last_3d(const Tensor& t) {
    if (t.dim() != 5) return false;
    const int64_t n = t.size(0), c = t.size(1), d = t.size(2), h = t.size(3), w = t.size(4);
    if (c <= 1 && d * h * w <= 1) return false;
    const auto st = t.strides();
    if (st[1] != 1) return false;
    if (w > 1 && st[4] != c) return false;
    if (h > 1 && st[3] != w * c) return false;
    if (d > 1 && st[2] != h * w * c) return false;
    if (n > 1 && st[0] != d * h * w * c) return false;
    return !(d == 1 && h == 1 && w == 1);
}

Tensor empty_channels_last_on(const std::vector<int64_t>& sizes, DType dtype, int index) {
    if (sizes.size() == 4) {
        Tensor buf = empty_on({sizes[0], sizes[2], sizes[3], sizes[1]}, dtype, index);
        return buf.permute({0, 3, 1, 2});
    }
    if (sizes.size() == 5) {
        Tensor buf = empty_on({sizes[0], sizes[2], sizes[3], sizes[4], sizes[1]}, dtype, index);
        return buf.permute({0, 4, 1, 2, 3});
    }
    return empty_on(sizes, dtype, index);
}

Tensor to_channels_last_on_device(const Tensor& t) {
    if (is_channels_last(t)) return t;
    if (t.dim() == 4) {
        return contiguous_on_device(t.permute({0, 2, 3, 1})).permute({0, 3, 1, 2});
    }
    if (t.dim() == 5) {
        return contiguous_on_device(t.permute({0, 2, 3, 4, 1})).permute({0, 4, 1, 2, 3});
    }
    return contiguous_on_device(t);
}

TensorDesc::TensorDesc(const Tensor& t) {
    set(t.sizes().vec(), t.strides(), t.dtype(), is_channels_last(t));
}

TensorDesc::TensorDesc(const std::vector<int64_t>& sizes, DType dtype) {
    std::vector<int64_t> strides(sizes.size(), 1);
    for (int64_t i = static_cast<int64_t>(sizes.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] =
            strides[static_cast<size_t>(i + 1)] * sizes[static_cast<size_t>(i + 1)];
    }
    set(sizes, strides, dtype, false);
}

void TensorDesc::set(const std::vector<int64_t>& sizes, const std::vector<int64_t>& strides,
                     DType dtype, bool nhwc) {
    const auto type = mudnn_dtype(dtype);
    if (!type.has_value()) return;
    std::vector<int> dims, steps;
    if (!to_int_dims(sizes, &dims) || !to_int_dims(strides, &steps)) return;
    if (dims.empty()) {
        dims = {1};
        steps = {1};
    }
    mudnnTensorDescriptor_t desc = nullptr;
    if (!ok(mudnnCreateTensorDescriptor(&desc))) return;
    if (nhwc && dims.size() == 4) {
        if (!ok(mudnnSetTensor4dDescriptor(desc, MUDNN_TENSOR_NHWC, *type, dims[0], dims[1],
                                           dims[2], dims[3]))) {
            mudnnDestroyTensorDescriptor(desc);
            return;
        }
        desc_ = desc;
        return;
    }
    if (!ok(mudnnSetTensorNdDescriptor(desc, *type, static_cast<int>(dims.size()), dims.data(),
                                       steps.data()))) {
        mudnnDestroyTensorDescriptor(desc);
        return;
    }
    desc_ = desc;
}

TensorDesc::~TensorDesc() {
    if (desc_ != nullptr) mudnnDestroyTensorDescriptor(desc_);
}

TensorDesc& TensorDesc::operator=(TensorDesc&& other) noexcept {
    if (this != &other) {
        if (desc_ != nullptr) mudnnDestroyTensorDescriptor(desc_);
        desc_ = other.desc_;
        other.desc_ = nullptr;
    }
    return *this;
}

FilterDesc::FilterDesc(const Tensor& w, bool channels_last) {
    const auto type = mudnn_dtype(w.dtype());
    if (!type.has_value()) return;
    std::vector<int> dims;
    if (!to_int_dims(w.sizes().vec(), &dims) || dims.empty()) return;
    mudnnFilterDescriptor_t desc = nullptr;
    if (!ok(mudnnCreateFilterDescriptor(&desc))) return;
    mudnnTensorFormat_t fmt = MUDNN_TENSOR_NCHW;
    if (channels_last) {
        fmt = (dims.size() == 5) ? MUDNN_TENSOR_NDHWC : MUDNN_TENSOR_NHWC;
    }
    if (!ok(mudnnSetFilterNdDescriptor(desc, *type, fmt, static_cast<int>(dims.size()),
                                       dims.data()))) {
        mudnnDestroyFilterDescriptor(desc);
        return;
    }
    desc_ = desc;
}

FilterDesc::~FilterDesc() {
    if (desc_ != nullptr) mudnnDestroyFilterDescriptor(desc_);
}

FilterDesc& FilterDesc::operator=(FilterDesc&& other) noexcept {
    if (this != &other) {
        if (desc_ != nullptr) mudnnDestroyFilterDescriptor(desc_);
        desc_ = other.desc_;
        other.desc_ = nullptr;
    }
    return *this;
}

std::optional<std::vector<int>> spread(const std::vector<int64_t>& list, int n,
                                       int64_t fallback) {
    std::vector<int> out(static_cast<size_t>(n), static_cast<int>(fallback));
    if (list.empty()) return out;
    if (list.size() == 1) {
        std::fill(out.begin(), out.end(), static_cast<int>(list[0]));
        return out;
    }
    if (static_cast<int>(list.size()) != n) return std::nullopt;
    for (int i = 0; i < n; ++i) out[static_cast<size_t>(i)] = static_cast<int>(list[i]);
    return out;
}

} // namespace musa
} // namespace tensorplay