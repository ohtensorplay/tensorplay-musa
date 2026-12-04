#include "Mudnn.h"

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

mudnnHandle_t handle(int index) {
    struct Handles {
        std::array<mudnnHandle_t, kMaxDevices> handles{};
    };
    // Leaked on purpose: destroying a handle during interpreter teardown can
    // race the runtime's own shutdown.
    thread_local Handles* local = new Handles();
    if (index < 0 || index >= kMaxDevices) return nullptr;
    mudnnHandle_t& h = local->handles[index];
    if (h == nullptr) {
        DeviceGuard guard(index);
        if (!ok(mudnnCreate(&h))) return nullptr;
    }
    if (!ok(mudnnSetStream(h, stream(index)))) return nullptr;
    return h;
}

Workspace::Workspace(size_t nbytes, int index)
    : data_(nbytes == 0 ? DataPtr()
                        : allocator()->allocate(nbytes, Device(DeviceType::PrivateUse1, index))),
      size_(nbytes) {}

TensorDesc::TensorDesc(const Tensor& t) {
    set(t.sizes().vec(), t.strides(), t.dtype());
}

TensorDesc::TensorDesc(const std::vector<int64_t>& sizes, DType dtype) {
    std::vector<int64_t> strides(sizes.size(), 1);
    for (int64_t i = static_cast<int64_t>(sizes.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] =
            strides[static_cast<size_t>(i + 1)] * sizes[static_cast<size_t>(i + 1)];
    }
    set(sizes, strides, dtype);
}

void TensorDesc::set(const std::vector<int64_t>& sizes, const std::vector<int64_t>& strides,
                     DType dtype) {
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

FilterDesc::FilterDesc(const Tensor& w) {
    const auto type = mudnn_dtype(w.dtype());
    if (!type.has_value()) return;
    std::vector<int> dims;
    if (!to_int_dims(w.sizes().vec(), &dims) || dims.empty()) return;
    mudnnFilterDescriptor_t desc = nullptr;
    if (!ok(mudnnCreateFilterDescriptor(&desc))) return;
    if (!ok(mudnnSetFilterNdDescriptor(desc, *type, MUDNN_TENSOR_NCHW,
                                       static_cast<int>(dims.size()), dims.data()))) {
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