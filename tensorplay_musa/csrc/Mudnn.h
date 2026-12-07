#pragma once

// Tensor, filter and convolution descriptors for the muDNN kernels, plus the
// per-device handle they run on.  Everything here is limited to layouts the
// convolution operators accept: contiguous channel-first tensors.

#include <cstdint>
#include <optional>
#include <vector>

#include <mudnn.h>

#include "MusaAllocator.h"
#include "MusaRuntime.h"
#include "Tensor.h"

namespace tensorplay {
namespace musa {

constexpr int kMaxMudnnDims = 8;

// muDNN element type for ``dtype``; nothing when muDNN has none.
std::optional<mudnnDataType_t> mudnn_dtype(DType dtype);

// The floating types the muDNN operators take and accumulate in float.
inline bool mudnn_float(DType dtype) {
    return dtype == DType::Float32 || dtype == DType::Float16 ||
           dtype == DType::BFloat16;
}

// The per-thread, per-device handle, ordered on the device's stream.  Null
// when muDNN cannot create one.
mudnnHandle_t handle(int index);

inline bool ok(mudnnStatus_t status) { return status == MUDNN_STATUS_SUCCESS; }

// Device scratch memory from the caching allocator, released on scope exit.
class Workspace {
public:
    Workspace(size_t nbytes, int index);
    void* get() const { return const_cast<void*>(static_cast<const void*>(data_.get())); }
    size_t size() const { return size_; }

private:
    DataPtr data_;
    size_t size_;
};

// Channels-last layout helpers (NHWC for 4-D, NDHWC for 5-D).
bool is_channels_last_2d(const Tensor& t);
bool is_channels_last_3d(const Tensor& t);
inline bool is_channels_last(const Tensor& t) {
    return is_channels_last_2d(t) || is_channels_last_3d(t);
}
Tensor empty_channels_last_on(const std::vector<int64_t>& sizes, DType dtype, int index);
Tensor to_channels_last_on_device(const Tensor& t);

// A tensor descriptor.  Sizes and strides come from the tensor (a 0-d tensor
// is described as one element).  Channels-last 4-D/5-D tensors use the explicit
// MUDNN_TENSOR_NHWC / MUDNN_TENSOR_NDHWC format so muDNN selects NHWC kernels.
class TensorDesc {
public:
    explicit TensorDesc(const Tensor& t);
    TensorDesc(const std::vector<int64_t>& sizes, DType dtype);
    ~TensorDesc();
    TensorDesc(TensorDesc&& other) noexcept : desc_(other.desc_) { other.desc_ = nullptr; }
    TensorDesc& operator=(TensorDesc&& other) noexcept;
    TensorDesc(const TensorDesc&) = delete;
    TensorDesc& operator=(const TensorDesc&) = delete;

    bool valid() const { return desc_ != nullptr; }
    mudnnTensorDescriptor_t get() const { return desc_; }
    operator mudnnTensorDescriptor_t() const { return desc_; }

private:
    void set(const std::vector<int64_t>& sizes, const std::vector<int64_t>& strides,
             DType dtype, bool nhwc = false);
    mudnnTensorDescriptor_t desc_ = nullptr;
};

// A filter descriptor in either NCHW (channel-first) or NHWC/NDHWC (channels-last) order.
class FilterDesc {
public:
    explicit FilterDesc(const Tensor& w, bool channels_last = false);
    ~FilterDesc();
    FilterDesc(FilterDesc&& other) noexcept : desc_(other.desc_) { other.desc_ = nullptr; }
    FilterDesc& operator=(FilterDesc&& other) noexcept;
    FilterDesc(const FilterDesc&) = delete;
    FilterDesc& operator=(const FilterDesc&) = delete;

    bool valid() const { return desc_ != nullptr; }
    mudnnFilterDescriptor_t get() const { return desc_; }
    operator mudnnFilterDescriptor_t() const { return desc_; }

private:
    mudnnFilterDescriptor_t desc_ = nullptr;
};

// A spatial-parameter list expanded to one entry per spatial dimension: an
// empty list becomes ``fallback`` and a single entry broadcasts.  Nothing when
// the length is neither the dimension count nor 1.
std::optional<std::vector<int>> spread(const std::vector<int64_t>& list, int n,
                                       int64_t fallback);

// A 1-D operator runs as the 2-D one with a unit third axis: this adds that
// axis to the tensors and to each spatial parameter, and drops it from the
// result.
class UnitAxis {
public:
    explicit UnitAxis(bool active) : active_(active) {}

    Tensor lift(const Tensor& t) const { return active_ ? t.unsqueeze(2) : t; }

    std::vector<int64_t> lift(const std::vector<int64_t>& v, int64_t fill) const {
        if (!active_) return v;
        std::vector<int64_t> out = v;
        out.insert(out.begin(), fill);
        return out;
    }

    Tensor lower(const Tensor& t) const { return active_ ? t.squeeze(2) : t; }

private:
    bool active_;
};

// Rebind cached muDNN handle away from ``s`` before ``s`` is destroyed.
void mudnn_unbind_stream(int index, musaStream_t s);

} // namespace musa
} // namespace tensorplay