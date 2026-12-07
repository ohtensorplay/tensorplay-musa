// Complex64 (ComplexFloat) and Complex128 (ComplexDouble) factories, views,
// and elementwise math on MUSA devices.

#include <cstdint>
#include <vector>

#include "CpuFallback.h"
#include "Dispatcher.h"
#include "MusaKernels.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

extern "C" {
int tp_musa_make_complex(const void* re, const void* im, void* out, int is_double, int64_t n,
                         musaStream_t s);
int tp_musa_polar(const void* r, const void* a, void* out, int is_double, int64_t n,
                  musaStream_t s);
int tp_musa_complex_part(const void* in, void* out, int is_double, int64_t n, int part,
                         musaStream_t s);
int tp_musa_complex_unary(const void* in, void* out, int is_double, int64_t n, int op,
                          double scale_val, musaStream_t s);
int tp_musa_complex_binary(void* dst, const void* lhs, const void* rhs, int is_double, int op,
                           double alpha, Geo g, musaStream_t s);
}

namespace {

bool is_c64_or_c128(DType dt) {
    return dt == DType::ComplexFloat || dt == DType::ComplexDouble;
}

Tensor complex_kernel(const Tensor& real, const Tensor& imag) {
    if (!real.device().is_privateuse1() || !imag.device().is_privateuse1() ||
        (real.dtype() != DType::Float32 && real.dtype() != DType::Float64) ||
        real.dtype() != imag.dtype()) {
        return cpu_fallback::Kernel<"complex", kernel_signatures::complex>::call(real, imag);
    }
    const int index = index_of(real.device());
    const auto shape = broadcast_shape(real.sizes().vec(), imag.sizes().vec());
    Tensor re = contiguous_on_device(real.sizes().vec() == shape ? real : real.expand(shape));
    Tensor im = contiguous_on_device(imag.sizes().vec() == shape ? imag : imag.expand(shape));
    const bool is_double = (real.dtype() == DType::Float64);
    Tensor out = empty_on(shape, is_double ? DType::ComplexDouble : DType::ComplexFloat, index);
    if (out.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_make_complex(re.data_ptr(), im.data_ptr(), out.data_ptr(),
                                          is_double ? 1 : 0, out.numel(), stream(index)),
                     "complex");
    }
    return out;
}

Tensor polar_kernel(const Tensor& abs, const Tensor& angle) {
    if (!abs.device().is_privateuse1() || !angle.device().is_privateuse1() ||
        (abs.dtype() != DType::Float32 && abs.dtype() != DType::Float64) ||
        abs.dtype() != angle.dtype()) {
        return cpu_fallback::Kernel<"polar", kernel_signatures::polar>::call(abs, angle);
    }
    const int index = index_of(abs.device());
    const auto shape = broadcast_shape(abs.sizes().vec(), angle.sizes().vec());
    Tensor r = contiguous_on_device(abs.sizes().vec() == shape ? abs : abs.expand(shape));
    Tensor a = contiguous_on_device(angle.sizes().vec() == shape ? angle : angle.expand(shape));
    const bool is_double = (abs.dtype() == DType::Float64);
    Tensor out = empty_on(shape, is_double ? DType::ComplexDouble : DType::ComplexFloat, index);
    if (out.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_polar(r.data_ptr(), a.data_ptr(), out.data_ptr(), is_double ? 1 : 0,
                                   out.numel(), stream(index)),
                     "polar");
    }
    return out;
}

Tensor extract_part(const Tensor& self, int part, const char* name) {
    const int index = index_of(self.device());
    const bool is_double = (self.dtype() == DType::ComplexDouble);
    Tensor x = contiguous_on_device(self);
    Tensor out = empty_on(x.sizes().vec(), is_double ? DType::Float64 : DType::Float32, index);
    if (out.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_complex_part(x.data_ptr(), out.data_ptr(), is_double ? 1 : 0,
                                          out.numel(), part, stream(index)),
                     name);
    }
    return out;
}

Tensor real_kernel(const Tensor& self) {
    if (!isComplexType(self.dtype())) {
        return self.requires_grad() ? self.as_strided(self.sizes().vec(), self.strides()) : self;
    }
    if (!is_c64_or_c128(self.dtype())) {
        return cpu_fallback::Kernel<"real", kernel_signatures::real>::call(self);
    }
    return extract_part(self, 0, "real");
}

Tensor imag_kernel(const Tensor& self) {
    if (!is_c64_or_c128(self.dtype())) {
        return cpu_fallback::Kernel<"imag", kernel_signatures::imag>::call(self);
    }
    return extract_part(self, 1, "imag");
}

Tensor angle_kernel(const Tensor& self) {
    if (!is_c64_or_c128(self.dtype())) {
        return cpu_fallback::Kernel<"angle", kernel_signatures::angle>::call(self);
    }
    return extract_part(self, 3, "angle");
}

Tensor conj_physical_kernel(const Tensor& self) {
    if (!isComplexType(self.dtype())) return self.clone();
    if (!is_c64_or_c128(self.dtype())) {
        return cpu_fallback::Kernel<"conj_physical", kernel_signatures::conj_physical>::call(self);
    }
    const int index = index_of(self.device());
    const bool is_double = (self.dtype() == DType::ComplexDouble);
    Tensor x = contiguous_on_device(self);
    Tensor out = empty_on(x.sizes().vec(), x.dtype(), index);
    if (out.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_complex_unary(x.data_ptr(), out.data_ptr(), is_double ? 1 : 0,
                                           out.numel(), 0, 1.0, stream(index)),
                     "conj_physical");
    }
    return out;
}

Tensor& conj_physical_inplace_kernel(Tensor& self) {
    if (!isComplexType(self.dtype())) return self;
    if (!is_c64_or_c128(self.dtype())) {
        return cpu_fallback::Kernel<"conj_physical_", kernel_signatures::conj_physical_>::call(self);
    }
    const int index = index_of(self.device());
    const bool is_double = (self.dtype() == DType::ComplexDouble);
    Tensor x = contiguous_on_device(self);
    if (x.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_complex_unary(x.data_ptr(), x.data_ptr(), is_double ? 1 : 0,
                                           x.numel(), 0, 1.0, stream(index)),
                     "conj_physical_");
        if (!self.is_contiguous()) strided_copy(self, x);
    }
    return self;
}

Tensor conj_kernel(const Tensor& self) { return conj_physical_kernel(self); }

Tensor view_as_real_kernel(const Tensor& self) {
    if (!is_c64_or_c128(self.dtype())) {
        return cpu_fallback::Kernel<"view_as_real", kernel_signatures::view_as_real>::call(self);
    }
    const DType rt = (self.dtype() == DType::ComplexDouble) ? DType::Float64 : DType::Float32;
    const auto& impl = self.unsafeGetTensorImpl();
    std::vector<int64_t> sizes = self.sizes().vec();
    sizes.push_back(2);
    std::vector<int64_t> strides = self.strides();
    for (int64_t& st : strides) st *= 2;
    strides.push_back(1);
    return Tensor(impl->storage(), sizes, strides, rt, impl->storage_offset() * 2);
}

Tensor view_as_complex_kernel(const Tensor& self) {
    if ((self.dtype() != DType::Float32 && self.dtype() != DType::Float64) || self.dim() < 1 ||
        self.size(-1) != 2 || self.strides().back() != 1) {
        return cpu_fallback::Kernel<"view_as_complex", kernel_signatures::view_as_complex>::call(
            self);
    }
    const DType ct = (self.dtype() == DType::Float64) ? DType::ComplexDouble : DType::ComplexFloat;
    const auto& impl = self.unsafeGetTensorImpl();
    std::vector<int64_t> sizes(self.sizes().begin(), self.sizes().end() - 1);
    std::vector<int64_t> strides(self.strides().begin(), self.strides().end() - 1);
    for (int64_t& st : strides) {
        if ((st % 2) != 0) {
            return cpu_fallback::Kernel<"view_as_complex",
                                        kernel_signatures::view_as_complex>::call(self);
        }
        st /= 2;
    }
    if ((impl->storage_offset() % 2) != 0) {
        return cpu_fallback::Kernel<"view_as_complex", kernel_signatures::view_as_complex>::call(
            self);
    }
    return Tensor(impl->storage(), sizes, strides, ct, impl->storage_offset() / 2);
}

namespace sig = kernel_signatures;

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSAComplexKernels) {
    m.impl("complex", static_cast<sig::complex*>(&complex_kernel));
    m.impl("polar", static_cast<sig::polar*>(&polar_kernel));
    m.impl("real", static_cast<sig::real*>(&real_kernel));
    m.impl("imag", static_cast<sig::imag*>(&imag_kernel));
    m.impl("angle", static_cast<sig::angle*>(&angle_kernel));
    m.impl("conj", static_cast<sig::conj*>(&conj_kernel));
    m.impl("conj_physical", static_cast<sig::conj_physical*>(&conj_physical_kernel));
    m.impl("conj_physical_", static_cast<sig::conj_physical_*>(&conj_physical_inplace_kernel));
    m.impl("view_as_real", static_cast<sig::view_as_real*>(&view_as_real_kernel));
    m.impl("view_as_complex", static_cast<sig::view_as_complex*>(&view_as_complex_kernel));
}

} // namespace
} // namespace musa
} // namespace tensorplay
