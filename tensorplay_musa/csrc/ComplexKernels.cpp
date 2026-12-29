// Complex64 (ComplexFloat) and Complex128 (ComplexDouble) factories, views,
// and elementwise math on MUSA devices.

#include <cstdint>
#include <vector>

#include "Dispatcher.h"
#include "MusaKernels.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

namespace {

bool is_c64_or_c128(DType dt) {
    return dt == DType::ComplexFloat || dt == DType::ComplexDouble;
}

Tensor complex_kernel(const Tensor& real, const Tensor& imag) {
    if (!real.device().is_privateuse1() || !imag.device().is_privateuse1() ||
        (real.dtype() != DType::Float32 && real.dtype() != DType::Float64) ||
        real.dtype() != imag.dtype()) {
        return audited_host_fallback<"complex", kernel_signatures::complex>(real, imag);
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
        return audited_host_fallback<"polar", kernel_signatures::polar>(abs, angle);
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
        return audited_host_fallback<"real", kernel_signatures::real>(self);
    }
    return extract_part(self, 0, "real");
}

Tensor imag_kernel(const Tensor& self) {
    if (!is_c64_or_c128(self.dtype())) {
        return audited_host_fallback<"imag", kernel_signatures::imag>(self);
    }
    return extract_part(self, 1, "imag");
}

Tensor angle_kernel(const Tensor& self) {
    if (!is_c64_or_c128(self.dtype())) {
        return audited_host_fallback<"angle", kernel_signatures::angle>(self);
    }
    return extract_part(self, 3, "angle");
}

Tensor conj_physical_kernel(const Tensor& self) {
    if (!isComplexType(self.dtype())) return self.clone();
    if (!is_c64_or_c128(self.dtype())) {
        return audited_host_fallback<"conj_physical", kernel_signatures::conj_physical>(self);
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
        return audited_host_fallback<"conj_physical_", kernel_signatures::conj_physical_>(self);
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
        return audited_host_fallback<"view_as_real", kernel_signatures::view_as_real>(self);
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
        return audited_host_fallback<"view_as_complex", kernel_signatures::view_as_complex>(
            self);
    }
    const DType ct = (self.dtype() == DType::Float64) ? DType::ComplexDouble : DType::ComplexFloat;
    const auto& impl = self.unsafeGetTensorImpl();
    std::vector<int64_t> sizes(self.sizes().begin(), self.sizes().end() - 1);
    std::vector<int64_t> strides(self.strides().begin(), self.strides().end() - 1);
    for (int64_t& st : strides) {
        if ((st % 2) != 0) {
            return audited_host_fallback<"view_as_complex",
                                        kernel_signatures::view_as_complex>(self);
        }
        st /= 2;
    }
    if ((impl->storage_offset() % 2) != 0) {
        return audited_host_fallback<"view_as_complex", kernel_signatures::view_as_complex>(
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
