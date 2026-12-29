"""Layered CUDA -> MUSA translation tables for token-aware `musify`.

Unlike blind global regex substitution, `musify.py` lexes C++/CUDA source into
comments, string literals, preprocessor `#include` targets, identifiers, and
punctuation, applying `INCLUDE_MAP` strictly to `#include` targets and
`SYMBOL_MAP` strictly to standalone `IDENTIFIER` tokens.
"""

from __future__ import annotations

# Exact `#include` path translations (inner path without quotes/angle brackets).
INCLUDE_MAP: dict[str, tuple[str, str]] = {
    # Runtime & driver headers -> <...>
    "cuda.h": ("<", "musa.h"),
    "cuda_runtime.h": ("<", "musa_runtime.h"),
    "cuda_runtime_api.h": ("<", "musa_runtime_api.h"),
    "cuda_fp16.h": ("<", "musa_fp16.h"),
    "cuda_bf16.h": ("<", "musa_bf16.h"),
    "cuda_fp8.h": ('"', "tp_musa_compat/musa_fp8_compat.h"),
    "cublas_v2.h": ("<", "mublas.h"),
    "cublas.h": ("<", "mublas.h"),
    "cublasLt.h": ("<", "mublasLt.h"),
    "cudnn.h": ("<", "mudnn.h"),
    "cudnn_adv.h": ("<", "mudnn_adv.h"),
    "cufft.h": ("<", "mufft.h"),
    "curand.h": ("<", "murand.h"),
    "curand_kernel.h": ("<", "murand_kernel.h"),
    "cusolverDn.h": ("<", "musolverDn.h"),
    "cusparse.h": ("<", "musparse.h"),
    "nccl.h": ("<", "mccl.h"),
    "cupti.h": ("<", "mupti.h"),
    "cupti_activity.h": ("<", "mupti_activity.h"),
    "math_constants.h": ("<", "musa_math_constants.h"),
    "cub/cub.cuh": ('"', "tp_musa_compat/cub_compat.h"),
}

# Exact standalone identifier rewrites (highest priority over prefix rules).
SYMBOL_MAP: dict[str, str] = {
    # Architecture / compiler macros
    "__CUDACC__": "__MUSACC__",
    "__CUDA_ARCH__": "__MUSA_ARCH__",
    "CUDART_INF_F": "MUSART_INF_F",
    "CUDART_NAN_F": "MUSART_NAN_F",
    "CUDART_PI_F": "MUSART_PI_F",
    # Half / BF16 types
    "__nv_bfloat16": "__mt_bfloat16",
    "__nv_bfloat162": "__mt_bfloat162",
    # Data types
    "CUDA_R_16F": "MUSA_R_16F",
    "CUDA_C_16F": "MUSA_C_16F",
    "CUDA_R_16BF": "MUSA_R_16BF",
    "CUDA_C_16BF": "MUSA_C_16BF",
    "CUDA_R_32F": "MUSA_R_32F",
    "CUDA_C_32F": "MUSA_C_32F",
    "CUDA_R_64F": "MUSA_R_64F",
    "CUDA_C_64F": "MUSA_C_64F",
    "CUDA_R_8I": "MUSA_R_8I",
    "CUDA_R_8U": "MUSA_R_8U",
    "CUDA_R_32I": "MUSA_R_32I",
    "CUDA_R_8F_E4M3": "MUSA_R_8F_E4M3",
    "CUDA_R_8F_E5M2": "MUSA_R_8F_E5M2",
    # Driver types & constants
    "CUresult": "MUresult",
    "CUdevice": "MUdevice",
    "CUdeviceptr": "MUdeviceptr",
    "CUcontext": "MUcontext",
    "CUmemGenericAllocationHandle": "MUmemGenericAllocationHandle",
    "CUmemAllocationProp": "MUmemAllocationProp",
    "CUmemAccessDesc": "MUmemAccessDesc",
    "CUDA_SUCCESS": "MUSA_SUCCESS",
    "CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED": "MU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED",
    "CU_MEM_ALLOCATION_TYPE_PINNED": "MU_MEM_ALLOCATION_TYPE_PINNED",
    "CU_MEM_LOCATION_TYPE_DEVICE": "MU_MEM_LOCATION_TYPE_DEVICE",
    "CU_MEM_ALLOC_GRANULARITY_MINIMUM": "MU_MEM_ALLOC_GRANULARITY_MINIMUM",
    "CU_MEM_ACCESS_FLAGS_PROT_READWRITE": "MU_MEM_ACCESS_FLAGS_PROT_READWRITE",
    # Driver VMM functions
    "cuDeviceGet": "muDeviceGet",
    "cuDeviceGetAttribute": "muDeviceGetAttribute",
    "cuMemGetAllocationGranularity": "muMemGetAllocationGranularity",
    "cuMemAddressReserve": "muMemAddressReserve",
    "cuMemAddressFree": "muMemAddressFree",
    "cuMemCreate": "muMemCreate",
    "cuMemRelease": "muMemRelease",
    "cuMemMap": "muMemMap",
    "cuMemUnmap": "muMemUnmap",
    "cuMemSetAccess": "muMemSetAccess",
    # Complex helpers
    "cuFloatComplex": "muFloatComplex",
    "cuDoubleComplex": "muDoubleComplex",
    "cuConj": "muConj",
}

# Ordered (prefix, replacement) rules applied ONLY to standalone C++ identifiers
# that are not in `PASSTHROUGH_IDENTIFIERS` and not already in `SYMBOL_MAP`.
PREFIX_RULES: tuple[tuple[str, str], ...] = (
    ("cuda", "musa"),
    ("CUDA_", "MUSA_"),
    ("cublasLt", "mublasLt"),
    ("cublas", "mublas"),
    ("CUBLASLT_", "MUBLASLT_"),
    ("CUBLAS_", "MUBLAS_"),
    ("cudnn", "mudnn"),
    ("CUDNN_", "MUDNN_"),
    ("cufft", "mufft"),
    ("CUFFT_", "MUFFT_"),
    ("curand", "murand"),
    ("CURAND_", "MURAND_"),
    ("cusolverDn", "musolverDn"),
    ("cusolver", "musolver"),
    ("CUSOLVER_", "MUSOLVER_"),
    ("cusparse", "musparse"),
    ("CUSPARSE_", "MUSPARSE_"),
    ("nccl", "mccl"),
    ("NCCL_", "MCCL_"),
    ("cupti", "mupti"),
    ("CUPTI_", "MUPTI_"),
    ("CUpti_", "MUpti_"),
)

# Identifiers that must NEVER be rewritten even if they start with a CUDA prefix.
PASSTHROUGH_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "cuda_compat_guard",
        "TP_WARP_SIZE",
    }
)
