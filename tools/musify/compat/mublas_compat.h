#pragma once

// muBLAS / muBLASLt compatibility aliases for musified CUDA BLAS sources.

#include <mublas.h>
#include <mublasLt.h>

#ifndef MUBLAS_GEMM_DEFAULT_TENSOR_OP
#define MUBLAS_GEMM_DEFAULT_TENSOR_OP MUBLAS_GEMM_DEFAULT
#endif
