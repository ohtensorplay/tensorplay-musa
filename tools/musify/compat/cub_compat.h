#pragma once

// CUB compatibility umbrella for musified device sources.

#if __has_include(<cub/cub.cuh>)
#include <cub/cub.cuh>
#elif __has_include(<cub/device/device_radix_sort.cuh>)
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#endif
