// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <atomic>
#include <tuple>
#include <type_traits>

#if defined(_MSC_VER)
#include <intrin.h>
#define __device__ __forceinline
#else
#define __device__ __attribute__((always_inline))
#endif

#include "chrono_compute/runtime/backends/cpu/prelude/CpuGroupLaunch.h"

#define __forceinline__ inline
#define __constant__ static thread_local
#define __shared__ static thread_local
#define __syncthreads() WaitAtBarrier()
#define __threadfence() ::std::atomic_thread_fence(::std::memory_order_seq_cst)
#define __threadfence_block() __threadfence()

namespace chrono_compute::cpu_kernels {

// clang-format off
#include "chrono_compute/runtime/backends/prelude/Platform.cuh"
#include "chrono_compute/runtime/backends/cpu/prelude/CpuBuiltins.h"
#include "chrono_compute/runtime/backends/prelude/Half.cuh"
#include "chrono_compute/runtime/backends/prelude/Vectors.cuh"
#include "chrono_compute/runtime/backends/prelude/Matrices.cuh"
#include "chrono_compute/runtime/backends/prelude/Scalars.cuh"
#include "chrono_compute/runtime/backends/cpu/prelude/CpuTextures.h"
#include "chrono_compute/runtime/backends/cpu/prelude/CpuGroups.h"
#include "chrono_compute/runtime/backends/prelude/PackedNames.cuh"
// clang-format on

}  // namespace chrono_compute::cpu_kernels
