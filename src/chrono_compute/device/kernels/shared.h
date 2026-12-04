// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#ifdef __SLANG__

#define CHRONO_COMPUTE_SHARED
#define CHRONO_COMPUTE_CONSTEXPR
#define CHRONO_COMPUTE_CONSTANT static const
#define CHRONO_COMPUTE_GENERIC(...) __generic<__VA_ARGS__>
#define CHRONO_COMPUTE_CONST
#define CHRONO_COMPUTE_DEFAULT(value)
#define CHRONO_COMPUTE_CHECK_SIZE(type, bytes)
#define CHRONO_COMPUTE_ENUM(name) enum class name : uint
#define CHRONO_COMPUTE_INOUT(type) inout type
#define CHRONO_COMPUTE_KERNEL(name, Params, threads)                                               \
    [shader("compute")][numthreads(threads, 1, 1)] void name(                                      \
        uniform Params p, uint3 chrono_compute_thread : SV_DispatchThreadID)
#define CHRONO_COMPUTE_THREAD (chrono_compute_thread.x)
#define CHRONO_COMPUTE_GUARD(count)                                                                \
    if (chrono_compute_thread.x >= uint(count)) {                                                  \
        return;                                                                                    \
    }

#else

#include <cstdint>

#define CHRONO_COMPUTE_SHARED inline
#define CHRONO_COMPUTE_CONSTEXPR constexpr
#define CHRONO_COMPUTE_CONSTANT inline constexpr
#define CHRONO_COMPUTE_GENERIC(...) template <__VA_ARGS__>
#define CHRONO_COMPUTE_CONST const
#define CHRONO_COMPUTE_DEFAULT(value) = value
#define CHRONO_COMPUTE_CHECK_SIZE(type, bytes)                                                     \
    static_assert(sizeof(type) == (bytes), #type " keeps its shared layout")
#define CHRONO_COMPUTE_ENUM(name) enum class name : uint32_t
#define CHRONO_COMPUTE_INOUT(type) type&

using uint = unsigned int;

#endif
