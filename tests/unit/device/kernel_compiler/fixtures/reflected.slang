// SPDX-License-Identifier: BSD-3-Clause
#include "reflected.h"

namespace fixture {

[shader("compute")][numthreads(8, 4, 1)] void Reflected(uniform ReflectedParams p) {}

#if CHRONO_COMPUTE_TARGET_HIP
[shader("compute")][numthreads(64, 1, 1)] void OnlyOnHip() {}
#endif

} // namespace fixture
