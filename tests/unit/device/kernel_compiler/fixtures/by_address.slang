// SPDX-License-Identifier: BSD-3-Clause
#include "reflected.h"

namespace fixture {

[shader("compute")][numthreads(8, 4, 1)] void ReflectedByAddress(uniform Ptr<ReflectedParams> p) {}

} // namespace fixture
