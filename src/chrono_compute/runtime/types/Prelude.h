// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#ifndef __SLANG__
#include <cstdint>
#endif

namespace chrono_compute {

static const int32_t device_binding_space = 0;
static const int32_t descriptor_table_space = 1;

static const uint32_t unlimited_registers = 0;

}  // namespace chrono_compute

#ifdef __SLANG__
[__AttributeUsage(_AttributeTargets.Function)] struct CudaMaxRegistersAttribute { int count; };

namespace chrono_compute {

#ifdef CHRONO_COMPUTE_BACKWARD
static const bool is_backward_pass = true;
#else
static const bool is_backward_pass = false;
#endif

}  // namespace chrono_compute

namespace cc {
using namespace chrono_compute;
}  // namespace cc

using namespace chrono_compute;
#else
namespace cc = chrono_compute;
#endif
