// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "chrono_compute/runtime/backends/KernelCode.h"
#include "chrono_compute/runtime/device/KernelLoad.h"
#include "chrono_compute/runtime/device/TypedKernel.h"

namespace chrono_compute {

struct KernelModuleIr {
    const char* name;
    const uint32_t* words;
    size_t byte_count;
    uint64_t hash;
};

struct GenericKernelCode {
    const char* name;
    KernelModuleIr module;
    uint64_t signature;
};

template <typename Parameters>
struct GenericKernel {
    GenericKernelCode code;
};

const KernelCode& SpecializeKernel(
    const GenericKernelCode& code,
    const std::vector<std::string>& type_arguments
);

template <typename Parameters>
TypedKernel<Parameters> Specialize(
    const GenericKernel<Parameters>& kernel,
    const std::vector<std::string>& type_arguments
)
{
    return {SpecializeKernel(kernel.code, type_arguments)};
}

template <typename Parameters>
DeferredKernelCode DeferSpecialization(
    const GenericKernel<Parameters>& kernel,
    const std::vector<std::string>& type_arguments
)
{
    return {kernel.code.name, [code = kernel.code, type_arguments] {
                return HeldKernelCode(SpecializeKernel(code, type_arguments));
            }};
}

}  // namespace chrono_compute
