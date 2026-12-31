// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <functional>
#include <string>

#include "chrono_compute/runtime/backends/KernelCode.h"
#include "chrono_compute/runtime/compiler/CompiledModule.h"
#include "chrono_compute/runtime/compiler/SlangCompiler.h"
#include "chrono_compute/runtime/core/ContentHash.h"
#include "chrono_compute/runtime/core/DiskCache.h"

namespace chrono_compute {

using CompileStep = std::function<CompiledModule(const SlangCompiler&)>;

KernelCode DescribeKernelCode(const CompiledModule& module, const CompiledKernel& kernel);
ContentHash StartCacheKey();
uint64_t MakeCacheKey(const SlangSource& source);
SlangCallResult DescribeOrLoadCall(const SlangSource& source, const SlangCall& call);
CompiledModule CompileOrLoadModule(
    const CacheEntry& entry,
    const std::string& source,
    const CompileStep& compile
);
CompiledModule CompileOrLoadSpecialization(const SlangSpecialization& specialization, uint64_t key);

}  // namespace chrono_compute
