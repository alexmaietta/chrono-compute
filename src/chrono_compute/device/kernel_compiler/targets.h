// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <optional>
#include <string_view>

#include <slang.h>

#include "chrono_compute/device/programs/entry_point.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::device::kernel_compiler {

enum class CodeUnit { Module, Entry };

enum class Payload { Bytes, HostCode };

enum class CppLayout { Matches, Differs };

struct SlangOption {
    slang::CompilerOptionName name;
    int value;
};

struct TargetProfile {
    KernelTarget target;
    std::string_view name;
    std::string_view enumerator;
    SlangCompileTarget format;
    const char* profile;
    util::Span<const char* const> capabilities;
    std::string_view prelude;
    util::Span<const char* const> defines;
    util::Span<const SlangOption> options;
    util::Span<const SlangOption> crossBackendOptions;
    CodeUnit unit;
    Payload payload;
    CppLayout cppLayout;
};

const TargetProfile& DescribeTarget(KernelTarget target);

std::optional<KernelTarget> FindTarget(std::string_view name);

util::Span<const TargetProfile> ListTargets();

std::string_view DeterminismEnumerator(Determinism level);

std::optional<Determinism> FindDeterminism(std::string_view name);

util::Span<const std::string_view> ListDeterminismEnumerators();

} // namespace chrono_compute::device::kernel_compiler
