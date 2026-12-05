// SPDX-License-Identifier: BSD-3-Clause
#include "merge.h"

#include <algorithm>
#include <string>
#include <string_view>

#include <fmt/format.h>

#include "chrono_compute/util/error.h"
#include "targets.h"

namespace chrono_compute::device::kernel_compiler {
namespace {

constexpr size_t kMaxParamBytesByValue = 128;

struct MergedEntry {
    KernelEntry entry;
    KernelTarget firstTarget;
    KernelTarget layoutTarget;
};

std::optional<std::string> FindParamsType(const ReflectedEntry& reflected) {
    if (!reflected.params) {
        return std::nullopt;
    }
    return reflected.params->type;
}

ParamsPassing FindPassing(const ReflectedEntry& reflected) {
    return reflected.params ? reflected.params->passing : ParamsPassing::ByValue;
}

std::string_view DescribePassing(ParamsPassing passing) {
    return passing == ParamsPassing::ByAddress ? "by address" : "by value";
}

std::string DescribeParams(const std::optional<std::string>& type) {
    return type.value_or("no params");
}

std::string DescribeGroupSize(Size3 size) {
    return fmt::format("{}x{}x{}", size.x, size.y, size.z);
}

bool SameFields(const std::vector<ParamsField>& first, const std::vector<ParamsField>& second) {
    return std::equal(first.begin(), first.end(), second.begin(), second.end(),
                      [](const ParamsField& a, const ParamsField& b) {
                          return a.name == b.name && a.offset == b.offset;
                      });
}

bool SameLayout(const ParamsLayout& first, const ParamsLayout& second) {
    return first.bytes == second.bytes && first.pointerOffsets == second.pointerOffsets &&
           SameFields(first.fields, second.fields);
}

void RequireAgreement(const MergedEntry& merged, const ReflectedEntry& reflected,
                      KernelTarget target) {
    const KernelEntry& entry = merged.entry;
    const std::string_view first = DescribeTarget(merged.firstTarget).name;
    const std::string_view second = DescribeTarget(target).name;

    const std::optional<std::string> type = FindParamsType(reflected);
    if (type != entry.paramsType) {
        throw util::Error(fmt::format("{} takes {} for {} but {} for {}", entry.name,
                                      DescribeParams(entry.paramsType), first, DescribeParams(type),
                                      second));
    }

    const ParamsPassing passing = FindPassing(reflected);
    if (passing != entry.passing) {
        throw util::Error(fmt::format("{} takes its params {} for {} but {} for {}", entry.name,
                                      DescribePassing(entry.passing), first,
                                      DescribePassing(passing), second));
    }

    const Size3 size = reflected.groupSize;
    const bool sameSize =
        size.x == entry.groupSize.x && size.y == entry.groupSize.y && size.z == entry.groupSize.z;
    if (!sameSize) {
        throw util::Error(fmt::format("{} runs groups of {} for {} but {} for {}", entry.name,
                                      DescribeGroupSize(entry.groupSize), first,
                                      DescribeGroupSize(size), second));
    }
}

void MergeLayout(MergedEntry& merged, const ReflectedEntry& reflected, KernelTarget target) {
    if (!reflected.params) {
        return;
    }

    const ParamsLayout& layout = reflected.params->layout;
    if (!merged.entry.layout) {
        merged.entry.layout = layout;
        merged.layoutTarget = target;
        return;
    }
    if (!SameLayout(*merged.entry.layout, layout)) {
        throw util::Error(fmt::format(
            "{} lays out {} differently for {} and {}", merged.entry.name, reflected.params->type,
            DescribeTarget(merged.layoutTarget).name, DescribeTarget(target).name));
    }
}

MergedEntry& FindOrAdd(std::vector<MergedEntry>& merged, const ReflectedEntry& reflected,
                       KernelTarget target) {
    const auto found = std::find_if(merged.begin(), merged.end(), [&](const MergedEntry& known) {
        return known.entry.name == reflected.name;
    });
    if (found != merged.end()) {
        return *found;
    }

    return merged.emplace_back(
        MergedEntry{{reflected.name, reflected.groupSize, FindParamsType(reflected), std::nullopt,
                     FindPassing(reflected)},
                    target,
                    target});
}

void RequireParamsByValueFit(const KernelEntry& entry) {
    const bool tooLarge = entry.passing == ParamsPassing::ByValue && entry.layout &&
                          entry.layout->bytes > kMaxParamBytesByValue;
    if (tooLarge) {
        throw util::Error(fmt::format(
            "{} takes {} bytes of params by value, more than the {} every Vulkan device accepts, "
            "so declare them as uniform Ptr<{}> to pass them by address",
            entry.name, entry.layout->bytes, kMaxParamBytesByValue, entry.paramsType.value_or("")));
    }
}

} // namespace

std::vector<KernelEntry> MergeEntries(const std::vector<CompiledCode>& codes) {
    std::vector<MergedEntry> merged;
    for (const CompiledCode& code : codes) {
        for (const ReflectedEntry& reflected : code.entries) {
            MergedEntry& entry = FindOrAdd(merged, reflected, code.target);
            RequireAgreement(entry, reflected, code.target);
            MergeLayout(entry, reflected, code.target);
        }
    }

    std::vector<KernelEntry> entries;
    entries.reserve(merged.size());
    for (MergedEntry& entry : merged) {
        RequireParamsByValueFit(entry.entry);
        entries.push_back(std::move(entry.entry));
    }
    return entries;
}

} // namespace chrono_compute::device::kernel_compiler
