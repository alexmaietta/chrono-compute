// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "chrono_compute/tensor/axes.h"
#include "chrono_compute/tensor/dtype.h"

template <>
struct fmt::formatter<chrono_compute::tensor::DType> : fmt::formatter<fmt::string_view> {
    auto format(chrono_compute::tensor::DType type, fmt::format_context& context) const {
        const std::string_view name = chrono_compute::tensor::DTypeName(type);
        return fmt::formatter<fmt::string_view>::format({name.data(), name.size()}, context);
    }
};

template <> struct fmt::formatter<chrono_compute::tensor::Axes> {
    constexpr auto parse(fmt::format_parse_context& context) {
        return context.begin();
    }

    auto format(const chrono_compute::tensor::Axes& axes, fmt::format_context& context) const {
        return fmt::format_to(context.out(), "[{}]", fmt::join(axes, ", "));
    }
};
