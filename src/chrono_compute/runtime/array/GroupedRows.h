// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"

namespace chrono_compute {

struct GroupGrid {
    int32_t groups_per_line;
    int32_t line_count;
};

constexpr int32_t DivideRoundingUp(int32_t value, int32_t divisor)
{
    return (value + divisor - 1) / divisor;
}

constexpr GroupGrid ArrangeGroups(int32_t group_count)
{
    constexpr int32_t longest_line = static_cast<int32_t>(portable_group_count);
    const int32_t line_count = std::max(DivideRoundingUp(group_count, longest_line), 1);
    return {DivideRoundingUp(group_count, line_count), line_count};
}

template <typename Row>
class GroupedRows {
  public:
    explicit GroupedRows(int32_t group_size)
        : m_group_size(group_size)
    {
    }

    void Add(const Row& row, int32_t element_count)
    {
        if (element_count == 0)
            return;
        m_rows.push_back(row);
        m_first_groups.push_back(m_group_count);
        m_group_count += DivideRoundingUp(element_count, m_group_size);
    }

    template <typename Kernel>
    void Launch(const Kernel& kernel, const Stream& stream) const
    {
        if (m_rows.empty())
            return;

        const GroupGrid grid = ArrangeGroups(m_group_count);
        const std::array<uint32_t, 3> threads = {
            static_cast<uint32_t>(grid.groups_per_line * m_group_size),
            static_cast<uint32_t>(grid.line_count),
            1
        };
        const Array<Row> rows(m_rows, stream);
        const Array<int32_t> first_groups(m_first_groups, stream);
        chrono_compute::Launch(kernel, threads, {rows, first_groups, grid.groups_per_line}, stream);
    }

  private:
    int32_t m_group_size;
    int32_t m_group_count = 0;
    std::vector<Row> m_rows;
    std::vector<int32_t> m_first_groups;
};

}  // namespace chrono_compute
