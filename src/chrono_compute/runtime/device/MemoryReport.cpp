// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/MemoryReport.h"

#include <algorithm>
#include <iomanip>
#include <map>
#include <sstream>
#include <utility>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/MemoryLedger.h"

namespace chrono_compute {

namespace {

constexpr const char* unlabeled_memory = "other";

std::string& GetLabelPath()
{
    thread_local std::string path;
    return path;
}

bool IsInnermostLabel(std::string_view path, std::string_view label)
{
    if (path.size() < label.size() || path.substr(path.size() - label.size()) != label)
        return false;
    return path.size() == label.size() || path[path.size() - label.size() - 1] == '/';
}

std::string FormatSize(size_t size)
{
    constexpr double bytes_per_mib = 1024.0 * 1024.0;
    std::ostringstream text;
    text << std::fixed << std::setprecision(1) << static_cast<double>(size) / bytes_per_mib
         << " MiB";
    return text.str();
}

void PrintUses(std::ostream& text, const std::vector<MemoryUse>& uses)
{
    constexpr int size_width = 14;
    size_t label_width = 0;
    for (const MemoryUse& use : uses)
        label_width = std::max(label_width, use.label.size());

    for (const MemoryUse& use : uses)
        text << "\n   " << std::left << std::setw(static_cast<int>(label_width)) << use.label
             << std::right << std::setw(size_width) << FormatSize(use.size) << " in "
             << use.allocation_count << ", peak " << FormatSize(use.peak_size);
}

}  // namespace

std::string MemoryReport::ToString() const
{
    std::ostringstream text;
    text << "Memory of device '" << device_alias << "', " << FormatSize(used_memory) << " used, "
         << FormatSize(peak_memory) << " at the peak, " << FormatSize(free_memory) << " free of "
         << FormatSize(total_memory);
    if (memory_budget)
        text << ", budget " << FormatSize(*memory_budget);
    PrintUses(text, uses);

    if (pools)
        text << "\nMemory pools, " << FormatSize(pools->allocated_size) << " allocated of "
             << FormatSize(pools->reserved_size) << " reserved, " << pools->gap_count
             << " gaps, the largest " << FormatSize(pools->largest_gap);
    text << "\nKept by the runtime, " << FormatSize(internal_memory);
    PrintUses(text, internal_uses);

    if (driver_memory)
        text << "\nHeld by the driver, " << FormatSize(*driver_memory);
    PrintUses(text, driver_uses);
    return text.str();
}

ScopedMemoryLabel::ScopedMemoryLabel(std::string_view label)
    : m_outer_length(GetLabelPath().size())
{
    if (label.empty())
        throw ArgumentError("A memory label needs a name");

    std::string& path = GetLabelPath();
    if (IsInnermostLabel(path, label))
        return;
    if (!path.empty())
        path += '/';
    path += label;
}

ScopedMemoryLabel::~ScopedMemoryLabel()
{
    GetLabelPath().resize(m_outer_length);
}

void MemoryLedger::SetBudget(std::optional<size_t> budget)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    m_budget = budget;
}

void MemoryLedger::RequireRoom(size_t size) const
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    RequireRoomLocked(size);
}

std::shared_ptr<const void> MemoryLedger::Record(size_t size)
{
    const std::string& path = GetLabelPath();
    return Record(path.empty() ? unlabeled_memory : path, size);
}

std::shared_ptr<const void> MemoryLedger::Record(const std::string& label, size_t size)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    RequireRoomLocked(size);
    MemoryUse& use = m_uses[label];
    use.label = label;
    use.size += size;
    use.peak_size = std::max(use.peak_size, use.size);
    ++use.allocation_count;
    m_used += size;
    m_peak = std::max(m_peak, m_used);

    return {&use, [ledger = shared_from_this(), size](MemoryUse* released) {
                ledger->Release(*released, size);
            }};
}

MemoryReport MemoryLedger::Report() const
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    MemoryReport report;
    report.used_memory = m_used;
    report.peak_memory = m_peak;
    report.memory_budget = m_budget;
    for (const auto& [label, use] : m_uses)
        report.uses.push_back(use);

    const auto is_larger = [](const MemoryUse& a, const MemoryUse& b) { return a.size > b.size; };
    std::stable_sort(report.uses.begin(), report.uses.end(), is_larger);
    return report;
}

void MemoryLedger::RequireRoomLocked(size_t size) const
{
    if (!m_budget)
        return;

    const bool has_room = m_used <= *m_budget && size <= *m_budget - m_used;
    if (!has_room)
        throw OutOfMemoryError(
            "Allocating {} on top of {} goes over the memory budget of {}",
            FormatSize(size),
            FormatSize(m_used),
            FormatSize(*m_budget)
        );
}

void MemoryLedger::Release(MemoryUse& use, size_t size)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    use.size -= size;
    --use.allocation_count;
    m_used -= size;
}

}  // namespace chrono_compute
