// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/utils/AppendRecords.h"

#include <algorithm>
#include <cstddef>
#include <limits>

#include "AppendRecords_kernels.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/utils/ItemView.h"
#include "chrono_compute/runtime/utils/Sort.h"

namespace chrono_compute::utils {

namespace {

int32_t ChooseCapacity(const AnyArray& array, int32_t thread_count)
{
    constexpr int32_t largest_capacity = std::numeric_limits<int32_t>::max() / 2;
    const int32_t array_size = static_cast<int32_t>(array.GetSize());
    return std::min(std::max(array_size, thread_count), largest_capacity);
}

}  // namespace

AppendRecords::AppendRecords(const AnyArray& array, int32_t thread_count, const Stream& stream)
    : m_array(array),
      m_thread_count(thread_count),
      m_capacity(ChooseCapacity(array, thread_count)),
      m_items(array.GetDevice(), static_cast<size_t>(m_capacity) * array.GetDtype().GetSize()),
      m_threads(Empty<uint32_t>({m_capacity}, array.GetDevice())),
      m_log(array.GetDevice(), sizeof(AppendLog))
{
    const AppendLog opened = {{m_items.GetAddress()}, {m_threads.GetPtr()}, 0, m_capacity};
    Launch(
        OpenAppendLog,
        {1, 1, 1},
        {{m_log.GetAddress()}, opened, {m_array.GetCount()->GetPtr()}},
        stream
    );
}

uint64_t AppendRecords::GetLogAddress() const
{
    return m_log.GetAddress();
}

void AppendRecords::MoveToArray(uint64_t kernel_hash, const Stream& stream) const
{
    const int32_t item_count = CountItems(stream);
    if (item_count == 0)
        return;

    const int32_t array_size = static_cast<int32_t>(m_array.GetSize());
    const bool may_overflow = stream.IsCapturing() || item_count > m_capacity;
    if (may_overflow)
        Launch(
            ReportAppendOverflow,
            {1, 1, 1},
            {{m_log.GetAddress()}, {m_array.GetCount()->GetPtr()}, array_size, kernel_hash},
            stream
        );

    const int32_t record_count = std::min(item_count, m_capacity);
    const Array<int32_t> order = OrderByThread(record_count, stream);
    const int32_t kept_count = std::min(record_count, array_size);
    const uint32_t thread_count =
        static_cast<uint32_t>(LimitThreadCount(KeepRecords.code, kept_count));
    Launch(
        KeepRecords,
        thread_count,
        {{m_log.GetAddress()},
         {m_array.GetCount()->GetPtr()},
         {order.GetPtr()},
         {m_array.GetPtr()},
         static_cast<int32_t>(m_array.GetDtype().GetSize() / sizeof(uint32_t)),
         array_size,
         kept_count,
         static_cast<int32_t>(thread_count)},
        stream
    );
}

int32_t AppendRecords::CountItems(const Stream& stream) const
{
    if (stream.IsCapturing())
        return m_capacity;

    int32_t first = 0;
    m_log.Read(offsetof(AppendLog, first), &first, sizeof(first), stream);
    return Array<int32_t>(*m_array.GetCount()).ReadItem(stream) - first;
}

Array<int32_t> AppendRecords::OrderByThread(int32_t record_count, const Stream& stream) const
{
    const Device& device = m_array.GetDevice();
    const uint32_t thread_count =
        static_cast<uint32_t>(LimitThreadCount(KeyRecords.code, record_count));
    const Array<uint32_t> keys = Empty<uint32_t>({2 * record_count}, device);
    const Array<int32_t> order = Empty<int32_t>({2 * record_count}, device);
    Launch(
        KeyRecords,
        thread_count,
        {{m_log.GetAddress()},
         {m_array.GetCount()->GetPtr()},
         {keys.GetPtr()},
         {order.GetPtr()},
         m_thread_count,
         record_count,
         static_cast<int32_t>(thread_count)},
        stream
    );
    RadixSortPairs(
        keys, order, record_count, stream, 0, CountBits(static_cast<uint32_t>(m_thread_count))
    );
    return order;
}

}  // namespace chrono_compute::utils
