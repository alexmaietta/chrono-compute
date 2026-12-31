// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/metal/MetalTimestamp.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

NS::SharedPtr<MTL4::CounterHeap> CreateHeap(MTL::Device& device)
{
    const MetalPool pool;
    const auto desc = NS::TransferPtr(MTL4::CounterHeapDescriptor::alloc()->init());
    desc->setType(MTL4::CounterHeapTypeTimestamp);
    desc->setCount(1);

    NS::Error* error = nullptr;
    auto heap = NS::TransferPtr(device.newCounterHeap(desc.get(), &error));
    if (!heap)
        throw DriverError("Creating a timestamp failed, {}", DescribeMetalError(error));
    return heap;
}

}  // namespace

MetalTimestamp::MetalTimestamp(std::shared_ptr<const MetalContext> context)
    : m_context(std::move(context)),
      m_heap(CreateHeap(m_context->GetDevice()))
{
}

uint64_t MetalTimestamp::ReadNanoseconds() const
{
    if (!m_written_event)
        throw ArgumentError("Reading a timestamp needs submitted work that writes it");

    constexpr uint64_t forever = std::numeric_limits<uint64_t>::max();
    const MetalPool pool;
    m_written_event->waitUntilSignaledValue(m_written_value, forever);

    const NS::Data* const entries = m_heap->resolveCounterRange(NS::Range::Make(0, 1));
    MTL4::TimestampHeapEntry entry = {};
    if (!entries || entries->length() < sizeof(entry))
        throw DriverError("Reading a timestamp failed");
    std::memcpy(&entry, entries->bytes(), sizeof(entry));

    constexpr double nanoseconds_per_second = 1e9;
    const double ticks_per_second =
        static_cast<double>(m_context->GetDevice().queryTimestampFrequency());
    const double seconds = static_cast<double>(entry.timestamp) / ticks_per_second;
    return static_cast<uint64_t>(std::llround(seconds * nanoseconds_per_second));
}

void MetalTimestamp::Record(MTL4::ComputeCommandEncoder& encoder) const
{
    encoder.writeTimestamp(MTL4::TimestampGranularityPrecise, m_heap.get(), 0);
}

void MetalTimestamp::MarkSubmitted(const MetalFence& fence, uint64_t value)
{
    m_written_event = fence.GetEvent();
    m_written_value = value;
}

}  // namespace chrono_compute
