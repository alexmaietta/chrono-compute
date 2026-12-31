// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/array/tape/OverwriteCheck.h"

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "OverwriteCheck_kernels.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/OverwriteRecord.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "chrono_compute/runtime/core/Format.h"
#include "chrono_compute/runtime/device/TypedKernel.h"

namespace chrono_compute {

namespace {

std::string FormatPosition(int32_t element, const std::vector<int32_t>& shape)
{
    std::string position;
    for (size_t axis = shape.size(); axis-- > 0;)
    {
        const std::string index = std::to_string(element % shape[axis]);
        position = position.empty() ? index : index + ", " + position;
        element /= shape[axis];
    }
    return position;
}

Array<uint64_t> UploadRecords(const std::vector<OverwriteCheck>& checks, const Stream& stream)
{
    std::vector<uint64_t> records;
    for (const OverwriteCheck& check : checks)
        records.push_back(check.GetRecord());
    return Array<uint64_t>(records, stream);
}

}  // namespace

OverwriteCheck::OverwriteCheck(const AnyArray& values, std::string name, const Stream& stream)
    : m_values(values),
      m_name(std::move(name)),
      m_record(
          values.GetDevice(),
          recorded_values_offset + values.GetSize() * values.GetDtype().GetSize()
      )
{
    static_assert(sizeof(OverwriteRecord) <= recorded_values_offset);

    OverwriteRecord record = {};
    if (const std::optional<AnyArray> grad = values.GetGrad())
        record.grads = DescribeElements(*grad);
    record.first_overwritten = no_overwritten_element;
    m_record.Write(0, &record, sizeof(record), stream);

    CaptureValues(stream);
}

void OverwriteCheck::CaptureValues(const Stream& stream) const
{
    if (m_values.GetSize() == 0)
        return;

    const AnyArray recorded(
        m_record, m_values.GetDtype(), m_values.GetShape(), {}, recorded_values_offset
    );
    Copy(recorded, m_values.Detach(), stream);
}

uint64_t OverwriteCheck::GetRecord() const
{
    return m_record.GetAddress();
}

void OverwriteCheck::CompareEveryElement(const Stream& stream) const
{
    const int32_t element_count = static_cast<int32_t>(m_values.GetSize());
    if (element_count == 0)
        return;

    ArrayComparison comparison = {};
    comparison.values = DescribeElements(m_values);
    comparison.record = GetRecord();
    comparison.word_count = static_cast<int32_t>(m_values.GetDtype().GetSize() / sizeof(uint32_t));
    comparison.element_count = element_count;
    comparison.thread_count = LimitThreadCount(CompareArray.code, element_count);

    Launch(CompareArray, comparison.thread_count, {comparison}, stream);
}

std::string OverwriteCheck::DescribeElement(int32_t element) const
{
    return FormatText("Element [{}] of {}", FormatPosition(element, m_values.GetShape()), m_name);
}

void ResetChecks(const std::vector<OverwriteCheck>& checks, const Stream& stream)
{
    const Array<uint64_t> records = UploadRecords(checks, stream);
    Launch(ResetRecords, static_cast<int64_t>(checks.size()), {records}, stream);
}

void RequireUnchanged(const std::vector<OverwriteCheck>& checks, const Stream& stream)
{
    const Array<uint64_t> records = UploadRecords(checks, stream);
    const Array<int32_t> gathered = Empty<int32_t>({records.GetShape()[0]}, stream.GetDevice());
    Launch(GatherOverwrites, static_cast<int64_t>(checks.size()), {records, gathered}, stream);

    const std::vector<int32_t> elements = gathered.List(stream);
    for (size_t index = 0; index < checks.size(); ++index)
    {
        if (elements[index] != no_overwritten_element)
            throw OverwriteError(
                "{} was overwritten after the tape recorded its use, so the gradients are wrong. "
                "Write to another array instead, such as one per step",
                checks[index].DescribeElement(elements[index])
            );
    }
}

}  // namespace chrono_compute
