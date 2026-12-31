// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/KernelReports.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Logger.h"
#include "chrono_compute/runtime/device/PrintfText.h"
#include "chrono_compute/runtime/types/IndexFault.h"
#include "chrono_compute/runtime/types/Printf.h"

namespace chrono_compute {

namespace {

constexpr size_t printf_words_offset = printf_log_offset + sizeof(PrintfLogHeader);

bool IsComplete(const FenceMark& mark)
{
    return mark.fence->GetCompletedValue() >= mark.value;
}

}  // namespace

KernelReports::KernelReports(IDevice& device, InternalMemory& memory)
{
    const size_t size = printf_words_offset + printf_word_capacity * sizeof(uint32_t);
    m_buffer = memory.CreateBuffer("kernel reports", {size, MemoryType::ReadBack});

    const std::vector<std::byte> zeros(size);
    m_buffer->Write(0, zeros.data(), size);

    const IndexFaultBlock block = {m_buffer->GetDeviceAddress(), {}, {}, {}};
    m_buffer->Write(0, &block, sizeof(block));
    device.BindIndexFaults(*m_buffer);
}

void KernelReports::RegisterKernel(const KernelCode& code)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    m_kernel_names.emplace(code.hash, code.name);

    const char* text = code.printf_formats.terminated_texts;
    for (size_t index = 0; index < code.printf_formats.count; ++index)
    {
        m_printf_formats.emplace(code.printf_formats.hashes[index], text);
        text += std::strlen(text) + 1;
    }
}

void KernelReports::AddSubmission(const FenceMark& submission)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    const auto is_replaced = [&](const FenceMark& mark) {
        return mark.fence == submission.fence || IsComplete(mark);
    };
    m_submissions.erase(
        std::remove_if(m_submissions.begin(), m_submissions.end(), is_replaced), m_submissions.end()
    );
    m_submissions.push_back(submission);
}

void KernelReports::Deliver()
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    DeliverPrints();
    ThrowPendingFault();
    ThrowPendingOverflow();
    ThrowPendingAppendOverflow();
}

void KernelReports::DeliverPrints()
{
    if (m_printf_formats.empty() || !IsDeviceIdle())
        return;

    const std::vector<uint32_t> words = TakePrintedWords();
    size_t position = 0;
    while (position < words.size() && words[position] != 0)
    {
        const PrintfRecord record = {words[position], words[position + 1]};
        const auto begin = words.begin() + static_cast<std::ptrdiff_t>(position);
        const std::vector<uint32_t> arguments(
            begin + sizeof(PrintfRecord) / sizeof(uint32_t), begin + record.word_count
        );
        position += record.word_count;

        const std::string text = FormatPrintf(m_printf_formats.at(record.format_hash), arguments);
        std::fwrite(text.data(), 1, text.size(), stdout);
    }
    if (!words.empty())
        std::fflush(stdout);
}

void KernelReports::ThrowPendingFault()
{
    const size_t fault_offset = offsetof(IndexFaultBlock, fault);
    IndexFault fault = {};
    m_buffer->Read(fault_offset, &fault, sizeof(fault));
    if (fault.is_raised == 0)
        return;

    const IndexFault cleared = {};
    m_buffer->Write(fault_offset, &cleared, sizeof(cleared));
    throw IndexError(
        "{} indexed axis {} at {}, outside its extent of {}",
        m_kernel_names.at(fault.kernel_hash),
        fault.axis,
        fault.index,
        fault.extent
    );
}

void KernelReports::ThrowPendingOverflow()
{
    const size_t overflow_offset = offsetof(IndexFaultBlock, overflow);
    ScatterOverflow overflow = {};
    m_buffer->Read(overflow_offset, &overflow, sizeof(overflow));
    if (overflow.demanded == 0)
        return;

    const ScatterOverflow cleared = {};
    m_buffer->Write(overflow_offset, &cleared, sizeof(cleared));

    const uint32_t thread_count = static_cast<uint32_t>(overflow.thread_count);
    throw ArgumentError(
        "{} made {} additions in a deterministic launch with room for {}, so the result isn't "
        "reproducible. Raise max_records_per_thread in the device config to at least {}",
        m_kernel_names.at(overflow.kernel_hash),
        overflow.demanded,
        overflow.capacity,
        (overflow.demanded - 1) / thread_count + 1
    );
}

void KernelReports::ThrowPendingAppendOverflow()
{
    const size_t overflow_offset = offsetof(IndexFaultBlock, append_overflow);
    AppendOverflow overflow = {};
    m_buffer->Read(overflow_offset, &overflow, sizeof(overflow));
    if (overflow.item_count == 0)
        return;

    const AppendOverflow cleared = {};
    m_buffer->Write(overflow_offset, &cleared, sizeof(cleared));
    throw ArgumentError(
        "{} appended {} items in a deterministic launch that can order {}, so which of them the "
        "array keeps isn't reproducible. Give the array room for at least {} items",
        m_kernel_names.at(overflow.kernel_hash),
        overflow.item_count,
        overflow.capacity,
        overflow.required_size
    );
}

bool KernelReports::IsDeviceIdle() const
{
    return std::all_of(m_submissions.begin(), m_submissions.end(), IsComplete);
}

std::vector<uint32_t> KernelReports::TakePrintedWords()
{
    PrintfLogHeader header = {};
    m_buffer->Read(printf_log_offset, &header, sizeof(header));
    if (header.word_count == 0)
        return {};

    constexpr uint32_t capacity = printf_word_capacity;
    std::vector<uint32_t> words(std::min(header.word_count, capacity));
    const size_t size = words.size() * sizeof(uint32_t);
    m_buffer->Read(printf_words_offset, words.data(), size);

    const std::vector<uint32_t> zeros(words.size());
    m_buffer->Write(printf_words_offset, zeros.data(), size);
    const PrintfLogHeader cleared = {};
    m_buffer->Write(printf_log_offset, &cleared, sizeof(cleared));

    if (header.word_count > capacity)
        LogWarning("Kernels printed more than fits in the log, so some of it is missing");
    return words;
}

}  // namespace chrono_compute
