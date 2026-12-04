// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>

namespace chrono_compute::device::backends::cpu {

struct FiberStart;

class FiberContext {
  public:
    using Entry = void (*)();

    FiberContext();
    explicit FiberContext(Entry entry);
    FiberContext(const FiberContext&) = delete;
    FiberContext& operator=(const FiberContext&) = delete;
    ~FiberContext();

    void SwitchTo(FiberContext& next);

  private:
    friend struct FiberStart;

    Entry m_entry = nullptr;
    void* m_handle = nullptr;
    void* m_mapping = nullptr;
    size_t m_mappedBytes = 0;
    const void* m_stackBottom = nullptr;
    size_t m_stackBytes = 0;
#if defined(_WIN32)
    bool m_convertedThread = false;
#endif
    void* m_sanitizerFiber = nullptr;
};

} // namespace chrono_compute::device::backends::cpu
