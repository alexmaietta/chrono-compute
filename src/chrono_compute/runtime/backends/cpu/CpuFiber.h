// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define CHRONO_COMPUTE_HAS_ASAN
#endif
#if __has_feature(thread_sanitizer)
#define CHRONO_COMPUTE_HAS_TSAN
#endif
#endif

#if defined(__SANITIZE_ADDRESS__)
#define CHRONO_COMPUTE_HAS_ASAN
#endif
#if defined(__SANITIZE_THREAD__)
#define CHRONO_COMPUTE_HAS_TSAN
#endif

namespace chrono_compute {

class CpuFiber {
  public:
    struct Work {
        void (*run)(void* source);
        void* source;
    };

    CpuFiber();
    CpuFiber(const Work& work, size_t index);
    ~CpuFiber();

    CpuFiber(const CpuFiber&) = delete;
    CpuFiber& operator=(const CpuFiber&) = delete;

    void SwitchTo(CpuFiber& next);

  private:
    [[noreturn]] static void Start();

    void Create(size_t index);
    void Destroy();

    Work m_work = {};
    void* m_handle = nullptr;
    const void* m_stack = nullptr;
    size_t m_stack_size = 0;
    bool m_has_started = true;

#if defined(_WIN32)
    static void __stdcall StartOnWindows(void*);

    bool m_owns_thread = false;
#endif
#if defined(CHRONO_COMPUTE_HAS_ASAN)
    CpuFiber* m_previous = nullptr;
#endif
#if defined(CHRONO_COMPUTE_HAS_TSAN)
    void* m_tsan_fiber = nullptr;
#endif
};

}  // namespace chrono_compute
