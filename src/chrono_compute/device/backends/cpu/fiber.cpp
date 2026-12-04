// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/backends/cpu/fiber.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "chrono_compute/util/error.h"

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define CHRONO_COMPUTE_ASAN 1
#endif
#if __has_feature(thread_sanitizer)
#define CHRONO_COMPUTE_TSAN 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__)
#define CHRONO_COMPUTE_ASAN 1
#endif
#if defined(__SANITIZE_THREAD__)
#define CHRONO_COMPUTE_TSAN 1
#endif

#if defined(CHRONO_COMPUTE_ASAN)
#include <sanitizer/common_interface_defs.h>
#endif
#if defined(CHRONO_COMPUTE_TSAN)
#include <sanitizer/tsan_interface.h>
#endif

#if !defined(_WIN32)
extern "C" void chrono_compute_fiber_switch(void** save, void* load);

#if defined(__APPLE__)
#define CHRONO_COMPUTE_FIBER_SYMBOL "_chrono_compute_fiber_switch"
#define CHRONO_COMPUTE_FIBER_TYPE ""
#else
#define CHRONO_COMPUTE_FIBER_SYMBOL "chrono_compute_fiber_switch"
#define CHRONO_COMPUTE_FIBER_TYPE ".type chrono_compute_fiber_switch, @function\n"
#endif

#if defined(__x86_64__)
asm(".text\n"
    ".globl " CHRONO_COMPUTE_FIBER_SYMBOL "\n" CHRONO_COMPUTE_FIBER_TYPE
    ".p2align 4\n" CHRONO_COMPUTE_FIBER_SYMBOL ":\n"
    "    pushq %rbp\n"
    "    pushq %rbx\n"
    "    pushq %r12\n"
    "    pushq %r13\n"
    "    pushq %r14\n"
    "    pushq %r15\n"
    "    movq %rsp, (%rdi)\n"
    "    movq %rsi, %rsp\n"
    "    popq %r15\n"
    "    popq %r14\n"
    "    popq %r13\n"
    "    popq %r12\n"
    "    popq %rbx\n"
    "    popq %rbp\n"
    "    ret\n");
#elif defined(__aarch64__)
asm(".text\n"
    ".globl " CHRONO_COMPUTE_FIBER_SYMBOL "\n" CHRONO_COMPUTE_FIBER_TYPE
    ".p2align 4\n" CHRONO_COMPUTE_FIBER_SYMBOL ":\n"
    "    sub sp, sp, #176\n"
    "    stp x19, x20, [sp, #0]\n"
    "    stp x21, x22, [sp, #16]\n"
    "    stp x23, x24, [sp, #32]\n"
    "    stp x25, x26, [sp, #48]\n"
    "    stp x27, x28, [sp, #64]\n"
    "    stp x29, x30, [sp, #80]\n"
    "    stp d8, d9, [sp, #96]\n"
    "    stp d10, d11, [sp, #112]\n"
    "    stp d12, d13, [sp, #128]\n"
    "    stp d14, d15, [sp, #144]\n"
    "    mov x2, sp\n"
    "    str x2, [x0]\n"
    "    mov sp, x1\n"
    "    ldp x19, x20, [sp, #0]\n"
    "    ldp x21, x22, [sp, #16]\n"
    "    ldp x23, x24, [sp, #32]\n"
    "    ldp x25, x26, [sp, #48]\n"
    "    ldp x27, x28, [sp, #64]\n"
    "    ldp x29, x30, [sp, #80]\n"
    "    ldp d8, d9, [sp, #96]\n"
    "    ldp d10, d11, [sp, #112]\n"
    "    ldp d12, d13, [sp, #128]\n"
    "    ldp d14, d15, [sp, #144]\n"
    "    add sp, sp, #176\n"
    "    ret\n");
#else
#error "the CPU backend has no fiber switch for this architecture"
#endif
#endif

namespace chrono_compute::device::backends::cpu {

struct FiberStart {
    [[noreturn]] static void Run();
};

namespace {

constexpr size_t kStackBytes = size_t(256) * 1024;

struct Switch {
    FiberContext* from = nullptr;
    FiberContext* to = nullptr;
};

thread_local Switch t_switch;

void* CreateSanitizerFiber() {
#if defined(CHRONO_COMPUTE_TSAN)
    return __tsan_create_fiber(0);
#else
    return nullptr;
#endif
}

void* CurrentSanitizerFiber() {
#if defined(CHRONO_COMPUTE_TSAN)
    return __tsan_get_current_fiber();
#else
    return nullptr;
#endif
}

void DestroySanitizerFiber(void* fiber) {
#if defined(CHRONO_COMPUTE_TSAN)
    __tsan_destroy_fiber(fiber);
#else
    static_cast<void>(fiber);
#endif
}

#if defined(_WIN32)

void WINAPI StartWindowsFiber(void*) {
    FiberStart::Run();
}

#endif

} // namespace

void FiberStart::Run() {
    const Switch arrived = t_switch;
#if defined(CHRONO_COMPUTE_ASAN)
    __sanitizer_finish_switch_fiber(nullptr, &arrived.from->m_stackBottom,
                                    &arrived.from->m_stackBytes);
#endif
    arrived.to->m_entry();
    std::fputs("chrono_compute CPU backend: a fiber entry returned\n", stderr);
    std::abort();
}

FiberContext::FiberContext() : m_sanitizerFiber(CurrentSanitizerFiber()) {
#if defined(_WIN32)
    m_convertedThread = !IsThreadAFiber();
    m_handle = m_convertedThread ? ConvertThreadToFiber(nullptr) : GetCurrentFiber();
    if (!m_handle) {
        throw util::Error("turning a CPU thread into a fiber failed");
    }
#endif
}

FiberContext::FiberContext(Entry entry)
    : m_entry(entry), m_stackBytes(kStackBytes), m_sanitizerFiber(CreateSanitizerFiber()) {
#if defined(_WIN32)
    m_handle = CreateFiberEx(m_stackBytes, m_stackBytes, 0, StartWindowsFiber, nullptr);
    if (!m_handle) {
        throw util::OutOfMemoryError("creating a CPU lane fiber failed");
    }
#else
    const size_t guard = size_t(sysconf(_SC_PAGESIZE));
    m_mappedBytes = m_stackBytes + guard;
    m_mapping =
        mmap(nullptr, m_mappedBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m_mapping == MAP_FAILED) {
        throw util::OutOfMemoryError("mapping a CPU lane stack failed");
    }
    mprotect(m_mapping, guard, PROT_NONE);
    m_stackBottom = static_cast<std::byte*>(m_mapping) + guard;

    constexpr uintptr_t kStackAlignment = 16;
    const uintptr_t top =
        (reinterpret_cast<uintptr_t>(m_mapping) + m_mappedBytes) & ~(kStackAlignment - 1);
    auto* frame = reinterpret_cast<uint64_t*>(top);
    const auto start = uint64_t(reinterpret_cast<uintptr_t>(&FiberStart::Run));
#if defined(__x86_64__)
    constexpr int kSavedRegisters = 6;
    *--frame = 0;
    *--frame = start;
    for (int i = 0; i < kSavedRegisters; ++i) {
        *--frame = 0;
    }
#else
    constexpr int kSavedWords = 22;
    constexpr int kLinkRegister = 11;
    frame -= kSavedWords;
    for (int i = 0; i < kSavedWords; ++i) {
        frame[i] = 0;
    }
    frame[kLinkRegister] = start;
#endif
    m_handle = frame;
#endif
}

FiberContext::~FiberContext() {
#if defined(_WIN32)
    if (m_entry) {
        DeleteFiber(m_handle);
    } else if (m_convertedThread) {
        ConvertFiberToThread();
    }
#else
    if (m_mapping) {
        munmap(m_mapping, m_mappedBytes);
    }
#endif
    if (m_entry) {
        DestroySanitizerFiber(m_sanitizerFiber);
    }
}

void FiberContext::SwitchTo(FiberContext& next) {
    t_switch = {this, &next};
#if defined(CHRONO_COMPUTE_ASAN)
    void* fakeStack = nullptr;
    __sanitizer_start_switch_fiber(&fakeStack, next.m_stackBottom, next.m_stackBytes);
#endif
#if defined(CHRONO_COMPUTE_TSAN)
    __tsan_switch_to_fiber(next.m_sanitizerFiber, 0);
#endif
#if defined(_WIN32)
    SwitchToFiber(next.m_handle);
#else
    chrono_compute_fiber_switch(&m_handle, next.m_handle);
#endif
#if defined(CHRONO_COMPUTE_ASAN)
    __sanitizer_finish_switch_fiber(fakeStack, &t_switch.from->m_stackBottom,
                                    &t_switch.from->m_stackBytes);
#endif
}

} // namespace chrono_compute::device::backends::cpu
