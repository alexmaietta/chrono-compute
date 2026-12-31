// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cpu/CpuFiber.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "chrono_compute/runtime/core/Error.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(CHRONO_COMPUTE_HAS_ASAN)
#include <sanitizer/common_interface_defs.h>
#endif
#if defined(CHRONO_COMPUTE_HAS_TSAN)
#include <sanitizer/tsan_interface.h>
#endif

#if !defined(_WIN32)

extern "C" void chrono_compute_switch_fiber(void** saved_stack, void* next_stack);

#if defined(__APPLE__)
#define SWITCH_SYMBOL "_chrono_compute_switch_fiber"
#define SWITCH_VISIBILITY ".private_extern " SWITCH_SYMBOL "\n"
#else
#define SWITCH_SYMBOL "chrono_compute_switch_fiber"
#define SWITCH_VISIBILITY                                                                          \
    ".hidden " SWITCH_SYMBOL "\n"                                                                  \
    ".type " SWITCH_SYMBOL ", %function\n"
#endif

#define SWITCH_HEADER                                                                              \
    ".text\n"                                                                                      \
    ".globl " SWITCH_SYMBOL "\n" SWITCH_VISIBILITY ".p2align 4\n" SWITCH_SYMBOL ":\n"

#if defined(__x86_64__)
asm(SWITCH_HEADER "    pushq %rbp\n"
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
                  "    popq %rcx\n"
                  "    jmp *%rcx\n");
#elif defined(__aarch64__)
asm(SWITCH_HEADER "    sub sp, sp, #160\n"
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
                  "    add sp, sp, #160\n"
                  "    ret\n");
#else
#error "Block kernels on the CPU have no fiber switch for this architecture"
#endif

#endif

namespace chrono_compute {

namespace {

constexpr size_t stack_size = 256 * 1024;

thread_local CpuFiber* starting_fiber = nullptr;

#if !defined(_WIN32)

size_t StaggerStack(size_t index)
{
    constexpr size_t cache_line_size = 64;
    constexpr size_t lines_per_page = 64;
    return index % lines_per_page * cache_line_size;
}

void* PrepareStack(void* top, void (*start)())
{
#if defined(__x86_64__)
    constexpr size_t num_words = 8;
    constexpr size_t return_address = 6;
#else
    constexpr size_t num_words = 20;
    constexpr size_t return_address = 11;
#endif
    uint64_t* frame = static_cast<uint64_t*>(top) - num_words;
    std::fill_n(frame, num_words, uint64_t(0));
    frame[return_address] = reinterpret_cast<uintptr_t>(start);
    return frame;
}

#endif

}  // namespace

CpuFiber::CpuFiber()
{
#if defined(_WIN32)
    m_owns_thread = !IsThreadAFiber();
    m_handle = m_owns_thread ? ConvertThreadToFiber(nullptr) : GetCurrentFiber();
    if (!m_handle)
        throw DriverError("A CPU thread could not be prepared for block kernels");
#endif
#if defined(CHRONO_COMPUTE_HAS_TSAN)
    m_tsan_fiber = __tsan_get_current_fiber();
#endif
}

CpuFiber::CpuFiber(const Work& work, size_t index)
    : m_work(work),
      m_stack_size(stack_size),
      m_has_started(false)
{
    Create(index);
#if defined(CHRONO_COMPUTE_HAS_TSAN)
    m_tsan_fiber = __tsan_create_fiber(0);
#endif
}

CpuFiber::~CpuFiber()
{
    Destroy();
#if defined(CHRONO_COMPUTE_HAS_TSAN)
    if (m_work.run)
        __tsan_destroy_fiber(m_tsan_fiber);
#endif
}

void CpuFiber::SwitchTo(CpuFiber& next)
{
    if (!next.m_has_started)
        starting_fiber = &next;

#if defined(CHRONO_COMPUTE_HAS_ASAN)
    next.m_previous = this;
    void* fake_stack = nullptr;
    __sanitizer_start_switch_fiber(&fake_stack, next.m_stack, next.m_stack_size);
#endif
#if defined(CHRONO_COMPUTE_HAS_TSAN)
    __tsan_switch_to_fiber(next.m_tsan_fiber, 0);
#endif

#if defined(_WIN32)
    SwitchToFiber(next.m_handle);
#else
    chrono_compute_switch_fiber(&m_handle, next.m_handle);
#endif

#if defined(CHRONO_COMPUTE_HAS_ASAN)
    __sanitizer_finish_switch_fiber(fake_stack, nullptr, nullptr);
#endif
}

void CpuFiber::Start()
{
    CpuFiber& fiber = *starting_fiber;
    fiber.m_has_started = true;
#if defined(CHRONO_COMPUTE_HAS_ASAN)
    __sanitizer_finish_switch_fiber(
        nullptr, &fiber.m_previous->m_stack, &fiber.m_previous->m_stack_size
    );
#endif
    fiber.m_work.run(fiber.m_work.source);
    std::abort();
}

#if defined(_WIN32)

void CpuFiber::StartOnWindows(void*)
{
    Start();
}

void CpuFiber::Create(size_t)
{
    constexpr size_t committed = 0;
    constexpr DWORD flags = 0;
    m_handle = CreateFiberEx(committed, m_stack_size, flags, StartOnWindows, nullptr);
    if (!m_handle)
        throw OutOfMemoryError("The stack of a block thread could not be created");
}

void CpuFiber::Destroy()
{
    if (m_work.run)
        DeleteFiber(m_handle);
    else if (m_owns_thread)
        ConvertFiberToThread();
}

#else

void CpuFiber::Create(size_t index)
{
    constexpr int no_file = -1;
    const size_t guard_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    void* mapping = mmap(
        nullptr,
        guard_size + m_stack_size,
        PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
        no_file,
        0
    );
    if (mapping == MAP_FAILED)
        throw OutOfMemoryError("The stack of a block thread could not be created");
    if (mprotect(mapping, guard_size, PROT_NONE) != 0)
    {
        munmap(mapping, guard_size + m_stack_size);
        throw OutOfMemoryError("The stack of a block thread could not be guarded");
    }

    void* stack = static_cast<std::byte*>(mapping) + guard_size;
    m_stack = stack;
    std::byte* top = static_cast<std::byte*>(stack) + m_stack_size - StaggerStack(index);
    m_handle = PrepareStack(top, Start);
}

void CpuFiber::Destroy()
{
    if (!m_work.run)
        return;

    const size_t guard_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const std::byte* mapping = static_cast<const std::byte*>(m_stack) - guard_size;
    munmap(const_cast<std::byte*>(mapping), guard_size + m_stack_size);
}

#endif

}  // namespace chrono_compute
