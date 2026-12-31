// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/core/SharedHandle.h"

#include <utility>

#include "chrono_compute/runtime/core/Error.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace chrono_compute {

namespace {

#if defined(_WIN32)
constexpr NativeSharedHandle no_handle = nullptr;

void CloseNativeHandle(NativeSharedHandle handle)
{
    CloseHandle(handle);
}

NativeSharedHandle DuplicateNativeHandle(NativeSharedHandle handle)
{
    const HANDLE process = GetCurrentProcess();
    HANDLE copy = no_handle;
    const BOOL is_copied =
        DuplicateHandle(process, handle, process, &copy, 0, FALSE, DUPLICATE_SAME_ACCESS);
    return is_copied ? copy : no_handle;
}
#else
constexpr NativeSharedHandle no_handle = -1;

void CloseNativeHandle(NativeSharedHandle handle)
{
    close(handle);
}

NativeSharedHandle DuplicateNativeHandle(NativeSharedHandle handle)
{
    return fcntl(handle, F_DUPFD_CLOEXEC, 0);
}
#endif

}  // namespace

SharedHandle::SharedHandle(NativeSharedHandle handle)
    : m_handle(handle)
{
}

SharedHandle::~SharedHandle()
{
    if (m_handle != no_handle)
        CloseNativeHandle(m_handle);
}

SharedHandle::SharedHandle(SharedHandle&& other) noexcept
    : m_handle(other.Release())
{
}

NativeSharedHandle SharedHandle::Get() const
{
    return m_handle;
}

NativeSharedHandle SharedHandle::Release()
{
    return std::exchange(m_handle, no_handle);
}

SharedHandle SharedHandle::Duplicate() const
{
    const NativeSharedHandle copy = DuplicateNativeHandle(m_handle);
    if (copy == no_handle)
        throw DriverError("The system could not duplicate a handle shared between APIs");
    return SharedHandle(copy);
}

}  // namespace chrono_compute
