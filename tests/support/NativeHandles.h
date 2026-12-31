// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#endif

#include "chrono_compute/runtime/core/SharedHandle.h"

namespace chrono_compute {

inline NativeSharedHandle OpenNativeHandle()
{
#if defined(_WIN32)
    return CreateEventW(nullptr, TRUE, FALSE, nullptr);
#else
    return open("/dev/null", O_RDONLY);
#endif
}

inline bool IsOpen(NativeSharedHandle handle)
{
#if defined(_WIN32)
    DWORD flags = 0;
    return GetHandleInformation(handle, &flags) != 0;
#else
    return fcntl(handle, F_GETFD) != -1;
#endif
}

}  // namespace chrono_compute
