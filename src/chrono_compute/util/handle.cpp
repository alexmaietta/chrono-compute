// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/handle.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <system_error>

#include <fcntl.h>
#include <unistd.h>
#endif

#include <string>

#include "chrono_compute/util/error.h"

namespace chrono_compute::util {

intptr_t CopyHandle(intptr_t handle) {
#ifdef _WIN32
    HANDLE copy = nullptr;
    const HANDLE process = GetCurrentProcess();
    if (!DuplicateHandle(process, reinterpret_cast<HANDLE>(handle), process, &copy, 0, FALSE,
                         DUPLICATE_SAME_ACCESS)) {
        throw Error("can't duplicate handle " + std::to_string(handle) + ", error " +
                    std::to_string(GetLastError()));
    }
    return reinterpret_cast<intptr_t>(copy);
#else
    const int copy = fcntl(int(handle), F_DUPFD_CLOEXEC, 0);
    if (copy < 0) {
        throw Error("can't duplicate file descriptor " + std::to_string(handle) + ": " +
                    std::generic_category().message(errno));
    }
    return copy;
#endif
}

std::vector<intptr_t> CopyHandles(const std::vector<intptr_t>& handles) {
    std::vector<intptr_t> copies;
    copies.reserve(handles.size());
    try {
        for (const intptr_t handle : handles) {
            copies.push_back(CopyHandle(handle));
        }
    } catch (...) {
        ReleaseHandles(copies);
        throw;
    }
    return copies;
}

void ReleaseHandle(intptr_t handle) {
#ifdef _WIN32
    const bool valid = handle != 0 && handle != intptr_t(INVALID_HANDLE_VALUE);
    if (valid) {
        CloseHandle(reinterpret_cast<HANDLE>(handle));
    }
#else
    if (handle >= 0) {
        close(int(handle));
    }
#endif
}

void ReleaseHandles(const std::vector<intptr_t>& handles) {
    for (const intptr_t handle : handles) {
        ReleaseHandle(handle);
    }
}

} // namespace chrono_compute::util
