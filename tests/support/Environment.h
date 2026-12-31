// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdlib>

namespace chrono_compute {

inline void SetEnvironment(const char* name, const char* value)
{
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

inline void ClearEnvironment(const char* name)
{
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

}  // namespace chrono_compute
