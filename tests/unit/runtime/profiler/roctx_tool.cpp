// SPDX-License-Identifier: BSD-3-Clause

#include <sstream>
#include <string>

#if defined(_WIN32)
#define TOOL_EXPORT extern "C" __declspec(dllexport)
#else
#define TOOL_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

std::ostringstream& GetLog()
{
    static std::ostringstream log;
    return log;
}

}  // namespace

TOOL_EXPORT int roctxRangePushA(const char* message)
{
    GetLog() << "push " << message << "\n";
    return 0;
}

TOOL_EXPORT int roctxRangePop()
{
    GetLog() << "pop\n";
    return 0;
}

TOOL_EXPORT void roctxMarkA(const char* message)
{
    GetLog() << "mark " << message << "\n";
}

TOOL_EXPORT int roctxNameOsThread(const char* name)
{
    GetLog() << "thread " << name << "\n";
    return 0;
}

TOOL_EXPORT const char* ReadRoctxLog()
{
    static std::string text;
    text = GetLog().str();
    return text.c_str();
}
