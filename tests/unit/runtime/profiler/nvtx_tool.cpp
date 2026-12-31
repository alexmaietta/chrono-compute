// SPDX-License-Identifier: BSD-3-Clause

#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>

#if defined(_WIN32)
#define TOOL_EXPORT extern "C" __declspec(dllexport)
#else
#define TOOL_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

struct Event {
    uint16_t version;
    uint16_t size;
    uint32_t category;
    int32_t color_type;
    uint32_t color;
    int32_t payload_type;
    int32_t reserved;
    double payload;
    int32_t message_type;
    const char* message;
};

using Function = void (*)();
using GetExportTable = const void*(uint32_t table);

struct CallbackTable {
    size_t struct_size;
    int (*find_module_functions)(int module, Function*** slots, unsigned* function_count);
};

int g_domain = 0;

std::ostringstream& GetLog()
{
    static std::ostringstream log;
    return log;
}

std::ostringstream& StartEntry(const void* domain)
{
    if (domain != &g_domain)
        GetLog() << "stray ";
    return GetLog();
}

void* CreateDomain(const char* name)
{
    GetLog() << "domain " << name << "\n";
    return &g_domain;
}

void Mark(void* domain, const void* data)
{
    const auto* event = static_cast<const Event*>(data);
    StartEntry(domain) << "mark " << event->message;
    if (event->payload_type != 0)
        GetLog() << " " << event->payload;
    GetLog() << "\n";
}

int Push(void* domain, const void* data)
{
    const auto* event = static_cast<const Event*>(data);
    StartEntry(domain) << "push " << event->message << "\n";
    return 0;
}

int Pop(void* domain)
{
    StartEntry(domain) << "pop\n";
    return 0;
}

void NameThread(uint32_t, const char* name)
{
    GetLog() << "thread " << name << "\n";
}

template <typename F>
void Install(Function** slots, size_t index, F* function)
{
    *slots[index] = reinterpret_cast<Function>(function);
}

}  // namespace

TOOL_EXPORT int InitializeInjectionNvtx2(GetExportTable* get_export_table)
{
    constexpr uint32_t callback_table = 1;
    constexpr int module_count = 6;
    constexpr unsigned module_sizes[module_count] = {16, 9, 15, 7, 16, 7};

    const auto* callbacks = static_cast<const CallbackTable*>(get_export_table(callback_table));
    Function** modules[module_count] = {};
    for (int i = 0; i < module_count; i++)
    {
        unsigned size = 0;
        const int is_found = callbacks->find_module_functions(i + 1, &modules[i], &size);
        if (!is_found || size != module_sizes[i])
            return 0;
    }

    Function** core = modules[0];
    Function** domains = modules[4];
    Install(core, 14, &NameThread);
    Install(domains, 1, &Mark);
    Install(domains, 4, &Push);
    Install(domains, 5, &Pop);
    Install(domains, 12, &CreateDomain);
    return 1;
}

TOOL_EXPORT const char* ReadNvtxLog()
{
    static std::string text;
    text = GetLog().str();
    return text.c_str();
}
