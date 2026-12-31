// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/profiler/Nvtx.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Library.h"
#include "chrono_compute/runtime/core/Logger.h"
#include "chrono_compute/runtime/profiler/Profiler.h"

namespace chrono_compute {

namespace {

constexpr uint32_t nvtx_version = 3;

enum NvtxModuleId {
    core_module = 1,
    cuda_module = 2,
    open_cl_module = 3,
    cuda_runtime_module = 4,
    domain_module = 5,
    sync_module = 6,
    module_count = 7
};

using NvtxFunction = void (*)();

struct NvtxModule {
    void SetFunctionCount(size_t function_count)
    {
        functions.resize(function_count);
        slots.resize(function_count + 1);
        for (size_t i = 1; i < function_count; ++i)
            slots[i] = &functions[i];
    }

    template <typename Result, typename... Arguments>
    Result Call(size_t index, Arguments... arguments) const
    {
        const auto function = reinterpret_cast<Result (*)(Arguments...)>(functions[index]);
        return function ? function(arguments...) : Result();
    }

    std::vector<NvtxFunction> functions;
    std::vector<NvtxFunction*> slots;
};

struct NvtxModules {
    static NvtxModules& Get()
    {
        static NvtxModules& modules = *new NvtxModules();
        return modules;
    }

    NvtxModules()
    {
        modules[core_module].SetFunctionCount(16);
        modules[cuda_module].SetFunctionCount(9);
        modules[open_cl_module].SetFunctionCount(15);
        modules[cuda_runtime_module].SetFunctionCount(7);
        modules[domain_module].SetFunctionCount(16);
        modules[sync_module].SetFunctionCount(7);
    }

    std::array<NvtxModule, module_count> modules;
};

int FindModuleFunctions(int module, NvtxFunction*** slots, unsigned* function_count)
{
    const bool is_known = module >= core_module && module < module_count;
    if (!is_known)
        return 0;

    NvtxModule& found = NvtxModules::Get().modules[module];
    if (slots)
        *slots = found.slots.data();
    if (function_count)
        *function_count = static_cast<unsigned>(found.functions.size());
    return 1;
}

struct NvtxCallbackTable {
    size_t struct_size = sizeof(NvtxCallbackTable);
    int (*find_module_functions)(int, NvtxFunction***, unsigned*) = FindModuleFunctions;
};

struct NvtxVersionTable {
    size_t struct_size = sizeof(NvtxVersionTable);
    uint32_t version = nvtx_version;
    uint32_t reserved = 0;
    void (*set_tool_version)(uint32_t) = [](uint32_t) {};
};

const void* GetExportTable(uint32_t table)
{
    constexpr uint32_t callbacks = 1;
    constexpr uint32_t version = 3;
    static const NvtxCallbackTable callback_table;
    static const NvtxVersionTable version_table;

    if (table == callbacks)
        return &callback_table;
    if (table == version)
        return &version_table;
    return nullptr;
}

struct NvtxEvent {
    static constexpr int32_t ascii_message = 1;

    explicit NvtxEvent(const ProfileName& name)
        : message(name.GetText().c_str())
    {
    }

    uint16_t version = nvtx_version;
    uint16_t size = sizeof(NvtxEvent);
    uint32_t category = 0;
    int32_t color_type = 0;
    uint32_t color = 0;
    int32_t payload_type = 0;
    int32_t reserved = 0;
    double payload = 0;
    int32_t message_type = ascii_message;
    const char* message;
};

static_assert(sizeof(NvtxEvent) == 48, "NVTX tools read events of 48 bytes");

uint32_t GetNativeThread()
{
#if defined(_WIN32)
    return GetCurrentThreadId();
#elif defined(__linux__)
    return static_cast<uint32_t>(syscall(SYS_gettid));
#else
    return 0;
#endif
}

class NvtxSink : public ProfileSink {
  public:
    explicit NvtxSink(std::unique_ptr<const Library> tool);

    void BeginZone(const ProfileName& name) override;
    void EndZone(const ProfileName& name) override;
    void RecordCounter(const ProfileName& name, double value) override;
    void RecordMark(const ProfileName& name) override;
    void NameThread(const std::string& name) override;

  private:
    void SendMark(const NvtxEvent& event);

    const std::unique_ptr<const Library> m_tool;
    const NvtxModule& m_core_functions = NvtxModules::Get().modules[core_module];
    const NvtxModule& m_domain_functions = NvtxModules::Get().modules[domain_module];
    void* m_domain = nullptr;
};

NvtxSink::NvtxSink(std::unique_ptr<const Library> tool)
    : m_tool(std::move(tool))
{
    constexpr size_t create_domain = 12;
    m_domain = m_domain_functions.Call<void*>(create_domain, "chrono_compute");
}

void NvtxSink::BeginZone(const ProfileName& name)
{
    constexpr size_t push_range = 4;
    const NvtxEvent event(name);
    m_domain_functions.Call<int, void*, const void*>(push_range, m_domain, &event);
}

void NvtxSink::EndZone(const ProfileName&)
{
    constexpr size_t pop_range = 5;
    m_domain_functions.Call<int>(pop_range, m_domain);
}

void NvtxSink::RecordCounter(const ProfileName& name, double value)
{
    constexpr int32_t double_payload = 3;
    NvtxEvent event(name);
    event.payload_type = double_payload;
    event.payload = value;
    SendMark(event);
}

void NvtxSink::RecordMark(const ProfileName& name)
{
    SendMark(NvtxEvent(name));
}

void NvtxSink::SendMark(const NvtxEvent& event)
{
    constexpr size_t mark = 1;
    m_domain_functions.Call<void, void*, const void*>(mark, m_domain, &event);
}

void NvtxSink::NameThread(const std::string& name)
{
    constexpr size_t name_thread = 14;
    m_core_functions.Call<void>(name_thread, GetNativeThread(), name.c_str());
}

std::unique_ptr<const Library> LoadTool(const std::string& path)
{
    using Initialize = int(const void* (*get_export_table)(uint32_t));

    auto tool = std::make_unique<const Library>(path);
    Initialize* initialize = tool->GetFunction<Initialize>("InitializeInjectionNvtx2");
    const bool is_ready = initialize(GetExportTable) != 0;
    if (!is_ready)
        throw DriverError("{} refused to start", path);
    return tool;
}

}  // namespace

bool AttachNvtx()
{
    static std::mutex mutex;
    static bool is_attached = false;
    const std::lock_guard<std::mutex> lock(mutex);
    if (is_attached)
        return true;

    const char* path = std::getenv("NVTX_INJECTION64_PATH");
    if (!path || *path == '\0')
        return false;

    try
    {
        AddProfileSink(std::make_shared<NvtxSink>(LoadTool(path)));
        is_attached = true;
    }
    catch (const DriverError& error)
    {
        LogWarning("The NVTX tool can't be used, {}", error.what());
    }
    return is_attached;
}

}  // namespace chrono_compute
