// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cpu/CpuBackend.h"

#include "chrono_compute/runtime/backends/cpu/CpuDevice.h"

#if defined(_WIN32)
#include <windows.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <unistd.h>
#else
#include <fstream>
#include <sstream>

#include <unistd.h>
#endif

namespace chrono_compute {

namespace {

#if defined(_WIN32)

MEMORYSTATUSEX ReadMemoryStatus()
{
    MEMORYSTATUSEX status = {};
    status.dwLength = sizeof(status);
    GlobalMemoryStatusEx(&status);
    return status;
}

std::string ReadCpuName()
{
    char name[256] = {};
    DWORD size = sizeof(name);
    RegGetValueA(
        HKEY_LOCAL_MACHINE,
        "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
        "ProcessorNameString",
        RRF_RT_REG_SZ,
        nullptr,
        name,
        &size
    );
    return name;
}

size_t ReadTotalHostMemory()
{
    return static_cast<size_t>(ReadMemoryStatus().ullTotalPhys);
}

#elif defined(__APPLE__)

std::string ReadCpuName()
{
    char name[256] = {};
    size_t size = sizeof(name) - 1;
    sysctlbyname("machdep.cpu.brand_string", name, &size, nullptr, 0);
    return name;
}

size_t ReadTotalHostMemory()
{
    uint64_t total = 0;
    size_t size = sizeof(total);
    sysctlbyname("hw.memsize", &total, &size, nullptr, 0);
    return static_cast<size_t>(total);
}

#else

std::string ReadField(const char* path, const std::string& label)
{
    std::ifstream file(path);
    std::string line;
    while (std::getline(file, line))
    {
        const bool has_label = line.compare(0, label.size(), label) == 0;
        const size_t colon = line.find(':');
        if (!has_label || colon == std::string::npos)
            continue;

        const size_t value = line.find_first_not_of(" \t", colon + 1);
        return value == std::string::npos ? "" : line.substr(value);
    }
    return "";
}

std::string ReadCpuName()
{
    return ReadField("/proc/cpuinfo", "model name");
}

size_t ReadTotalHostMemory()
{
    return static_cast<size_t>(sysconf(_SC_PHYS_PAGES)) *
           static_cast<size_t>(sysconf(_SC_PAGESIZE));
}

#endif

DeviceInfo DescribeHost()
{
    const std::string name = ReadCpuName();

    DeviceInfo info = {};
    info.name = name.empty() ? "CPU" : name;
    info.is_cpu = true;
    info.has_64_bit_compare_exchange = true;
    info.total_memory = ReadTotalHostMemory();
    info.backend_kind = BackendKind::Cpu;
    return info;
}

}  // namespace

const DeviceInfo& DescribeCpuDevice()
{
    static const DeviceInfo info = DescribeHost();
    return info;
}

std::unique_ptr<IDevice> CreateCpuDevice()
{
    return std::make_unique<CpuDevice>(DescribeCpuDevice());
}

size_t ReadFreeHostMemory()
{
#if defined(_WIN32)
    return static_cast<size_t>(ReadMemoryStatus().ullAvailPhys);
#elif defined(__APPLE__)
    vm_statistics64_data_t statistics = {};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    host_statistics64(
        mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&statistics), &count
    );
    const size_t free_pages = size_t{statistics.free_count} + statistics.inactive_count;
    return free_pages * static_cast<size_t>(getpagesize());
#else
    constexpr size_t bytes_per_kib = 1024;
    std::istringstream available(ReadField("/proc/meminfo", "MemAvailable"));
    size_t kib = 0;
    available >> kib;
    return kib * bytes_per_kib;
#endif
}

}  // namespace chrono_compute
