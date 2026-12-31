// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/core/Library.h"

#include <cstddef>
#include <string>

#if defined(_WIN32)
#include <windows.h>

#include <psapi.h>
#else
#include <dlfcn.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#else
#include <link.h>
#endif
#endif

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

#if defined(_WIN32)

void* OpenLibrary(const std::filesystem::path& path)
{
    const DWORD flags = path.is_absolute() ? LOAD_WITH_ALTERED_SEARCH_PATH : 0;
    return LoadLibraryExW(path.c_str(), nullptr, flags);
}

void CloseLibrary(void* handle)
{
    FreeLibrary(static_cast<HMODULE>(handle));
}

void* FindSymbol(void* handle, const char* name)
{
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), name));
}

std::string DescribeLastError()
{
    return "Windows error " + std::to_string(GetLastError());
}

std::filesystem::path GetModulePath(HMODULE module)
{
    constexpr DWORD max_path_length = 32768;
    std::wstring path(max_path_length, L'\0');
    path.resize(GetModuleFileNameW(module, path.data(), max_path_length));
    return path;
}

#else

void* OpenLibrary(const std::filesystem::path& path)
{
    return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
}

void CloseLibrary(void* handle)
{
    dlclose(handle);
}

void* FindSymbol(void* handle, const char* name)
{
    return dlsym(handle, name);
}

std::string DescribeLastError()
{
    const char* text = dlerror();
    return text ? text : "unknown error";
}

#endif

}  // namespace

Library::Library(const std::filesystem::path& path)
    : m_path(path),
      m_handle(OpenLibrary(path))
{
    if (!m_handle)
        throw DriverError("Cannot load {}, {}", path.u8string(), DescribeLastError());
}

Library::~Library()
{
    CloseLibrary(m_handle);
}

bool Library::HasSymbol(const char* name) const
{
    return FindSymbol(m_handle, name) != nullptr;
}

void* Library::GetSymbol(const char* name) const
{
    void* symbol = FindSymbol(m_handle, name);
    if (!symbol)
        throw DriverError("{} has no function {}", m_path.u8string(), name);
    return symbol;
}

#if defined(_WIN32)

std::vector<std::filesystem::path> ListLoadedLibraries()
{
    DWORD byte_count = 0;
    K32EnumProcessModules(GetCurrentProcess(), nullptr, 0, &byte_count);
    std::vector<HMODULE> modules(byte_count / sizeof(HMODULE));
    if (!K32EnumProcessModules(GetCurrentProcess(), modules.data(), byte_count, &byte_count))
        return {};

    std::vector<std::filesystem::path> paths;
    for (const HMODULE module : modules)
        paths.push_back(GetModulePath(module));
    return paths;
}

std::filesystem::path FindOwnLibrary()
{
    constexpr DWORD flags =
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    HMODULE module = nullptr;
    GetModuleHandleExW(flags, reinterpret_cast<LPCWSTR>(&FindOwnLibrary), &module);
    return GetModulePath(module);
}

#else

#if defined(__APPLE__)

std::vector<std::filesystem::path> ListLoadedLibraries()
{
    std::vector<std::filesystem::path> paths;
    for (uint32_t i = 0; i < _dyld_image_count(); i++)
    {
        const char* name = _dyld_get_image_name(i);
        if (name)
            paths.emplace_back(name);
    }
    return paths;
}

#else

std::vector<std::filesystem::path> ListLoadedLibraries()
{
    const auto add_path = [](dl_phdr_info* info, size_t, void* paths) {
        static_cast<std::vector<std::filesystem::path>*>(paths)->emplace_back(info->dlpi_name);
        return 0;
    };

    std::vector<std::filesystem::path> paths;
    dl_iterate_phdr(add_path, &paths);
    return paths;
}

#endif

std::filesystem::path FindOwnLibrary()
{
    Dl_info info = {};
    dladdr(reinterpret_cast<const void*>(&FindOwnLibrary), &info);
    return std::filesystem::absolute(info.dli_fname);
}

#endif

}  // namespace chrono_compute
