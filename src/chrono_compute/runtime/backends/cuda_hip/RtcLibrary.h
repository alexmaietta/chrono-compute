// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "chrono_compute/runtime/core/Library.h"
#include "chrono_compute/runtime/core/LibrarySearch.h"

namespace chrono_compute {

struct RtcProgramReader {
    std::string size_name;
    int (*get_size)(void* program, size_t* size) = nullptr;

    std::string text_name;
    int (*get_text)(void* program, char* text) = nullptr;
};

class RtcLibrary {
  public:
    RtcLibrary(const LibrarySearch& search, std::string prefix);

    RtcProgramReader LoadReader(const std::string& size_name, const std::string& text_name) const;

    template <typename... Arguments>
    void Call(const std::string& name, Arguments... arguments) const
    {
        const auto function = LoadFunction<int(Arguments...)>(name);
        Check(function(arguments...), name);
    }

    std::string Describe(const std::vector<std::string>& options) const;
    std::string Compile(
        const std::string& source,
        const std::vector<std::string>& options,
        const RtcProgramReader& output
    ) const;

  private:
    class Program;

    using CreateFunction =
        int(void** program,
            const char* source,
            const char* name,
            int header_count,
            const char* const* headers,
            const char* const* include_names);
    using CompileFunction = int(void* program, int option_count, const char* const* options);
    using DestroyFunction = int(void** program);

    template <typename Function>
    Function* LoadFunction(const std::string& name) const
    {
        const std::string symbol = m_prefix + name;
        return m_library.GetFunction<Function>(symbol.c_str());
    }

    void Check(int code, const std::string& call) const;
    std::string Read(const Program& program, const RtcProgramReader& reader) const;

    std::string m_prefix;
    Library m_library;
    CreateFunction* m_create;
    CompileFunction* m_compile;
    DestroyFunction* m_destroy;
    RtcProgramReader m_log;
};

}  // namespace chrono_compute
