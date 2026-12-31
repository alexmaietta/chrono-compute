// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/RtcLibrary.h"

#include <utility>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

class RtcLibrary::Program {
  public:
    Program(const RtcLibrary& library, const std::string& source)
        : m_library(library)
    {
        const int code =
            library.m_create(&m_handle, source.c_str(), "kernels.cu", 0, nullptr, nullptr);
        library.Check(code, "CreateProgram");
    }

    ~Program()
    {
        m_library.m_destroy(&m_handle);
    }

    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;

    void* GetHandle() const
    {
        return m_handle;
    }

  private:
    const RtcLibrary& m_library;
    void* m_handle = nullptr;
};

RtcLibrary::RtcLibrary(const LibrarySearch& search, std::string prefix)
    : m_prefix(std::move(prefix)),
      m_library(search.Open()),
      m_create(LoadFunction<CreateFunction>("CreateProgram")),
      m_compile(LoadFunction<CompileFunction>("CompileProgram")),
      m_destroy(LoadFunction<DestroyFunction>("DestroyProgram")),
      m_log(LoadReader("GetProgramLogSize", "GetProgramLog"))
{
}

RtcProgramReader RtcLibrary::LoadReader(
    const std::string& size_name,
    const std::string& text_name
) const
{
    return {
        size_name,
        LoadFunction<int(void*, size_t*)>(size_name),
        text_name,
        LoadFunction<int(void*, char*)>(text_name)
    };
}

std::string RtcLibrary::Describe(const std::vector<std::string>& options) const
{
    int major = 0;
    int minor = 0;
    Call("Version", &major, &minor);

    std::string description = m_prefix + " " + std::to_string(major) + "." + std::to_string(minor);
    for (const std::string& option : options)
        description += " " + option;
    return description;
}

std::string RtcLibrary::Compile(
    const std::string& source,
    const std::vector<std::string>& options,
    const RtcProgramReader& output
) const
{
    std::vector<const char*> arguments;
    for (const std::string& option : options)
        arguments.push_back(option.c_str());

    const Program program(*this, source);
    const int argument_count = static_cast<int>(arguments.size());
    const int code = m_compile(program.GetHandle(), argument_count, arguments.data());
    if (code != 0)
        throw DriverError(
            "{} could not compile the kernels, error {}\n{}", m_prefix, code, Read(program, m_log)
        );
    return Read(program, output);
}

void RtcLibrary::Check(int code, const std::string& call) const
{
    if (code != 0)
        throw DriverError("{}{} failed with error {}", m_prefix, call, code);
}

std::string RtcLibrary::Read(const Program& program, const RtcProgramReader& reader) const
{
    size_t size = 0;
    Check(reader.get_size(program.GetHandle(), &size), reader.size_name);

    std::string text(size, '\0');
    if (size > 0)
        Check(reader.get_text(program.GetHandle(), text.data()), reader.text_name);
    return text;
}

}  // namespace chrono_compute
