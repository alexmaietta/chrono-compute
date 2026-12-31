// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/core/LibrarySearch.h"

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <system_error>
#include <utility>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

#if defined(_WIN32)
constexpr const char* library_directories[] = {"bin\\x86_64", "bin\\x64", "bin"};

std::string FormatFilePattern(const std::string& name)
{
    return name + "[0-9_]*\\.dll";
}
#else
constexpr const char* library_directories[] = {"lib64", "lib"};

std::string FormatFilePattern(const std::string& name)
{
    return "lib" + name + "\\.so[0-9.]*";
}
#endif

using NumberKey = std::pair<size_t, std::string>;

std::vector<NumberKey> ReadVersion(const std::filesystem::path& path)
{
    static const std::regex number("0*([0-9]+)");
    const std::string file_name = path.filename().u8string();

    std::vector<NumberKey> version;
    const std::sregex_iterator end;
    for (std::sregex_iterator match(file_name.begin(), file_name.end(), number); match != end;
         ++match)
    {
        const std::string digits = match->str(1);
        version.emplace_back(digits.size(), digits);
    }
    return version;
}

bool IsNewer(const std::filesystem::path& first, const std::filesystem::path& second)
{
    return ReadVersion(first) > ReadVersion(second);
}

std::regex CompileFilePattern(const std::string& name)
{
    return std::regex(FormatFilePattern(name), std::regex::icase);
}

bool Matches(const std::filesystem::path& path, const std::regex& file_pattern)
{
    return std::regex_match(path.filename().u8string(), file_pattern);
}

std::vector<std::filesystem::path> FindLoaded(const std::regex& file_pattern)
{
    std::vector<std::filesystem::path> found;
    for (const std::filesystem::path& path : ListLoadedLibraries())
    {
        if (Matches(path, file_pattern))
            found.push_back(path);
    }
    return found;
}

std::string ReadEnvironment(const char* variable)
{
    const char* value = std::getenv(variable);
    return value ? value : "";
}

}  // namespace

LibrarySearch::LibrarySearch(const std::string& name)
    : m_name(name),
      m_file_pattern(CompileFilePattern(name))
{
}

void LibrarySearch::AddOverride(const char* variable)
{
    const std::string value = ReadEnvironment(variable);
    if (value.empty())
    {
        AddMiss(std::string(variable) + " is not set");
        return;
    }

    m_is_overridden = true;
    m_misses = {std::string(variable) + " only allows " + value};

    const std::filesystem::path path = std::filesystem::u8path(value);
    std::error_code error;
    const bool is_directory = std::filesystem::is_directory(path, error);
    m_candidates = is_directory ? FindFiles(path) : std::vector<std::filesystem::path>{path};
}

void LibrarySearch::AddLoaded()
{
    for (const std::filesystem::path& path : FindLoaded(m_file_pattern))
        AddCandidate(path);
}

void LibrarySearch::AddBesideLoaded(const std::string& name)
{
    for (const std::filesystem::path& path : FindLoaded(CompileFilePattern(name)))
        AddDirectory(path.parent_path());
}

void LibrarySearch::AddWheel(const std::filesystem::path& package)
{
    const std::filesystem::path own_package = FindOwnLibrary().parent_path();
    AddInstallation(own_package.parent_path() / package);
}

void LibrarySearch::AddRoot(const char* variable)
{
    const std::string root = ReadEnvironment(variable);
    if (root.empty())
        AddMiss(std::string(variable) + " is not set");
    else
        AddInstallation(std::filesystem::u8path(root));
}

#if defined(_WIN32)
void LibrarySearch::AddSystem(std::initializer_list<int>)
{
    std::istringstream directories(ReadEnvironment("PATH"));
    for (std::string directory; std::getline(directories, directory, ';');)
        AddDirectory(std::filesystem::u8path(directory));
}
#else
void LibrarySearch::AddSystem(std::initializer_list<int> versions)
{
    const std::string file_name = "lib" + m_name + ".so";
    for (const int version : versions)
        AddCandidate(file_name + "." + std::to_string(version));
    AddCandidate(file_name);
}
#endif

void LibrarySearch::AddDirectory(const std::filesystem::path& directory)
{
    const std::vector<std::filesystem::path> files = FindFiles(directory);
    if (files.empty())
        AddMiss("Nothing in " + directory.u8string());
    for (const std::filesystem::path& file : files)
        AddCandidate(file);
}

Library LibrarySearch::Open() const
{
    std::ostringstream problems;
    for (const std::string& miss : m_misses)
        problems << "\n  " << miss;

    for (const std::filesystem::path& file : m_candidates)
    {
        try
        {
            return Library(file);
        }
        catch (const DriverError& error)
        {
            problems << "\n  " << error.what();
        }
    }
    throw DriverError("Cannot find the {} library{}", m_name, problems.str());
}

void LibrarySearch::AddCandidate(const std::filesystem::path& file)
{
    if (!m_is_overridden)
        m_candidates.push_back(file);
}

void LibrarySearch::AddMiss(const std::string& reason)
{
    if (!m_is_overridden)
        m_misses.push_back(reason);
}

void LibrarySearch::AddInstallation(const std::filesystem::path& root)
{
    for (const char* directory : library_directories)
        AddDirectory(root / directory);
}

std::vector<std::filesystem::path> LibrarySearch::FindFiles(
    const std::filesystem::path& directory
) const
{
    std::vector<std::filesystem::path> files;
    std::error_code error;
    for (const auto& entry : std::filesystem::directory_iterator(directory, error))
    {
        if (Matches(entry.path(), m_file_pattern))
            files.push_back(entry.path());
    }

    std::sort(files.begin(), files.end(), IsNewer);
    return files;
}

}  // namespace chrono_compute
