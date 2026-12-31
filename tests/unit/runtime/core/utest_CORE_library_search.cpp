// SPDX-License-Identifier: BSD-3-Clause

#include <filesystem>
#include <fstream>
#include <string>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/LibrarySearch.h"

using namespace chrono_compute;

namespace {

#if defined(_WIN32)
constexpr const char* old_file = "cc_search_test_9.dll";
constexpr const char* new_file = "cc_search_test_10.dll";
#else
constexpr const char* old_file = "libcc_search_test.so.9";
constexpr const char* new_file = "libcc_search_test.so.10";
#endif

class CORE_library_search : public testing::Test {
  protected:
    CORE_library_search()
        : m_directory(std::filesystem::path(testing::TempDir()) / "cc_library_search")
    {
        std::filesystem::remove_all(m_directory);
        std::filesystem::create_directories(m_directory);
    }

    ~CORE_library_search() override
    {
        std::error_code error;
        std::filesystem::remove_all(m_directory, error);
    }

    void AddBrokenLibrary(const char* name) const
    {
        std::ofstream(m_directory / name) << "not a library";
    }

    std::string DescribeFailure() const
    {
        LibrarySearch search("cc_search_test");
        search.AddDirectory(m_directory);
        try
        {
            search.Open();
        }
        catch (const DriverError& error)
        {
            return error.what();
        }
        return "";
    }

    std::filesystem::path m_directory;
};

}  // namespace

TEST_F(CORE_library_search, tries_the_newest_version_first)
{
    AddBrokenLibrary(old_file);
    AddBrokenLibrary(new_file);

    const std::string failure = DescribeFailure();
    const size_t newest = failure.find(new_file);
    const size_t oldest = failure.find(old_file);

    ASSERT_NE(newest, std::string::npos);
    ASSERT_NE(oldest, std::string::npos);
    EXPECT_LT(newest, oldest);
}

TEST_F(CORE_library_search, falls_back_to_an_older_version_that_loads)
{
    AddBrokenLibrary(new_file);
    std::filesystem::copy_file(CHRONO_COMPUTE_TEST_LIBRARY, m_directory / old_file);

    EXPECT_EQ(DescribeFailure(), "");
}

TEST_F(CORE_library_search, names_the_directories_without_a_match)
{
    AddBrokenLibrary("unrelated.so");

    EXPECT_NE(DescribeFailure().find(m_directory.u8string()), std::string::npos);
}
