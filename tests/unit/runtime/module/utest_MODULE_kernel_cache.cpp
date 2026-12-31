// SPDX-License-Identifier: BSD-3-Clause

#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/File.h"
#include "chrono_compute/runtime/core/KernelCache.h"
#include "chrono_compute/runtime/core/Logger.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/module/KernelHeaders.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "support/DeviceTest.h"
#include "support/TemporaryKernelCache.h"

using namespace chrono_compute;

namespace {

using MODULE_kernel_cache = DeviceTest;

constexpr const char* write_answer = R"slang(
#include "chrono_compute/runtime/types/ArrayView.h"
#include "Answer.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void WriteAnswer(uniform ArrayView<int> result, uint3 thread: SV_DispatchThreadID)
{
    result[0] = answer;
}
)slang";

constexpr const char* uses_pair = R"slang(
#include "chrono_compute/runtime/types/ArrayView.h"

struct Pair
{
    float3 first;
    double second;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void Swap(uniform ArrayView<Pair> pairs, uint3 thread: SV_DispatchThreadID)
{
}
)slang";

constexpr const char* generic_fill = R"slang(
#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void Fill<T : IArithmetic>(uniform ArrayView<T> values, uniform T value)
{
    values[0] = value;
}
)slang";

void WriteTextFile(const std::filesystem::path& path, const std::string& text)
{
    std::ofstream(path, std::ios::binary) << text;
}

class AnswerDirectory {
  public:
    AnswerDirectory()
        : path(
              std::filesystem::path(::testing::TempDir()) /
              ("chrono_compute_answer_" + std::to_string(std::random_device{}()))
          )
    {
        std::filesystem::create_directories(path);
    }

    ~AnswerDirectory()
    {
        std::filesystem::remove_all(path);
    }

    AnswerDirectory(const AnswerDirectory&) = delete;
    AnswerDirectory& operator=(const AnswerDirectory&) = delete;

    const std::filesystem::path path;
};

std::filesystem::path MakeAnswerDirectory(int answer)
{
    static const AnswerDirectory directory;
    WriteTextFile(
        directory.path / "Answer.h", "static const int answer = " + std::to_string(answer) + ";\n"
    );
    return directory.path;
}

class RecordingLogger : public Logger {
  public:
    void Debug(const std::string&) override {}

    void Info(const std::string& message) override
    {
        messages.push_back(message);
    }

    void Warning(const std::string&) override {}
    void Error(const std::string&) override {}

    std::vector<std::string> messages;
};

}  // namespace

TEST_F(MODULE_kernel_cache, stores_one_entry_per_module)
{
    const TemporaryKernelCache cache;

    Module module(write_answer, {MakeAnswerDirectory(1)});
    Module twin(write_answer, {MakeAnswerDirectory(1)});

    EXPECT_EQ(cache.ListEntries().size(), 1u);
}

TEST_F(MODULE_kernel_cache, reuses_a_stored_entry)
{
    const TemporaryKernelCache cache;
    Module module(write_answer, {MakeAnswerDirectory(1)});
    const std::filesystem::path entry = cache.ListEntries().at(0);
    const std::filesystem::path spirv = entry / (entry.filename().u8string() + ".WriteAnswer.spv");
    const std::filesystem::file_time_type stored = std::filesystem::last_write_time(spirv);

    Module twin(write_answer, {MakeAnswerDirectory(1)});

    EXPECT_EQ(std::filesystem::last_write_time(spirv), stored);
}

TEST_F(MODULE_kernel_cache, marks_a_reused_entry_as_recently_used)
{
    const TemporaryKernelCache cache;
    Module module(write_answer, {MakeAnswerDirectory(1)});
    const std::filesystem::path entry = cache.ListEntries().at(0);
    const std::filesystem::file_time_type old =
        std::filesystem::file_time_type::clock::now() - std::chrono::hours(1);
    std::filesystem::last_write_time(entry, old);

    Module twin(write_answer, {MakeAnswerDirectory(1)});

    EXPECT_GT(std::filesystem::last_write_time(entry), old);
}

TEST_F(MODULE_kernel_cache, keeps_only_the_newest_entry_under_a_zero_size_limit)
{
    const TemporaryKernelCache cache;
    SetKernelCacheSizeLimit(0);

    Module module(write_answer, {MakeAnswerDirectory(1)}, "first");
    Module twin(write_answer, {MakeAnswerDirectory(1)}, "second");

    const std::vector<std::filesystem::path> entries = cache.ListEntries();
    ASSERT_EQ(entries.size(), 1u);
    EXPECT_EQ(entries[0].filename().u8string().rfind("cc_second_", 0), 0u);
}

TEST_F(MODULE_kernel_cache, keeps_struct_descriptions_in_stored_entries)
{
    const TemporaryKernelCache cache;
    const Module module(uses_pair);

    const Module twin(uses_pair);

    EXPECT_EQ(
        twin.GetKernel("Swap").GetParameters().at(0).type,
        module.GetKernel("Swap").GetParameters().at(0).type
    );
    EXPECT_EQ(twin.GetKernel("Swap").GetParameters().at(0).type.dtype.GetName(), "Pair");
}

TEST_F(MODULE_kernel_cache, recompiles_when_an_included_file_changes)
{
    const TemporaryKernelCache cache;
    const Array<int32_t> result = Zeros<int32_t>({1}, GetStream());
    const Stream stream = GetStream();

    Launch(
        Module(write_answer, {MakeAnswerDirectory(1)}).GetKernel("WriteAnswer"),
        {1, 1, 1},
        {result},
        stream
    );
    EXPECT_EQ(result.List(GetStream()), std::vector<int32_t>{1});

    Launch(
        Module(write_answer, {MakeAnswerDirectory(2)}).GetKernel("WriteAnswer"),
        {1, 1, 1},
        {result},
        stream
    );
    EXPECT_EQ(result.List(GetStream()), std::vector<int32_t>{2});
}

TEST_F(MODULE_kernel_cache, compiles_with_headers_that_other_libraries_add)
{
    constexpr const char* write_added_answer = R"slang(
#include "chrono_compute/runtime/types/ArrayView.h"
#include "added_library/Answer.slang"

[shader("compute")]
[numthreads(1, 1, 1)]
void WriteAnswer(uniform ArrayView<int> result)
{
    result[0] = GetAnswer();
}
)slang";
    const std::string path = "added_library/Answer.slang";
    const std::string text = "int GetAnswer() { return 3; }";
    const TemporaryKernelCache cache;
    const Stream stream = GetStream();
    const Array<int32_t> result = Zeros<int32_t>({1}, stream);
    const std::filesystem::path directory = MakeAnswerDirectory(1);
    std::filesystem::create_directories(directory / "added_library");
    WriteTextFile(directory / path, "int GetAnswer() { return 1; }");

    Launch(
        Module(write_added_answer, {directory}).GetKernel("WriteAnswer"),
        {1, 1, 1},
        {result},
        stream
    );
    EXPECT_EQ(result.List(stream), std::vector<int32_t>{1});

    AddKernelHeader(path, text);
    AddKernelHeader(path, text);
    Launch(
        Module(write_added_answer, {directory}).GetKernel("WriteAnswer"),
        {1, 1, 1},
        {result},
        stream
    );
    EXPECT_EQ(result.List(stream), std::vector<int32_t>{3});
}

TEST_F(MODULE_kernel_cache, refuses_to_replace_a_header)
{
    AddKernelHeader("added_library/Fixed.slang", "");

    EXPECT_THROW(AddKernelHeader("added_library/Fixed.slang", "int other;"), ArgumentError);
    EXPECT_THROW(AddKernelHeader("chrono_compute/runtime/types/ArrayView.h", ""), ArgumentError);
    EXPECT_THROW(AddKernelHeader("", ""), ArgumentError);
}

TEST_F(MODULE_kernel_cache, replaces_a_corrupt_entry)
{
    const TemporaryKernelCache cache;
    Module module(write_answer, {MakeAnswerDirectory(3)});
    const std::filesystem::path entry = cache.ListEntries().at(0);
    const std::filesystem::path meta = entry / (entry.filename().u8string() + ".meta");
    WriteTextFile(meta, "CCMODULE");
    const Array<int32_t> result = Zeros<int32_t>({1}, GetStream());

    Launch(
        Module(write_answer, {MakeAnswerDirectory(3)}).GetKernel("WriteAnswer"),
        {1, 1, 1},
        {result},
        GetStream()
    );

    EXPECT_EQ(result.List(GetStream()), std::vector<int32_t>{3});
    EXPECT_GT(std::filesystem::file_size(meta), std::string("CCMODULE").size());
}

TEST_F(MODULE_kernel_cache, stores_the_source_binary_and_metadata_in_a_named_folder)
{
    const TemporaryKernelCache cache;

    Module module(write_answer, {MakeAnswerDirectory(1)}, "answers");

    const std::filesystem::path entry = cache.ListEntries().at(0);
    const std::string folder = entry.filename().u8string();
    EXPECT_EQ(folder.rfind("cc_answers_", 0), 0u);
    EXPECT_EQ(ReadFile(entry / (folder + ".slang")), std::string(write_answer));
    EXPECT_TRUE(std::filesystem::is_regular_file(entry / (folder + ".WriteAnswer.spv")));
    EXPECT_TRUE(std::filesystem::is_regular_file(entry / (folder + ".meta")));
}

TEST_F(MODULE_kernel_cache, logs_whether_a_module_was_compiled_or_cached)
{
    const TemporaryKernelCache cache;
    const auto logger = std::make_shared<RecordingLogger>();
    SetLogger(logger);

    Module module(write_answer, {MakeAnswerDirectory(1)}, "answers");
    Module twin(write_answer, {MakeAnswerDirectory(1)}, "answers");
    SetLogger(nullptr);

    ASSERT_EQ(logger->messages.size(), 2u);
    EXPECT_EQ(logger->messages[0].rfind("Module answers ", 0), 0u);
    EXPECT_NE(logger->messages[0].find(" ms  (compiled)"), std::string::npos);
    EXPECT_NE(logger->messages[1].find(" ms  (cached)"), std::string::npos);
}

TEST_F(MODULE_kernel_cache, keeps_a_relative_directory_as_an_absolute_path)
{
    const TemporaryKernelCache cache;

    SetKernelCacheDirectory("relative/../kernels");

    EXPECT_EQ(GetKernelCacheDirectory(), std::filesystem::current_path() / "kernels");
}

TEST_F(MODULE_kernel_cache, clears_every_entry)
{
    const TemporaryKernelCache cache;
    Module module(write_answer, {MakeAnswerDirectory(1)});

    ClearKernelCache();

    EXPECT_TRUE(cache.ListEntries().empty());
}

TEST_F(MODULE_kernel_cache, keeps_generic_kernels_in_stored_entries)
{
    const TemporaryKernelCache cache;
    const Module module(generic_fill);
    const Array<int32_t> values = Zeros<int32_t>({1}, GetStream());

    const Module twin(generic_fill);
    Launch(twin.GetKernel("Fill"), {1, 1, 1}, {values, 5}, GetStream());

    EXPECT_EQ(twin.GetKernel("Fill").GetTypeParameters(), std::vector<std::string>{"T"});
    EXPECT_EQ(values.List(GetStream()), std::vector<int32_t>{5});
}
