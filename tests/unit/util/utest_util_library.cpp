// SPDX-License-Identifier: BSD-3-Clause
#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#ifndef _WIN32
#include <sys/resource.h>
#endif
#ifdef __linux__
#include <dlfcn.h>
#include <link.h>
#include <sys/prctl.h>
#endif

#include "chrono_compute/util/environment.h"
#include "chrono_compute/util/error.h"
#include "chrono_compute/util/library.h"
#include "chrono_compute/util/version.h"
#include "support/support.h"

namespace chrono_compute::util {
namespace {

using StringLength = size_t (*)(const char*);

Library LoadSystemC() {
    return Library::Load({"libc.so.6", "libSystem.B.dylib", "msvcrt.dll"});
}

struct StringApi {
    StringLength length = nullptr;
};

Loaded<StringApi> LoadStringApi(Library library) {
    if (!library) {
        return std::string("no C library");
    }

    StringApi api;
    SymbolResolver resolve(std::move(library));
    resolve("strlen", api.length);
    if (resolve.FirstMissing()) {
        return "missing " + *resolve.FirstMissing();
    }
    return api;
}

TEST(LibraryTest, LoadsTheCLibraryAndFindsSymbols) {
    const Library c = LoadSystemC();
    ASSERT_TRUE(c);
    EXPECT_FALSE(c.Name().empty());

    const auto length = c.FindSymbol<StringLength>("strlen");
    ASSERT_NE(length, nullptr);
    EXPECT_EQ(length("chrono_compute"), 14u);
    EXPECT_EQ(c.FindSymbol("chrono_compute_symbol_that_does_not_exist"), nullptr);
    EXPECT_TRUE(Library::FindLoaded({"libc.so.6", "libSystem.B.dylib", "msvcrt.dll"}));
}

TEST(LibraryTest, OpensExactlyTheGivenFile) {
    const Library util = Library::Open(CHRONO_COMPUTE_TEST_UTIL_LIBRARY);

    EXPECT_EQ(util.Name(), std::filesystem::absolute(CHRONO_COMPUTE_TEST_UTIL_LIBRARY).string());
    EXPECT_NE(util.FindSymbol("chrono_compute_version"), nullptr);
}

TEST(LibraryTest, OpensBareNamesFromTheWorkingDirectoryNotTheSearchPath) {
    const Library c = LoadSystemC();
    ASSERT_TRUE(c);

    EXPECT_THROW(Library::Open(c.Name()), Error);
}

TEST(LibraryTest, SaysWhyAFileWontOpen) {
    const std::filesystem::path missing =
        std::filesystem::path(CHRONO_COMPUTE_TEST_UTIL_LIBRARY).parent_path() /
        "chrono_compute_no_such_plugin.so";

    try {
        Library::Open(missing);
        ADD_FAILURE() << "opened a missing file";
    } catch (const Error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("chrono_compute_no_such_plugin"), std::string::npos) << message;
        EXPECT_GT(message.size(), missing.string().size() + std::string("can't load : ").size())
            << message;
    }
}

TEST(LibraryTest, ReportsMissingLibrariesAndSymbols) {
    const Library missing = Library::Load({"libchrono_compute_missing_library.so.1"});
    EXPECT_FALSE(missing);
    EXPECT_EQ(missing.FindSymbol("strlen"), nullptr);
    EXPECT_FALSE(Library::FindLoaded({"libchrono_compute_missing_library.so.1"}));

    SymbolResolver resolve(LoadSystemC());
    void (*first)() = nullptr;
    void (*second)() = nullptr;
    resolve(std::string("chrono_compute_missing_first").c_str(), first);
    resolve("chrono_compute_missing_second", second);

    EXPECT_EQ(resolve.FirstMissing(), "chrono_compute_missing_first");
}

TEST(LibraryTest, RequiresLoadedApisOrExplainsWhyNot) {
    const Loaded<StringApi> loaded = LogIfUnavailable("strings", LoadStringApi(LoadSystemC()));
    EXPECT_EQ(RequireLoaded(loaded).length("abc"), 3u);

    const Loaded<StringApi> missing = LogIfUnavailable("strings", LoadStringApi(Library()));
    EXPECT_THROW(RequireLoaded(missing), UnsupportedError);
    try {
        RequireLoaded(missing);
    } catch (const UnsupportedError& error) {
        EXPECT_STREQ(error.what(), "no C library");
    }
}

#ifdef __linux__
std::filesystem::path FindLoadedLibc() {
    void* handle = dlopen("libc.so.6", RTLD_NOW | RTLD_NOLOAD);
    link_map* map = nullptr;
    if (handle == nullptr || dlinfo(handle, RTLD_DI_LINKMAP, static_cast<void*>(&map)) != 0) {
        return {};
    }
    return map->l_name;
}

class LibraryDirectoryTest : public ::testing::Test {
  protected:
    void SetUp() override {
        const std::filesystem::path libc = FindLoadedLibc();
        ASSERT_FALSE(libc.empty());
        std::filesystem::create_symlink(libc, m_directory.Path() / "libchrono_compute_probe.so.1");
    }

    const test::TemporaryDirectory m_directory{"chrono_compute_library_path"};
};

TEST_F(LibraryDirectoryTest, SearchesTheLibraryPathFromTheEnvironment) {
    EXPECT_FALSE(Library::Load({"libchrono_compute_probe.so.1"}));

    const test::ScopedEnvironment path("CHRONO_COMPUTE_LIBRARY_PATH",
                                       "/nonexistent::" + m_directory.Path().string());
    const Library found = Library::Load({"libchrono_compute_probe.so.1"});

    ASSERT_TRUE(found);
    EXPECT_NE(found.FindSymbol("strlen"), nullptr);
}

TEST_F(LibraryDirectoryTest, FallsBackToTheGivenDirectories) {
    const std::string directory = m_directory.Path().string();
    const Library found =
        Library::Load({"libchrono_compute_probe.so.1"}, {"/nonexistent", directory});

    ASSERT_TRUE(found);
    EXPECT_EQ(std::filesystem::path(found.Name()).parent_path(), m_directory.Path());
}
#endif

TEST(SoleCopyTest, AllowsOneCopyToClaimTwice) {
    static const SoleCopy kFirst("library_test");
    static const SoleCopy kSecond("library_test");

    const std::string claim = ReadEnvironmentVariable("CHRONO_COMPUTE_LIBRARY_TEST_COPY");
    EXPECT_NE(claim.find("chrono_compute_util_tests"), std::string::npos) << claim;
    EXPECT_NE(claim.find(GetBuildInfo().fullVersion), std::string::npos) << claim;
}

TEST(SoleCopyTest, NeedsAModuleToClaimFor) {
    EXPECT_THROW(SoleCopy("library_stack"), Error);

    const SoleCopy anchored("library_anchor", reinterpret_cast<const void*>(&LoadSystemC));
    const std::string claim = ReadEnvironmentVariable("CHRONO_COMPUTE_LIBRARY_ANCHOR_COPY");
    EXPECT_NE(claim.find("chrono_compute_util_tests"), std::string::npos) << claim;
}

#ifndef _WIN32
void SkipCoreDump() {
    const rlimit noCore{};
    setrlimit(RLIMIT_CORE, &noCore);
#ifdef __linux__
    prctl(PR_SET_DUMPABLE, 0);
#endif
}

TEST(SoleCopyDeathTest, AbortsWhenAnotherModuleHoldsTheClaim) {
    const SoleCopy utilCopy("library_death", reinterpret_cast<const void*>(&GetBuildInfo));

    EXPECT_DEATH(
        {
            SkipCoreDump();
            const SoleCopy testCopy("library_death", reinterpret_cast<const void*>(&LoadSystemC));
        },
        "loaded two copies of chrono_compute_library_death");
}
#endif

} // namespace
} // namespace chrono_compute::util
