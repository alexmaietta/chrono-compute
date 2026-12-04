// SPDX-License-Identifier: BSD-3-Clause
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include <gtest/gtest.h>

#include "chrono_compute/util/capi.h"
#include "chrono_compute/util/capi_call.h"
#include "chrono_compute/util/error.h"
#include "chrono_compute/util/version.h"

extern "C" int chrono_compute_c_check_util(void);

namespace chrono_compute::capi {
namespace {

TEST(CApiTest, MapsExceptionsToStatusesAndMessages) {
    EXPECT_EQ(Call([] {}), CHRONO_COMPUTE_OK);
    EXPECT_STREQ(chrono_compute_last_error(), "");

    EXPECT_EQ(Call([] { throw util::DeviceLostError("lost"); }), CHRONO_COMPUTE_DEVICE_LOST);
    EXPECT_STREQ(chrono_compute_last_error(), "lost");
    EXPECT_EQ(Call([] { throw util::UnsupportedError("no"); }), CHRONO_COMPUTE_UNSUPPORTED);
    EXPECT_EQ(Call([] { throw util::OutOfMemoryError("full"); }), CHRONO_COMPUTE_OUT_OF_MEMORY);
    EXPECT_EQ(Call([] { throw std::invalid_argument("bad"); }), CHRONO_COMPUTE_INVALID_ARGUMENT);
    EXPECT_EQ(Call([] { throw std::bad_alloc(); }), CHRONO_COMPUTE_OUT_OF_MEMORY);
    EXPECT_STREQ(chrono_compute_last_error(), "out of memory");
    EXPECT_EQ(Call([] { throw util::Error("plain"); }), CHRONO_COMPUTE_ERROR);
    EXPECT_EQ(Call([] { throw 7; }), CHRONO_COMPUTE_ERROR);
    EXPECT_STREQ(chrono_compute_last_error(), "unknown error");

    EXPECT_EQ(Call([] {}), CHRONO_COMPUTE_OK);
    EXPECT_STREQ(chrono_compute_last_error(), "");
}

enum class Result { Ok, Error, Invalid, Unsupported, Lost, Memory, Missing, Small };

constexpr StatusCodes<Result> kResults{Result::Ok,          Result::Error, Result::Invalid,
                                       Result::Unsupported, Result::Lost,  Result::Memory};

struct Missing : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Small : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

template <class Function> Result CallMapped(Function&& function) {
    return Call(kResults, std::forward<Function>(function), Map<Missing>(Result::Missing),
                Map<Small>(Result::Small));
}

TEST(CApiTest, MapsExceptionsToAConsumersOwnStatuses) {
    EXPECT_EQ(CallMapped([] {}), Result::Ok);

    EXPECT_EQ(CallMapped([] { throw Missing("gone"); }), Result::Missing);
    EXPECT_STREQ(chrono_compute_last_error(), "gone");
    EXPECT_EQ(CallMapped([] { throw Small("tiny"); }), Result::Small);
    EXPECT_EQ(CallMapped([] { throw std::invalid_argument("bad"); }), Result::Invalid);
    EXPECT_EQ(CallMapped([] { throw util::DeviceLostError("lost"); }), Result::Lost);
    EXPECT_EQ(CallMapped([] { throw std::bad_alloc(); }), Result::Memory);
    EXPECT_EQ(CallMapped([] { throw 7; }), Result::Error);
    EXPECT_STREQ(chrono_compute_last_error(), "unknown error");

    EXPECT_EQ(CallMapped([] {}), Result::Ok);
    EXPECT_STREQ(LastError(), "");
}

TEST(CApiTest, KeepsTheLastErrorPerThread) {
    EXPECT_EQ(Call([] { throw util::Error("main thread"); }), CHRONO_COMPUTE_ERROR);

    std::thread([] {
        EXPECT_STREQ(chrono_compute_last_error(), "");
        EXPECT_EQ(Call([] { throw util::Error("worker"); }), CHRONO_COMPUTE_ERROR);
        EXPECT_STREQ(chrono_compute_last_error(), "worker");
    }).join();

    EXPECT_STREQ(chrono_compute_last_error(), "main thread");
}

TEST(CApiTest, ChecksArguments) {
    int value = 3;
    EXPECT_EQ(&Deref(&value, "value"), &value);
    EXPECT_THROW(Deref(static_cast<int*>(nullptr), "value"), std::invalid_argument);

    EXPECT_EQ(RequireText("abc", "name"), "abc");
    EXPECT_EQ(Call([] { RequireText(nullptr, "name"); }), CHRONO_COMPUTE_INVALID_ARGUMENT);
    EXPECT_STREQ(chrono_compute_last_error(), "name is null");
}

TEST(CApiTest, ReportsTheFullVersionAndCompilesAsC) {
    EXPECT_EQ(std::string(chrono_compute_version()), std::string(util::GetBuildInfo().fullVersion));
    EXPECT_EQ(chrono_compute_c_check_util(), 1);
}

} // namespace
} // namespace chrono_compute::capi
