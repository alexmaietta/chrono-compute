// SPDX-License-Identifier: BSD-3-Clause

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/module/Specialize.h"
#include "support/DeviceTest.h"
#include "utest_MODULE_specialize_kernels.h"

using namespace chrono_compute;

namespace {

using MODULE_specialize = DeviceTest;

const std::vector<std::string> doubling_with_offset = {"Doubling", "UnitOffset"};

std::vector<float> RunOnValues(
    const TypedKernel<module_test::ScaleValuesParameters>& kernel,
    const Stream& stream
)
{
    const Array<float> values({1.0f, 2.0f, 3.0f}, stream);
    Launch(kernel, {3, 1, 1}, {values}, stream);
    return values.List(stream);
}

std::string DescribeFailure(const std::vector<std::string>& type_arguments)
{
    try
    {
        Specialize(module_test::ScaleValues, type_arguments);
    }
    catch (const ArgumentError& error)
    {
        return error.what();
    }
    return "no error";
}

}  // namespace

TEST_F(MODULE_specialize, launches_each_specialization_with_its_types)
{
    const TypedKernel identity = Specialize(module_test::ScaleValues, {"Identity", "NoOffset"});
    const TypedKernel doubling = Specialize(module_test::ScaleValues, doubling_with_offset);

    EXPECT_EQ(RunOnValues(identity, GetStream()), (std::vector<float>{1.0f, 2.0f, 3.0f}));
    EXPECT_EQ(RunOnValues(doubling, GetStream()), (std::vector<float>{3.0f, 5.0f, 7.0f}));
}

TEST_F(MODULE_specialize, launches_a_specialization_that_was_loaded_ahead_of_time)
{
    const std::vector<std::string> type_arguments = {"Doubling", "NoOffset"};
    const KernelLoad load =
        GetDevice().LoadKernels({DeferSpecialization(module_test::ScaleValues, type_arguments)});
    load.Synchronize();
    const int32_t loaded_count = GetDevice().GetKernelProgress().loaded_count;

    const TypedKernel kernel = Specialize(module_test::ScaleValues, type_arguments);

    EXPECT_EQ(RunOnValues(kernel, GetStream()), (std::vector<float>{2.0f, 4.0f, 6.0f}));
    EXPECT_EQ(GetDevice().GetKernelProgress().loaded_count, loaded_count);
}

TEST_F(MODULE_specialize, reports_a_wrong_type_every_time_it_is_loaded)
{
    const std::vector<std::string> type_arguments = {"Missing", "NoOffset"};
    for (int attempt = 0; attempt < 2; ++attempt)
    {
        const KernelLoad load = GetDevice().LoadKernels(
            {DeferSpecialization(module_test::ScaleValues, type_arguments)}
        );
        EXPECT_THROW(load.Synchronize(), ArgumentError);
    }
}

TEST_F(MODULE_specialize, launches_plain_kernels_of_the_same_module_as_built)
{
    const Array<float> values({1.0f, -2.0f}, GetStream());

    Launch(module_test::NegateValues, {2, 1, 1}, {values}, GetStream());

    EXPECT_EQ(values.List(GetStream()), (std::vector<float>{-1.0f, 2.0f}));
}

TEST_F(MODULE_specialize, reuses_the_code_of_an_earlier_specialization)
{
    const TypedKernel first = Specialize(module_test::ScaleValues, doubling_with_offset);
    const TypedKernel second = Specialize(module_test::ScaleValues, doubling_with_offset);
    const TypedKernel other = Specialize(module_test::ScaleValues, {"Identity", "UnitOffset"});

    EXPECT_EQ(first.code.spirv, second.code.spirv);
    EXPECT_NE(first.code.spirv, other.code.spirv);
}

TEST_F(MODULE_specialize, rejects_unknown_types_and_wrong_type_counts)
{
    EXPECT_EQ(
        DescribeFailure({"Doubling", "Missing"}),
        "utest_MODULE_specialize has no type named Missing"
    );
    EXPECT_EQ(
        DescribeFailure({"Doubling"}),
        "utest_MODULE_specialize.ScaleValues takes 2 type arguments, not 1"
    );
}

TEST_F(MODULE_specialize, rejects_a_kernel_whose_parameters_differ_from_its_wrapper)
{
    GenericKernel<module_test::ScaleValuesParameters> stale = module_test::ScaleValues;
    ++stale.code.signature;

    try
    {
        Specialize(stale, doubling_with_offset);
        FAIL() << "A specialization with different parameters was accepted";
    }
    catch (const ArgumentError& error)
    {
        EXPECT_STREQ(
            error.what(),
            "Specializing utest_MODULE_specialize.ScaleValues changes the parameters it was "
            "built with"
        );
    }
}
