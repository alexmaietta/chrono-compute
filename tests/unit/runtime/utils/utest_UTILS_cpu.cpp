// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/backends/cpu/CpuPool.h"
#include "chrono_compute/runtime/utils/cpu/CpuReduce.h"
#include "chrono_compute/runtime/utils/cpu/CpuScan.h"
#include "chrono_compute/runtime/utils/cpu/CpuSort.h"

using namespace chrono_compute;
using namespace chrono_compute::utils;

namespace {

constexpr int32_t several_chunks = 150001;

std::vector<float> DrawValues(int32_t count)
{
    std::mt19937 generator(3);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    std::vector<float> values(count);
    for (float& value : values)
        value = distribution(generator);
    return values;
}

template <typename T>
ArrayView<T> View(std::vector<T>& values)
{
    return {
        {reinterpret_cast<uint64_t>(values.data())},
        {static_cast<int32_t>(values.size())},
        {sizeof(T)}
    };
}

bool HasSameBits(const std::vector<float>& first, const std::vector<float>& second)
{
    return first.size() == second.size() &&
           std::memcmp(first.data(), second.data(), first.size() * sizeof(float)) == 0;
}

std::vector<float> Scan(int32_t thread_count)
{
    CpuPool pool(thread_count);
    std::vector<float> values = DrawValues(several_chunks);
    ScanOnPool(pool, View(values), View(values), ScanKind::Inclusive);
    return values;
}

std::vector<float> Sum(int32_t thread_count)
{
    CpuPool pool(thread_count);
    std::vector<float> values = DrawValues(several_chunks);
    std::vector<float> total(1);
    const LaneLayout layout = {reinterpret_cast<uint64_t>(values.data()),
                               {1, 1, 1},
                               {},
                               1,
                               0,
                               several_chunks,
                               sizeof(float)};
    SumOnPool<float>(pool, layout, reinterpret_cast<uint64_t>(total.data()));
    return total;
}

}  // namespace

TEST(UTILS_cpu, gives_floats_the_same_bits_with_any_number_of_threads)
{
    EXPECT_TRUE(HasSameBits(Scan(1), Scan(5)));
    EXPECT_TRUE(HasSameBits(Scan(5), Scan(5)));
    EXPECT_TRUE(HasSameBits(Sum(1), Sum(5)));
    EXPECT_TRUE(HasSameBits(Sum(5), Sum(5)));
}

TEST(UTILS_cpu, scans_integers_like_the_standard_library_around_chunk_edges)
{
    CpuPool pool(4);
    for (const int32_t count : {1, 65535, 65536, 65537, several_chunks})
    {
        std::vector<uint32_t> values(count);
        std::iota(values.begin(), values.end(), 5u);
        std::vector<uint32_t> expected(count);
        std::exclusive_scan(values.begin(), values.end(), expected.begin(), 0u);

        ScanOnPool(pool, View(values), View(values), ScanKind::Exclusive);

        ASSERT_EQ(values, expected) << count << " items";
    }
}

TEST(UTILS_cpu, sorts_stably_by_a_range_of_bits_around_the_insertion_limit)
{
    constexpr SortBits bits = {SortKeyKind::Unsigned, 3, 14};
    CpuPool pool(4);
    std::mt19937 generator(11);
    for (const int32_t count : {2, 48, 49, 40000})
    {
        std::vector<uint32_t> keys(2 * count);
        std::generate_n(keys.begin(), count, std::ref(generator));
        std::vector<uint32_t> order(2 * count);
        std::iota(order.begin(), order.begin() + count, 0u);

        const std::vector<uint32_t> drawn = keys;
        const auto rank = [&](uint32_t item) { return (drawn[item] >> 3) & 0x7ffu; };
        std::vector<uint32_t> expected(order.begin(), order.begin() + count);
        std::stable_sort(expected.begin(), expected.end(), [&](uint32_t a, uint32_t b) {
            return rank(a) < rank(b);
        });

        SortOnPool(pool, SortColumns<uint32_t, uint32_t>{keys.data(), order.data()}, count, bits);

        order.resize(count);
        ASSERT_EQ(order, expected) << count << " items";
        for (int32_t item = 0; item < count; ++item)
            ASSERT_EQ(keys[item], drawn[expected[item]]);
    }
}
