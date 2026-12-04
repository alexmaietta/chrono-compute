// SPDX-License-Identifier: BSD-3-Clause
#include <set>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/profiler/frame.h"
#include "unit/profiler/recording.h"

namespace chrono_compute::profiler {
namespace {

constexpr size_t kDefaultHistory = 300;

class FrameTest : public testing::Test {
  protected:
    void TearDown() override {
        SetHistory(kDefaultHistory);
    }
};

TEST_F(FrameTest, TheFirstBeginOnlyStartsAFrame) {
    const Domain domain = test::CreateDomain("frame test first");

    BeginFrame(domain);
    EXPECT_TRUE(GetFrames(domain).empty());
    EXPECT_EQ(GetCurrentFrame(domain), 0u);

    BeginFrame(domain);
    const std::vector<Frame> frames = GetFrames(domain);
    ASSERT_EQ(frames.size(), 1u);
    EXPECT_EQ(frames[0].index, 0u);
    EXPECT_EQ(frames[0].domain, domain.Index());
    EXPECT_LE(frames[0].startNs, frames[0].endNs);
    EXPECT_EQ(GetCurrentFrame(domain), 1u);
}

TEST_F(FrameTest, KeepsOnlyTheNewestFramesInTheHistory) {
    const Domain domain = test::CreateDomain("frame test history");
    SetHistory(2);
    for (int frame = 0; frame < 5; ++frame) {
        BeginFrame(domain);
    }
    const std::vector<Frame> frames = GetFrames(domain);

    ASSERT_EQ(frames.size(), 2u);
    EXPECT_EQ(frames[0].index, 2u);
    EXPECT_EQ(frames[1].index, 3u);
}

TEST_F(FrameTest, KeepsAtLeastOneFrame) {
    const Domain domain = test::CreateDomain("frame test minimum");
    SetHistory(0);
    for (int frame = 0; frame < 3; ++frame) {
        BeginFrame(domain);
    }

    EXPECT_EQ(GetFrames(domain).size(), 1u);
}

TEST_F(FrameTest, ListsEveryDomainsFramesByStartTime) {
    const Domain first = test::CreateDomain("frame test all first");
    const Domain second = test::CreateDomain("frame test all second");
    BeginFrame(first);
    BeginFrame(second);
    BeginFrame(first);
    BeginFrame(second);
    const std::vector<Frame> all = GetAllFrames();

    std::set<uint32_t> domains;
    for (size_t frame = 0; frame < all.size(); ++frame) {
        domains.insert(all[frame].domain);
        if (frame > 0) {
            EXPECT_LE(all[frame - 1].startNs, all[frame].startNs);
        }
    }
    EXPECT_EQ(domains.count(first.Index()), 1u);
    EXPECT_EQ(domains.count(second.Index()), 1u);
}

TEST_F(FrameTest, ClearDropsKeptFramesButKeepsCounting) {
    const Domain domain = test::CreateDomain("frame test clear");
    BeginFrame(domain);
    BeginFrame(domain);

    Clear();

    EXPECT_TRUE(GetFrames(domain).empty());
    EXPECT_EQ(GetCurrentFrame(domain), 1u);
}

} // namespace
} // namespace chrono_compute::profiler
