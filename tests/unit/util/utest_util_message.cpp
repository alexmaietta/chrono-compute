// SPDX-License-Identifier: BSD-3-Clause
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

#include <gtest/gtest.h>

#include "chrono_compute/util/handle.h"
#include "chrono_compute/util/message.h"

namespace chrono_compute::util {
namespace {

TEST(MessageTest, StartsEmpty) {
    const Message message;

    EXPECT_TRUE(message.Bytes().empty());
    EXPECT_TRUE(message.Handles().empty());
}

TEST(MessageTest, SharesItsBytesBetweenCopies) {
    const Message message(std::vector<std::byte>{std::byte(1), std::byte(2), std::byte(3)});

    const Message copy = message; // NOLINT(performance-unnecessary-copy-initialization)

    EXPECT_EQ(copy.Bytes().size(), 3u);
    EXPECT_EQ(copy.Bytes().data(), message.Bytes().data());
}

#ifndef _WIN32
bool IsOpen(intptr_t handle) {
    return fcntl(int(handle), F_GETFD) != -1;
}

class HandleTest : public ::testing::Test {
  protected:
    void SetUp() override {
        ASSERT_EQ(pipe(m_ends), 0);
    }

    void TearDown() override {
        ReleaseHandles({m_ends[0], m_ends[1]});
    }

    int m_ends[2] = {-1, -1};
};

TEST_F(HandleTest, CopiesAreIndependentOfTheOriginal) {
    const std::vector<intptr_t> copies = CopyHandles({m_ends[0], m_ends[1]});
    ASSERT_EQ(copies.size(), 2u);
    EXPECT_NE(copies[0], m_ends[0]);

    ReleaseHandles(copies);

    EXPECT_FALSE(IsOpen(copies[0]));
    EXPECT_TRUE(IsOpen(m_ends[0]));
}

TEST_F(HandleTest, AttachedHandlesStayWithTheCaller) {
    {
        Message message;
        message.Attach({m_ends[0]});
        EXPECT_EQ(message.Handles(), std::vector<intptr_t>{m_ends[0]});
    }

    EXPECT_TRUE(IsOpen(m_ends[0]));
}

TEST_F(HandleTest, AdoptedHandlesCloseWithTheLastCopy) {
    const intptr_t adopted = CopyHandle(m_ends[0]);
    std::optional<Message> message(std::in_place);
    message->Adopt({adopted});
    std::optional<Message> copy = message;

    message.reset();
    EXPECT_TRUE(IsOpen(adopted));

    copy.reset();
    EXPECT_FALSE(IsOpen(adopted));
}
#endif

} // namespace
} // namespace chrono_compute::util
