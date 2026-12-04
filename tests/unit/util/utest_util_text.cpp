// SPDX-License-Identifier: BSD-3-Clause
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/util/text.h"

namespace chrono_compute::util {
namespace {

using Parts = std::vector<std::string_view>;
using Halves = std::pair<std::string_view, std::string_view>;

TEST(TextTest, FormatsCountsWithPluralNouns) {
    EXPECT_EQ(FormatCount(1, "device"), "1 device");
    EXPECT_EQ(FormatCount(0, "device"), "0 devices");
    EXPECT_EQ(FormatCount(3, "device"), "3 devices");
}

TEST(TextTest, LowercasesOnlyAsciiLetters) {
    EXPECT_EQ(Lowercase("NVIDIA GeForce RTX 5070"), "nvidia geforce rtx 5070");
    EXPECT_EQ(Lowercase("caf\xc3\x89"), "caf\xc3\x89");
    EXPECT_EQ(Lowercase(""), "");
}

TEST(TextTest, JoinsWithASeparator) {
    EXPECT_EQ(Join({}), "");
    EXPECT_EQ(Join({"a"}), "a");
    EXPECT_EQ(Join({"a", "b", "c"}), "a, b, c");
    EXPECT_EQ(Join({"a", "b"}, " | "), "a | b");
}

TEST(TextTest, SplitsAtEverySeparator) {
    EXPECT_EQ(Split("", '/'), (Parts{""}));
    EXPECT_EQ(Split("abc", '/'), (Parts{"abc"}));
    EXPECT_EQ(Split("a/b/c", '/'), (Parts{"a", "b", "c"}));
    EXPECT_EQ(Split("/a//b/", '/'), (Parts{"", "a", "", "b", ""}));
}

TEST(TextTest, SplitsAtTheLastSeparator) {
    EXPECT_EQ(SplitLast("abc", '/'), (Halves{"", "abc"}));
    EXPECT_EQ(SplitLast("/a/b/c", '/'), (Halves{"/a/b", "c"}));
    EXPECT_EQ(SplitLast("/a", '/'), (Halves{"", "a"}));
    EXPECT_EQ(SplitLast("a/", '/'), (Halves{"a", ""}));
}

TEST(TextTest, IdentifiersStartWithALetterOrUnderscore) {
    EXPECT_TRUE(IsIdentifier("Robot"));
    EXPECT_TRUE(IsIdentifier("robot"));
    EXPECT_TRUE(IsIdentifier("_private2"));
    EXPECT_TRUE(IsIdentifier("Z9_z"));

    EXPECT_FALSE(IsIdentifier(""));
    EXPECT_FALSE(IsIdentifier("2fast"));
    EXPECT_FALSE(IsIdentifier("b-c"));
    EXPECT_FALSE(IsIdentifier("a b"));
    EXPECT_FALSE(IsIdentifier("caf\xc3\xa9"));
    EXPECT_FALSE(IsIdentifier("{"));
    EXPECT_FALSE(IsIdentifier("a{"));
    EXPECT_FALSE(IsIdentifier("a:"));
}

TEST(TextTest, DigestsAreStableHexFnv1a) {
    EXPECT_EQ(Digest(""), "cbf29ce484222325");
    EXPECT_EQ(Digest("a"), "af63dc4c8601ec8c");
    EXPECT_EQ(Digest(std::string_view("\xff", 1)), "af64724c8602eb6e");
    EXPECT_NE(Digest("kernel a"), Digest("kernel b"));
}

} // namespace
} // namespace chrono_compute::util
