// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/text.h"

#include <algorithm>
#include <cctype>

#include <fmt/format.h>

namespace chrono_compute::util {
namespace {

constexpr uint64_t kFnvOffsetBasis = 0xcbf29ce484222325ull;
constexpr uint64_t kFnvPrime = 0x100000001b3ull;

} // namespace

std::string FormatCount(uint64_t count, std::string_view noun) {
    return fmt::format("{} {}{}", count, noun, count == 1 ? "" : "s");
}

std::string Lowercase(std::string_view text) {
    std::string lower(text);
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    return lower;
}

std::string Join(const std::vector<std::string>& parts, std::string_view separator) {
    std::string joined;
    for (const std::string& part : parts) {
        if (!joined.empty()) {
            joined += separator;
        }
        joined += part;
    }
    return joined;
}

std::vector<std::string_view> Split(std::string_view text, char separator) {
    std::vector<std::string_view> parts;
    size_t start = 0;
    for (size_t end = text.find(separator); end != std::string_view::npos;
         end = text.find(separator, start)) {
        parts.push_back(text.substr(start, end - start));
        start = end + 1;
    }
    parts.push_back(text.substr(start));
    return parts;
}

std::pair<std::string_view, std::string_view> SplitLast(std::string_view text, char separator) {
    const size_t at = text.rfind(separator);
    if (at == std::string_view::npos) {
        return {std::string_view(), text};
    }
    return {text.substr(0, at), text.substr(at + 1)};
}

bool IsIdentifier(std::string_view text) {
    const auto isLetter = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
    };
    const auto isLetterOrDigit = [&](char c) { return isLetter(c) || (c >= '0' && c <= '9'); };

    return !text.empty() && isLetter(text[0]) &&
           std::all_of(text.begin() + 1, text.end(), isLetterOrDigit);
}

std::string Digest(std::string_view bytes) {
    uint64_t hash = kFnvOffsetBasis;
    for (const char byte : bytes) {
        hash = (hash ^ uint8_t(byte)) * kFnvPrime;
    }
    return fmt::format("{:016x}", hash);
}

} // namespace chrono_compute::util
