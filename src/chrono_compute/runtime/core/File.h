// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>

namespace chrono_compute {

struct SourceFile {
    std::string_view path;
    std::string_view text;
};

inline std::optional<std::string> ReadFile(const std::filesystem::path& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
        return std::nullopt;

    return std::string(std::istreambuf_iterator<char>(file), {});
}

inline std::filesystem::path FindFreeFile(const std::filesystem::path& wanted)
{
    std::filesystem::path path = wanted;
    for (int32_t number = 2; std::filesystem::exists(path); ++number)
    {
        const std::string name = wanted.stem().string() + "_" + std::to_string(number);
        path.replace_filename(name + wanted.extension().string());
    }
    return path;
}

}  // namespace chrono_compute
