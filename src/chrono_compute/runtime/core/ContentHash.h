// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace chrono_compute {

class ContentHash {
  public:
    void Append(const void* data, size_t size)
    {
        constexpr uint64_t fnv_prime = 0x100000001b3ull;
        const auto* bytes = static_cast<const unsigned char*>(data);
        for (size_t index = 0; index < size; ++index)
        {
            m_value ^= bytes[index];
            m_value *= fnv_prime;
        }
    }

    void Append(std::string_view text)
    {
        const uint64_t size = text.size();
        Append(&size, sizeof(size));
        Append(text.data(), text.size());
    }

    uint64_t GetValue() const
    {
        return m_value;
    }

  private:
    static constexpr uint64_t fnv_offset_basis = 0xcbf29ce484222325ull;

    uint64_t m_value = fnv_offset_basis;
};

}  // namespace chrono_compute
