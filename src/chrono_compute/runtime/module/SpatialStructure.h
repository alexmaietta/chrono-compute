// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/device/Device.h"

namespace chrono_compute {

struct StructureContents {
    std::vector<AnyArray> arrays;
    std::vector<uint64_t> revisions;
};

template <typename T, typename = void>
inline constexpr bool is_spatial_structure = false;

template <typename T>
inline constexpr bool is_spatial_structure<
    T,
    std::enable_if_t<
        std::is_same_v<decltype(std::declval<const T&>().ListContents()), StructureContents>>> =
    true;

class SpatialStructure {
  public:
    template <typename T, std::enable_if_t<is_spatial_structure<T>, int> = 0>
    SpatialStructure(const T& structure)
        : m_structure(std::make_shared<const Holder<T>>(structure))
    {
    }

    uint64_t GetId() const;
    const Device& GetDevice() const;
    StructureContents ListContents() const;

  private:
    class IHolder {
      public:
        virtual ~IHolder() = default;

        virtual uint64_t GetId() const = 0;
        virtual const Device& GetDevice() const = 0;
        virtual StructureContents ListContents() const = 0;
    };

    template <typename T>
    class Holder final : public IHolder {
      public:
        explicit Holder(const T& structure)
            : m_structure(structure)
        {
        }

        uint64_t GetId() const override
        {
            return m_structure.GetId();
        }

        const Device& GetDevice() const override
        {
            return m_structure.GetDevice();
        }

        StructureContents ListContents() const override
        {
            return m_structure.ListContents();
        }

      private:
        T m_structure;
    };

    std::shared_ptr<const IHolder> m_structure;
};

struct StructureVersion {
    std::vector<uint64_t> revisions;
    std::vector<uint64_t> array_addresses;

    bool operator==(const StructureVersion& other) const;
};

StructureVersion GetVersion(const SpatialStructure& structure);
std::vector<AnyArray> ListGradArrays(const SpatialStructure& structure);

}  // namespace chrono_compute
