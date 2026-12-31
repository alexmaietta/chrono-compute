// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/IndexedArray.h"
#include "chrono_compute/runtime/device/LaunchSize.h"
#include "chrono_compute/runtime/module/Module.h"
#include "chrono_compute/runtime/module/SpatialStructure.h"
#include "chrono_compute/runtime/texture/Texture.h"
#include "chrono_compute/runtime/types/DevicePointer.h"
#include "chrono_compute/runtime/types/KernelParameter.h"

namespace chrono_compute {

class Stream;

const Device& GetDevice(const HeldResource& resource);

class KernelArgument {
  public:
    KernelArgument(const AnyArray& array, std::vector<HeldResource> resources = {});
    KernelArgument(const IndexedArray& array);
    KernelArgument(const Texture1D& texture);
    KernelArgument(const Texture2D& texture);
    KernelArgument(const Texture3D& texture);
    KernelArgument(const TextureCube& texture);
    KernelArgument(const SpatialStructure& structure);

    template <typename T, std::enable_if_t<is_spatial_structure<T>, int> = 0>
    KernelArgument(const T& structure)
        : KernelArgument(SpatialStructure(structure))
    {
    }

    template <typename T, int N>
    KernelArgument(const Array<T, N>& array)
        : KernelArgument(static_cast<const AnyArray&>(array))
    {
    }

    template <typename T>
    KernelArgument(const DevicePointer<T>& pointer)
        : KernelArgument({ParameterKind::Pointer, dtype_for<T>}, &pointer, sizeof(pointer))
    {
    }

    template <typename T, typename = std::enable_if_t<std::is_trivially_copyable_v<T>>>
    KernelArgument(const T& value)
        : KernelArgument({ParameterKind::Value, dtype_for<T>}, &value, sizeof(value))
    {
    }

    template <typename T, typename = std::enable_if_t<std::is_trivially_copyable_v<T>>>
    KernelArgument(const T& value, std::vector<HeldResource> resources)
        : KernelArgument(
              {ParameterKind::Value, dtype_for<T>},
              &value,
              sizeof(value),
              std::move(resources)
          )
    {
    }

    KernelArgument(
        const ParameterType& type,
        const void* bytes,
        size_t size,
        std::vector<HeldResource> resources = {}
    );

    static KernelArgument PointTo(const AnyArray& array);

    const ParameterType& GetType() const;
    const std::vector<std::byte>& GetBytes() const;
    std::optional<std::reference_wrapper<const AnyArray>> FindArray() const;
    std::optional<std::reference_wrapper<const SpatialStructure>> FindStructure() const;
    const std::vector<HeldResource>& GetResources() const;
    std::vector<HeldResource> ListReachableResources() const;
    std::vector<Texture> GetTextures() const;
    std::optional<Device> GetDevice() const;
    uint32_t GetTexturePaths() const;

  private:
    using Source = std::variant<std::monostate, AnyArray, IndexedArray, SpatialStructure>;

    template <typename View>
    KernelArgument(ParameterKind kind, const View& view, const Texture& texture);

    ParameterType m_type;
    std::vector<std::byte> m_bytes;
    Source m_source;
    std::vector<HeldResource> m_resources;
    uint32_t m_texture_paths;
};

struct KernelLaunch {
    Kernel kernel;
    LaunchSize dim;
    std::vector<KernelArgument> arguments;
};

LaunchSize LimitLaunch(const LaunchSize& largest, const Array<int32_t>& count);
LaunchSize KeepCountForTape(const LaunchSize& size, const Stream& stream);

void Launch(
    const Kernel& kernel,
    const LaunchSize& dim,
    const std::vector<KernelArgument>& arguments,
    const Stream& stream
);

void LaunchTogether(const std::vector<KernelLaunch>& launches, const Stream& stream);

KernelLoad LoadKernels(const std::vector<Kernel>& kernels, const Device& device);

}  // namespace chrono_compute
