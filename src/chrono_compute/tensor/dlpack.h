// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

#include <dlpack/dlpack.h>
#include <fmt/format.h>

#include "chrono_compute/tensor/tensor.h"
#include "chrono_compute/tensor_export.h"

namespace chrono_compute::device {
class CommandQueue;
class Device;
} // namespace chrono_compute::device

namespace chrono_compute::tensor {

inline constexpr int64_t kUnorderedStream = -1;

struct ExportDesc {
    std::optional<int64_t> stream;
    std::optional<DLDevice> device;
};

enum class Access : uint32_t { Read, Write };

enum class CopyPolicy : uint32_t { Never, IfNeeded, Always };

struct ImportDesc {
    Access access = Access::Write;
    CopyPolicy copy = CopyPolicy::Never;
};

CHRONO_COMPUTE_TENSOR_API std::string_view DLDeviceTypeName(int32_t type);

CHRONO_COMPUTE_TENSOR_API DLDataType DLPackType(DType type);

CHRONO_COMPUTE_TENSOR_API DLDevice DLPackDevice(const Tensor& tensor);

CHRONO_COMPUTE_TENSOR_API DLManagedTensorVersioned*
ToDLPack(device::CommandQueue& queue, const Tensor& tensor, const ExportDesc& desc = {});

CHRONO_COMPUTE_TENSOR_API DLManagedTensorVersioned* ToDLPack(const Tensor& tensor,
                                                             const ExportDesc& desc = {});

CHRONO_COMPUTE_TENSOR_API Tensor FromDLPack(device::Device& device,
                                            DLManagedTensorVersioned* managed,
                                            const ImportDesc& desc = {});

CHRONO_COMPUTE_TENSOR_API Tensor FromDLPack(DLManagedTensorVersioned* managed,
                                            const ImportDesc& desc = {});

CHRONO_COMPUTE_TENSOR_API Tensor FromDLPack(device::Device& device, DLManagedTensor* managed,
                                            const ImportDesc& desc = {});

CHRONO_COMPUTE_TENSOR_API Tensor FromDLPack(DLManagedTensor* managed, const ImportDesc& desc = {});

} // namespace chrono_compute::tensor

template <> struct fmt::formatter<DLDevice> {
    constexpr auto parse(fmt::format_parse_context& context) {
        return context.begin();
    }

    auto format(const DLDevice& device, fmt::format_context& context) const {
        return fmt::format_to(context.out(), "{}:{}",
                              chrono_compute::tensor::DLDeviceTypeName(device.device_type),
                              device.device_id);
    }
};
