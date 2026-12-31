// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "chrono_compute/runtime/backends/ICommandList.h"
#include "chrono_compute/runtime/backends/KernelCode.h"
#include "chrono_compute/runtime/device/LaunchSize.h"
#include "chrono_compute/runtime/types/KernelParameter.h"

namespace chrono_compute {

struct GenericKernelSignature;
struct ModuleState;
class Device;
class KernelArgument;
class KernelLoad;
class Stream;

enum class KernelMode {
    Release,
    Debug,
};

KernelMode GetKernelMode();
void SetKernelMode(KernelMode mode);

class Kernel {
  public:
    const std::string& GetName() const;
    const std::array<uint32_t, 3>& GetBlockShape() const;
    bool IsGeneric() const;
    bool IsDifferentiable() const;
    const std::vector<std::string>& GetTypeParameters() const;
    const std::vector<KernelParameter>& GetParameters() const;
    const KernelCode& GetCode() const;
    std::vector<std::string> InferTypeArguments(
        const std::vector<ParameterType>& argument_types
    ) const;
    Kernel Specialize(const std::vector<std::string>& type_arguments) const;
    Kernel GetBackward() const;

  private:
    friend class Module;
    friend KernelLoad LoadKernels(const std::vector<Kernel>& kernels, const Device& device);
    friend void LaunchInOrder(
        const Kernel& kernel,
        const LaunchSize& size,
        const std::vector<KernelArgument>& arguments,
        DispatchOrder order,
        const Stream& stream
    );

    Kernel(std::shared_ptr<const ModuleState> module, size_t index);

    const GenericKernelSignature& RequireGeneric() const;
    std::optional<Kernel> FindDeterministicKernel() const;

    std::shared_ptr<const ModuleState> m_module;
    size_t m_index;
};

class Module {
  public:
    explicit Module(
        const std::string& source,
        std::vector<std::filesystem::path> include_directories = {},
        const std::string& name = "module",
        const std::vector<DataType>& structs = {}
    );

    const std::string& GetName() const;
    std::vector<Kernel> GetKernels() const;
    Kernel GetKernel(const std::string& name) const;

  private:
    std::shared_ptr<const ModuleState> m_state;
};

}  // namespace chrono_compute
