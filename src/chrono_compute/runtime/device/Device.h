// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/backends/IFence.h"
#include "chrono_compute/runtime/device/KernelLoad.h"
#include "chrono_compute/runtime/device/MemoryReport.h"

namespace chrono_compute {

class Attachments;
struct DeviceState;
class Stream;

enum class Determinism {
    NotGuaranteed,
    RunToRun,
};

struct DeviceConfig {
    Determinism determinism = Determinism::NotGuaranteed;
    int32_t max_records_per_thread = 8;
    std::optional<size_t> memory_budget = std::nullopt;
};

class Device {
  public:
    const std::string& GetName() const;
    const std::string& GetAlias() const;
    BackendKind GetBackendKind() const;
    bool IsCpu() const;
    bool IsLost() const;
    bool SupportsRayTracing() const;
    bool SupportsHardwareTextures() const;
    bool IsOnSameGpu(const Device& other) const;
    bool SharesMemory(const Device& other) const;
    size_t GetTotalMemory() const;
    size_t GetFreeMemory() const;
    MemoryReport GetMemoryReport() const;
    void RequireMemory(size_t size) const;
    std::shared_ptr<const void> RecordMemory(size_t size) const;

    DeviceConfig GetConfig() const;
    void SetConfig(const DeviceConfig& config) const;

    Stream GetStream() const;
    void SetStream(const Stream& stream) const;

    IDevice& GetBackend() const;
    Attachments& GetAttachments() const;
    const IKernel& LoadKernel(const KernelCode& code) const;
    KernelLoad LoadKernels(const std::vector<KernelRequest>& requests) const;
    KernelProgress GetKernelProgress() const;

    void Synchronize() const;
    std::vector<FenceMark> MarkStreams() const;

    template <typename T>
    std::shared_ptr<T> AdoptResource(std::unique_ptr<T> resource) const
    {
        return std::shared_ptr<T>(resource.release(), [device = *this](T* released) {
            device.RetireResource(std::unique_ptr<T>(released));
        });
    }

    template <typename T>
    std::shared_ptr<T> AdoptResource(std::unique_ptr<T> resource, size_t memory_size) const
    {
        const auto retire = [device = *this, record = RecordMemory(memory_size)](T* released) {
            device.RetireResource(std::shared_ptr<const T>(released, [record](const T* unused) {
                delete unused;
            }));
        };
        return std::shared_ptr<T>(resource.release(), retire);
    }
    void RetireResource(std::shared_ptr<const void> resource) const;
    void ReleaseRetired() const;

    bool operator==(const Device& other) const;
    bool operator!=(const Device& other) const;

  private:
    friend class ScopedGpuZone;
    friend class Stream;
    friend Device GetDevice(const std::string& alias);
    friend Device RegisterDevice(const std::string& alias, std::unique_ptr<IDevice> backend);
    friend void Synchronize();

    explicit Device(std::shared_ptr<DeviceState> state);

    std::shared_ptr<DeviceState> m_state;
};

class ScopedDevice {
  public:
    explicit ScopedDevice(const Device& device);
    ~ScopedDevice();

    ScopedDevice(const ScopedDevice&) = delete;
    ScopedDevice& operator=(const ScopedDevice&) = delete;

  private:
    std::optional<std::string> m_previous_alias;
};

std::vector<Device> GetDevices();
Device GetDevice();
Device GetDevice(const std::string& alias);
Device RegisterDevice(const std::string& alias, std::unique_ptr<IDevice> backend);
void SetDevice(const Device& device);
void Synchronize();
void RequireSameDevice(const Device& expected, const Device& given);

}  // namespace chrono_compute
