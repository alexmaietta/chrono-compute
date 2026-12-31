// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>

#include "chrono_compute/runtime/backends/IBuffer.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverContext.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverEvent.h"

namespace chrono_compute {

class DriverExternalBuffer : public IBuffer {
  public:
    DriverExternalBuffer(uint64_t address, size_t size, std::shared_ptr<const void> owner);

    size_t GetSize() const override;
    uint64_t GetDeviceAddress() const override;

    SharedMemory ShareMemory() const override;

    void Write(size_t offset, const void* data, size_t size) override;
    void Read(size_t offset, void* data, size_t size) const override;

  private:
    uint64_t m_address;
    size_t m_size;
    std::shared_ptr<const void> m_owner;
};

class DriverMappedBlock {
  public:
    DriverMappedBlock(std::shared_ptr<const DriverContext> context, SharedBlock& block);
    ~DriverMappedBlock();

    DriverMappedBlock(const DriverMappedBlock&) = delete;
    DriverMappedBlock& operator=(const DriverMappedBlock&) = delete;

    uint64_t GetAddress() const;

  private:
    void Import(SharedBlock& block);
    void Map(size_t size);

    std::shared_ptr<const DriverContext> m_context;
    void* m_import = nullptr;
    uint64_t m_address = 0;
};

class DriverReleaseQueue {
  public:
    explicit DriverReleaseQueue(std::shared_ptr<const DriverContext> context);
    ~DriverReleaseQueue();

    DriverReleaseQueue(const DriverReleaseQueue&) = delete;
    DriverReleaseQueue& operator=(const DriverReleaseQueue&) = delete;

    void Hold(std::shared_ptr<const void> resource) noexcept;
    void ReleaseCompleted();
    void Synchronize();

  private:
    struct Release {
        std::unique_ptr<DriverEvent> event;
        std::shared_ptr<const void> resource;
    };

    std::shared_ptr<const DriverContext> m_context;
    std::mutex m_mutex;
    std::deque<Release> m_pending;
};

class DriverMappedMemory {
  public:
    DriverMappedMemory(
        std::shared_ptr<const DriverContext> context,
        std::shared_ptr<DriverReleaseQueue> releases,
        std::shared_ptr<const IBuffer> buffer
    );
    DriverMappedMemory(std::shared_ptr<const DriverContext> context, uint64_t address);
    ~DriverMappedMemory();

    DriverMappedMemory(const DriverMappedMemory&) = delete;
    DriverMappedMemory& operator=(const DriverMappedMemory&) = delete;

    int GetOrdinal() const;
    uint64_t GetAddress() const;
    void CopyFrom(uint64_t source, size_t size, void* stream) const;

  private:
    std::shared_ptr<const DriverContext> m_context;
    std::shared_ptr<DriverReleaseQueue> m_releases;
    std::shared_ptr<const IBuffer> m_buffer;
    uint64_t m_address;
};

}  // namespace chrono_compute
