// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "chrono_compute/runtime/backends/cuda_hip/DriverContext.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverKernel.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverModule.h"

namespace chrono_compute {

class DriverGraphSetters {
  public:
    explicit DriverGraphSetters(std::shared_ptr<const DriverContext> context);

    void* Load(const char* name);

  private:
    std::shared_ptr<const DriverContext> m_context;
    std::mutex m_mutex;
    std::map<std::string, DriverModule> m_modules;
};

class DriverGraph {
  public:
    DriverGraph(std::shared_ptr<const DriverContext> context, void* recorded);

    void Upload(void* stream);
    void Launch(void* stream);

  private:
    std::shared_ptr<const DriverContext> m_context;
    std::shared_ptr<void> m_recorded;
    std::shared_ptr<void> m_instance;
    std::mutex m_mutex;
};

class DriverGraphCapture {
  public:
    DriverGraphCapture(std::shared_ptr<const DriverContext> context, DriverGraphSetters& setters);
    ~DriverGraphCapture();

    DriverGraphCapture(const DriverGraphCapture&) = delete;
    DriverGraphCapture& operator=(const DriverGraphCapture&) = delete;

    void* GetStream() const;

    void BeginCondition(uint64_t predicate);
    void EndCondition();
    void LaunchIndirect(
        const DriverKernel& kernel,
        const std::array<uint32_t, 3>& largest_group_count,
        uint64_t group_count,
        void** parameters
    );
    std::unique_ptr<DriverGraph> End();

  private:
    void LaunchSetter(const char* name, void** parameters);
    uint64_t CreateCondition() const;
    void* AddConditionalNode(uint64_t condition) const;

    std::shared_ptr<const DriverContext> m_context;
    DriverGraphSetters& m_setters;
    std::shared_ptr<void> m_stream;
    std::shared_ptr<void> m_body_stream;
    bool m_is_open = false;
    bool m_is_in_body = false;
};

}  // namespace chrono_compute
