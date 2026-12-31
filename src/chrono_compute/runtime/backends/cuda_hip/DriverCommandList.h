// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <variant>
#include <vector>

#include "chrono_compute/runtime/backends/ICommandList.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverBuffer.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverContext.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverGraph.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverKernel.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverTimestamp.h"

namespace chrono_compute {

struct DriverCopy {
    uint64_t target;
    uint64_t source;
    size_t size;
};

struct DriverFill {
    uint64_t target;
    size_t size;
};

struct DriverLaunch {
    const DriverKernel& kernel;
    std::array<uint32_t, 3> group_count;
    std::optional<uint64_t> indirect_group_count;
    size_t parameters;
};

struct DriverTimeRecord {
    DriverTimestamp& timestamp;
};

struct DriverCondition {
    uint64_t predicate;
    size_t end;
};

using DriverCommand =
    std::variant<DriverCopy, DriverBoxCopy, DriverFill, DriverLaunch, DriverTimeRecord>;
using DriverStep = std::variant<DriverCommand, DriverCondition>;

struct DriverReplayRange {
    size_t first;
    size_t end;
    std::unique_ptr<DriverGraph> graph;
};

class DriverCommandList : public ICommandList {
  public:
    DriverCommandList(
        std::shared_ptr<const DriverContext> context,
        std::shared_ptr<DriverGraphSetters> graph_setters,
        QueueKind kind,
        CommandListUsage usage
    );

    bool IsEmpty() const override;
    void BeginLabel(const char* name) override;
    void EndLabel() override;

    void Submit(void* stream);

  private:
    void Record(const BufferCopy& copy) override;
    void Record(const BufferToTextureCopy& copy) override;
    void Record(const TextureToBufferCopy& copy) override;
    void Record(const TextureToTextureCopy& copy) override;
    void Record(const KernelDispatch& dispatch) override;
    void Record(const RenderPass& pass) override;
    void RecordClear(ITexture& texture) override;
    void RecordTimestamp(ITimestamp& timestamp) override;
    void RecordConditionBegin(const ConditionalPredicate& predicate) override;
    void RecordConditionEnd() override;

    bool FitsInGraph(size_t first, size_t end) const;
    void BuildReplay(void* stream);
    void AddReplayRange(size_t first, size_t end);
    std::unique_ptr<DriverGraph> BuildGraph(size_t first, size_t end) const;
    void Capture(const DriverCommand& command, DriverGraphCapture& capture) const;

    void Play(void* stream) const;
    void Play(const DriverCommand& command, void* stream) const;
    void Play(const DriverCopy& copy, void* stream) const;
    void Play(const DriverBoxCopy& copy, void* stream) const;
    void Play(const DriverFill& fill, void* stream) const;
    void Play(const DriverLaunch& launch, void* stream) const;
    void Play(const DriverTimeRecord& record, void* stream) const;
    bool IsMet(const DriverCondition& condition, void* stream) const;

    std::vector<void*> ListParameters(const DriverLaunch& launch) const;
    template <typename Value>
    Value ReadToHost(uint64_t source, void* stream) const;

    std::shared_ptr<const DriverContext> m_context;
    std::shared_ptr<DriverGraphSetters> m_graph_setters;
    CommandListUsage m_usage;
    std::vector<DriverStep> m_steps;
    std::vector<std::byte> m_parameters;
    std::vector<std::unique_ptr<DriverBuffer>> m_zeros;
    size_t m_open_condition = 0;
    std::once_flag m_replay_built;
    std::vector<DriverReplayRange> m_replay;
};

}  // namespace chrono_compute
