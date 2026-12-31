// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <variant>
#include <vector>

#include "chrono_compute/runtime/backends/ICommandList.h"
#include "chrono_compute/runtime/backends/cpu/CpuKernel.h"
#include "chrono_compute/runtime/backends/cpu/CpuPool.h"
#include "chrono_compute/runtime/backends/cpu/CpuTimestamp.h"

namespace chrono_compute {

using CpuTask = std::function<void(CpuPool& pool)>;

struct CpuCopy {
    std::byte* target;
    const std::byte* source;
    size_t size;
};

struct CpuLaunch {
    const CpuKernel& kernel;
    std::array<uint32_t, 3> group_count;
    size_t parameters;
    const std::array<uint32_t, 3>* indirect_group_count;
};

struct CpuTimeRecord {
    CpuTimestamp& timestamp;
};

struct CpuCondition {
    const uint32_t* predicate;
    size_t end;
};

class CpuCommandList : public ICommandList {
  public:
    explicit CpuCommandList(QueueKind kind);

    bool IsEmpty() const override;
    void BeginLabel(const char* name) override;
    void EndLabel() override;

    void RunTask(CpuTask task);
    void Play(CpuPool& pool) const;

  private:
    using Step = std::variant<CpuCopy, CpuLaunch, CpuTimeRecord, CpuTask, CpuCondition>;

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

    void Play(const Step& step, CpuPool& pool) const;

    std::vector<Step> m_steps;
    std::vector<std::byte> m_parameters;
    size_t m_open_condition = 0;
};

}  // namespace chrono_compute
