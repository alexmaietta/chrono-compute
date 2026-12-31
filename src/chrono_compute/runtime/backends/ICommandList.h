// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/backends/IBuffer.h"
#include "chrono_compute/runtime/backends/IGraphicsPipeline.h"
#include "chrono_compute/runtime/backends/IKernel.h"
#include "chrono_compute/runtime/backends/IQueue.h"
#include "chrono_compute/runtime/backends/ITexture.h"
#include "chrono_compute/runtime/backends/ITimestamp.h"

namespace chrono_compute {

enum class CommandListUsage { Once, Replay };

struct BufferCopy {
    const IBuffer& source;
    size_t source_offset;
    IBuffer& target;
    size_t target_offset;
    size_t size;
};

struct BufferToTextureCopy {
    const IBuffer& source;
    size_t source_offset;
    ITexture& target;
    TextureRegion region;
};

struct TextureToBufferCopy {
    const ITexture& source;
    TextureRegion region;
    IBuffer& target;
    size_t target_offset;
};

struct TextureToTextureCopy {
    const ITexture& source;
    ITexture& target;
};

struct IndirectGroupCount {
    const IBuffer& buffer;
    size_t offset;
};

enum class DispatchOrder { AfterPrevious, WithPrevious };

struct KernelDispatch {
    const IKernel& kernel;
    const void* parameters;
    size_t parameter_size;
    std::array<uint32_t, 3> group_count;
    std::optional<IndirectGroupCount> indirect_group_count = std::nullopt;
    DispatchOrder order = DispatchOrder::AfterPrevious;
};

struct PixelRect {
    uint32_t x;
    uint32_t y;
    uint32_t width;
    uint32_t height;
};

struct Draw {
    const IGraphicsPipeline& pipeline;
    const void* parameters;
    size_t parameter_size;
    uint32_t vertex_count;
    std::optional<PixelRect> scissor = std::nullopt;
};

struct RenderPass {
    ITexture& target;
    std::optional<std::array<float, 4>> clear_color;
    std::vector<Draw> draws;
};

struct ConditionalPredicate {
    const IBuffer& buffer;
    size_t offset;
};

class ICommandList {
  public:
    explicit ICommandList(QueueKind kind);
    virtual ~ICommandList() = default;

    virtual bool IsEmpty() const = 0;

    void CopyBuffer(const BufferCopy& copy);
    void CopyBufferToTexture(const BufferToTextureCopy& copy);
    void CopyTextureToBuffer(const TextureToBufferCopy& copy);
    void CopyTextureToTexture(const TextureToTextureCopy& copy);
    void ClearTexture(ITexture& texture);
    void Dispatch(const KernelDispatch& dispatch);
    void Render(const RenderPass& pass);
    void WriteTimestamp(ITimestamp& timestamp);
    void BeginConditionalDispatch(const ConditionalPredicate& predicate);
    void EndConditionalDispatch();
    virtual void BeginLabel(const char* name) = 0;
    virtual void EndLabel() = 0;

    void RequireUngated(const char* command) const;
    void RequireKernelQueue(const char* command) const;
    void RequireGraphicsQueue(const char* command) const;
    void RequireClosable() const;

  private:
    virtual void Record(const BufferCopy& copy) = 0;
    virtual void Record(const BufferToTextureCopy& copy) = 0;
    virtual void Record(const TextureToBufferCopy& copy) = 0;
    virtual void Record(const TextureToTextureCopy& copy) = 0;
    virtual void Record(const KernelDispatch& dispatch) = 0;
    virtual void Record(const RenderPass& pass) = 0;
    virtual void RecordClear(ITexture& texture) = 0;
    virtual void RecordTimestamp(ITimestamp& timestamp) = 0;
    virtual void RecordConditionBegin(const ConditionalPredicate& predicate) = 0;
    virtual void RecordConditionEnd() = 0;

    QueueKind m_kind;
    bool m_is_conditional = false;
};

}  // namespace chrono_compute
