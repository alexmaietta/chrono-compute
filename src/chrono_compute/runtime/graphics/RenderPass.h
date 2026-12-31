// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#include "chrono_compute/runtime/backends/ICommandList.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/graphics/GraphicsPipeline.h"
#include "chrono_compute/runtime/texture/Texture.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute::graphics {

class RenderPass {
  public:
    explicit RenderPass(
        const Texture& target,
        const std::optional<Vec4>& clear_color = std::nullopt
    );

    template <typename Parameters>
    void Draw(
        const GraphicsPipeline& pipeline,
        const Parameters& parameters,
        uint32_t vertex_count,
        const std::optional<PixelRect>& scissor = std::nullopt
    )
    {
        static_assert(std::is_trivially_copyable_v<Parameters>);
        Add(pipeline, &parameters, sizeof(parameters), vertex_count, scissor);
    }

    void Render(const Stream& stream) const;

  private:
    struct RecordedDraw {
        GraphicsPipeline pipeline;
        size_t first_parameter;
        size_t parameter_size;
        uint32_t vertex_count;
        std::optional<PixelRect> scissor;
    };

    void Add(
        const GraphicsPipeline& pipeline,
        const void* parameters,
        size_t parameter_size,
        uint32_t vertex_count,
        const std::optional<PixelRect>& scissor
    );

    Texture m_target;
    std::optional<Vec4> m_clear_color;
    std::vector<RecordedDraw> m_draws;
    std::vector<std::byte> m_parameters;
};

}  // namespace chrono_compute::graphics
