// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/graphics/RenderPass.h"

#include <array>

namespace chrono_compute::graphics {

RenderPass::RenderPass(const Texture& target, const std::optional<Vec4>& clear_color)
    : m_target(target),
      m_clear_color(clear_color)
{
}

void RenderPass::Render(const Stream& stream) const
{
    RequireSameDevice(m_target.GetDevice(), stream.GetDevice());

    std::optional<std::array<float, 4>> clear_color;
    if (m_clear_color)
        clear_color = {m_clear_color->x, m_clear_color->y, m_clear_color->z, m_clear_color->w};

    chrono_compute::RenderPass pass = {m_target.GetBackend(), clear_color, {}};
    pass.draws.reserve(m_draws.size());
    for (const RecordedDraw& draw : m_draws)
        pass.draws.push_back(
            {*draw.pipeline.m_pipeline,
             m_parameters.data() + draw.first_parameter,
             draw.parameter_size,
             draw.vertex_count,
             draw.scissor}
        );
    stream.GetCommandList()->Render(pass);
}

void RenderPass::Add(
    const GraphicsPipeline& pipeline,
    const void* parameters,
    size_t parameter_size,
    uint32_t vertex_count,
    const std::optional<PixelRect>& scissor
)
{
    RequireSameDevice(m_target.GetDevice(), pipeline.GetDevice());

    const std::byte* const bytes = static_cast<const std::byte*>(parameters);
    m_draws.push_back({pipeline, m_parameters.size(), parameter_size, vertex_count, scissor});
    m_parameters.insert(m_parameters.end(), bytes, bytes + parameter_size);
}

}  // namespace chrono_compute::graphics
