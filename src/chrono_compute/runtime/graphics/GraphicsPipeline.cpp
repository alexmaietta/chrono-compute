// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/graphics/GraphicsPipeline.h"

namespace chrono_compute::graphics {

GraphicsPipeline::GraphicsPipeline(
    const Device& device,
    const KernelCode& vertex,
    const KernelCode& fragment,
    const GraphicsPipelineOptions& options
)
    : m_device(device),
      m_pipeline(device.AdoptResource(device.GetBackend().CreateGraphicsPipeline(
          {vertex, fragment, options.target_format, options.blend_mode}
      )))
{
}

const Device& GraphicsPipeline::GetDevice() const
{
    return m_device;
}

TextureFormat GraphicsPipeline::GetTargetFormat() const
{
    return m_pipeline->GetTargetFormat();
}

}  // namespace chrono_compute::graphics
