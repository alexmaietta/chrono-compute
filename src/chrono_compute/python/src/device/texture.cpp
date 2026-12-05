// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/memory/texture.h"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>

#include "bindings.h"
#include "chrono_compute/device/device.h"
#include "chrono_compute/nanobind/casters.h"

namespace chrono_compute::python {

using namespace nb::literals;

namespace {

void BindFormats(nb::module_& module) {
    nb::enum_<device::Format>(module, "Format")
        .value("R8_UNORM", device::Format::R8Unorm)
        .value("R8_SNORM", device::Format::R8Snorm)
        .value("R8_UINT", device::Format::R8Uint)
        .value("R8_SINT", device::Format::R8Sint)
        .value("RG8_UNORM", device::Format::Rg8Unorm)
        .value("RG8_SNORM", device::Format::Rg8Snorm)
        .value("RG8_UINT", device::Format::Rg8Uint)
        .value("RG8_SINT", device::Format::Rg8Sint)
        .value("RGBA8_UNORM", device::Format::Rgba8Unorm)
        .value("RGBA8_SNORM", device::Format::Rgba8Snorm)
        .value("RGBA8_UINT", device::Format::Rgba8Uint)
        .value("RGBA8_SINT", device::Format::Rgba8Sint)
        .value("RGBA8_SRGB", device::Format::Rgba8Srgb)
        .value("R16_UNORM", device::Format::R16Unorm)
        .value("R16_SNORM", device::Format::R16Snorm)
        .value("R16_UINT", device::Format::R16Uint)
        .value("R16_SINT", device::Format::R16Sint)
        .value("R16_FLOAT", device::Format::R16Float)
        .value("RG16_UNORM", device::Format::Rg16Unorm)
        .value("RG16_SNORM", device::Format::Rg16Snorm)
        .value("RG16_UINT", device::Format::Rg16Uint)
        .value("RG16_SINT", device::Format::Rg16Sint)
        .value("RG16_FLOAT", device::Format::Rg16Float)
        .value("RGBA16_UNORM", device::Format::Rgba16Unorm)
        .value("RGBA16_SNORM", device::Format::Rgba16Snorm)
        .value("RGBA16_UINT", device::Format::Rgba16Uint)
        .value("RGBA16_SINT", device::Format::Rgba16Sint)
        .value("RGBA16_FLOAT", device::Format::Rgba16Float)
        .value("BGRA8_UNORM", device::Format::Bgra8Unorm)
        .value("BGRA8_SRGB", device::Format::Bgra8Srgb)
        .value("R32_UINT", device::Format::R32Uint)
        .value("R32_SINT", device::Format::R32Sint)
        .value("R32_FLOAT", device::Format::R32Float)
        .value("RG32_UINT", device::Format::Rg32Uint)
        .value("RG32_SINT", device::Format::Rg32Sint)
        .value("RG32_FLOAT", device::Format::Rg32Float)
        .value("RGBA32_UINT", device::Format::Rgba32Uint)
        .value("RGBA32_SINT", device::Format::Rgba32Sint)
        .value("RGBA32_FLOAT", device::Format::Rgba32Float)
        .value("RGB10_A2_UNORM", device::Format::Rgb10A2Unorm)
        .value("RGB10_A2_UINT", device::Format::Rgb10A2Uint)
        .value("RG11_B10_FLOAT", device::Format::Rg11B10Float)
        .value("RGB9_E5_FLOAT", device::Format::Rgb9E5Float)
        .value("D16_UNORM", device::Format::D16Unorm)
        .value("D32_FLOAT", device::Format::D32Float)
        .value("D24_UNORM_S8_UINT", device::Format::D24UnormS8Uint)
        .value("D32_FLOAT_S8_UINT", device::Format::D32FloatS8Uint)
        .value("BC1_UNORM", device::Format::Bc1Unorm)
        .value("BC1_SRGB", device::Format::Bc1Srgb)
        .value("BC2_UNORM", device::Format::Bc2Unorm)
        .value("BC2_SRGB", device::Format::Bc2Srgb)
        .value("BC3_UNORM", device::Format::Bc3Unorm)
        .value("BC3_SRGB", device::Format::Bc3Srgb)
        .value("BC4_UNORM", device::Format::Bc4Unorm)
        .value("BC4_SNORM", device::Format::Bc4Snorm)
        .value("BC5_UNORM", device::Format::Bc5Unorm)
        .value("BC5_SNORM", device::Format::Bc5Snorm)
        .value("BC6H_UFLOAT", device::Format::Bc6hUfloat)
        .value("BC6H_SFLOAT", device::Format::Bc6hSfloat)
        .value("BC7_UNORM", device::Format::Bc7Unorm)
        .value("BC7_SRGB", device::Format::Bc7Srgb)
        .value("ETC2_RGB8_UNORM", device::Format::Etc2Rgb8Unorm)
        .value("ETC2_RGB8_SRGB", device::Format::Etc2Rgb8Srgb)
        .value("ETC2_RGB8_A1_UNORM", device::Format::Etc2Rgb8A1Unorm)
        .value("ETC2_RGB8_A1_SRGB", device::Format::Etc2Rgb8A1Srgb)
        .value("ETC2_RGBA8_UNORM", device::Format::Etc2Rgba8Unorm)
        .value("ETC2_RGBA8_SRGB", device::Format::Etc2Rgba8Srgb)
        .value("EAC_R11_UNORM", device::Format::EacR11Unorm)
        .value("EAC_R11_SNORM", device::Format::EacR11Snorm)
        .value("EAC_RG11_UNORM", device::Format::EacRg11Unorm)
        .value("EAC_RG11_SNORM", device::Format::EacRg11Snorm)
        .value("ASTC4X4_UNORM", device::Format::Astc4x4Unorm)
        .value("ASTC4X4_SRGB", device::Format::Astc4x4Srgb)
        .value("ASTC5X4_UNORM", device::Format::Astc5x4Unorm)
        .value("ASTC5X4_SRGB", device::Format::Astc5x4Srgb)
        .value("ASTC5X5_UNORM", device::Format::Astc5x5Unorm)
        .value("ASTC5X5_SRGB", device::Format::Astc5x5Srgb)
        .value("ASTC6X5_UNORM", device::Format::Astc6x5Unorm)
        .value("ASTC6X5_SRGB", device::Format::Astc6x5Srgb)
        .value("ASTC6X6_UNORM", device::Format::Astc6x6Unorm)
        .value("ASTC6X6_SRGB", device::Format::Astc6x6Srgb)
        .value("ASTC8X5_UNORM", device::Format::Astc8x5Unorm)
        .value("ASTC8X5_SRGB", device::Format::Astc8x5Srgb)
        .value("ASTC8X6_UNORM", device::Format::Astc8x6Unorm)
        .value("ASTC8X6_SRGB", device::Format::Astc8x6Srgb)
        .value("ASTC8X8_UNORM", device::Format::Astc8x8Unorm)
        .value("ASTC8X8_SRGB", device::Format::Astc8x8Srgb)
        .value("ASTC10X5_UNORM", device::Format::Astc10x5Unorm)
        .value("ASTC10X5_SRGB", device::Format::Astc10x5Srgb)
        .value("ASTC10X6_UNORM", device::Format::Astc10x6Unorm)
        .value("ASTC10X6_SRGB", device::Format::Astc10x6Srgb)
        .value("ASTC10X8_UNORM", device::Format::Astc10x8Unorm)
        .value("ASTC10X8_SRGB", device::Format::Astc10x8Srgb)
        .value("ASTC10X10_UNORM", device::Format::Astc10x10Unorm)
        .value("ASTC10X10_SRGB", device::Format::Astc10x10Srgb)
        .value("ASTC12X10_UNORM", device::Format::Astc12x10Unorm)
        .value("ASTC12X10_SRGB", device::Format::Astc12x10Srgb)
        .value("ASTC12X12_UNORM", device::Format::Astc12x12Unorm)
        .value("ASTC12X12_SRGB", device::Format::Astc12x12Srgb);

    nb::enum_<device::FormatEncoding>(module, "FormatEncoding")
        .value("UNORM", device::FormatEncoding::Unorm)
        .value("SNORM", device::FormatEncoding::Snorm)
        .value("UINT", device::FormatEncoding::Uint)
        .value("SINT", device::FormatEncoding::Sint)
        .value("FLOAT", device::FormatEncoding::Float)
        .value("DEPTH", device::FormatEncoding::Depth)
        .value("DEPTH_STENCIL", device::FormatEncoding::DepthStencil);

    nb::class_<device::FormatInfo>(module, "FormatInfo")
        .def(nb::init<>())
        .def_rw("block_width", &device::FormatInfo::blockWidth)
        .def_rw("block_height", &device::FormatInfo::blockHeight)
        .def_rw("block_depth", &device::FormatInfo::blockDepth)
        .def_rw("bytes_per_block", &device::FormatInfo::bytesPerBlock)
        .def_rw("channels", &device::FormatInfo::channels)
        .def_rw("encoding", &device::FormatInfo::encoding)
        .def_rw("srgb", &device::FormatInfo::srgb)
        .def_rw("compressed", &device::FormatInfo::compressed);

    module.def("describe_format", &device::DescribeFormat, "format"_a);
    module.def("format_name", &device::FormatName, "format"_a);
}

void BindTextureDescriptions(nb::module_& module) {
    nb::enum_<device::TextureType>(module, "TextureType")
        .value("TEXTURE1D", device::TextureType::Texture1D)
        .value("TEXTURE1D_ARRAY", device::TextureType::Texture1DArray)
        .value("TEXTURE2D", device::TextureType::Texture2D)
        .value("TEXTURE2D_ARRAY", device::TextureType::Texture2DArray)
        .value("TEXTURE3D", device::TextureType::Texture3D)
        .value("CUBE", device::TextureType::Cube)
        .value("CUBE_ARRAY", device::TextureType::CubeArray);

    nb::enum_<device::TextureUsage>(module, "TextureUsage", nb::is_flag())
        .value("NONE", device::TextureUsage::None)
        .value("SAMPLED", device::TextureUsage::Sampled)
        .value("STORAGE", device::TextureUsage::Storage)
        .value("RENDER_TARGET", device::TextureUsage::RenderTarget)
        .value("DEPTH_STENCIL", device::TextureUsage::DepthStencil)
        .value("COPY_SOURCE", device::TextureUsage::CopySource)
        .value("COPY_DESTINATION", device::TextureUsage::CopyDestination)
        .value("EXPORTABLE", device::TextureUsage::Exportable);

    module.attr("ALL_LEVELS") = device::kAllLevels;
    module.attr("ALL_LAYERS") = device::kAllLayers;

    nb::enum_<device::TextureAspect>(module, "TextureAspect")
        .value("ALL", device::TextureAspect::All)
        .value("DEPTH", device::TextureAspect::Depth)
        .value("STENCIL", device::TextureAspect::Stencil);

    nb::class_<device::TextureExtent>(module, "TextureExtent")
        .def(nb::init<>())
        .def(
            "__init__",
            [](device::TextureExtent* extent, uint32_t width, uint32_t height, uint32_t depth) {
                new (extent) device::TextureExtent{width, height, depth};
            },
            "width"_a, "height"_a = 1, "depth"_a = 1)
        .def_rw("width", &device::TextureExtent::width)
        .def_rw("height", &device::TextureExtent::height)
        .def_rw("depth", &device::TextureExtent::depth);

    nb::class_<device::TextureOffset>(module, "TextureOffset")
        .def(nb::init<>())
        .def(
            "__init__",
            [](device::TextureOffset* offset, uint32_t x, uint32_t y, uint32_t z) {
                new (offset) device::TextureOffset{x, y, z};
            },
            "x"_a, "y"_a = 0, "z"_a = 0)
        .def_rw("x", &device::TextureOffset::x)
        .def_rw("y", &device::TextureOffset::y)
        .def_rw("z", &device::TextureOffset::z);

    nb::class_<device::TextureDesc>(module, "TextureDesc")
        .def(nb::init<>())
        .def_rw("format", &device::TextureDesc::format)
        .def_rw("type", &device::TextureDesc::type)
        .def_rw("size", &device::TextureDesc::size)
        .def_rw("usage", &device::TextureDesc::usage)
        .def_rw("levels", &device::TextureDesc::levels)
        .def_rw("layers", &device::TextureDesc::layers)
        .def_rw("samples", &device::TextureDesc::samples)
        .def_rw("label", &device::TextureDesc::label);

    nb::class_<device::TextureRegion>(module, "TextureRegion")
        .def(nb::init<>())
        .def_rw("level", &device::TextureRegion::level)
        .def_rw("first_layer", &device::TextureRegion::firstLayer)
        .def_rw("layers", &device::TextureRegion::layers)
        .def_rw("offset", &device::TextureRegion::offset)
        .def_rw("size", &device::TextureRegion::size);

    nb::class_<device::TextureView>(module, "TextureView")
        .def(nb::init<>())
        .def_rw("first_level", &device::TextureView::firstLevel)
        .def_rw("levels", &device::TextureView::levels)
        .def_rw("first_layer", &device::TextureView::firstLayer)
        .def_rw("layers", &device::TextureView::layers)
        .def_rw("format", &device::TextureView::format)
        .def_rw("aspect", &device::TextureView::aspect);
}

void BindSamplers(nb::module_& module) {
    nb::enum_<device::Filter>(module, "Filter")
        .value("NEAREST", device::Filter::Nearest)
        .value("LINEAR", device::Filter::Linear);

    nb::enum_<device::AddressMode>(module, "AddressMode")
        .value("REPEAT", device::AddressMode::Repeat)
        .value("MIRRORED_REPEAT", device::AddressMode::MirroredRepeat)
        .value("CLAMP_TO_EDGE", device::AddressMode::ClampToEdge)
        .value("CLAMP_TO_BORDER", device::AddressMode::ClampToBorder);

    nb::enum_<device::CompareOp>(module, "CompareOp")
        .value("NEVER", device::CompareOp::Never)
        .value("LESS", device::CompareOp::Less)
        .value("EQUAL", device::CompareOp::Equal)
        .value("LESS_OR_EQUAL", device::CompareOp::LessOrEqual)
        .value("GREATER", device::CompareOp::Greater)
        .value("NOT_EQUAL", device::CompareOp::NotEqual)
        .value("GREATER_OR_EQUAL", device::CompareOp::GreaterOrEqual)
        .value("ALWAYS", device::CompareOp::Always);

    nb::enum_<device::Reduction>(module, "Reduction")
        .value("AVERAGE", device::Reduction::Average)
        .value("MINIMUM", device::Reduction::Minimum)
        .value("MAXIMUM", device::Reduction::Maximum);

    nb::enum_<device::BorderColor>(module, "BorderColor")
        .value("TRANSPARENT_BLACK", device::BorderColor::TransparentBlack)
        .value("OPAQUE_BLACK", device::BorderColor::OpaqueBlack)
        .value("OPAQUE_WHITE", device::BorderColor::OpaqueWhite);

    module.attr("NO_LOD_CLAMP") = device::kNoLodClamp;

    nb::class_<device::SamplerDesc>(module, "SamplerDesc")
        .def(nb::init<>())
        .def_rw("min_filter", &device::SamplerDesc::minFilter)
        .def_rw("mag_filter", &device::SamplerDesc::magFilter)
        .def_rw("mip_filter", &device::SamplerDesc::mipFilter)
        .def_rw("address_u", &device::SamplerDesc::addressU)
        .def_rw("address_v", &device::SamplerDesc::addressV)
        .def_rw("address_w", &device::SamplerDesc::addressW)
        .def_rw("max_anisotropy", &device::SamplerDesc::maxAnisotropy)
        .def_rw("min_lod", &device::SamplerDesc::minLod)
        .def_rw("max_lod", &device::SamplerDesc::maxLod)
        .def_rw("lod_bias", &device::SamplerDesc::lodBias)
        .def_rw("compare", &device::SamplerDesc::compare)
        .def_rw("reduction", &device::SamplerDesc::reduction)
        .def_rw("border", &device::SamplerDesc::border);

    nb::class_<device::Sampler>(module, "Sampler")
        .def("get_device",
             [](const device::Sampler& sampler) {
                 return device::Ref<device::Device>(&sampler.GetDevice());
             })
        .def_prop_ro("desc", &device::Sampler::Desc, nb::rv_policy::reference_internal);
}

void BindTextures(nb::module_& module) {
    nb::class_<device::SampledHandle>(module, "SampledHandle")
        .def(nb::init<>())
        .def_rw("value", &device::SampledHandle::value);

    nb::class_<device::StorageHandle>(module, "StorageHandle")
        .def(nb::init<>())
        .def_rw("value", &device::StorageHandle::value);

    nb::class_<device::Texture>(module, "Texture")
        .def("get_device",
             [](const device::Texture& texture) {
                 return device::Ref<device::Device>(&texture.GetDevice());
             })
        .def_prop_ro("desc", &device::Texture::Desc, nb::rv_policy::reference_internal)
        .def("sampled", &device::Texture::Sampled, "sampler"_a, "view"_a = device::TextureView{})
        .def("storage", &device::Texture::Storage, "level"_a = 0, "view"_a = device::TextureView{})
        .def("export", &device::Texture::Export);
}

} // namespace

void BindDeviceTexture(nb::module_& module) {
    BindFormats(module);
    BindTextureDescriptions(module);
    BindSamplers(module);
    BindTextures(module);
}

} // namespace chrono_compute::python
