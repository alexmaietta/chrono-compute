// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
#include <variant>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "array/host_values.h"
#include "bindings.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/texture/Texture.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

struct TextureArguments {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    int32_t num_channels;
    std::optional<DataType> dtype;
    TextureAllocation allocation;
};

using AddressModes = std::variant<TextureAddressMode, std::vector<TextureAddressMode>>;

struct SamplingArguments {
    std::optional<TextureFilterMode> filter_mode;
    AddressModes address_mode;
    std::array<std::optional<TextureAddressMode>, 3> axis_address_modes;
    bool normalized_coords;
    std::optional<TextureFilterMode> mip_filter_mode;
    std::optional<TextureMode> mode;
};

TextureSampling DescribeSampling(const SamplingArguments& arguments)
{
    TextureSampling sampling;
    sampling.filter_mode = arguments.filter_mode;
    sampling.normalized_coords = arguments.normalized_coords;
    sampling.mip_filter_mode = arguments.mip_filter_mode;
    sampling.mode = arguments.mode;

    if (const TextureAddressMode* mode = std::get_if<TextureAddressMode>(&arguments.address_mode))
        sampling.address_modes.fill(*mode);
    else
    {
        const std::vector<TextureAddressMode>& modes =
            std::get<std::vector<TextureAddressMode>>(arguments.address_mode);
        if (modes.size() > sampling.address_modes.size())
            throw ArgumentError("A texture has at most three address modes, not {}", modes.size());
        std::copy(modes.begin(), modes.end(), sampling.address_modes.begin());
    }

    for (size_t axis = 0; axis < sampling.address_modes.size(); ++axis)
        sampling.address_modes[axis] =
            arguments.axis_address_modes[axis].value_or(sampling.address_modes[axis]);
    return sampling;
}

AnyArray ToTexels(nb::handle data, const Stream& stream)
{
    if (nb::isinstance<AnyArray>(data))
        return nb::cast<AnyArray>(data);
    return CreateArray(data, std::nullopt, stream);
}

void RequireWholeTextureCopy(uint32_t level, const std::array<uint32_t, 3>& offset)
{
    const bool is_whole = level == 0 && offset == std::array<uint32_t, 3>{};
    if (!is_whole)
        throw ArgumentError(
            "Copies between textures take every level whole, without a level or offset"
        );
}

TextureLayout DescribeLayout(const TextureArguments& arguments)
{
    TextureLayout layout;
    layout.width = arguments.width;
    layout.height = arguments.height;
    layout.depth = arguments.depth;
    layout.num_channels = arguments.num_channels == 0 ? 1 : arguments.num_channels;
    layout.dtype = arguments.dtype ? arguments.dtype->scalar_type : ScalarType::Float32;
    layout.allocation = arguments.allocation;
    return layout;
}

void RequireMatchingData(const Texture& texture, const TextureArguments& arguments)
{
    const bool matches =
        (arguments.width == 0 || arguments.width == texture.GetWidth()) &&
        (arguments.height == 0 || arguments.height == texture.GetHeight()) &&
        (arguments.depth == 0 || arguments.depth == texture.GetDepth()) &&
        (arguments.num_channels == 0 || arguments.num_channels == texture.GetNumChannels()) &&
        (!arguments.dtype || arguments.dtype->scalar_type == texture.GetDtype().scalar_type);
    if (!matches)
        throw ArgumentError("The given size, channels or dtype don't match the texture's data");
}

template <typename Kind>
Kind CreateTexture(
    nb::handle data,
    const TextureArguments& arguments,
    const SamplingArguments& sampling_arguments,
    const std::optional<Device>& device,
    const std::optional<Stream>& stream
)
{
    const Device chosen = ChooseDevice(device, stream);
    const Stream chosen_stream = ChooseStream(stream, chosen);
    const TextureSampling sampling = DescribeSampling(sampling_arguments);
    if (data.is_none())
        return Kind(chosen_stream, DescribeLayout(arguments), sampling);

    const Kind texture(
        ToTexels(data, chosen_stream), chosen_stream, arguments.allocation, sampling
    );
    RequireMatchingData(texture, arguments);
    return texture;
}

void BindEnums(nb::module_& module)
{
    nb::enum_<TextureFilterMode>(module, "TextureFilterMode")
        .value("CLOSEST", TextureFilterMode::Closest)
        .value("LINEAR", TextureFilterMode::Linear);

    nb::enum_<TextureMode>(module, "TextureMode")
        .value("HARDWARE", TextureMode::Hardware)
        .value("SOFTWARE", TextureMode::Software);

    nb::enum_<TextureAddressMode>(module, "TextureAddressMode")
        .value("WRAP", TextureAddressMode::Wrap)
        .value("CLAMP", TextureAddressMode::Clamp)
        .value("MIRROR", TextureAddressMode::Mirror)
        .value("BORDER", TextureAddressMode::Border);

    nb::enum_<TextureDimension>(module, "TextureDimension")
        .value("TEXTURE_1D", TextureDimension::Texture1D)
        .value("TEXTURE_2D", TextureDimension::Texture2D)
        .value("TEXTURE_3D", TextureDimension::Texture3D)
        .value("TEXTURE_CUBE", TextureDimension::TextureCube);

    nb::enum_<TextureFormat>(module, "TextureFormat")
        .value("R8_UNORM", TextureFormat::R8Unorm)
        .value("RG8_UNORM", TextureFormat::Rg8Unorm)
        .value("RGBA8_UNORM", TextureFormat::Rgba8Unorm)
        .value("R8_SNORM", TextureFormat::R8Snorm)
        .value("RG8_SNORM", TextureFormat::Rg8Snorm)
        .value("RGBA8_SNORM", TextureFormat::Rgba8Snorm)
        .value("R16_UNORM", TextureFormat::R16Unorm)
        .value("RG16_UNORM", TextureFormat::Rg16Unorm)
        .value("RGBA16_UNORM", TextureFormat::Rgba16Unorm)
        .value("R16_SNORM", TextureFormat::R16Snorm)
        .value("RG16_SNORM", TextureFormat::Rg16Snorm)
        .value("RGBA16_SNORM", TextureFormat::Rgba16Snorm)
        .value("R32_UINT", TextureFormat::R32Uint)
        .value("RG32_UINT", TextureFormat::Rg32Uint)
        .value("RGBA32_UINT", TextureFormat::Rgba32Uint)
        .value("R32_SINT", TextureFormat::R32Sint)
        .value("RG32_SINT", TextureFormat::Rg32Sint)
        .value("RGBA32_SINT", TextureFormat::Rgba32Sint)
        .value("R16_FLOAT", TextureFormat::R16Float)
        .value("RG16_FLOAT", TextureFormat::Rg16Float)
        .value("RGBA16_FLOAT", TextureFormat::Rgba16Float)
        .value("R32_FLOAT", TextureFormat::R32Float)
        .value("RG32_FLOAT", TextureFormat::Rg32Float)
        .value("RGBA32_FLOAT", TextureFormat::Rgba32Float)
        .value("RGBA8_UNORM_SRGB", TextureFormat::Rgba8UnormSrgb)
        .value("D32_FLOAT", TextureFormat::D32Float)
        .value("BC1_RGBA_UNORM", TextureFormat::Bc1RgbaUnorm)
        .value("BC1_RGBA_UNORM_SRGB", TextureFormat::Bc1RgbaUnormSrgb)
        .value("BC2_RGBA_UNORM", TextureFormat::Bc2RgbaUnorm)
        .value("BC2_RGBA_UNORM_SRGB", TextureFormat::Bc2RgbaUnormSrgb)
        .value("BC3_RGBA_UNORM", TextureFormat::Bc3RgbaUnorm)
        .value("BC3_RGBA_UNORM_SRGB", TextureFormat::Bc3RgbaUnormSrgb)
        .value("BC4_R_UNORM", TextureFormat::Bc4RUnorm)
        .value("BC4_R_SNORM", TextureFormat::Bc4RSnorm)
        .value("BC5_RG_UNORM", TextureFormat::Bc5RgUnorm)
        .value("BC5_RG_SNORM", TextureFormat::Bc5RgSnorm)
        .value("BC6H_RGB_UFLOAT", TextureFormat::Bc6hRgbUfloat)
        .value("BC6H_RGB_FLOAT", TextureFormat::Bc6hRgbFloat)
        .value("BC7_RGBA_UNORM", TextureFormat::Bc7RgbaUnorm)
        .value("BC7_RGBA_UNORM_SRGB", TextureFormat::Bc7RgbaUnormSrgb);

    nb::enum_<TextureUsage>(module, "TextureUsage", nb::is_flag())
        .value("NONE", TextureUsage::None)
        .value("SAMPLED", TextureUsage::Sampled)
        .value("STORAGE", TextureUsage::Storage)
        .value("COPY_SOURCE", TextureUsage::CopySource)
        .value("COPY_TARGET", TextureUsage::CopyTarget)
        .value("RENDER_TARGET", TextureUsage::RenderTarget);
}

void BindDesc(nb::module_& module)
{
    nb::class_<TextureDesc>(module, "TextureDesc")
        .def(
            "__init__",
            [](TextureDesc* desc,
               TextureDimension dimension,
               uint32_t width,
               TextureFormat format,
               TextureUsage usage,
               uint32_t height,
               uint32_t depth,
               uint32_t layer_count,
               uint32_t mip_count) {
                new (desc) TextureDesc{
                    dimension, width, height, depth, layer_count, mip_count, format, usage
                };
            },
            "dimension"_a,
            "width"_a,
            "format"_a,
            "usage"_a,
            "height"_a = 1,
            "depth"_a = 1,
            "layer_count"_a = 1,
            "mip_count"_a = 1
        )
        .def_rw("dimension", &TextureDesc::dimension)
        .def_rw("width", &TextureDesc::width)
        .def_rw("height", &TextureDesc::height)
        .def_rw("depth", &TextureDesc::depth)
        .def_rw("layer_count", &TextureDesc::layer_count)
        .def_rw("mip_count", &TextureDesc::mip_count)
        .def_rw("format", &TextureDesc::format)
        .def_rw("usage", &TextureDesc::usage);
}

template <typename Class>
void BindWithSampling(Class& bound)
{
    using Kind = typename Class::Type;

    bound.def(
        "with_sampling",
        [](const Kind& texture,
           const std::optional<TextureFilterMode>& filter_mode,
           const AddressModes& address_mode,
           const std::optional<TextureAddressMode>& address_mode_u,
           const std::optional<TextureAddressMode>& address_mode_v,
           const std::optional<TextureAddressMode>& address_mode_w,
           bool normalized_coords,
           const std::optional<TextureFilterMode>& mip_filter_mode) {
            return texture.WithSampling(DescribeSampling(
                {filter_mode,
                 address_mode,
                 {address_mode_u, address_mode_v, address_mode_w},
                 normalized_coords,
                 mip_filter_mode,
                 std::nullopt}
            ));
        },
        "filter_mode"_a = nb::none(),
        "address_mode"_a = TextureAddressMode::Clamp,
        "address_mode_u"_a = nb::none(),
        "address_mode_v"_a = nb::none(),
        "address_mode_w"_a = nb::none(),
        "normalized_coords"_a = true,
        "mip_filter_mode"_a = nb::none()
    );
}

void BindTexture(nb::module_& module)
{
    auto texture_class = nb::class_<Texture>(module, "Texture");
    BindWithSampling(texture_class);
    texture_class
        .def(
            "__init__",
            [](Texture* texture,
               const TextureDesc& desc,
               const std::optional<DeviceArgument>& device) {
                new (texture) Texture(ChooseDevice(device), desc);
            },
            "desc"_a,
            "device"_a = nb::none()
        )
        .def_prop_ro("device", [](const Texture& texture) { return texture.GetDevice(); })
        .def_prop_ro("dimension", &Texture::GetDimension)
        .def_prop_ro("ndim", &Texture::GetNdim)
        .def_prop_ro("width", &Texture::GetWidth)
        .def_prop_ro("height", &Texture::GetHeight)
        .def_prop_ro("depth", &Texture::GetDepth)
        .def_prop_ro("layer_count", &Texture::GetLayerCount)
        .def_prop_ro("num_channels", &Texture::GetNumChannels)
        .def_prop_ro(
            "dtype", [](const Texture& texture) { return FindDtypeClass(texture.GetDtype()); }
        )
        .def_prop_ro("num_mip_levels", &Texture::GetNumMipLevels)
        .def_prop_ro("is_mipmapped", &Texture::IsMipmapped)
        .def_prop_ro("format", &Texture::GetFormat)
        .def_prop_ro("usage", &Texture::GetUsage)
        .def_prop_ro("size", &Texture::GetSize)
        .def_prop_ro("filter_mode", &Texture::GetFilterMode)
        .def_prop_ro("mip_filter_mode", &Texture::GetMipFilterMode)
        .def_prop_ro("address_mode_u", &Texture::GetAddressModeU)
        .def_prop_ro("address_mode_v", &Texture::GetAddressModeV)
        .def_prop_ro("address_mode_w", &Texture::GetAddressModeW)
        .def_prop_ro("normalized_coords", &Texture::GetNormalizedCoords)
        .def_prop_ro("mode", &Texture::GetMode)
        .def_prop_ro("desc", &Texture::GetDesc)
        .def_prop_ro("sampled_handle", &Texture::GetSampledHandle)
        .def("shares_texels", &Texture::SharesTexels, "other"_a)
        .def_prop_ro("requires_grad", &Texture::RequiresGrad)
        .def("get_grad", &Texture::GetGrad, "level"_a = 0)
        .def("get_grad_texels", &Texture::GetGradTexels)
        .def(
            "copy_from",
            [](const Texture& texture,
               nb::handle source,
               uint32_t level,
               const std::array<uint32_t, 3>& offset,
               const std::optional<Stream>& stream) {
                const Stream chosen = ChooseStream(stream, texture.GetDevice());
                if (!nb::isinstance<Texture>(source))
                    return texture.CopyFrom(ToTexels(source, chosen), chosen, level, offset);
                RequireWholeTextureCopy(level, offset);
                texture.CopyFrom(nb::cast<const Texture&>(source), chosen);
            },
            "src"_a,
            "level"_a = 0,
            "offset"_a = std::array<uint32_t, 3>{},
            "stream"_a = nb::none()
        )
        .def(
            "copy_to",
            [](const Texture& texture,
               const std::variant<Texture, AnyArray>& target,
               uint32_t level,
               const std::array<uint32_t, 3>& offset,
               const std::optional<Stream>& stream) {
                const Stream chosen = ChooseStream(stream, texture.GetDevice());
                if (const AnyArray* texels = std::get_if<AnyArray>(&target))
                    return texture.CopyTo(*texels, chosen, level, offset);
                RequireWholeTextureCopy(level, offset);
                texture.CopyTo(std::get<Texture>(target), chosen);
            },
            "dst"_a,
            "level"_a = 0,
            "offset"_a = std::array<uint32_t, 3>{},
            "stream"_a = nb::none()
        )
        .def(
            "generate_mips",
            [](const Texture& texture, const std::optional<Stream>& stream) {
                texture.GenerateMips(ChooseStream(stream, texture.GetDevice()));
            },
            "stream"_a = nb::none()
        );
}

void BindKinds(nb::module_& module)
{
    constexpr TextureAddressMode clamp = TextureAddressMode::Clamp;

    auto texture_1d_class = nb::class_<Texture1D, Texture>(module, "Texture1D");
    BindWithSampling(texture_1d_class);
    texture_1d_class
        .def_prop_ro(
            "view",
            [](const Texture1D& texture) {
                const Texture1DView view = texture;
                return std::tuple(
                    view.handle, view.surfaces, view.grads, view.format, view.sampling, view.width
                );
            }
        )
        .def(
            "__init__",
            [](Texture1D* texture,
               nb::handle data,
               uint32_t width,
               int32_t num_channels,
               const std::optional<DtypeArgument>& dtype,
               const std::optional<TextureFormat>& format,
               const std::optional<TextureFilterMode>& filter_mode,
               TextureAddressMode address_mode,
               const std::optional<TextureAddressMode>& address_mode_u,
               bool normalized_coords,
               bool surface_access,
               uint32_t num_mip_levels,
               const std::optional<TextureFilterMode>& mip_filter_mode,
               const std::optional<TextureMode>& mode,
               bool requires_grad,
               const std::optional<DeviceArgument>& device,
               const std::optional<Stream>& stream) {
                new (texture) Texture1D(
                    CreateTexture<Texture1D>(
                        data,
                        {width,
                         1,
                         1,
                         num_channels,
                         dtype,
                         {num_mip_levels, surface_access, format, requires_grad}},
                        {filter_mode,
                         address_mode,
                         {address_mode_u, std::nullopt, std::nullopt},
                         normalized_coords,
                         mip_filter_mode,
                         mode},
                        device,
                        stream
                    )
                );
            },
            "data"_a = nb::none(),
            "width"_a = 0,
            "num_channels"_a = 0,
            "dtype"_a = nb::none(),
            "format"_a = nb::none(),
            "filter_mode"_a = nb::none(),
            "address_mode"_a = clamp,
            "address_mode_u"_a = nb::none(),
            "normalized_coords"_a = true,
            "surface_access"_a = false,
            "num_mip_levels"_a = 1,
            "mip_filter_mode"_a = nb::none(),
            "mode"_a = nb::none(),
            "requires_grad"_a = false,
            "device"_a = nb::none(),
            "stream"_a = nb::none()
        );

    auto texture_2d_class = nb::class_<Texture2D, Texture>(module, "Texture2D");
    BindWithSampling(texture_2d_class);
    texture_2d_class
        .def_prop_ro(
            "view",
            [](const Texture2D& texture) {
                const Texture2DView view = texture;
                return std::tuple(
                    view.handle,
                    view.surfaces,
                    view.grads,
                    view.format,
                    view.sampling,
                    view.width,
                    view.height
                );
            }
        )
        .def(
            "__init__",
            [](Texture2D* texture,
               nb::handle data,
               uint32_t width,
               uint32_t height,
               int32_t num_channels,
               const std::optional<DtypeArgument>& dtype,
               const std::optional<TextureFormat>& format,
               const std::optional<TextureFilterMode>& filter_mode,
               const AddressModes& address_mode,
               const std::optional<TextureAddressMode>& address_mode_u,
               const std::optional<TextureAddressMode>& address_mode_v,
               bool normalized_coords,
               bool surface_access,
               uint32_t num_mip_levels,
               const std::optional<TextureFilterMode>& mip_filter_mode,
               const std::optional<TextureMode>& mode,
               bool requires_grad,
               const std::optional<DeviceArgument>& device,
               const std::optional<Stream>& stream) {
                new (texture) Texture2D(
                    CreateTexture<Texture2D>(
                        data,
                        {width,
                         height,
                         1,
                         num_channels,
                         dtype,
                         {num_mip_levels, surface_access, format, requires_grad}},
                        {filter_mode,
                         address_mode,
                         {address_mode_u, address_mode_v, std::nullopt},
                         normalized_coords,
                         mip_filter_mode,
                         mode},
                        device,
                        stream
                    )
                );
            },
            "data"_a = nb::none(),
            "width"_a = 0,
            "height"_a = 0,
            "num_channels"_a = 0,
            "dtype"_a = nb::none(),
            "format"_a = nb::none(),
            "filter_mode"_a = nb::none(),
            "address_mode"_a = clamp,
            "address_mode_u"_a = nb::none(),
            "address_mode_v"_a = nb::none(),
            "normalized_coords"_a = true,
            "surface_access"_a = false,
            "num_mip_levels"_a = 1,
            "mip_filter_mode"_a = nb::none(),
            "mode"_a = nb::none(),
            "requires_grad"_a = false,
            "device"_a = nb::none(),
            "stream"_a = nb::none()
        );

    auto texture_3d_class = nb::class_<Texture3D, Texture>(module, "Texture3D");
    BindWithSampling(texture_3d_class);
    texture_3d_class
        .def_prop_ro(
            "view",
            [](const Texture3D& texture) {
                const Texture3DView view = texture;
                return std::tuple(
                    view.handle,
                    view.surfaces,
                    view.grads,
                    view.format,
                    view.sampling,
                    view.width,
                    view.height,
                    view.depth
                );
            }
        )
        .def(
            "__init__",
            [](Texture3D* texture,
               nb::handle data,
               uint32_t width,
               uint32_t height,
               uint32_t depth,
               int32_t num_channels,
               const std::optional<DtypeArgument>& dtype,
               const std::optional<TextureFormat>& format,
               const std::optional<TextureFilterMode>& filter_mode,
               const AddressModes& address_mode,
               const std::optional<TextureAddressMode>& address_mode_u,
               const std::optional<TextureAddressMode>& address_mode_v,
               const std::optional<TextureAddressMode>& address_mode_w,
               bool normalized_coords,
               bool surface_access,
               uint32_t num_mip_levels,
               const std::optional<TextureFilterMode>& mip_filter_mode,
               const std::optional<TextureMode>& mode,
               bool requires_grad,
               const std::optional<DeviceArgument>& device,
               const std::optional<Stream>& stream) {
                new (texture) Texture3D(
                    CreateTexture<Texture3D>(
                        data,
                        {width,
                         height,
                         depth,
                         num_channels,
                         dtype,
                         {num_mip_levels, surface_access, format, requires_grad}},
                        {filter_mode,
                         address_mode,
                         {address_mode_u, address_mode_v, address_mode_w},
                         normalized_coords,
                         mip_filter_mode,
                         mode},
                        device,
                        stream
                    )
                );
            },
            "data"_a = nb::none(),
            "width"_a = 0,
            "height"_a = 0,
            "depth"_a = 0,
            "num_channels"_a = 0,
            "dtype"_a = nb::none(),
            "format"_a = nb::none(),
            "filter_mode"_a = nb::none(),
            "address_mode"_a = clamp,
            "address_mode_u"_a = nb::none(),
            "address_mode_v"_a = nb::none(),
            "address_mode_w"_a = nb::none(),
            "normalized_coords"_a = true,
            "surface_access"_a = false,
            "num_mip_levels"_a = 1,
            "mip_filter_mode"_a = nb::none(),
            "mode"_a = nb::none(),
            "requires_grad"_a = false,
            "device"_a = nb::none(),
            "stream"_a = nb::none()
        );

    auto texture_cube_class = nb::class_<TextureCube, Texture>(module, "TextureCube");
    BindWithSampling(texture_cube_class);
    texture_cube_class
        .def_prop_ro(
            "view",
            [](const TextureCube& texture) {
                const TextureCubeView view = texture;
                return std::tuple(
                    view.handle, view.surfaces, view.grads, view.format, view.sampling, view.width
                );
            }
        )
        .def(
            "__init__",
            [](TextureCube* texture,
               nb::handle data,
               uint32_t width,
               int32_t num_channels,
               const std::optional<DtypeArgument>& dtype,
               const std::optional<TextureFormat>& format,
               const std::optional<TextureFilterMode>& filter_mode,
               bool surface_access,
               uint32_t num_mip_levels,
               const std::optional<TextureFilterMode>& mip_filter_mode,
               const std::optional<TextureMode>& mode,
               bool requires_grad,
               const std::optional<DeviceArgument>& device,
               const std::optional<Stream>& stream) {
                new (texture) TextureCube(
                    CreateTexture<TextureCube>(
                        data,
                        {width,
                         width,
                         1,
                         num_channels,
                         dtype,
                         {num_mip_levels, surface_access, format, requires_grad}},
                        {filter_mode, TextureAddressMode::Clamp, {}, true, mip_filter_mode, mode},
                        device,
                        stream
                    )
                );
            },
            "data"_a = nb::none(),
            "width"_a = 0,
            "num_channels"_a = 0,
            "dtype"_a = nb::none(),
            "format"_a = nb::none(),
            "filter_mode"_a = nb::none(),
            "surface_access"_a = false,
            "num_mip_levels"_a = 1,
            "mip_filter_mode"_a = nb::none(),
            "mode"_a = nb::none(),
            "requires_grad"_a = false,
            "device"_a = nb::none(),
            "stream"_a = nb::none()
        );
}

}  // namespace

void BindTextures(nb::module_& module)
{
    BindEnums(module);
    BindDesc(module);
    BindTexture(module);
    BindKinds(module);
}

}  // namespace chrono_compute::python
