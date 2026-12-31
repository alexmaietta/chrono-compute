// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Prelude.h"

#ifdef __SLANG__
#include "chrono_compute/runtime/types/IndexFault.h"
#else
#include "chrono_compute/runtime/types/DataType.h"
#endif

namespace chrono_compute {

static const uint32_t unorm8_texels = 0;
static const uint32_t snorm8_texels = 1;
static const uint32_t unorm16_texels = 2;
static const uint32_t snorm16_texels = 3;
static const uint32_t uint32_texels = 4;
static const uint32_t sint32_texels = 5;
static const uint32_t float16_texels = 6;
static const uint32_t float32_texels = 7;
static const uint32_t srgb8_texels = 8;
static const uint32_t compressed_texels = 9;

static const uint32_t format_channel_mask = 0x7;
static const uint32_t format_encoding_shift = 3;
static const uint32_t format_encoding_mask = 0xf;

static const uint32_t normalized_coords_flag = 0x1;
static const uint32_t linear_filter_flag = 0x2;
static const uint32_t linear_mip_filter_flag = 0x4;
static const uint32_t address_mode_shift = 3;
static const uint32_t address_mode_width = 2;
static const uint32_t address_mode_mask = 0x3;
static const uint32_t level_count_shift = 9;
static const uint32_t level_count_mask = 0x1f;
static const uint32_t software_texels_flag = 0x4000;

static const uint64_t no_surfaces = 0xffffffffffffffffull;
static const uint64_t no_grads = 0;

static const uint32_t texture_paths_constant = 1;
static const uint32_t no_texture_paths = 0;
static const uint32_t hardware_texture_paths = 0x1;
static const uint32_t software_texture_paths = 0x2;
static const uint32_t any_texture_paths = hardware_texture_paths | software_texture_paths;

static const uint32_t wrap_address = 0;
static const uint32_t clamp_address = 1;
static const uint32_t mirror_address = 2;
static const uint32_t border_address = 3;

#ifdef __SLANG__
[vk::constant_id(texture_paths_constant)] const uint32_t texture_paths = any_texture_paths;

uint32_t FindEncoding(uint32_t format)
{
    return (format >> format_encoding_shift) & format_encoding_mask;
}
#endif

#ifdef __SLANG__
struct Texture1DView<E : ITexelEncoding = AnyTexels> {
#else
struct Texture1DView {
#endif
    uint64_t handle;
    uint64_t surfaces;
    uint64_t grads;
    uint32_t format;
    uint32_t sampling;
    uint32_t width;
};

#ifdef __SLANG__
struct Texture2DView<E : ITexelEncoding = AnyTexels> {
#else
struct Texture2DView {
#endif
    uint64_t handle;
    uint64_t surfaces;
    uint64_t grads;
    uint32_t format;
    uint32_t sampling;
    uint32_t width;
    uint32_t height;
};

#ifdef __SLANG__
struct Texture3DView<E : ITexelEncoding = AnyTexels> {
#else
struct Texture3DView {
#endif
    uint64_t handle;
    uint64_t surfaces;
    uint64_t grads;
    uint32_t format;
    uint32_t sampling;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
};

struct TextureCubeView {
    uint64_t handle;
    uint64_t surfaces;
    uint64_t grads;
    uint32_t format;
    uint32_t sampling;
    uint32_t width;
};

#ifndef __SLANG__
enum class TexelEncoding : uint32_t {
    Unorm8 = unorm8_texels,
    Snorm8 = snorm8_texels,
    Unorm16 = unorm16_texels,
    Snorm16 = snorm16_texels,
    Uint32 = uint32_texels,
    Sint32 = sint32_texels,
    Float16 = float16_texels,
    Float32 = float32_texels,
    Srgb8 = srgb8_texels,
    Compressed = compressed_texels,
    Any,
};

struct TexelEncodingName {
    TexelEncoding encoding;
    const char* name;
};

inline constexpr TexelEncodingName texel_encoding_names[] = {
    {TexelEncoding::Unorm8, "Unorm8Texels"},
    {TexelEncoding::Snorm8, "Snorm8Texels"},
    {TexelEncoding::Unorm16, "Unorm16Texels"},
    {TexelEncoding::Snorm16, "Snorm16Texels"},
    {TexelEncoding::Uint32, "Uint32Texels"},
    {TexelEncoding::Sint32, "Sint32Texels"},
    {TexelEncoding::Float16, "Float16Texels"},
    {TexelEncoding::Float32, "Float32Texels"},
    {TexelEncoding::Srgb8, "Srgb8Texels"},
    {TexelEncoding::Compressed, "CompressedTexels"},
    {TexelEncoding::Any, "AnyTexels"},
};

inline TexelEncoding FindTexelEncoding(uint32_t format)
{
    return static_cast<TexelEncoding>((format >> format_encoding_shift) & format_encoding_mask);
}

inline constexpr StructField texture_1d_view_fields[] = {
    {"handle", dtype_for<uint64_t>, 0},
    {"surfaces", dtype_for<uint64_t>, 8},
    {"grads", dtype_for<uint64_t>, 16},
    {"format", dtype_for<uint32_t>, 24},
    {"sampling", dtype_for<uint32_t>, 28},
    {"width", dtype_for<uint32_t>, 32},
};

inline constexpr StructField texture_2d_view_fields[] = {
    {"handle", dtype_for<uint64_t>, 0},
    {"surfaces", dtype_for<uint64_t>, 8},
    {"grads", dtype_for<uint64_t>, 16},
    {"format", dtype_for<uint32_t>, 24},
    {"sampling", dtype_for<uint32_t>, 28},
    {"width", dtype_for<uint32_t>, 32},
    {"height", dtype_for<uint32_t>, 36},
};

inline constexpr StructField texture_3d_view_fields[] = {
    {"handle", dtype_for<uint64_t>, 0},
    {"surfaces", dtype_for<uint64_t>, 8},
    {"grads", dtype_for<uint64_t>, 16},
    {"format", dtype_for<uint32_t>, 24},
    {"sampling", dtype_for<uint32_t>, 28},
    {"width", dtype_for<uint32_t>, 32},
    {"height", dtype_for<uint32_t>, 36},
    {"depth", dtype_for<uint32_t>, 40},
};

inline constexpr StructField texture_cube_view_fields[] = {
    {"handle", dtype_for<uint64_t>, 0},
    {"surfaces", dtype_for<uint64_t>, 8},
    {"grads", dtype_for<uint64_t>, 16},
    {"format", dtype_for<uint32_t>, 24},
    {"sampling", dtype_for<uint32_t>, 28},
    {"width", dtype_for<uint32_t>, 32},
};

template <>
inline constexpr DataType dtype_for<Texture1DView> =
    DescribeStruct<Texture1DView>(texture_1d_view_fields, "Texture1DView");
template <>
inline constexpr DataType dtype_for<Texture2DView> =
    DescribeStruct<Texture2DView>(texture_2d_view_fields, "Texture2DView");
template <>
inline constexpr DataType dtype_for<Texture3DView> =
    DescribeStruct<Texture3DView>(texture_3d_view_fields, "Texture3DView");
template <>
inline constexpr DataType dtype_for<TextureCubeView> =
    DescribeStruct<TextureCubeView>(texture_cube_view_fields, "TextureCubeView");

inline constexpr DataType texture_view_dtypes[] = {
    dtype_for<Texture1DView>,
    dtype_for<Texture2DView>,
    dtype_for<Texture3DView>,
    dtype_for<TextureCubeView>,
};
#endif

}  // namespace chrono_compute

#ifdef __SLANG__
#include "chrono_compute/runtime/texture/CubeSampling.slang"
#include "chrono_compute/runtime/texture/TextureSampling.slang"
#endif
