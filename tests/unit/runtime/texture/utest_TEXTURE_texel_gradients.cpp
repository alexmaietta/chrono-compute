// SPDX-License-Identifier: BSD-3-Clause

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "Decal.h"
#include "TextureTest.h"
#include "chrono_compute/autodiff/GradCheck.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "chrono_compute/runtime/module/VariantKernel.h"
#include "chrono_compute/runtime/texture/Texture.h"
#include "utest_TEXTURE_gradients_kernels.h"

using namespace chrono_compute;

using texture_gradient_test::Decal;

constexpr StructField decal_fields[] = {
    {"image", dtype_for<Texture2DView>, offsetof(Decal, image)},
    {"gain", dtype_for<float>, offsetof(Decal, gain)},
};

template <>
inline constexpr DataType chrono_compute::dtype_for<Decal> =
    DescribeStruct<Decal>(decal_fields, "Decal");

using TEXTURE_texel_gradients = TextureModeTest;
using TEXTURE_texel_gradients_checks = DeviceTest;
using TEXTURE_texel_gradients_across_modes = HardwareTextureTest;

namespace {

constexpr const char* source = R"slang(
#include "chrono_compute/runtime/array/GradArrayView.h"
#include "chrono_compute/runtime/texture/TextureSampling.slang"

[Differentiable]
void WriteSample(float4 sample, no_diff GradArrayView<float, 2> samples, int query)
{
    [ForceUnroll]
    for (int channel = 0; channel < 4; ++channel)
        samples[query, channel] = sample[channel];
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void SampleLine(uniform Texture1DView<Float32Texels> texture,
                uniform GradArrayView<float, 2> queries,
                uniform GradArrayView<float, 2> samples,
                uint3 thread: SV_DispatchThreadID)
{
    int query = int(thread.x);
    WriteSample(texture.SampleExact(queries[query, 0], queries[query, 1]), samples, query);
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void SampleImage(uniform Texture2DView texture,
                 uniform GradArrayView<float, 2> queries,
                 uniform GradArrayView<float, 2> samples,
                 uint3 thread: SV_DispatchThreadID)
{
    int query = int(thread.x);
    float2 uv = float2(queries[query, 0], queries[query, 1]);
    WriteSample(texture.SampleExact(uv, queries[query, 2]), samples, query);
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void SampleVolume(uniform Texture3DView<Float32Texels> texture,
                  uniform GradArrayView<float, 2> queries,
                  uniform GradArrayView<float, 2> samples,
                  uint3 thread: SV_DispatchThreadID)
{
    int query = int(thread.x);
    float3 uvw = float3(queries[query, 0], queries[query, 1], queries[query, 2]);
    WriteSample(texture.SampleExact(uvw, queries[query, 3]), samples, query);
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void SampleCube(uniform TextureCubeView texture,
                uniform GradArrayView<float, 2> queries,
                uniform GradArrayView<float, 2> samples,
                uint3 thread: SV_DispatchThreadID)
{
    int query = int(thread.x);
    float3 direction = float3(queries[query, 0], queries[query, 1], queries[query, 2]);
    WriteSample(texture.Sample(direction, queries[query, 3]), samples, query);
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void SampleImageFootprint(uniform Texture2DView texture,
                          uniform GradArrayView<float, 2> queries,
                          uniform GradArrayView<float, 2> samples,
                          uint3 thread: SV_DispatchThreadID)
{
    int query = int(thread.x);
    float2 uv = float2(queries[query, 0], queries[query, 1]);
    float2 across = float2(queries[query, 2], queries[query, 3]);
    float2 down = float2(queries[query, 4], queries[query, 5]);
    WriteSample(texture.SampleFootprint(uv, across, down), samples, query);
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void SampleCubeFootprint(uniform TextureCubeView texture,
                         uniform GradArrayView<float, 2> queries,
                         uniform GradArrayView<float, 2> samples,
                         uint3 thread: SV_DispatchThreadID)
{
    int query = int(thread.x);
    float3 direction = float3(queries[query, 0], queries[query, 1], queries[query, 2]);
    float3 across = float3(queries[query, 3], queries[query, 4], queries[query, 5]);
    float3 down = float3(queries[query, 6], queries[query, 7], queries[query, 8]);
    WriteSample(texture.SampleFootprint(direction, across, down), samples, query);
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void SquareTexels(uniform Texture2DView texels, uniform Texture2DView squares, uint3 thread: SV_DispatchThreadID)
{
    int2 texel = int2(thread.xy);
    float4 value = texels.Load(texel);
    squares.Store(texel, value * value);
}

struct Decal {
    Texture2DView image;
    float gain;
};

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void ShadeDecal(uniform Decal decal, uniform GradArrayView<float> shade)
{
    shade[0] = decal.gain * decal.image.Load(int2(0)).x;
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void ShadeDecals(uniform ArrayView<Decal> decals, uniform GradArrayView<float> shades, uint3 thread: SV_DispatchThreadID)
{
    int decal = int(thread.x);
    if (decal < Length(decals))
        shades[decal] = decals[decal].gain * decals[decal].image.Load(int2(0)).x;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void InspectDecals(uniform ArrayView<Decal> decals, uniform GradArrayView<float> shades)
{
    shades[0] = decals[0].gain;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void InspectDecal(uniform Decal decal, uniform GradArrayView<float> shade)
{
    shade[0] = decal.gain;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void ReadTexel(uniform Texture2DView texture, uniform ArrayView<float> texel)
{
    texel[0] = texture.Load(int2(0)).x;
}
)slang";

Kernel GetKernel(const char* name)
{
    static const Module module(source);
    return module.GetKernel(name);
}

Texture2D TrackTexel(float value, const TextureSampling& sampling, const Stream& stream)
{
    TextureAllocation allocation;
    allocation.requires_grad = true;
    return Texture2D(UploadRows<float>({value}, 1, stream), stream, allocation, sampling);
}

AnyArray TrackTexels(const std::vector<int32_t>& shape, const Stream& stream)
{
    constexpr int32_t pattern_period = 17;
    int32_t count = 1;
    for (const int32_t extent : shape)
        count *= extent;

    std::vector<float> texels;
    for (int32_t index = 0; index < count; ++index)
        texels.push_back(static_cast<float>(index * 7 % pattern_period) / pattern_period);
    const AnyArray row = Array<float>(texels, stream);
    return row.Reshape(shape).WithGrad(stream);
}

std::vector<float> ListGrad(const std::optional<AnyArray>& grad, const Stream& stream)
{
    return Array<float>(grad->Contiguous(stream).Flatten()).List(stream);
}

template <typename Kind>
void CheckSamples(
    const char* kernel,
    const AnyArray& texels,
    const AnyArray& queries,
    const TextureSampling& sampling,
    const Stream& stream
)
{
    const auto sample = [&](const std::vector<AnyArray>& inputs) {
        const TextureAllocation full_chain = {0};
        const Kind texture(inputs[0], stream, full_chain, sampling);
        const int32_t count = inputs[1].GetShape()[0];
        const AnyArray samples = Zeros<float, 2>({count, texel_channels}, stream).WithGrad(stream);
        Launch(
            GetKernel(kernel),
            {static_cast<uint32_t>(count), 1, 1},
            {texture, inputs[1], samples},
            stream
        );
        return std::vector<AnyArray>{samples};
    };
    autodiff::GradCheck(sample, {texels, queries}, stream);
}

AnyArray TrackQueries(const std::vector<float>& queries, int32_t columns, const Stream& stream)
{
    return UploadRows(queries, columns, stream).WithGrad(stream);
}

const std::vector<float> cube_queries =
    {0.3f, -0.2f, 1.0f, 0.4f, 0.8f, 0.1f, -1.0f, 0.3f, 0.93f, 1.0f, 0.9f, 0.2f};

std::vector<float> DifferentiateCube(TextureMode mode, const Stream& stream)
{
    const AnyArray texels = TrackTexels({6, 2, 2}, stream);
    const AnyArray queries = TrackQueries(cube_queries, 4, stream);
    const int32_t count = queries.GetShape()[0];
    const AnyArray samples = Zeros<float, 2>({count, texel_channels}, stream).WithGrad(stream);
    const TextureAllocation full_chain = {0};

    Tape tape;
    {
        const ScopedTape recording(tape);
        const TextureCube cube(texels, stream, full_chain, DescribeSampling(mode));
        Launch(
            GetKernel("SampleCube"),
            {static_cast<uint32_t>(count), 1, 1},
            {cube, queries, samples},
            stream
        );
    }
    tape.Backward({{samples, Ones<float, 2>({count, texel_channels}, stream)}});

    std::vector<float> gradients = ListGrad(texels.GetGrad(), stream);
    const std::vector<float> slopes = ListGrad(queries.GetGrad(), stream);
    gradients.insert(gradients.end(), slopes.begin(), slopes.end());
    return gradients;
}

std::vector<float> DifferentiateCrowdedImage(TextureMode mode, const Stream& stream)
{
    constexpr int32_t query_count = 4000;
    std::vector<float> places;
    for (int32_t query = 0; query < query_count; ++query)
    {
        const float phase = static_cast<float>(query);
        const float u = 0.5f + 0.5f * std::sin(phase);
        const float v = 0.5f + 0.5f * std::cos(1.7f * phase);
        places.insert(places.end(), {u, v, 0.4f});
    }
    const Array<float, 2> queries = UploadRows(places, 3, stream);
    const AnyArray texels = TrackTexels({4, 4, 4}, stream);
    const AnyArray samples =
        Zeros<float, 2>({query_count, texel_channels}, stream).WithGrad(stream);
    const TextureAllocation full_chain = {0};
    places.resize(query_count * texel_channels, 0.3f);
    const Array<float, 2> seeds = UploadRows(places, texel_channels, stream);

    Tape tape;
    {
        const ScopedTape recording(tape);
        const Texture2D image(texels, stream, full_chain, DescribeSampling(mode));
        Launch(GetKernel("SampleImage"), {query_count, 1, 1}, {image, queries, samples}, stream);
    }
    tape.Backward({{samples, seeds}});
    return ListGrad(texels.GetGrad(), stream);
}

struct SquaredImage {
    AnyArray texels;
    AnyArray squares;
};

SquaredImage SquareThroughTextures(const TextureSampling& sampling, const Stream& stream)
{
    const AnyArray texels = TrackTexels({2, 2}, stream);
    const AnyArray squares = Zeros<float, 2>({2, 2}, stream).WithGrad(stream);
    TextureAllocation writable;
    writable.surface_access = true;
    writable.requires_grad = true;
    TextureLayout layout;
    layout.width = 2;
    layout.height = 2;
    layout.allocation = writable;

    Tape tape;
    {
        const ScopedTape recording(tape);
        const Texture2D source_texture(texels, stream, {}, sampling);
        const Texture2D target(stream, layout, sampling);
        Launch(GetKernel("SquareTexels"), {2, 2, 1}, {source_texture, target}, stream);
        target.CopyTo(squares, stream);
    }
    tape.Backward({{squares, Ones<float, 2>({2, 2}, stream)}});
    return {texels, squares};
}

}  // namespace

TEST_P(TEXTURE_texel_gradients, follow_mipmapped_samples_of_images)
{
    const Stream stream = GetStream();
    TextureSampling wrapped = DescribeMode();
    wrapped.address_modes.fill(TextureAddressMode::Wrap);

    CheckSamples<Texture2D>(
        "SampleImage",
        TrackTexels({3, 4, 2}, stream),
        TrackQueries({0.4f, 0.58f, 0.3f, 1.05f, -0.1f, 1.4f}, 3, stream),
        wrapped,
        stream
    );
}

TEST_P(TEXTURE_texel_gradients, leave_border_texels_out)
{
    const Stream stream = GetStream();
    TextureSampling bordered = DescribeMode();
    bordered.address_modes.fill(TextureAddressMode::Border);

    CheckSamples<Texture2D>(
        "SampleImage",
        TrackTexels({2, 2}, stream),
        TrackQueries({0.07f, 0.9f, 0.3f}, 3, stream),
        bordered,
        stream
    );
}

TEST_P(TEXTURE_texel_gradients, reach_the_closest_texel)
{
    const Stream stream = GetStream();
    TextureSampling closest = DescribeMode();
    closest.filter_mode = TextureFilterMode::Closest;
    closest.mip_filter_mode = TextureFilterMode::Closest;

    CheckSamples<Texture2D>(
        "SampleImage",
        TrackTexels({2, 2}, stream),
        TrackQueries({0.7f, 0.2f, 0.3f}, 3, stream),
        closest,
        stream
    );
}

TEST_P(TEXTURE_texel_gradients, follow_samples_of_lines_and_volumes)
{
    const Stream stream = GetStream();

    CheckSamples<Texture1D>(
        "SampleLine",
        TrackTexels({4}, stream),
        TrackQueries({0.33f, 0.7f}, 2, stream),
        DescribeMode(),
        stream
    );
    CheckSamples<Texture3D>(
        "SampleVolume",
        TrackTexels({2, 2, 2}, stream),
        TrackQueries({0.4f, 0.58f, 0.3f, 0.6f}, 4, stream),
        DescribeMode(),
        stream
    );
}

TEST_F(TEXTURE_texel_gradients_checks, follow_samples_of_cube_faces_edges_and_corners)
{
    const Stream stream = GetStream();

    CheckSamples<TextureCube>(
        "SampleCube",
        TrackTexels({6, 2, 2}, stream),
        TrackQueries(cube_queries, 4, stream),
        DescribeSampling(TextureMode::Software),
        stream
    );
}

TEST_F(TEXTURE_texel_gradients_across_modes, agree_between_hardware_and_software_cubes)
{
    constexpr float tolerance = 1e-4f;

    const std::vector<float> hardware = DifferentiateCube(TextureMode::Hardware, GetStream());
    const std::vector<float> software = DifferentiateCube(TextureMode::Software, GetStream());

    EXPECT_THAT(hardware, testing::Pointwise(testing::FloatNear(tolerance), software));
}

TEST_F(TEXTURE_texel_gradients_checks, follow_footprints_to_the_level_they_pick)
{
    const Stream stream = GetStream();
    const TextureSampling software = DescribeSampling(TextureMode::Software);

    CheckSamples<Texture2D>(
        "SampleImageFootprint",
        TrackTexels({4, 4}, stream),
        TrackQueries({0.4f, 0.58f, 0.35f, 0.1f, 0.05f, 0.2f}, 6, stream),
        software,
        stream
    );
    CheckSamples<TextureCube>(
        "SampleCubeFootprint",
        TrackTexels({6, 4, 4}, stream),
        TrackQueries({0.3f, -0.2f, 1.0f, 0.1f, 0.0f, 0.1f, 0.2f, 0.7f, 0.1f}, 9, stream),
        software,
        stream
    );
}

TEST_P(TEXTURE_texel_gradients, pass_through_loads_stores_and_copies)
{
    const SquaredImage image = SquareThroughTextures(DescribeMode(), GetStream());

    const std::vector<float> texels = Array<float, 2>(image.texels).List(GetStream());
    const std::vector<float> squares = Array<float, 2>(image.squares).List(GetStream());
    const std::vector<float> gradients = ListGrad(image.texels.GetGrad(), GetStream());
    for (size_t index = 0; index < texels.size(); ++index)
    {
        EXPECT_FLOAT_EQ(squares[index], texels[index] * texels[index]) << "texel " << index;
        EXPECT_FLOAT_EQ(gradients[index], 2.0f * texels[index]) << "texel " << index;
    }
}

TEST_P(TEXTURE_texel_gradients, replay_as_they_run_eagerly)
{
    const Stream stream = GetStream();
    TextureAllocation tracked;
    tracked.requires_grad = true;
    const Texture2D texture(TrackTexels({2, 2}, stream).Detach(), stream, tracked, DescribeMode());
    const AnyArray queries = TrackQueries({0.4f, 0.58f, 0.0f}, 3, stream);
    const AnyArray samples = Zeros<float, 2>({1, texel_channels}, stream).WithGrad(stream);
    const AnyArray seed = Ones<float, 2>({1, texel_channels}, stream);
    const auto differentiate = [&] {
        Tape tape;
        {
            const ScopedTape recording(tape);
            Launch(GetKernel("SampleImage"), {1, 1, 1}, {texture, queries, samples}, stream);
        }
        tape.Zero();
        tape.Backward({{samples, seed}});
    };
    differentiate();
    const std::vector<float> eager = ListGrad(texture.GetGrad(), stream);

    ScopedCapture capture(stream);
    differentiate();
    const auto graph = capture.End();
    texture.GetGrad()->Zero(stream);
    CaptureLaunch(graph, stream);

    EXPECT_EQ(ListGrad(texture.GetGrad(), stream), eager);
}

TEST_P(TEXTURE_texel_gradients, return_only_from_the_region_a_copy_wrote)
{
    const Stream stream = GetStream();
    const AnyArray base = TrackTexels({2, 2}, stream);
    const AnyArray patch = TrackTexels({1, 1}, stream);
    const AnyArray copy = Zeros<float, 2>({2, 2}, stream).WithGrad(stream);
    Tape tape;
    {
        const ScopedTape recording(tape);
        const Texture2D texture(base, stream, {}, DescribeMode());
        texture.CopyFrom(patch, stream, 0, {1, 0, 0});
        const Texture2D twin(copy.Detach().WithGrad(stream), stream, {}, DescribeMode());
        twin.CopyFrom(texture, stream);
        twin.CopyTo(copy, stream);
    }
    const Array<float, 2> seed = UploadRows<float>({1.0f, 2.0f, 3.0f, 4.0f}, 2, stream);

    tape.Backward({{copy, seed}});
    EXPECT_EQ(ListGrad(base.GetGrad(), stream), (std::vector<float>{1.0f, 0.0f, 3.0f, 4.0f}));
    EXPECT_EQ(ListGrad(patch.GetGrad(), stream), std::vector<float>{2.0f});

    tape.Zero();
    EXPECT_EQ(ListGrad(base.GetGrad(), stream), std::vector<float>(4, 0.0f));
}

TEST_P(TEXTURE_texel_gradients, collect_in_the_texture_itself_without_an_array)
{
    const Stream stream = GetStream();
    TextureAllocation tracked;
    tracked.requires_grad = true;
    const Texture2D texture(TrackTexels({2, 2}, stream).Detach(), stream, tracked, DescribeMode());
    const AnyArray queries = TrackQueries({0.5f, 0.5f, 0.0f}, 3, stream);
    const AnyArray samples = Zeros<float, 2>({1, texel_channels}, stream).WithGrad(stream);
    Tape tape;
    {
        const ScopedTape recording(tape);
        Launch(GetKernel("SampleImage"), {1, 1, 1}, {texture, queries, samples}, stream);
    }
    const Array<float, 2> seed = Ones<float, 2>({1, texel_channels}, stream);
    tape.Backward({{samples, seed}});

    EXPECT_TRUE(texture.RequiresGrad());
    EXPECT_EQ(ListGrad(texture.GetGrad(), stream), std::vector<float>(4, 0.25f));
    tape.Zero();
    EXPECT_EQ(ListGrad(texture.GetGrad(), stream), std::vector<float>(4, 0.0f));
}

TEST_P(TEXTURE_texel_gradients, ignore_how_a_format_stores_its_texels)
{
    const Stream stream = GetStream();
    const auto differentiate = [&](TextureFormat format) {
        TextureLayout layout;
        layout.width = 4;
        layout.height = 4;
        layout.num_channels = texel_channels;
        layout.allocation.num_mip_levels = 0;
        layout.allocation.format = format;
        layout.allocation.requires_grad = true;
        const Texture2D texture(stream, layout, DescribeMode());
        const AnyArray queries = TrackQueries({0.4f, 0.58f, 0.6f}, 3, stream);
        const AnyArray samples = Zeros<float, 2>({1, texel_channels}, stream).WithGrad(stream);
        Tape tape;
        {
            const ScopedTape recording(tape);
            texture.GenerateMips(stream);
            Launch(GetKernel("SampleImage"), {1, 1, 1}, {texture, queries, samples}, stream);
        }
        tape.Backward({{samples, UploadRows<float>({1.0f, 2.0f, 3.0f, 4.0f}, 4, stream)}});
        return ListGrad(texture.GetGrad(), stream);
    };
    const std::vector<float> expected = differentiate(TextureFormat::Rgba32Float);

    EXPECT_NE(expected, std::vector<float>(expected.size(), 0.0f));
    EXPECT_EQ(differentiate(TextureFormat::Rgba16Float), expected);
    EXPECT_EQ(differentiate(TextureFormat::Rgba8Unorm), expected);
    EXPECT_EQ(differentiate(TextureFormat::Rgba8UnormSrgb), expected);
    EXPECT_EQ(differentiate(TextureFormat::Rgba16Snorm), expected);
}

TEST_P(TEXTURE_texel_gradients, stop_where_a_format_clamps_a_stored_value)
{
    const Stream stream = GetStream();
    const AnyArray texels = UploadRows<float>({0.5f, 2.0f}, 2, stream).WithGrad(stream);
    const AnyArray fourth_powers = Zeros<float, 2>({1, 2}, stream).WithGrad(stream);
    TextureLayout layout;
    layout.width = 2;
    layout.allocation.surface_access = true;
    layout.allocation.requires_grad = true;
    const Texture2D powers(stream, layout, DescribeMode());
    layout.allocation.format = TextureFormat::R8Unorm;
    const Texture2D squares(stream, layout, DescribeMode());
    const Kernel square = GetKernel("SquareTexels");
    Tape tape;
    {
        const ScopedTape recording(tape);
        const Texture2D texture(texels, stream, {}, DescribeMode());
        Launch(square, {2, 1, 1}, {texture, squares}, stream);
        Launch(square, {2, 1, 1}, {squares, powers}, stream);
        powers.CopyTo(fourth_powers, stream);
    }

    tape.Backward({{fourth_powers, Ones<float, 2>({1, 2}, stream)}});

    const float stored_square = 64.0f / 255.0f;
    EXPECT_THAT(
        ListGrad(texels.GetGrad(), stream),
        testing::ElementsAre(testing::FloatEq(2.0f * stored_square), 0.0f)
    );
}

TEST_P(TEXTURE_texel_gradients, reach_textures_held_by_structs)
{
    const Stream stream = GetStream();
    const Array<float> shade = Array<float>({0.0f}, stream).WithGrad(stream);
    std::optional<Texture2D> image = TrackTexel(2.0f, DescribeMode(), stream);
    const AnyArray grad = *image->GetGrad();
    const Decal decal = {*image, 3.0f};
    Tape tape;
    {
        const ScopedTape recording(tape);
        const KernelArgument held(decal, {*image});
        EXPECT_THROW(
            Launch(GetKernel("InspectDecal"), {1, 1, 1}, {held, shade}, stream), ArgumentError
        );
        Launch(GetKernel("ShadeDecal"), {1, 1, 1}, {held, shade}, stream);
    }
    image.reset();

    tape.Backward(shade);
    EXPECT_EQ(ListGrad(grad, stream), std::vector<float>{3.0f});
    tape.Zero();
    EXPECT_EQ(ListGrad(grad, stream), std::vector<float>{0.0f});
}

TEST_P(TEXTURE_texel_gradients, reach_textures_held_by_arrays_of_structs)
{
    const Stream stream = GetStream();
    const Array<float> shades = Zeros<float, 1>({2}, stream).WithGrad(stream);
    std::vector<Texture2D> images = {
        TrackTexel(2.0f, DescribeMode(), stream), TrackTexel(5.0f, DescribeMode(), stream)
    };
    const std::vector<AnyArray> grads = {*images[0].GetGrad(), *images[1].GetGrad()};
    const Array<Decal> decals(std::vector<Decal>{{images[0], 3.0f}, {images[1], 4.0f}}, stream);
    Tape tape;
    {
        const ScopedTape recording(tape);
        const KernelArgument held(decals, {images[0], images[1]});
        EXPECT_THROW(
            Launch(GetKernel("InspectDecals"), {1, 1, 1}, {held, shades}, stream), ArgumentError
        );
        Launch(GetKernel("ShadeDecals"), {2, 1, 1}, {held, shades}, stream);
    }
    images.clear();

    tape.Backward({{shades, Ones<float, 1>({2}, stream)}});
    EXPECT_EQ(ListGrad(grads[0], stream), std::vector<float>{3.0f});
    EXPECT_EQ(ListGrad(grads[1], stream), std::vector<float>{4.0f});
    tape.Zero();
    EXPECT_EQ(ListGrad(grads[0], stream), std::vector<float>{0.0f});
    EXPECT_EQ(ListGrad(grads[1], stream), std::vector<float>{0.0f});
}

TEST_P(TEXTURE_texel_gradients, reach_textures_of_structs_given_to_header_kernels)
{
    const Stream stream = GetStream();
    const Array<float> shades = Zeros<float, 1>({1}, stream).WithGrad(stream);
    std::optional<Texture2D> ground = TrackTexel(2.0f, DescribeMode(), stream);
    std::optional<Texture2D> layer = TrackTexel(5.0f, DescribeMode(), stream);
    const AnyArray ground_grad = *ground->GetGrad();
    const AnyArray layer_grad = *layer->GetGrad();
    const Array<Decal> layers(std::vector<Decal>{{*layer, 4.0f}}, stream);
    Tape tape;
    {
        const ScopedTape recording(tape);
        Launch(
            texture_gradient_test::ShadeDecals,
            {1, 1, 1},
            {{*ground, 3.0f}, {layers, {*layer}}, shades},
            stream
        );
    }
    ground.reset();
    layer.reset();

    tape.Backward({{shades, Ones<float, 1>({1}, stream)}});
    EXPECT_EQ(ListGrad(ground_grad, stream), std::vector<float>{3.0f * 4.0f * 5.0f});
    EXPECT_EQ(ListGrad(layer_grad, stream), std::vector<float>{4.0f * 3.0f * 2.0f});
    tape.Zero();
    EXPECT_EQ(ListGrad(ground_grad, stream), std::vector<float>{0.0f});
    EXPECT_EQ(ListGrad(layer_grad, stream), std::vector<float>{0.0f});
}

TEST_F(TEXTURE_texel_gradients_checks, need_real_texels_and_a_differentiable_kernel)
{
    const Stream stream = GetStream();
    TextureLayout layout;
    layout.allocation.requires_grad = true;
    const Texture2D tracked(stream, layout);
    layout.dtype = ScalarType::UInt32;
    EXPECT_THROW(Texture2D(stream, layout), ArgumentError);
    layout.dtype = ScalarType::UInt8;
    layout.num_channels = 4;
    layout.allocation.format = TextureFormat::Bc7RgbaUnorm;
    EXPECT_THROW(Texture2D(stream, layout), ArgumentError);

    EXPECT_THROW(tracked.GetGrad(1), ArgumentError);
    EXPECT_FALSE(Texture2D(stream, TextureLayout{}).GetGrad().has_value());

    Tape tape;
    const ScopedTape recording(tape);
    const Array<float> texel = Zeros<float, 1>({1}, stream);
    EXPECT_THROW(
        Launch(GetKernel("ReadTexel"), {1, 1, 1}, {tracked, texel}, stream), ArgumentError
    );
}

TEST_P(TEXTURE_texel_gradients, repeat_the_same_bits_on_a_deterministic_device)
{
    const ScopedDeviceConfig config(GetDevice(), {Determinism::RunToRun});

    const std::vector<float> first = DifferentiateCrowdedImage(GetParam(), GetStream());

    EXPECT_EQ(DifferentiateCrowdedImage(GetParam(), GetStream()), first);
}

INSTANTIATE_TEST_SUITE_P(
    each_mode,
    TEXTURE_texel_gradients,
    testing::Values(TextureMode::Hardware, TextureMode::Software),
    NameModeParameter
);
