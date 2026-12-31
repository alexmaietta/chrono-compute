// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/IndexedArray.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "chrono_compute/runtime/texture/Texture.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

using MODULE_launch = DeviceTest;

constexpr const char* kernels = R"slang(
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Transform.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void Scale(uniform ArrayView<float> values, uniform float factor, uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= values.shape[0])
        return;
    values[i] = factor * values[i];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void Move(uniform ArrayView<Vec3> points,
          uniform DevicePointer<uint> count,
          uniform Transform pose,
          uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i == 0)
        *count = uint(points.shape[0]);
    if (i >= points.shape[0])
        return;
    points[i] = TransformPoint(pose, points[i]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void DoubleSelected(uniform IndexedArrayView<float, 2> values, uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    int column = int(thread.y);
    if (row >= values.shape[0] || column >= values.shape[1])
        return;
    values[row, column] = 2.0 * values[row, column];
}
)slang";

struct Body {
    Vec3 position;
    Half charge;
};

constexpr const char* settle = R"slang(
#include "chrono_compute/runtime/types/ArrayView.h"

struct Body
{
    float3 position;
    half charge;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void Settle(uniform ArrayView<Body> bodies, uniform Body resting, uniform half charge)
{
    bodies[1] = resting;
    bodies[0].charge = charge;
}
)slang";

constexpr const char* read_red = R"slang(
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/TextureView.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void ReadRed(uniform Texture2DView<Unorm8Texels> texture, uniform ArrayView<float> red)
{
    red[0] = texture.Load(int2(0, 0)).x;
}
)slang";

constexpr const char* read_reds = R"slang(
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/TextureView.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void ReadReds(uniform Texture2DView first, uniform Texture2DView second, uniform ArrayView<float> reds)
{
    reds[0] = first.Load(int2(0, 0)).x;
    reds[1] = second.Load(int2(0, 0)).x;
}
)slang";

template <typename T>
Texture2D MakeTexel(T value, TextureMode mode, const Stream& stream)
{
    TextureSampling sampling;
    sampling.mode = mode;
    const Array<T, 2> texel(Array<T>(std::vector<T>{value}, stream).GetBuffer(), {1, 1});
    return Texture2D(texel, stream, {}, sampling);
}

constexpr const char* generic_scale = R"slang(
#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void Scale<T : IArithmetic>(uniform ArrayView<T> values, uniform T factor, uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < values.shape[0])
        values[i] = values[i] * factor;
}
)slang";

const Module& GetModule()
{
    static const Module module(kernels);
    return module;
}

}  // namespace

TEST_F(MODULE_launch, runs_a_kernel_on_arrays_and_values)
{
    const Array<float> values(std::vector<float>{1.0f, -2.0f, 3.0f}, GetStream());

    Launch(GetModule().GetKernel("Scale"), {3, 1, 1}, {values, 2.0f}, GetStream());

    EXPECT_EQ(values.List(GetStream()), (std::vector<float>{2.0f, -4.0f, 6.0f}));
}

TEST_F(MODULE_launch, passes_pointers_and_math_values)
{
    const Array<Vec3> points(
        std::vector<Vec3>{{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}}, GetStream()
    );
    const Array<uint32_t> count = Zeros<uint32_t>({1}, GetStream());
    const Transform shift = {{0.0f, 0.0f, 5.0f}, {0.0f, 0.0f, 0.0f, 1.0f}};

    Launch(GetModule().GetKernel("Move"), {2, 1, 1}, {points, count.GetPtr(), shift}, GetStream());
    const std::vector<Vec3> moved = points.List(GetStream());

    EXPECT_EQ(count.List(GetStream()), std::vector<uint32_t>{2});
    EXPECT_EQ(moved[1].y, 1.0f);
    EXPECT_EQ(moved[1].z, 5.0f);
}

TEST_F(MODULE_launch, rejects_arguments_of_another_type)
{
    const Kernel scale = GetModule().GetKernel("Scale");
    const Array<float> values = Zeros<float>({3}, GetStream());
    const Array<int32_t> integers = Zeros<int32_t>({3}, GetStream());
    const Array<float, 2> grid = Zeros<float, 2>({3, 3}, GetStream());
    const Stream stream = GetStream();

    EXPECT_THROW(Launch(scale, {3, 1, 1}, {values, 2}, stream), ArgumentError);
    EXPECT_THROW(Launch(scale, {3, 1, 1}, {integers, 2.0f}, stream), ArgumentError);
    EXPECT_THROW(Launch(scale, {3, 1, 1}, {grid, 2.0f}, stream), ArgumentError);
    EXPECT_THROW(Launch(scale, {3, 1, 1}, {values.GetPtr(), 2.0f}, stream), ArgumentError);
}

TEST_F(MODULE_launch, rejects_the_wrong_number_of_arguments)
{
    const Array<float> values = Zeros<float>({3}, GetStream());

    EXPECT_THROW(
        Launch(GetModule().GetKernel("Scale"), {3, 1, 1}, {values}, GetStream()), ArgumentError
    );
}

TEST_F(MODULE_launch, checks_the_size_of_raw_arguments)
{
    const float value = 1.0f;

    EXPECT_THROW(
        KernelArgument({ParameterKind::Value, dtype_for<double>}, &value, sizeof(value)),
        ArgumentError
    );
}

TEST_F(MODULE_launch, passes_structs_by_value_and_in_arrays)
{
    const Array<Body> bodies = Zeros<Body>({2}, GetStream());
    const Body resting = {{1.0f, 2.0f, 3.0f}, Half(4.0f)};

    Launch(
        Module(settle).GetKernel("Settle"), {1, 1, 1}, {bodies, resting, Half(0.5f)}, GetStream()
    );
    const std::vector<Body> settled = bodies.List(GetStream());

    EXPECT_EQ(float(settled[0].charge), 0.5f);
    EXPECT_EQ(float(settled[1].charge), 4.0f);
    EXPECT_EQ(settled[1].position.z, 3.0f);
}

TEST_F(MODULE_launch, rejects_structs_of_another_definition)
{
    const DataType mirrored =
        DefineStruct("Body", {{"charge", dtype_for<Half>}, {"position", dtype_for<Vec3>}});
    const Body resting = {};
    const Array<Body> bodies = Zeros<Body>({1}, GetStream());

    EXPECT_THROW(
        Launch(
            Module(settle).GetKernel("Settle"),
            {1, 1, 1},
            {bodies,
             KernelArgument({ParameterKind::Value, mirrored}, &resting, sizeof(resting)),
             Half(0.0f)},
            GetStream()
        ),
        ArgumentError
    );
}

TEST_F(MODULE_launch, remaps_indexed_axes_and_leaves_the_others_in_place)
{
    const Stream stream = GetStream();
    std::vector<float> values(12);
    std::iota(values.begin(), values.end(), 0.0f);
    const Array<float, 2> grid(Array<float>(values, stream).GetBuffer(), {3, 4});
    const Array<int32_t> rows(std::vector<int32_t>{2, 0}, stream);
    const IndexedArray selected(grid, {static_cast<const AnyArray&>(rows)}, stream);

    Launch(GetModule().GetKernel("DoubleSelected"), {2, 4, 1}, {selected}, stream);
    const std::vector<float> doubled = Array<float>(grid.GetBuffer(), {12}).List(stream);

    EXPECT_EQ(doubled[1], 2.0f);
    EXPECT_EQ(doubled[5], 5.0f);
    EXPECT_EQ(doubled[11], 22.0f);
}

TEST_F(MODULE_launch, reads_a_texture_through_a_view_of_its_encoding)
{
    const Texture2D texture = MakeTexel<uint8_t>(255, TextureMode::Software, GetStream());
    const Array<float> red = Zeros<float>({1}, GetStream());
    const Kernel kernel = Module(read_red).GetKernel("ReadRed");

    Launch(kernel, {1, 1, 1}, {texture, red}, GetStream());

    EXPECT_EQ(kernel.GetParameters()[0].type.encoding, TexelEncoding::Unorm8);
    EXPECT_EQ(red.List(GetStream()), std::vector<float>{1.0f});
}

TEST_F(MODULE_launch, rejects_a_texture_of_another_encoding_for_a_typed_view)
{
    const Texture2D texture = MakeTexel(1.0f, TextureMode::Software, GetStream());
    const Array<float> red = Zeros<float>({1}, GetStream());

    try
    {
        Launch(Module(read_red).GetKernel("ReadRed"), {1, 1, 1}, {texture, red}, GetStream());
        FAIL() << "A float texture was read as 8 bit unorm texels";
    }
    catch (const ArgumentError& error)
    {
        EXPECT_STREQ(
            error.what(),
            "Parameter texture of ReadRed takes Texture2DView<Unorm8Texels> but was given "
            "Texture2DView<Float32Texels>"
        );
    }
}

TEST_F(MODULE_launch, lets_threads_of_a_block_wait_for_each_other)
{
    const char* const rotate = R"slang(
#include "chrono_compute/runtime/types/ArrayView.h"

static const uint block_size = 8;
groupshared int waiting[block_size];

struct Place {
    uint local;
}

struct Seat {
    Place place;
}

int TakeFromNext(Seat seat)
{
    GroupMemoryBarrierWithGroupSync();
    int next = waiting[(seat.place.local + 1) % block_size];
    GroupMemoryBarrierWithGroupSync();
    return next;
}

[shader("compute")]
[numthreads(block_size, 1, 1)]
void RotateTwice(uniform ArrayView<int> values,
                 uint3 thread: SV_DispatchThreadID,
                 uint local: SV_GroupIndex)
{
    int i = int(thread.x);
    waiting[local] = values[i];
    for (int turn = 0; turn < 2; ++turn)
    {
        Seat seat;
        seat.place.local = local;
        waiting[local] = TakeFromNext(seat);
    }
    values[i] = waiting[local];
}
)slang";
    std::vector<int32_t> values(256);
    std::iota(values.begin(), values.end(), 0);
    const Array<int32_t> array(values, GetStream());

    Launch(Module(rotate).GetKernel("RotateTwice"), {256, 1, 1}, {array}, GetStream());

    std::vector<int32_t> rotated;
    for (const int32_t value : values)
        rotated.push_back(value / 8 * 8 + (value + 2) % 8);
    EXPECT_EQ(array.List(GetStream()), rotated);
}

TEST_F(MODULE_launch, reads_hardware_and_software_textures_alone_and_together)
{
    if (!GetDevice().SupportsHardwareTextures())
        GTEST_SKIP() << "Needs hardware textures";

    const Texture2D hardware = MakeTexel(0.25f, TextureMode::Hardware, GetStream());
    const Texture2D software = MakeTexel(0.75f, TextureMode::Software, GetStream());
    const Kernel kernel = Module(read_reds).GetKernel("ReadReds");
    const Array<float> reds = Zeros<float>({2}, GetStream());

    Launch(kernel, {1, 1, 1}, {hardware, hardware, reds}, GetStream());
    EXPECT_EQ(reds.List(GetStream()), (std::vector<float>{0.25f, 0.25f}));

    Launch(kernel, {1, 1, 1}, {software, software, reds}, GetStream());
    EXPECT_EQ(reds.List(GetStream()), (std::vector<float>{0.75f, 0.75f}));

    Launch(kernel, {1, 1, 1}, {hardware, software, reds}, GetStream());
    EXPECT_EQ(reds.List(GetStream()), (std::vector<float>{0.25f, 0.75f}));
}

TEST_F(MODULE_launch, specializes_a_generic_kernel_for_the_types_it_is_given)
{
    const Kernel scale = Module(generic_scale).GetKernel("Scale");
    const Array<float> floats(std::vector<float>{1.5f, -2.0f}, GetStream());
    const Array<int32_t> integers(std::vector<int32_t>{3, -4}, GetStream());

    Launch(scale, {2, 1, 1}, {floats, 2.0f}, GetStream());
    Launch(scale, {2, 1, 1}, {integers, 3}, GetStream());

    EXPECT_EQ(floats.List(GetStream()), (std::vector<float>{3.0f, -4.0f}));
    EXPECT_EQ(integers.List(GetStream()), (std::vector<int32_t>{9, -12}));
}
