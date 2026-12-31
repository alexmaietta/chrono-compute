// SPDX-License-Identifier: BSD-3-Clause

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/KernelCache.h"
#include "chrono_compute/runtime/module/Module.h"
#include "support/TemporaryKernelCache.h"

using namespace chrono_compute;

namespace {

constexpr const char* two_kernels = R"slang(
[shader("compute")]
[numthreads(64, 1, 1)]
void First(uint3 thread: SV_DispatchThreadID)
{
}

[shader("compute")]
[numthreads(8, 4, 2)]
void Second(uint3 thread: SV_DispatchThreadID)
{
}
)slang";

constexpr const char* every_parameter_kind = R"slang(
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Transform.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void Inspect(uniform ArrayView<Vec3, 2> points,
             uniform DevicePointer<uint> counter,
             uniform Transform pose,
             uniform float scale,
             uint3 thread: SV_DispatchThreadID)
{
}
)slang";

constexpr const char* lights = R"slang(
#include "chrono_compute/runtime/types/ArrayView.h"

struct Tint
{
    float3 color;
    half weight;
};

struct Light
{
    double power;
    Tint tint;
    uint8_t flag;
};

struct Weights
{
    float values[3];
};

[shader("compute")]
[numthreads(1, 1, 1)]
void Shine(uniform ArrayView<Light> lights, uniform Tint tint, uniform ArrayView<Weights> weights)
{
}
)slang";

constexpr const char* uses_body = R"slang(
#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void Weigh(uniform ArrayView<Body> bodies, uniform Body body)
{
}
)slang";

constexpr const char* generic_scale = R"slang(
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/TextureView.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void Scale<T : IArithmetic>(uniform ArrayView<T> values, uniform T factor, uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < values.shape[0])
        values[i] = values[i] * factor;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void ReadRed<E : ITexelEncoding>(uniform Texture2DView<E> texture, uniform ArrayView<float> red)
{
    red[0] = texture.Load(int2(0, 0)).x;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void Copy<T>(uniform ArrayView<T> source, uniform ArrayView<T> target)
{
    target[0] = source[0];
}

[shader("compute")]
[numthreads(1, 1, 1)]
void Clear(uniform ArrayView<float> values)
{
    values[0] = 0.0;
}
)slang";

const Module& GetGenericModule()
{
    static const Module module(generic_scale);
    return module;
}

std::string CatchArgumentError(const std::function<void()>& call)
{
    try
    {
        call();
    }
    catch (const ArgumentError& error)
    {
        return error.what();
    }
    return "";
}

std::vector<uint32_t> CopySpirv(const Kernel& kernel)
{
    const KernelCode& code = kernel.GetCode();
    return {code.spirv, code.spirv + code.spirv_word_count};
}

}  // namespace

TEST(MODULE_module, lists_its_kernels_with_their_block_shapes)
{
    const std::vector<Kernel> kernels = Module(two_kernels).GetKernels();

    ASSERT_EQ(kernels.size(), 2u);
    EXPECT_EQ(kernels[0].GetName(), "First");
    EXPECT_EQ(kernels[1].GetName(), "Second");
    EXPECT_EQ(kernels[1].GetBlockShape(), (std::array<uint32_t, 3>{8, 4, 2}));
}

TEST(MODULE_module, reflects_every_parameter_kind_with_its_offset)
{
    const Kernel kernel = Module(every_parameter_kind).GetKernel("Inspect");
    const std::vector<KernelParameter>& parameters = kernel.GetParameters();

    ASSERT_EQ(parameters.size(), 4u);
    EXPECT_EQ(parameters[0].type, (ParameterType{ParameterKind::Array, dtype_for<Vec3>, 2}));
    EXPECT_EQ(parameters[1].type, (ParameterType{ParameterKind::Pointer, dtype_for<uint32_t>}));
    EXPECT_EQ(parameters[2].type, (ParameterType{ParameterKind::Value, dtype_for<Transform>}));
    EXPECT_EQ(parameters[3].type, (ParameterType{ParameterKind::Value, dtype_for<float>}));
    EXPECT_EQ(parameters[1].offset, 24u);
    EXPECT_EQ(parameters[3].offset, 60u);
    EXPECT_EQ(kernel.GetCode().parameter_size, 64u);
}

TEST(MODULE_module, keeps_the_name_it_was_given)
{
    EXPECT_EQ(Module(two_kernels).GetName(), "module");
    EXPECT_EQ(Module(two_kernels, {}, "physics").GetName(), "physics");
}

TEST(MODULE_module, rejects_unknown_kernel_names)
{
    const Module module(two_kernels);

    EXPECT_THROW(module.GetKernel("Third"), ArgumentError);
}

TEST(MODULE_module, reports_slang_diagnostics)
{
    try
    {
        Module("void Broken( {");
        FAIL() << "Compiling broken Slang should throw";
    }
    catch (const ArgumentError& error)
    {
        EXPECT_NE(std::string(error.what()).find("module.slang"), std::string::npos);
    }
}

TEST(MODULE_module, shares_one_identity_between_modules_of_the_same_source)
{
    const Module module(two_kernels);
    const Module twin(two_kernels);

    EXPECT_EQ(module.GetKernel("First").GetCode().hash, twin.GetKernel("First").GetCode().hash);
    EXPECT_NE(module.GetKernel("First").GetCode().hash, module.GetKernel("Second").GetCode().hash);
}

TEST(MODULE_module, compiles_the_same_bits_every_time)
{
    const TemporaryKernelCache cache;
    const std::vector<uint32_t> first =
        CopySpirv(Module(every_parameter_kind).GetKernel("Inspect"));
    ClearKernelCache();
    const std::vector<uint32_t> second =
        CopySpirv(Module(every_parameter_kind).GetKernel("Inspect"));

    EXPECT_EQ(first, second);
}

TEST(MODULE_module, compiles_debug_modules_with_index_checks)
{
    const char* clear_first = R"slang(
#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void ClearFirst(uniform ArrayView<float> values)
{
    values[0] = 0.0;
}
)slang";

    const Kernel release = Module(clear_first).GetKernel("ClearFirst");
    SetKernelMode(KernelMode::Debug);
    const Kernel debug = Module(clear_first).GetKernel("ClearFirst");
    SetKernelMode(KernelMode::Release);

    EXPECT_NE(release.GetCode().hash, debug.GetCode().hash);
    EXPECT_GT(debug.GetCode().spirv_word_count, release.GetCode().spirv_word_count);
    EXPECT_EQ(GetKernelMode(), KernelMode::Release);
}

TEST(MODULE_module, describes_the_structs_declared_in_slang)
{
    const DataType tint =
        DefineStruct("Tint", {{"color", dtype_for<Vec3>}, {"weight", dtype_for<Half>}});
    const DataType light = DefineStruct(
        "Light", {{"power", dtype_for<double>}, {"tint", tint}, {"flag", dtype_for<uint8_t>}}
    );
    const DataType weights = {ScalarType::UInt8, ElementKind::Struct, 12};

    const std::vector<KernelParameter> parameters =
        Module(lights).GetKernel("Shine").GetParameters();

    EXPECT_EQ(parameters[0].type, (ParameterType{ParameterKind::Array, light, 1}));
    EXPECT_EQ(parameters[1].type, (ParameterType{ParameterKind::Value, tint}));
    EXPECT_EQ(parameters[2].type, (ParameterType{ParameterKind::Array, weights, 1}));
}

TEST(MODULE_module, declares_the_structs_it_is_given)
{
    const DataType body =
        DefineStruct("Body", {{"position", dtype_for<Vec3>}, {"mass", dtype_for<double>}});

    const std::vector<KernelParameter> parameters =
        Module(uses_body, {}, "bodies", {body}).GetKernel("Weigh").GetParameters();

    EXPECT_EQ(parameters[0].type, (ParameterType{ParameterKind::Array, body, 1}));
    EXPECT_EQ(parameters[1].type, (ParameterType{ParameterKind::Value, body}));
}

TEST(MODULE_module, rejects_structs_without_known_fields)
{
    const DataType opaque = {ScalarType::UInt8, ElementKind::Struct, 16};

    EXPECT_THROW(Module(uses_body, {}, "bodies", {opaque}), ArgumentError);
    EXPECT_THROW(Module(uses_body, {}, "bodies", {dtype_for<float>}), ArgumentError);
}

TEST(MODULE_module, lists_generic_kernels_with_their_type_parameters)
{
    const Kernel scale = GetGenericModule().GetKernel("Scale");
    const Kernel clear = GetGenericModule().GetKernel("Clear");

    EXPECT_EQ(GetGenericModule().GetKernels().size(), 4u);
    EXPECT_TRUE(scale.IsGeneric());
    EXPECT_EQ(scale.GetTypeParameters(), std::vector<std::string>{"T"});
    EXPECT_EQ(scale.GetBlockShape(), (std::array<uint32_t, 3>{64, 1, 1}));
    EXPECT_FALSE(clear.IsGeneric());
    EXPECT_TRUE(clear.GetTypeParameters().empty());
    EXPECT_EQ(
        CatchArgumentError([&] { scale.GetCode(); }),
        "Scale is generic, specialize it before launching it"
    );
}

TEST(MODULE_module, specializes_a_generic_kernel_once_per_type_list)
{
    const Kernel scale = GetGenericModule().GetKernel("Scale");

    const Kernel floats = scale.Specialize({"float"});
    const Kernel twin = scale.Specialize({"float"});
    const Kernel integers = scale.Specialize({"int"});

    EXPECT_FALSE(floats.IsGeneric());
    EXPECT_EQ(floats.GetName(), "Scale");
    EXPECT_EQ(
        floats.GetParameters()[0].type, (ParameterType{ParameterKind::Array, dtype_for<float>, 1})
    );
    EXPECT_EQ(
        integers.GetParameters()[1].type, (ParameterType{ParameterKind::Value, dtype_for<int32_t>})
    );
    EXPECT_EQ(&floats.GetCode(), &twin.GetCode());
    EXPECT_EQ(
        CatchArgumentError([&] { GetGenericModule().GetKernel("Clear").Specialize({"float"}); }),
        "Clear is not generic, so it takes no type arguments"
    );
}

TEST(MODULE_module, infers_type_arguments_from_argument_types)
{
    const Kernel scale = GetGenericModule().GetKernel("Scale");
    const Kernel read_red = GetGenericModule().GetKernel("ReadRed");
    const ParameterType half_values = {ParameterKind::Array, dtype_for<Half>, 1};
    const ParameterType bytes_texture = {
        ParameterKind::Texture2D, dtype_for<Texture2DView>, 0, TexelEncoding::Unorm8
    };
    const ParameterType compressed_texture = {
        ParameterKind::Texture2D, dtype_for<Texture2DView>, 0, TexelEncoding::Compressed
    };
    const ParameterType red = {ParameterKind::Array, dtype_for<float>, 1};

    EXPECT_EQ(
        read_red.InferTypeArguments({bytes_texture, red}), std::vector<std::string>{"Unorm8Texels"}
    );
    EXPECT_EQ(
        read_red.InferTypeArguments({compressed_texture, red}),
        std::vector<std::string>{"AnyTexels"}
    );
    EXPECT_EQ(
        scale.InferTypeArguments({half_values, {ParameterKind::Value, dtype_for<float>}}),
        std::vector<std::string>{"half"}
    );
    EXPECT_EQ(
        CatchArgumentError([&] {
            GetGenericModule().GetKernel("Copy").InferTypeArguments(
                {half_values, {ParameterKind::Array, dtype_for<float>, 1}}
            );
        }),
        "Copy infers T as half from source but as float from target"
    );
}
