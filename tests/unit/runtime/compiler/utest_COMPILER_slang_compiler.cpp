// SPDX-License-Identifier: BSD-3-Clause

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/compiler/DerivedSource.h"
#include "chrono_compute/runtime/compiler/KernelReflection.h"
#include "chrono_compute/runtime/compiler/SlangCompiler.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/types/Prelude.h"

using namespace chrono_compute;

namespace {

constexpr const char* traced = R"slang(
interface ITracer
{
    static float Trace(uint64_t scene, float distance);
}

struct HardwareTracer : ITracer
{
    static float Trace(uint64_t scene, float distance)
    {
        RayDesc ray = {float3(0), 0, float3(0, 0, 1), distance};
        RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
        query.TraceRayInline(RaytracingAccelerationStructure(scene), RAY_FLAG_NONE, 0xFF, ray);
        while (query.Proceed())
        {
        }
        return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? 1.0 : 0.0;
    }
}

struct SoftwareTracer : ITracer
{
    static float Trace(uint64_t scene, float distance)
    {
        return distance;
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void Trace<SceneTracer : ITracer>(uniform uint64_t scene, uniform float* distance)
{
    *distance = SceneTracer.Trace(scene, *distance);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void Clear(uniform float* distance)
{
    *distance = 0.0;
}
)slang";

constexpr const char* type_dependent = R"slang(
interface IPayload
{
    float Read();
}

[shader("compute")]
[numthreads(1, 1, 1)]
void ReadPayload<Payload : IPayload>(uniform Payload payload, uniform float* value)
{
    *value = payload.Read();
}
)slang";

constexpr const char* scaled = R"slang(
struct Placement
{
    float scale;
    float3 origin;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void Scale(uniform float3 axis, uniform float factor, uniform Placement placement, uniform float3* value)
{
    *value = axis * factor * placement.scale + placement.origin;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void ScaleDouble(uniform double factor, uniform double* value)
{
    *value *= factor;
}
)slang";

constexpr const char* namespaced = R"slang(
namespace outer::inner {
struct Payload
{
    float value;
}
}

[shader("compute")]
[numthreads(1, 1, 1)]
void Store(uniform outer::inner::Payload payload, uniform float* value)
{
    *value = payload.value;
}
)slang";

constexpr const char* register_limited = R"slang(
#include "chrono_compute/runtime/types/Prelude.h"

[shader("compute")]
[CudaMaxRegisters(64)]
[numthreads(1, 1, 1)]
void Limited<Value>(uniform float* value)
{
    *value = sizeof(Value);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void Unlimited(uniform float* value)
{
    *value = 0.0;
}
)slang";

bool DeclaresRayQueries(const std::vector<uint32_t>& spirv)
{
    constexpr size_t header_word_count = 5;
    constexpr uint32_t capability_opcode = 17;
    constexpr uint32_t ray_query_capability = 4472;

    for (size_t word = header_word_count; word < spirv.size(); word += spirv[word] >> 16)
    {
        const bool is_capability = (spirv[word] & 0xFFFF) == capability_opcode;
        if (is_capability && spirv[word + 1] == ray_query_capability)
            return true;
    }
    return false;
}

class COMPILER_slang_compiler : public ::testing::Test {
  protected:
    static const SlangCompiler& GetCompiler()
    {
        static const SlangCompiler compiler;
        return compiler;
    }
};

}  // namespace

TEST_F(COMPILER_slang_compiler, builds_plain_kernels_and_keeps_generic_ones_as_ir)
{
    const SpecializableModule compiled =
        GetCompiler().CompileSpecializable({"Main.slang", traced, {}, {}});

    ASSERT_EQ(compiled.module.kernels.size(), 1u);
    EXPECT_EQ(compiled.module.kernels[0].name, "Clear");
    ASSERT_EQ(compiled.generic_layouts.size(), 1u);
    EXPECT_EQ(compiled.generic_layouts[0].name, "Trace");
    ASSERT_EQ(compiled.generic_layouts[0].parameters.size(), 2u);
    EXPECT_EQ(compiled.generic_layouts[0].parameters[1].signature.offset, sizeof(uint64_t));
    EXPECT_FALSE(compiled.module.ir.empty());
}

TEST_F(COMPILER_slang_compiler, links_only_the_tracer_a_kernel_is_specialized_with)
{
    const SpecializableModule compiled =
        GetCompiler().CompileSpecializable({"Main.slang", traced, {}, {}});
    const CompiledModule hardware =
        GetCompiler().Specialize({{"Main", compiled.module.ir}, "Trace", {"HardwareTracer"}});
    const CompiledModule software =
        GetCompiler().Specialize({{"Main", compiled.module.ir}, "Trace", {"SoftwareTracer"}});

    ASSERT_EQ(hardware.kernels.size(), 1u);
    EXPECT_EQ(hardware.kernels[0].name, "Trace");
    EXPECT_EQ(HashSignature(hardware.kernels[0]), HashSignature(compiled.generic_layouts[0]));
    EXPECT_TRUE(DeclaresRayQueries(hardware.kernels[0].spirv));
    EXPECT_FALSE(DeclaresRayQueries(software.kernels.at(0).spirv));
    EXPECT_FALSE(DeclaresRayQueries(compiled.module.kernels[0].spirv));
}

TEST_F(COMPILER_slang_compiler, qualifies_structs_from_namespaces_for_cpp_and_keeps_short_names)
{
    const CompiledModule compiled = GetCompiler().Compile({"Namespaced.slang", namespaced, {}, {}});

    ASSERT_EQ(compiled.kernels.size(), 1u);
    EXPECT_EQ(compiled.kernels[0].parameters[0].cpp_type, "::outer::inner::Payload");
    ASSERT_EQ(compiled.structs.size(), 1u);
    EXPECT_EQ(compiled.structs[0].name, "Payload");
    EXPECT_EQ(compiled.structs[0].cpp_name, "::outer::inner::Payload");
}

TEST_F(COMPILER_slang_compiler, keeps_the_register_limit_of_plain_and_specialized_kernels)
{
    const std::filesystem::path sources = CHRONO_COMPUTE_SOURCE_DIR;
    const SpecializableModule compiled =
        GetCompiler().CompileSpecializable({"Main.slang", register_limited, {sources}, {}});
    const CompiledModule specialized =
        GetCompiler().Specialize({{"Main", compiled.module.ir}, "Limited", {"float"}});

    EXPECT_EQ(compiled.module.kernels[0].max_registers, unlimited_registers);
    EXPECT_EQ(specialized.kernels[0].max_registers, 64u);
}

TEST_F(COMPILER_slang_compiler, embeds_no_ir_without_generic_kernels)
{
    const SpecializableModule compiled = GetCompiler().CompileSpecializable(
        {"Plain.slang", "[shader(\"compute\")] [numthreads(1, 1, 1)] void Run() {}", {}, {}}
    );

    EXPECT_EQ(compiled.module.kernels.size(), 1u);
    EXPECT_TRUE(compiled.generic_layouts.empty());
    EXPECT_TRUE(compiled.module.ir.empty());
}

TEST_F(COMPILER_slang_compiler, rejects_generic_kernels_with_parameters_of_unknown_layout)
{
    try
    {
        GetCompiler().CompileSpecializable({"Payload.slang", type_dependent, {}, {}});
        FAIL() << "A parameter typed by a type parameter was accepted";
    }
    catch (const ArgumentError& error)
    {
        EXPECT_STREQ(
            error.what(),
            "Parameter payload of ReadPayload has a type that depends on the kernel's type "
            "parameters, so its layout is unknown until the kernel is specialized"
        );
    }
}

TEST_F(COMPILER_slang_compiler, reports_a_specialized_kernel_the_module_lacks)
{
    const SpecializableModule compiled =
        GetCompiler().CompileSpecializable({"Main.slang", traced, {}, {}});
    try
    {
        GetCompiler().Specialize({{"Main", compiled.module.ir}, "Missing", {}});
        FAIL() << "A missing kernel was specialized";
    }
    catch (const ArgumentError& error)
    {
        EXPECT_STREQ(error.what(), "Main has no kernel named Missing");
    }
}

TEST_F(COMPILER_slang_compiler, builds_a_backward_module_for_each_differentiable_kernel)
{
    constexpr const char* plain = R"slang(
#include "chrono_compute/runtime/array/GradArrayView.h"

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void Square(uniform GradArrayView<float> value, uniform GradArrayView<float> square)
{
    square[0] = value[0] * value[0];
}
)slang";
    const std::filesystem::path sources = CHRONO_COMPUTE_SOURCE_DIR;

    const SpecializableModule compiled =
        GetCompiler().CompileSpecializable({"Main.slang", plain, {sources}, {}});

    ASSERT_TRUE(compiled.variants.at(0).backward);
    EXPECT_EQ(compiled.variants[0].backward->kernels[0].name, "SquareBackward");
    EXPECT_FALSE(compiled.variants[0].backward->cuda_source.empty());
}

TEST_F(COMPILER_slang_compiler, builds_deterministic_modules_only_for_kernels_that_need_them)
{
    constexpr const char* mixed = R"slang(
#include "chrono_compute/runtime/array/AppendArrayView.h"
#include "chrono_compute/runtime/atomics/Atomics.slang"

[shader("compute")]
[numthreads(1, 1, 1)]
void AddFloat(uniform ArrayView<float> sum)
{
    AtomicAdd(sum, 0, 1.0f);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void AddDouble(uniform ArrayView<double> sum)
{
    AtomicAdd(sum, 0, 1.0);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void AppendOne(uniform AppendArrayView<int> list)
{
    Append(list, 1);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void CountOne(uniform ArrayView<int> count, uniform ArrayView<float> largest)
{
    AtomicAdd(count, 0, 1);
    AtomicMax(largest, 0, 1.0f);
}
)slang";
    const SlangSource source = {"Main.slang", mixed, {CHRONO_COMPUTE_SOURCE_DIR}, {}};

    const SpecializableModule built = GetCompiler().CompileSpecializable(source);
    const SpecializableModule skipped =
        GetCompiler().CompileSpecializable(source, DeterministicVariants::Skip);

    ASSERT_EQ(built.variants.size(), 4u);
    EXPECT_TRUE(built.variants[0].deterministic);
    EXPECT_TRUE(built.variants[1].deterministic);
    EXPECT_TRUE(built.variants[2].deterministic);
    EXPECT_FALSE(built.variants[3].deterministic);
    EXPECT_FALSE(skipped.variants.at(0).deterministic);
}

TEST_F(COMPILER_slang_compiler, specializes_the_backward_module_of_a_generic_kernel)
{
    constexpr const char* generic = R"slang(
#include "chrono_compute/runtime/array/GradArrayView.h"

interface ICurve
{
    [Differentiable]
    static float Bend(float value);
}

struct Parabola : ICurve
{
    [Differentiable]
    static float Bend(float value)
    {
        return value * value;
    }
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void Bend<Curve : ICurve>(uniform GradArrayView<float> value, uniform GradArrayView<float> bent)
{
    bent[0] = Curve.Bend(value[0]);
}
)slang";
    const std::filesystem::path sources = CHRONO_COMPUTE_SOURCE_DIR;

    const SpecializableModule compiled =
        GetCompiler().CompileSpecializable({"Main.slang", generic, {sources}, {}});
    ASSERT_TRUE(compiled.generic_variants.at(0).backward);
    const GenericVariant& backward = *compiled.generic_variants[0].backward;
    const CompiledModule parabola = GetCompiler().Specialize(
        {{"Main", compiled.variant_ir.backward}, backward.name, {"Parabola"}}
    );

    EXPECT_EQ(parabola.kernels.at(0).name, "BendBackward");
    EXPECT_EQ(HashSignature(parabola.kernels[0]), HashSignature(compiled.generic_layouts.at(0)));
    EXPECT_FALSE(parabola.cuda_source.empty());
}

TEST_F(COMPILER_slang_compiler, gives_each_kernel_only_the_vulkan_code_it_runs)
{
    constexpr const char* mixed = R"slang(
[shader("compute")]
[numthreads(1, 1, 1)]
void Trace(uniform uint64_t scene, uniform uint* hits)
{
    RayQuery<RAY_FLAG_NONE> query;
    RayDesc ray = {float3(0.0), 0.0, float3(0.0, 0.0, 1.0), 1.0};
    query.TraceRayInline(RaytracingAccelerationStructure(scene), RAY_FLAG_NONE, 0xFF, ray);
    query.Proceed();
    hits[0] = query.CommittedStatus();
}

[shader("compute")]
[numthreads(1, 1, 1)]
void Clear(uniform uint* hits)
{
    hits[0] = 0;
}
)slang";

    const CompiledModule module = GetCompiler().Compile({"Main.slang", mixed, {}, {}});

    ASSERT_EQ(module.kernels.size(), 2u);
    EXPECT_TRUE(DeclaresRayQueries(module.kernels[0].spirv));
    EXPECT_FALSE(DeclaresRayQueries(module.kernels[1].spirv));
}

TEST_F(COMPILER_slang_compiler, leaves_metal_out_unless_asked)
{
    const SlangCompiler compiler(MetalOutput::None);
    const CompiledModule module = compiler.Compile({"scaled.slang", scaled, {}, {}});

    EXPECT_TRUE(module.kernels.at(0).metal.source.empty());
    EXPECT_TRUE(module.kernels.at(0).metal.diagnostics.empty());
}

TEST_F(COMPILER_slang_compiler, keeps_metal_kernels_next_to_ones_that_need_doubles)
{
    const SlangCompiler compiler(MetalOutput::Source);
    const CompiledModule module = compiler.Compile({"scaled.slang", scaled, {}, {}});

    const MetalProgram& single = module.kernels.at(0).metal;
    EXPECT_NE(single.source.find("[[kernel]] void Scale("), std::string::npos);
    EXPECT_TRUE(single.diagnostics.empty());

    const MetalProgram& with_doubles = module.kernels.at(1).metal;
    EXPECT_TRUE(with_doubles.source.empty());
    EXPECT_NE(with_doubles.diagnostics.find("double"), std::string::npos);
}

TEST_F(COMPILER_slang_compiler, moves_parameters_to_their_metal_offsets)
{
    const SlangCompiler compiler(MetalOutput::Source);
    const CompiledModule module = compiler.Compile({"scaled.slang", scaled, {}, {}});

    std::vector<std::array<size_t, 3>> moves;
    for (const ParameterMove& move : module.kernels.at(0).metal.parameter_moves)
        moves.push_back({move.source, move.target, move.size});

    const std::vector<std::array<size_t, 3>> expected = {
        {0, 0, 12}, {12, 16, 4}, {16, 32, 4}, {20, 48, 12}, {32, 64, 8}
    };
    EXPECT_EQ(moves, expected);
}

TEST_F(COMPILER_slang_compiler, keeps_shaders_apart_from_the_kernels_cuda_runs)
{
    constexpr const char* drawn = R"slang(
[shader("vertex")]
float4 PlaceCorner(uint vertex : SV_VertexID, uniform float4* corners) : SV_Position
{
    return corners[vertex];
}

[shader("fragment")]
float4 FillColor(float4 position : SV_Position, uniform float4* corners) : SV_Target
{
    return corners[0];
}

[shader("compute")]
[numthreads(1, 1, 1)]
void Clear(uniform float4* corners)
{
    corners[0] = float4(0.0);
}
)slang";
    const SlangCompiler compiler(MetalOutput::Source);
    const CompiledModule module = compiler.Compile({"drawn.slang", drawn, {}, {}});

    ASSERT_EQ(module.kernels.size(), 1u);
    EXPECT_EQ(module.kernels[0].name, "Clear");
    EXPECT_NE(module.cuda_source.find("Clear"), std::string::npos);
    EXPECT_EQ(module.cuda_source.find("PlaceCorner"), std::string::npos);

    ASSERT_EQ(module.shaders.size(), 2u);
    EXPECT_EQ(module.shaders[0].parameters.size(), 1u);
    EXPECT_NE(module.shaders[0].metal.source.find("[[vertex]]"), std::string::npos);
    EXPECT_NE(module.shaders[1].metal.source.find("[[fragment]]"), std::string::npos);
}

TEST_F(COMPILER_slang_compiler, samples_stores_and_traces_in_one_metal_kernel)
{
    constexpr const char* textured = R"slang(
#include "chrono_compute/runtime/graphics/AccelerationStructures.slang"
#include "chrono_compute/runtime/texture/TextureSampling.slang"

using namespace chrono_compute;

[shader("compute")]
[numthreads(1, 1, 1)]
void Shade(uniform Texture2DView<AnyTexels> texture, uniform uint64_t scene)
{
    RayDesc ray = {float3(0), 0, float3(0, 0, 1), 1.0};
    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(FindAccelerationStructure(scene), RAY_FLAG_NONE, 0xFF, ray);
    while (query.Proceed())
    {
    }
    texture.Store(int2(0), query.CommittedRayT() * texture.Sample(float2(0.5)));
}
)slang";
    const SlangCompiler compiler(MetalOutput::Source);
    const CompiledModule module =
        compiler.Compile({"textured.slang", textured, {CHRONO_COMPUTE_SOURCE_DIR}, {}});

    const MetalProgram& metal = module.kernels.at(0).metal;
    EXPECT_EQ(metal.diagnostics.find("error"), std::string::npos) << metal.diagnostics;
    EXPECT_NE(metal.source.find("texture2d<float, access::sample>"), std::string::npos);
    EXPECT_NE(metal.source.find("texture2d<uint, access::read_write>"), std::string::npos);
    EXPECT_NE(metal.source.find("intersection_query"), std::string::npos);
}

TEST_F(COMPILER_slang_compiler, declares_the_thread_index_of_deterministic_kernels_once)
{
    constexpr const char* appending = R"slang(
[shader("compute")]
[numthreads(1, 1, 1)]
void AddSpace(uniform float* values, uint3 thread : SV_DispatchThreadID)
{
    values[thread.z] += 1.0f;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void AddPlane(uint2 pixel : SV_DispatchThreadID, uniform float* values)
{
    values[pixel.y] += 1.0f;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void AddLine(uniform float* values, uint index : SV_DispatchThreadID)
{
    values[index] += 1.0f;
}
)slang";
    constexpr std::string_view position = "[[thread_position_in_grid]]";
    const SlangSource source = {"appending.slang", appending, {CHRONO_COMPUTE_SOURCE_DIR}, {}};
    const SlangCompiler compiler(MetalOutput::Source);

    const CompiledModule module =
        compiler.Compile(MakeDeterministicSource(source, compiler.Compile(source).kernels));

    ASSERT_EQ(module.kernels.size(), 3u);
    for (const CompiledKernel& kernel : module.kernels)
    {
        const size_t declared = kernel.metal.source.find(position);
        ASSERT_NE(declared, std::string::npos) << kernel.metal.diagnostics;
        EXPECT_EQ(kernel.metal.source.find(position, declared + 1), std::string::npos)
            << kernel.metal.source;
    }
}

TEST_F(COMPILER_slang_compiler, measures_line_footprints_without_a_length_metal_lacks)
{
    constexpr const char* sampled = R"slang(
#include "chrono_compute/runtime/texture/TextureFiltering.slang"

using namespace chrono_compute;

[shader("compute")]
[numthreads(1, 1, 1)]
void MeasureLine(uniform float* lengths)
{
    lengths[0] = FindFootprintLod(float1(lengths[1]), float1(lengths[2]));
}
)slang";
    const SlangCompiler compiler(MetalOutput::Source);
    const CompiledModule module =
        compiler.Compile({"sampled.slang", sampled, {CHRONO_COMPUTE_SOURCE_DIR}, {}});

    const MetalProgram& metal = module.kernels.at(0).metal;
    EXPECT_NE(metal.source.find("abs("), std::string::npos) << metal.diagnostics;
    EXPECT_EQ(metal.source.find("length("), std::string::npos) << metal.source;
}

TEST_F(COMPILER_slang_compiler, splits_hash_map_keys_where_metal_swaps_only_words)
{
    constexpr const char* mapped = R"slang(
#include "chrono_compute/collections/HashMap.slang"

[shader("compute")]
[numthreads(1, 1, 1)]
void Remember(uniform uint64_t map, uniform uint64_t* keys)
{
    HashMapInsert(map, keys[0], 1);
    HashMapErase(map, keys[1]);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void SwapWide(uniform uint64_t* words)
{
    words[1] = CompareExchange<uint64_t>(words, 1, 2);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void AddWide(uniform int64_t* words)
{
    AddOperation.Apply<int64_t>(words, 1);
}
)slang";
    const SlangCompiler compiler(MetalOutput::Source);
    const CompiledModule module =
        compiler.Compile({"mapped.slang", mapped, {CHRONO_COMPUTE_SOURCE_DIR}, {}});

    const MetalProgram& map = module.kernels.at(0).metal;
    EXPECT_NE(map.source.find("atomic_compare_exchange"), std::string::npos) << map.diagnostics;
    EXPECT_EQ(map.source.find("atomic<ulong>"), std::string::npos);

    for (const size_t index : {1, 2})
    {
        const MetalProgram& wide = module.kernels.at(index).metal;
        EXPECT_TRUE(wide.source.empty());
        EXPECT_NE(wide.diagnostics.find("no 64-bit atomics"), std::string::npos)
            << wide.diagnostics;
    }
}
