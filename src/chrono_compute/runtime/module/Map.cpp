// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/module/Map.h"

#include <algorithm>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>

#include "chrono_compute/runtime/array/ArrayShape.h"
#include "chrono_compute/runtime/compiler/SlangCompiler.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/module/Module.h"
#include "chrono_compute/runtime/module/ModuleCache.h"
#include "chrono_compute/runtime/module/SlangTypes.h"

namespace chrono_compute {

namespace {

constexpr uint32_t block_size = 256;
constexpr uint32_t longest_row = portable_group_count * block_size;

using Shape = std::vector<int32_t>;

void RequireMappable(const MapFunction& function, const std::vector<KernelArgument>& inputs)
{
    bool has_array = false;
    for (const KernelArgument& input : inputs)
    {
        const ParameterKind kind = input.GetType().kind;
        const bool is_constant = kind == ParameterKind::Value && !input.FindStructure();
        if (kind != ParameterKind::Array && !is_constant)
            throw ArgumentError(
                "Mapping {} takes arrays and constants, not {}",
                function.name,
                input.GetType().GetName()
            );
        has_array = has_array || kind == ParameterKind::Array;
    }
    if (!has_array)
        throw ArgumentError("Mapping {} needs at least one array", function.name);
}

Shape BroadcastShapes(const Shape& first, const Shape& second)
{
    const Shape& longer = first.size() >= second.size() ? first : second;
    const Shape& shorter = first.size() >= second.size() ? second : first;
    const size_t leading = longer.size() - shorter.size();

    Shape broadcast = longer;
    for (size_t axis = 0; axis < shorter.size(); ++axis)
    {
        int32_t& extent = broadcast[leading + axis];
        const bool matches = extent == shorter[axis] || extent == 1 || shorter[axis] == 1;
        if (!matches)
            throw ArgumentError(
                "Shapes with extents {} and {} do not broadcast together", extent, shorter[axis]
            );
        extent = extent == 1 ? shorter[axis] : extent;
    }
    return broadcast;
}

Shape BroadcastInputs(const std::vector<KernelArgument>& inputs)
{
    Shape shape;
    for (const KernelArgument& input : inputs)
    {
        if (const auto array = input.FindArray())
            shape = BroadcastShapes(shape, array->get().GetShape());
    }
    return shape;
}

class MapSource {
  public:
    MapSource(
        const MapFunction& function,
        const std::vector<KernelArgument>& inputs,
        int32_t dimension_count
    )
        : m_function(function),
          m_dimension_count(dimension_count)
    {
        for (const KernelArgument& input : inputs)
            m_inputs.push_back(input.GetType());
    }

    std::vector<std::string> GetKey() const
    {
        std::vector<std::string> key = {
            m_function.name,
            WriteFunctionSource(),
            std::to_string(m_dimension_count),
            std::to_string(static_cast<int>(GetKernelMode()))
        };
        for (const std::filesystem::path& directory : m_function.include_directories)
            key.push_back(directory.u8string());
        for (const ParameterType& input : m_inputs)
            key.push_back(NameSlangType(input.dtype) + " " + std::to_string(input.ndim));
        return key;
    }

    Kernel Compile() const
    {
        const Module module(
            WriteKernel(DescribeFunctionCall()), m_function.include_directories, "map"
        );
        return module.GetKernel("MapElements");
    }

  private:
    std::string WriteFunctionSource() const
    {
        return "#include \"chrono_compute/runtime/array/GradArrayView.h\"\n"
               "#include \"chrono_compute/runtime/module/MapPosition.slang\"\n" +
               DeclareStructs(m_function.structs) + m_function.source + "\n";
    }

    SlangCallResult DescribeFunctionCall() const
    {
        std::vector<std::string> types;
        for (const ParameterType& input : m_inputs)
            types.push_back(NameSlangType(input.dtype));
        return DescribeOrLoadCall(
            {"map.slang", WriteFunctionSource(), m_function.include_directories, {}},
            {m_function.name, types}
        );
    }

    std::string WriteKernel(const SlangCallResult& result) const
    {
        const bool is_differentiable =
            result.is_differentiable && result.dtype && result.dtype->IsDifferentiable();

        std::ostringstream parameters;
        std::ostringstream arguments;
        for (size_t index = 0; index < m_inputs.size(); ++index)
        {
            const ParameterType& input = m_inputs[index];
            const std::string name = FormatText("input{}", index);
            const char* separator = index == 0 ? "" : ", ";
            const std::string type = NameSlangType(input.dtype);
            if (input.kind == ParameterKind::Value)
            {
                parameters << "uniform " << type << " " << name << ", ";
                arguments << separator << name;
                continue;
            }

            const bool has_gradient = is_differentiable && input.dtype.IsDifferentiable();
            const std::string position = FormatText("BroadcastPosition(position, {}.shape)", name);
            parameters << WriteView(type, input.ndim, has_gradient) << " " << name << ", ";
            arguments << separator
                      << (has_gradient ? FormatText("{}.Load({})", name, position)
                                       : FormatText("*{}.Locate({})", name, position));
        }

        const char* store = is_differentiable ? "result.Store(position, value)"
                                              : "WriteElement(result.Locate(position), value)";
        std::ostringstream text;
        text << WriteFunctionSource() << (is_differentiable ? "[Differentiable]\n" : "")
             << "[shader(\"compute\")]\n[numthreads(" << block_size << ", 1, 1)]\n"
             << "void MapElements(" << parameters.str()
             << WriteView(result.type, m_dimension_count, is_differentiable)
             << " result, uint3 thread: SV_DispatchThreadID)\n{\n"
             << "    int element = int(thread.x + thread.y * " << longest_row << "u);\n"
             << "    if (element < CountMapElements(result.shape))\n    {\n"
             << "        int position[" << m_dimension_count
             << "] = FindMapPosition(result.shape, element);\n"
             << "        " << result.type << " value = " << m_function.name << "("
             << arguments.str() << ");\n"
             << "        " << store << ";\n    }\n}\n";
        return text.str();
    }

    static std::string WriteView(
        const std::string& type,
        int32_t dimension_count,
        bool has_gradient
    )
    {
        return FormatText(
            "uniform {}<{}, {}>",
            has_gradient ? "GradArrayView" : "ArrayView",
            type,
            dimension_count
        );
    }

    MapFunction m_function;
    std::vector<ParameterType> m_inputs;
    int32_t m_dimension_count;
};

Kernel FindMapKernel(const MapSource& source)
{
    static std::mutex mutex;
    static std::map<std::vector<std::string>, Kernel> kernels;

    const std::vector<std::string> key = source.GetKey();
    const std::lock_guard<std::mutex> lock(mutex);
    const auto found = kernels.find(key);
    if (found != kernels.end())
        return found->second;
    return kernels.emplace(key, source.Compile()).first->second;
}

void LaunchMap(
    const Kernel& kernel,
    std::vector<KernelArgument> arguments,
    const AnyArray& out,
    const Stream& stream
)
{
    const size_t count = out.GetSize();
    if (count == 0)
        return;
    if (count > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
        throw ArgumentError("Mapping {} elements exceeds the kernel element limit", count);

    const uint32_t element_count = static_cast<uint32_t>(count);
    const uint32_t row_count = (element_count + longest_row - 1) / longest_row;
    arguments.push_back(out);
    Launch(kernel, {std::min(element_count, longest_row), row_count, 1}, arguments, stream);
}

bool AnyRequiresGrad(const std::vector<KernelArgument>& inputs)
{
    return std::any_of(inputs.begin(), inputs.end(), [](const KernelArgument& input) {
        const auto array = input.FindArray();
        return array && array->get().RequiresGrad();
    });
}

}  // namespace

AnyArray Map(
    const MapFunction& function,
    const std::vector<KernelArgument>& inputs,
    const Stream& stream
)
{
    RequireMappable(function, inputs);
    const Shape shape = BroadcastInputs(inputs);
    const Kernel kernel = FindMapKernel({function, inputs, static_cast<int32_t>(shape.size())});

    AnyArray out = Empty(shape, kernel.GetParameters().back().type.dtype, stream.GetDevice());
    if (kernel.IsDifferentiable() && AnyRequiresGrad(inputs))
        out = out.WithGrad(stream);
    LaunchMap(kernel, inputs, out, stream);
    return out;
}

void Map(
    const MapFunction& function,
    const std::vector<KernelArgument>& inputs,
    const AnyArray& out,
    const Stream& stream
)
{
    RequireMappable(function, inputs);
    const Shape shape = BroadcastInputs(inputs);
    if (out.GetShape() != shape)
        throw ArgumentError(
            "Mapping {} needs an output of the broadcast shape of its inputs, with {} elements",
            function.name,
            CountElements(shape)
        );
    LaunchMap(
        FindMapKernel({function, inputs, static_cast<int32_t>(shape.size())}), inputs, out, stream
    );
}

}  // namespace chrono_compute
