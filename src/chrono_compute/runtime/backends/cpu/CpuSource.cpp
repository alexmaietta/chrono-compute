// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cpu/CpuSource.h"

#include <algorithm>
#include <set>

namespace chrono_compute {

namespace {

constexpr std::string_view global_parameters = "SLANG_globalParams";

bool Contains(std::string_view text, std::string_view part)
{
    return text.find(part) != std::string_view::npos;
}

std::string MakeEntryPointsTemplates(std::string_view kernels)
{
    constexpr std::string_view entry_point = "extern \"C\" __global__ void ";
    constexpr std::string_view entry_template = "template <typename Thread>\nstatic void ";
    constexpr std::string_view thread_parameter = "Thread cpu_thread";

    std::string adapted;
    size_t copied = 0;
    for (size_t found = kernels.find(entry_point); found != std::string_view::npos;
         found = kernels.find(entry_point, copied))
    {
        const size_t name = found + entry_point.size();
        const size_t parameters = kernels.find('(', name) + 1;

        adapted.append(kernels.substr(copied, found - copied));
        adapted.append(entry_template);
        adapted.append(kernels.substr(name, parameters - name));
        adapted.append(thread_parameter);
        if (kernels.substr(parameters, 1) != ")")
            adapted.append(", ");
        copied = parameters;
    }
    adapted.append(kernels.substr(copied));
    return adapted;
}

void GiveConstantsInternalLinkage(std::string& kernels)
{
    constexpr std::string_view exported = "extern \"C\" __constant__ ";
    constexpr std::string_view internal = "__constant__ ";
    for (size_t found = kernels.find(exported); found != std::string::npos;
         found = kernels.find(exported, found))
        kernels.replace(found, exported.size(), internal);
}

struct GeneratedFunction {
    std::string_view name;
    std::string_view body;
};

std::vector<GeneratedFunction> ListFunctions(std::string_view kernels)
{
    constexpr std::string_view body_begin = "\n{\n";
    constexpr std::string_view body_end = "\n}";

    std::vector<GeneratedFunction> functions;
    size_t begin = kernels.find(body_begin);
    while (begin != std::string_view::npos)
    {
        const size_t end = std::min(kernels.find(body_end, begin), kernels.size());
        const size_t signature_begin = kernels.rfind('\n', begin - 1) + 1;
        const std::string_view signature = kernels.substr(signature_begin, begin - signature_begin);
        const std::string_view declarator = signature.substr(0, signature.find('('));

        functions.push_back(
            {declarator.substr(declarator.rfind(' ') + 1), kernels.substr(begin, end - begin)}
        );
        begin = kernels.find(body_begin, end);
    }
    return functions;
}

bool CallsAny(std::string_view body, const std::set<std::string_view>& names)
{
    return std::any_of(names.begin(), names.end(), [&](std::string_view name) {
        return Contains(body, name);
    });
}

std::set<std::string_view> FindWaitingFunctions(std::string_view kernels)
{
    const std::vector<GeneratedFunction> functions = ListFunctions(kernels);
    std::set<std::string_view> waiting = {"__syncthreads"};
    size_t known = 0;
    while (known != waiting.size())
    {
        known = waiting.size();
        for (const GeneratedFunction& function : functions)
            if (CallsAny(function.body, waiting))
                waiting.insert(function.name);
    }
    return waiting;
}

std::string ListValues(const std::vector<size_t>& values)
{
    std::string listed;
    for (const size_t value : values)
        listed += (listed.empty() ? "" : ", ") + std::to_string(value);
    return listed;
}

std::string IsolateKernels(const CpuKernels& module)
{
    std::string kernels = MakeEntryPointsTemplates(module.cuda_source);
    GiveConstantsInternalLinkage(kernels);
    return "\nnamespace chrono_compute::cpu_kernels {\nnamespace {\nnamespace " + module.name +
           " {\n" + kernels + "\n}  // namespace " + module.name +
           "\n}  // namespace\n}  // namespace chrono_compute::cpu_kernels\n";
}

std::string MakeRunnerBody(
    const CpuKernels& module,
    const CpuEntryPoint& entry_point,
    const std::set<std::string_view>& waiting_functions
)
{
    const auto& [x, y, z] = entry_point.block_shape;
    const std::string shape =
        std::to_string(x) + ", " + std::to_string(y) + ", " + std::to_string(z);
    const std::string threading =
        waiting_functions.count(entry_point.name) ? "Cooperating" : "Separate";
    const std::string globals = "cpu::" + module.name + "::" + std::string(global_parameters);

    std::string body = "    namespace cpu = ::chrono_compute::cpu_kernels;\n";
    if (Contains(module.cuda_source, global_parameters))
        body += "    memcpy(&" + globals + ", launch.globals, sizeof(" + globals + "));\n";
    return body + "    cpu::CpuKernelRunner<\n        &cpu::" + module.name +
           "::" + entry_point.name + "<cpu::CpuThread<" + shape +
           ">>,\n        cpu::CpuThreading::" + threading + ",\n        cpu::CpuOffsets<" +
           ListValues(entry_point.parameter_offsets) + ">>::Run(launch);\n";
}

}  // namespace

std::string NameCpuRunner(const std::string& kernel)
{
    return kernel + "_cpu";
}

std::string DeclareCpuRunner(const std::string& kernel)
{
    return "void " + NameCpuRunner(kernel) + "(const ::chrono_compute::CpuGroupLaunch& launch)";
}

std::string MakeCpuSource(const CpuRunners& runners, const std::vector<CpuKernels>& modules)
{
    std::string text = runners.declarations +
                       "\n#include \"chrono_compute/runtime/backends/cpu/prelude/CpuPrelude.h\"\n";
    for (const CpuKernels& module : modules)
    {
        text += IsolateKernels(module);
        text += "\nnamespace " + runners.name_space + " {\n";

        const std::set<std::string_view> waiting = FindWaitingFunctions(module.cuda_source);
        for (const CpuEntryPoint& entry_point : module.entry_points)
            text += "\n" + DeclareCpuRunner(entry_point.name) + "\n{\n" +
                    MakeRunnerBody(module, entry_point, waiting) + "}\n";
        text += "\n}  // namespace " + runners.name_space + "\n";
    }
    return text;
}

}  // namespace chrono_compute
