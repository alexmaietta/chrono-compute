// SPDX-License-Identifier: BSD-3-Clause
#include "emit.h"

#include <algorithm>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "chrono_compute/util/error.h"
#include "chrono_compute/util/text.h"
#include "host_code.h"
#include "targets.h"

namespace chrono_compute::device::kernel_compiler {
namespace {

constexpr size_t kBytesPerLine = 16;

std::string ModuleName(const Request& request) {
    const std::string name = request.source.stem().string();
    if (!util::IsIdentifier(name)) {
        throw util::Error(fmt::format("{} names a kernel module {}, which isn't a C++ identifier",
                                      request.source.string(), name));
    }
    return name;
}

std::filesystem::path PairedHeader(const Request& request) {
    return request.source.parent_path() / (request.source.stem().string() + ".h");
}

std::optional<std::string> IncludePath(const std::filesystem::path& header,
                                       const std::vector<std::filesystem::path>& directories) {
    std::optional<std::string> shortest;
    for (const std::filesystem::path& directory : directories) {
        const std::filesystem::path relative =
            header.lexically_normal().lexically_relative(directory.lexically_normal());
        const bool inside = !relative.empty() && *relative.begin() != "..";
        const std::string include = relative.generic_string();
        if (inside && (!shortest || include.size() < shortest->size())) {
            shortest = include;
        }
    }
    return shortest;
}

std::vector<std::string> ListIncludes(const Request& request) {
    std::vector<std::string> includes;
    const std::filesystem::path paired = PairedHeader(request);
    if (std::filesystem::exists(paired)) {
        const std::optional<std::string> include = IncludePath(paired, request.includeDirectories);
        if (!include) {
            throw util::Error(fmt::format("{} declares the params of {}, but it's under none of "
                                          "the kernel include directories",
                                          paired.string(), request.source.string()));
        }
        includes.push_back(*include);
    }
    includes.insert(includes.end(), request.extraHeaders.begin(), request.extraHeaders.end());
    return includes;
}

void RequireParamsDeclared(const Request& request, const std::vector<KernelEntry>& entries,
                           const std::vector<std::string>& includes) {
    if (!includes.empty()) {
        return;
    }
    for (const KernelEntry& entry : entries) {
        if (entry.paramsType) {
            throw util::Error(fmt::format("{}: {} takes {}, so the kernel needs {} declaring it "
                                          "for C++",
                                          request.source.string(), entry.name, *entry.paramsType,
                                          PairedHeader(request).string()));
        }
    }
}

void AppendEntryPoint(std::string& out, std::string_view module, const KernelEntry& entry) {
    std::string pointers = "{}";
    if (entry.layout && !entry.layout->pointerOffsets.empty()) {
        pointers = fmt::format("k{}PointerOffsets", entry.name);
        out += fmt::format("inline constexpr uint32_t {}[] = {{{}}};\n", pointers,
                           fmt::join(entry.layout->pointerOffsets, ", "));
    }

    const std::string params = entry.paramsType.value_or("::chrono_compute::device::NoParams");
    const std::string_view passing =
        entry.passing == ParamsPassing::ByAddress ? "ByAddress" : "ByValue";
    out += fmt::format("inline constexpr ::chrono_compute::device::EntryPoint<{}> {}{{{}, \"{}\", "
                       "{{{}, {}, {}}}, {}, ::chrono_compute::device::ParamsPassing::{}}};\n",
                       params, entry.name, module, entry.name, entry.groupSize.x, entry.groupSize.y,
                       entry.groupSize.z, pointers, passing);
}

void AppendLayoutChecks(std::string& out, const KernelEntry& entry) {
    if (!entry.paramsType || !entry.layout) {
        return;
    }

    const std::string& type = *entry.paramsType;
    out += fmt::format("static_assert(sizeof({}) == {}, \"{} params match the kernel's size\");\n",
                       type, entry.layout->bytes, entry.name);
    for (const ParamsField& field : entry.layout->fields) {
        out += fmt::format("static_assert(offsetof({}, {}) == {}, \"{} params place {} where the "
                           "kernel does\");\n",
                           type, field.name, field.offset, entry.name, field.name);
    }
}

std::string ComputeHash(const CompiledModule& compiled) {
    std::string hashed;
    for (const CompiledCode& code : compiled.codes) {
        hashed += fmt::format("{}\n{}\n", DescribeTarget(code.target).name, uint32_t(code.level));
        for (const ReflectedEntry& entry : code.entries) {
            hashed += entry.name + "\n";
        }
        hashed += code.bytes;
        hashed += '\n';
    }
    return util::Digest(hashed);
}

void AppendArray(std::string& out, std::string_view declaration, std::string_view bytes) {
    static constexpr char kDigits[] = "0123456789abcdef";
    out += fmt::format("{}[] = {{\n", declaration);
    for (size_t i = 0; i < bytes.size(); ++i) {
        const auto byte = static_cast<unsigned char>(bytes[i]);
        out += "0x";
        out += kDigits[byte >> 4];
        out += kDigits[byte & 15];
        out += (i + 1) % kBytesPerLine == 0 ? ",\n" : ",";
    }
    out += "\n};\n";
}

std::string FormatRow(size_t index, const CompiledCode& code, std::string_view entry) {
    const TargetProfile& profile = DescribeTarget(code.target);
    const bool hostCode = profile.payload == Payload::HostCode;
    const std::string bytes =
        hostCode ? "{}" : fmt::format("{{kCode{0}, sizeof(kCode{0})}}", index);
    const std::string host = hostCode ? FormatHostKernel(index, code, entry) : "{}";
    return fmt::format("    {{::chrono_compute::device::KernelTarget::{}, "
                       "::chrono_compute::device::Determinism::{}, \"{}\", {}, {}}},\n",
                       profile.enumerator, DeterminismEnumerator(code.level), entry, bytes, host);
}

bool HasEntries(const CompiledModule& compiled) {
    return std::any_of(compiled.codes.begin(), compiled.codes.end(),
                       [](const CompiledCode& code) { return !code.entries.empty(); });
}

std::string FormatCodeTable(const CompiledModule& compiled) {
    std::string arrays;
    std::string rows;
    for (size_t i = 0; i < compiled.codes.size(); ++i) {
        const CompiledCode& code = compiled.codes[i];
        if (DescribeTarget(code.target).payload == Payload::Bytes) {
            AppendArray(arrays, fmt::format("const uint8_t kCode{}", i), code.bytes);
        }
        for (const ReflectedEntry& entry : code.entries) {
            rows += FormatRow(i, code, entry.name);
        }
    }

    if (rows.empty()) {
        return arrays;
    }
    return arrays + "\nconst ::chrono_compute::device::EmbeddedCode kCodes[] = {\n" + rows + "};\n";
}

std::string EscapeDepfilePath(const std::filesystem::path& path) {
    std::string escaped;
    for (const char character : path.generic_string()) {
        if (character == ' ' || character == '#') {
            escaped += '\\';
        } else if (character == '$') {
            escaped += '$';
        }
        escaped += character;
    }
    return escaped;
}

} // namespace

std::string FormatHeader(const Request& request, const std::vector<KernelEntry>& entries) {
    const std::string module = ModuleName(request);
    const std::vector<std::string> includes = ListIncludes(request);
    RequireParamsDeclared(request, entries, includes);

    std::string out = "#pragma once\n\n#include <cstddef>\n\n"
                      "#include \"chrono_compute/device/programs/entry_point.h\"\n";
    for (const std::string& include : includes) {
        out += fmt::format("#include \"{}\"\n", include);
    }

    out += fmt::format("\nnamespace {} {{\n\nextern const ::chrono_compute::device::KernelModule "
                       "{};\n\n",
                       request.kernelNamespace, module);
    for (const KernelEntry& entry : entries) {
        AppendEntryPoint(out, module, entry);
    }
    for (const KernelEntry& entry : entries) {
        AppendLayoutChecks(out, entry);
    }

    out += fmt::format("\n}} // namespace {}\n", request.kernelNamespace);
    return out;
}

std::string FormatSource(const Request& request, const CompiledModule& compiled) {
    const std::string module = ModuleName(request);
    std::string out = fmt::format("#include \"{}\"\n", request.header.filename().generic_string());
    if (!request.hostCode.empty()) {
        out += fmt::format("#include \"{}\"\n", request.hostCode.filename().generic_string());
    }

    out += "\nnamespace {\n\n" + FormatCodeTable(compiled);
    const std::string_view codes = HasEntries(compiled) ? "kCodes" : "{}";
    out += fmt::format("\n}} // namespace\n\nnamespace {} {{\n\nextern const "
                       "::chrono_compute::device::KernelModule {} = {{\"{}\", \"{}\", {}}};\n\n}} "
                       "// namespace {}\n",
                       request.kernelNamespace, module, module, ComputeHash(compiled), codes,
                       request.kernelNamespace);
    return out;
}

std::string FormatDepfile(const Request& request, const CompiledModule& compiled) {
    std::string out = EscapeDepfilePath(request.output) + ":";
    for (const std::filesystem::path& dependency : compiled.dependencies) {
        out += " \\\n  " + EscapeDepfilePath(dependency);
    }
    return out + "\n";
}

} // namespace chrono_compute::device::kernel_compiler
