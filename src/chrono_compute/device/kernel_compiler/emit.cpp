// SPDX-License-Identifier: BSD-3-Clause
#include "emit.h"

#include <algorithm>
#include <filesystem>
#include <iterator>
#include <optional>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "chrono_compute/util/error.h"
#include "chrono_compute/util/text.h"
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

void RequireParamsDeclared(const Request& request, const CompiledModule& compiled,
                           const std::vector<std::string>& includes) {
    if (!includes.empty()) {
        return;
    }
    for (const EntryParams& entry : compiled.entries) {
        if (!entry.type.empty()) {
            throw util::Error(fmt::format(
                "{}: {} takes {}, so the kernel needs {} declaring it for C++",
                request.source.string(), entry.entry, entry.type, PairedHeader(request).string()));
        }
    }
}

std::string ComputeHash(const CompiledModule& compiled) {
    std::string hashed;
    for (const CompiledCode& code : compiled.codes) {
        hashed += fmt::format("{}\n{}\n{}\n", DescribeTarget(code.target).name,
                              uint32_t(code.level), code.entry);
        hashed += code.bytes;
        hashed += '\n';
        hashed += code.reflection;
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

std::string FormatSpan(std::string_view array, std::string_view bytes) {
    if (bytes.empty()) {
        return "{}";
    }
    return fmt::format("{{{0}, sizeof({0})}}", array);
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

std::string FormatHeader(const Request& request, const CompiledModule& compiled) {
    const std::string module = ModuleName(request);
    const std::vector<std::string> includes = ListIncludes(request);
    RequireParamsDeclared(request, compiled, includes);

    std::string out = "#pragma once\n\n#include \"chrono_compute/device/programs/entry_point.h\"\n";
    for (const std::string& include : includes) {
        out += fmt::format("#include \"{}\"\n", include);
    }

    out += fmt::format("\nnamespace {} {{\n\nextern const ::chrono_compute::device::KernelModule "
                       "{};\n\n",
                       request.kernelNamespace, module);
    for (const EntryParams& entry : compiled.entries) {
        const std::string params =
            entry.type.empty() ? "::chrono_compute::device::NoParams" : entry.type;
        out += fmt::format(
            "inline constexpr ::chrono_compute::device::EntryPoint<{}> {}{{{}, \"{}\"}};\n", params,
            entry.entry, module, entry.entry);
    }
    for (const EntryParams& entry : compiled.entries) {
        for (const LayoutSize& size : entry.sizes) {
            out +=
                fmt::format("static_assert(sizeof({}) == {}, \"{} params match the {} layout\");\n",
                            entry.type, size.bytes, entry.entry, DescribeTarget(size.target).name);
        }
    }

    out += fmt::format("\n}} // namespace {}\n", request.kernelNamespace);
    return out;
}

std::string FormatSource(const Request& request, const CompiledModule& compiled) {
    const std::string module = ModuleName(request);
    std::string out = fmt::format("#include \"{}\"\n\nnamespace {{\n\n",
                                  request.header.filename().generic_string());

    std::vector<std::string> rows;
    for (size_t i = 0; i < compiled.codes.size(); ++i) {
        const CompiledCode& code = compiled.codes[i];
        const std::string bytes = fmt::format("kCode{}", i);
        const std::string reflection = fmt::format("kReflection{}", i);
        if (!code.bytes.empty()) {
            AppendArray(out, "const uint8_t " + bytes, code.bytes);
        }
        if (!code.reflection.empty()) {
            AppendArray(out, "const char " + reflection, code.reflection);
        }
        rows.push_back(fmt::format(
            "    {{::chrono_compute::device::KernelTarget::{}, "
            "::chrono_compute::device::Determinism::{}, \"{}\", {}, {}}},\n",
            DescribeTarget(code.target).enumerator, DeterminismEnumerator(code.level), code.entry,
            FormatSpan(bytes, code.bytes), FormatSpan(reflection, code.reflection)));
    }

    std::string codes = "{}";
    if (!rows.empty()) {
        out += "\nconst ::chrono_compute::device::EmbeddedCode kCodes[] = {\n";
        for (const std::string& row : rows) {
            out += row;
        }
        out += "};\n";
        codes = "kCodes";
    }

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
