// SPDX-License-Identifier: BSD-3-Clause
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "chrono_compute/util/error.h"
#include "compile.h"
#include "emit.h"
#include "host_code.h"
#include "merge.h"
#include "request.h"

namespace {

void WriteIfChanged(const std::filesystem::path& path, const std::string& text) {
    std::ifstream existing(path, std::ios::binary);
    const bool unchanged = existing && std::string(std::istreambuf_iterator<char>(existing),
                                                   std::istreambuf_iterator<char>()) == text;
    if (unchanged) {
        return;
    }

    std::filesystem::create_directories(path.parent_path());
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file << text;
    if (!file.flush()) {
        throw chrono_compute::util::Error(fmt::format("can't write {}", path.string()));
    }
}

} // namespace

int main(int count, char** arguments) {
    using namespace chrono_compute::device::kernel_compiler;

    try {
        const std::vector<std::string_view> options(arguments + 1, arguments + count);
        const Request request = ParseRequest(options);
        const CompiledModule compiled = CompileModule(request);
        WriteIfChanged(request.header, FormatHeader(request, MergeEntries(compiled.codes)));
        WriteIfChanged(request.output, FormatSource(request, compiled));
        if (!request.hostCode.empty()) {
            WriteIfChanged(request.hostCode, FormatHostCode(compiled));
        }
        WriteIfChanged(request.depfile, FormatDepfile(request, compiled));
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }
}
