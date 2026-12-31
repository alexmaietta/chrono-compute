// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/module/KernelHeaders.h"

#include <iterator>
#include <map>
#include <mutex>
#include <vector>

#include "EmbeddedHeaders.h"
#include "EmbeddedVendorHeaders.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/module/KernelHeaderList.h"

namespace chrono_compute {

namespace {

struct AddedHeaders {
    std::mutex mutex;
    std::map<std::string, std::string> texts;
};

AddedHeaders& AccessAddedHeaders()
{
    static AddedHeaders& headers_that_outlive_workers = *new AddedHeaders();
    return headers_that_outlive_workers;
}

}  // namespace

void AddKernelHeader(const std::string& path, const std::string& text)
{
    if (path.empty())
        throw ArgumentError("A kernel header needs the path that kernels include it by");
    for (const SourceFile& embedded : ListEmbeddedHeaders())
        if (embedded.path == path)
            throw ArgumentError("The kernel header {} is part of chrono_compute", path);

    AddedHeaders& headers = AccessAddedHeaders();
    const std::lock_guard<std::mutex> lock(headers.mutex);
    const auto [added, is_new] = headers.texts.emplace(path, text);
    if (!is_new && added->second != text)
        throw ArgumentError("The kernel header {} was already added with another text", path);
}

std::vector<SourceFile> ListAddedHeaders()
{
    AddedHeaders& headers = AccessAddedHeaders();
    const std::lock_guard<std::mutex> lock(headers.mutex);
    std::vector<SourceFile> listed;
    for (const auto& [path, text] : headers.texts)
        listed.push_back({path, text});
    return listed;
}

std::vector<SourceFile> ListEmbeddedHeaders()
{
    std::vector<SourceFile> headers(std::begin(embedded_headers), std::end(embedded_headers));
    headers.insert(
        headers.end(), std::begin(embedded_vendor_headers), std::end(embedded_vendor_headers)
    );
    return headers;
}

}  // namespace chrono_compute
