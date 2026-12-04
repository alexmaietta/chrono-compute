// SPDX-License-Identifier: BSD-3-Clause
#pragma once

namespace chrono_compute::device {

struct Resource {
    Resource() = default;
    Resource(const Resource&) = delete;
    Resource& operator=(const Resource&) = delete;
    virtual ~Resource();
};

} // namespace chrono_compute::device
