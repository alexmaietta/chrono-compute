// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/types/DataType.h"

namespace chrono_compute {

struct MapFunction {
    std::string name;
    std::string source = "";
    std::vector<std::filesystem::path> include_directories = {};
    std::vector<DataType> structs = {};
};

AnyArray Map(
    const MapFunction& function,
    const std::vector<KernelArgument>& inputs,
    const Stream& stream
);
void Map(
    const MapFunction& function,
    const std::vector<KernelArgument>& inputs,
    const AnyArray& out,
    const Stream& stream
);

}  // namespace chrono_compute
