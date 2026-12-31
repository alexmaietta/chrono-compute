// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <string>
#include <vector>

#include "chrono_compute/runtime/types/DataType.h"

namespace chrono_compute {

std::string NameSlangType(const DataType& dtype);
std::string DeclareStructs(const std::vector<DataType>& structs);

}  // namespace chrono_compute
