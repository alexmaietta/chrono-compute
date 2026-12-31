// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <vector>

#include "chrono_compute/runtime/core/File.h"

namespace chrono_compute {

std::vector<SourceFile> ListAddedHeaders();
std::vector<SourceFile> ListEmbeddedHeaders();

}  // namespace chrono_compute
