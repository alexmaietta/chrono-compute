// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "chrono_compute/runtime/backends/cpu/prelude/CpuGroupLaunch.h"
#include "chrono_compute/runtime/types/Prelude.h"
#include "chrono_compute/runtime/types/TextureView.h"

namespace chrono_compute {

struct ParameterMove {
    size_t source;
    size_t target;
    size_t size;
};

struct MetalCode {
    const void* source = nullptr;
    size_t size = 0;
    uint32_t parameter_slot = 0;
    const ParameterMove* parameter_moves = nullptr;
    size_t parameter_move_count = 0;
};

struct PrintfFormats {
    const uint32_t* hashes = nullptr;
    const char* terminated_texts = nullptr;
    size_t count = 0;
};

struct KernelCode {
    const char* name;
    std::array<uint32_t, 3> block_shape;
    size_t parameter_size;
    const size_t* parameter_offsets;
    size_t parameter_count;
    const uint32_t* spirv;
    size_t spirv_word_count;
    const void* cuda_source;
    size_t cuda_size;
    uint64_t hash;
    uint32_t max_registers = unlimited_registers;
    uint32_t texture_paths = any_texture_paths;
    MetalCode metal = {};
    CpuGroupRunner run_cpu_groups = nullptr;
    PrintfFormats printf_formats = {};
    bool uses_reports = false;
};

}  // namespace chrono_compute
