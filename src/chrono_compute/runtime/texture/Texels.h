// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/backends/ITexture.h"
#include "chrono_compute/runtime/types/DataType.h"

namespace chrono_compute {

struct TexelKind {
    ScalarType dtype;
    int32_t num_channels;
    TextureFormat format;
    uint32_t encoding;
    TextureFormat decoded_format = format;
    uint32_t block_encoding = 0;
};

TextureFormat ChooseFormat(ScalarType dtype, int32_t num_channels);
const TexelKind& DescribeTexels(TextureFormat format);
uint32_t DescribeViewFormat(TextureFormat format);
TextureDesc DescribeDecodedTexture(const TextureDesc& desc);
TextureDesc DescribeGradTexture(const TextureDesc& desc);

std::vector<int32_t> ListTexelShape(const AnyArray& texels);
std::vector<int32_t> ListRegionShape(const TextureDesc& desc, const TextureExtent& extent);
TextureExtent MeasureTexelExtent(const TextureDesc& desc, const std::vector<int32_t>& shape);
std::string FormatShape(const std::vector<int32_t>& shape);

}  // namespace chrono_compute
