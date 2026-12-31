// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/texture/Texture.h"
#include "support/DeviceTest.h"

namespace chrono_compute {

constexpr int32_t texel_channels = 4;

template <typename T>
Array<T, 2> UploadRows(const std::vector<T>& values, int32_t columns, const Stream& stream)
{
    const int32_t rows = static_cast<int32_t>(values.size()) / columns;
    Array<T, 2> array = Zeros<T, 2>({rows, columns}, stream);
    array.Assign(values, stream);
    return array;
}

template <typename T>
Array<T, 3> UploadVolume(
    const std::vector<T>& values,
    const std::array<int32_t, 3>& shape,
    const Stream& stream
)
{
    Array<T, 3> array = Zeros<T, 3>(shape, stream);
    array.Assign(values, stream);
    return array;
}

inline AnyArray UploadBytes(
    size_t size,
    ScalarType dtype,
    std::vector<int32_t> shape,
    const Stream& stream
)
{
    std::vector<uint8_t> bytes(size);
    std::iota(bytes.begin(), bytes.end(), uint8_t{1});
    const Buffer buffer(stream.GetDevice(), size);
    buffer.Write(0, bytes.data(), size, stream);
    return AnyArray(buffer, DataType{dtype}, std::move(shape));
}

inline std::vector<uint8_t> ReadBytes(const AnyArray& array, const Stream& stream)
{
    std::vector<uint8_t> bytes(array.GetBuffer().GetSize());
    array.GetBuffer().Read(0, bytes.data(), bytes.size(), stream);
    return bytes;
}

inline std::vector<float> ListChannel(
    const Array<float, 2>& texels,
    int32_t channel,
    const Stream& stream
)
{
    const std::vector<float> values = texels.List(stream);
    std::vector<float> picked;
    for (size_t index = static_cast<size_t>(channel); index < values.size();
         index += texel_channels)
        picked.push_back(values[index]);
    return picked;
}

inline TextureSampling DescribeSampling(TextureMode mode)
{
    TextureSampling sampling;
    sampling.mode = mode;
    return sampling;
}

inline std::string NameMode(TextureMode mode)
{
    return mode == TextureMode::Software ? "software" : "hardware";
}

inline std::string NameModeParameter(const testing::TestParamInfo<TextureMode>& info)
{
    return NameMode(info.param);
}

class TextureModeTest : public DeviceTest, public testing::WithParamInterface<TextureMode> {
  protected:
    void SetUp() override
    {
        if (GetParam() == TextureMode::Hardware && !GetDevice().SupportsHardwareTextures())
            GTEST_SKIP() << "Needs hardware textures";
    }

    static TextureSampling DescribeMode()
    {
        return DescribeSampling(GetParam());
    }
};

}  // namespace chrono_compute
