// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <nanobind/nanobind.h>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/ArrayReadback.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/types/DataType.h"

namespace chrono_compute::python {

struct CopyRange {
    size_t dest_offset;
    size_t src_offset;
    std::optional<size_t> count;
};

std::vector<int32_t> RemoveElementAxes(std::vector<int32_t> shape, const DataType& dtype);
nanobind::object DescribeNumpyDtype(const DataType& dtype);
nanobind::object DescribeStoredDtype(const DataType& dtype);
nanobind::object EncodeElements(nanobind::handle data, const DataType& dtype);
nanobind::object DecodeElements(nanobind::handle stored, const DataType& dtype);
std::optional<DataType> FindDtypeAttribute(nanobind::handle value);
const std::byte* ReadableData(nanobind::handle values);
nanobind::object ToNumpyElement(nanobind::handle value, const DataType& dtype);
AnyArray CreateArray(
    nanobind::handle data,
    const std::optional<DataType>& dtype,
    const Stream& stream
);
void Assign(const AnyArray& array, nanobind::handle data, const Stream& stream);
nanobind::object ReadElements(const AnyArray& array, const Stream& stream);
nanobind::object ReadElements(const ArrayReadback& readback);
nanobind::object ToNumpy(const AnyArray& array, const Stream& stream);
nanobind::object ToNumpy(const ArrayReadback& readback);
nanobind::object List(const AnyArray& array, const Stream& stream);
nanobind::object ReadItem(const AnyArray& array, size_t index, const Stream& stream);
nanobind::object List(const ArrayReadback& readback);
void CopyFromHost(
    const AnyArray& dest,
    nanobind::handle src,
    const CopyRange& range,
    const Stream& stream
);
void CopyToHost(
    nanobind::handle dest,
    const AnyArray& src,
    const CopyRange& range,
    const Stream& stream
);

}  // namespace chrono_compute::python
