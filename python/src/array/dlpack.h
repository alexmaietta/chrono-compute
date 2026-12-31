// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <optional>

#include <nanobind/nanobind.h>

#include "bindings.h"
#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/types/DataType.h"

namespace chrono_compute::python {

nanobind::tuple DescribeDlpackDevice(const AnyArray& array);
nanobind::typed<nanobind::dict, nanobind::str, nanobind::any> DescribeCudaArray(
    const AnyArray& array
);
nanobind::object ExportDlpack(const AnyArray& array, const nanobind::kwargs& options);
AnyArray ImportDlpack(
    nanobind::handle source,
    const std::optional<DtypeArgument>& dtype,
    const std::optional<DeviceArgument>& device,
    const std::optional<Stream>& stream,
    std::optional<bool> copy
);

}  // namespace chrono_compute::python
