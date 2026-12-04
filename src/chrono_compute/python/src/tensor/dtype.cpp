// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/tensor/dtype.h"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string_view.h>

#include "bindings.h"

namespace chrono_compute::python {

using namespace nb::literals;

void BindTensorDType(nb::module_& module) {
    using tensor::DType;

    nb::enum_<DType>(module, "DType")
        .value("BOOL", DType::Bool)
        .value("INT8", DType::Int8)
        .value("UINT8", DType::UInt8)
        .value("INT16", DType::Int16)
        .value("UINT16", DType::UInt16)
        .value("INT32", DType::Int32)
        .value("UINT32", DType::UInt32)
        .value("INT64", DType::Int64)
        .value("UINT64", DType::UInt64)
        .value("FLOAT16", DType::Float16)
        .value("BFLOAT16", DType::BFloat16)
        .value("FLOAT32", DType::Float32)
        .value("FLOAT64", DType::Float64);

    module.def("dtype_bytes", &tensor::DTypeBytes, "dtype"_a);
    module.def("is_float", &tensor::IsFloat, "dtype"_a);
    module.def("is_integer", &tensor::IsInteger, "dtype"_a);
    module.def("is_signed", &tensor::IsSigned, "dtype"_a);
    module.def("dtype_name", &tensor::DTypeName, "dtype"_a);
    module.def("dtype_short_name", &tensor::DTypeShortName, "dtype"_a);
    module.def("find_dtype", &tensor::FindDType, "name"_a);
    module.def("convert_element", &tensor::ConvertElement, "bits"_a, "source"_a, "destination"_a);
}

} // namespace chrono_compute::python
