// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>

#include "chrono_compute/python/value_casters.h"
#include "chrono_compute/runtime/types/DataType.h"

namespace chrono_compute::python {

struct FloatScalar : Value {};
struct IntScalar : Value {};
struct BoolScalar : Value {};
struct FloatVector : Value {};
struct IntVector : Value {};
struct FloatQuaternion : Value {};
struct FloatTransform : Value {};
struct FloatMatrix : Value {};

struct ComponentSpan {
    std::string target;
    int32_t offset;
    int32_t length;
};

std::string NameClass(nanobind::handle self);
DataType FindDtype(nanobind::handle self);
nanobind::object ToArray(nanobind::handle self);
nanobind::object ToList(nanobind::handle self);
void WriteComponent(Value& value, nanobind::handle self, int32_t index, nanobind::handle component);
nanobind::list FlattenComponents(nanobind::handle arguments);
void WriteComponents(
    Value& value,
    nanobind::handle self,
    const ComponentSpan& span,
    const nanobind::list& components
);

void BindValueArithmetic(nanobind::module_& values);
void BindValueClasses(nanobind::module_& types, nanobind::handle values);

}  // namespace chrono_compute::python
