// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <nanobind/nanobind.h>

#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/module/SpatialStructure.h"

namespace chrono_compute::python {

struct StructureMembers : nanobind::def_visitor<StructureMembers> {
    template <typename Class, typename... Extra>
    void execute(Class& bound, const Extra&... extra) const
    {
        using Structure = typename Class::Type;
        static_assert(is_spatial_structure<Structure>, "Structures list their contents");

        bound.def_prop_ro("id", &Structure::GetId, extra...);
        bound.def_prop_ro(
            "device",
            [](const Structure& structure) -> Device { return structure.GetDevice(); },
            extra...
        );
        bound.def(
            "__spatial_structure__",
            [](const Structure& structure) { return SpatialStructure(structure); },
            extra...
        );
    }
};

}  // namespace chrono_compute::python
