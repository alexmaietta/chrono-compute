// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "chrono_compute/python/arguments.h"
#include "chrono_compute/python/array_casters.h"
#include "chrono_compute/python/value_casters.h"
#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/profiler/Profiler.h"
#include "chrono_compute/runtime/types/DataType.h"
#include "chrono_compute/runtime/utils/ItemCount.h"
#include "chrono_compute/spatial/bvh/Bvh.h"

namespace chrono_compute::python {

using ProfileNameArgument = ConvertibleArgument<ProfileName, std::string>;

std::optional<nanobind::type_object> FindTextureClass(const DataType& dtype);
nanobind::list ListValues(nanobind::handle elements, const DataType& dtype);

void BindCore(nanobind::module_& module);
void BindTypes(nanobind::module_& module);
void BindValues(nanobind::module_& module);
void BindMath(nanobind::module_& module);
void BindProfiler(nanobind::module_& module);
void BindDevices(nanobind::module_& module);
void BindMemoryReports(nanobind::module_& module);
void BindBuffers(nanobind::module_& module);
void BindArrays(nanobind::module_& module);
void BindIndexedArrays(nanobind::module_& module);
void BindTape(nanobind::module_& module);
void BindAutodiff(nanobind::module_& module);
void BindOptim(nanobind::module_& module);
void BindModules(nanobind::module_& module);
void BindUtils(nanobind::module_& module);
void BindBvh(nanobind::module_& module);
void BindHashGrid(nanobind::module_& module);
void BindCollections(nanobind::module_& module);
void BindMesh(nanobind::module_& module);
void BindHeightfield(nanobind::module_& module);
void BindGraphics(nanobind::module_& module);
void BindDisplay(nanobind::module_& module);
void BindTextures(nanobind::module_& module);
void BindVolume(nanobind::module_& module);
void BindImage(nanobind::module_& module);
void BindCpu(nanobind::module_& module);
void BindCuda(nanobind::module_& module);
void BindVulkan(nanobind::module_& module);

inline nanobind::typed<nanobind::tuple, int, nanobind::ellipsis> ToTuple(
    const std::vector<int32_t>& extents
)
{
    return nanobind::typed<nanobind::tuple, int, nanobind::ellipsis>(
        nanobind::tuple(nanobind::cast(extents))
    );
}

using BvhConstructorArgument = std::optional<std::variant<BvhConstructor, std::string>>;

std::optional<BvhConstructor> FindBvhConstructor(const BvhConstructorArgument& constructor);

template <typename T>
std::shared_ptr<const T> RetainPythonValue(T value)
{
    return std::shared_ptr<const T>(new T(std::move(value)), [](const T* retained) {
        if (!nanobind::is_alive())
            return;
        const nanobind::gil_scoped_acquire locked;
        delete retained;
    });
}

using ItemCountArgument = std::optional<std::variant<int32_t, AnyArray>>;

inline utils::ItemCount ToItemCount(const std::variant<int32_t, AnyArray>& count)
{
    if (const int32_t* host_count = std::get_if<int32_t>(&count))
        return *host_count;
    return Array<int32_t>(std::get<AnyArray>(count));
}

inline std::optional<utils::ItemCount> ToItemCount(const ItemCountArgument& count)
{
    if (!count)
        return std::nullopt;
    return ToItemCount(*count);
}

}  // namespace chrono_compute::python
