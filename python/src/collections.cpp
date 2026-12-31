// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>

#include "bindings.h"
#include "chrono_compute/collections/FreeList.h"
#include "chrono_compute/collections/HashMap.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

template <typename Result, typename Owner>
auto OnStream(Result (Owner::*method)(const Stream&))
{
    return [method](Owner& owner, const std::optional<Stream>& stream) {
        return (owner.*method)(ChooseStream(stream, owner.GetDevice()));
    };
}

template <typename Result, typename Owner>
auto OnStream(Result (Owner::*method)(const Stream&) const)
{
    return [method](const Owner& owner, const std::optional<Stream>& stream) {
        return (owner.*method)(ChooseStream(stream, owner.GetDevice()));
    };
}

void BindHashMap(nb::module_& module)
{
    nb::class_<HashMap>(module, "HashMap")
        .def(
            "__init__",
            [](HashMap* map,
               int32_t capacity,
               const std::optional<DeviceArgument>& device,
               const std::optional<Stream>& stream) {
                new (map) HashMap(capacity, ChooseStream(stream, ChooseDevice(device, stream)));
            },
            "capacity"_a,
            "device"_a = nb::none(),
            "stream"_a = nb::none()
        )
        .def_prop_ro("id", &HashMap::GetId)
        .def_prop_ro("device", [](const HashMap& map) { return map.GetDevice(); })
        .def_prop_ro("capacity", &HashMap::GetCapacity)
        .def_prop_ro("table_size", &HashMap::GetTableSize)
        .def("get_count", OnStream(&HashMap::GetCount), "stream"_a = nb::none())
        .def("get_failed_count", OnStream(&HashMap::GetFailedCount), "stream"_a = nb::none())
        .def(
            "has_overflowed",
            [](const HashMap& map, const std::optional<Stream>& stream) {
                return map.HasOverflowed(ChooseStream(stream, map.GetDevice()));
            },
            "stream"_a = nb::none()
        )
        .def("clear", OnStream(&HashMap::Clear), "stream"_a = nb::none())
        .def("rebuild", OnStream(&HashMap::Rebuild), "stream"_a = nb::none())
        .def("grow", OnStream(&HashMap::Grow), "stream"_a = nb::none())
        .def(
            "insert",
            [](HashMap& map,
               const Array<uint64_t>& keys,
               const Array<int32_t>& values,
               const ItemCountArgument& key_count,
               const std::optional<Stream>& stream) {
                map.Insert(
                    keys, values, ChooseStream(stream, map.GetDevice()), ToItemCount(key_count)
                );
            },
            "keys"_a,
            "values"_a,
            "key_count"_a = nb::none(),
            "stream"_a = nb::none()
        )
        .def(
            "find",
            [](const HashMap& map,
               const Array<uint64_t>& keys,
               const Array<int32_t>& values,
               int32_t missing_value,
               const ItemCountArgument& key_count,
               const std::optional<Stream>& stream) {
                map.Find(
                    keys,
                    values,
                    ChooseStream(stream, map.GetDevice()),
                    missing_value,
                    ToItemCount(key_count)
                );
            },
            "keys"_a,
            "values"_a,
            "missing_value"_a = -1,
            "key_count"_a = nb::none(),
            "stream"_a = nb::none()
        )
        .def(
            "erase",
            [](HashMap& map,
               const Array<uint64_t>& keys,
               const ItemCountArgument& key_count,
               const std::optional<Stream>& stream) {
                map.Erase(keys, ChooseStream(stream, map.GetDevice()), ToItemCount(key_count));
            },
            "keys"_a,
            "key_count"_a = nb::none(),
            "stream"_a = nb::none()
        );
}

void BindFreeList(nb::module_& module)
{
    nb::class_<FreeList>(module, "FreeList")
        .def(
            "__init__",
            [](FreeList* list,
               int32_t capacity,
               const std::optional<DeviceArgument>& device,
               const std::optional<Stream>& stream) {
                new (list) FreeList(capacity, ChooseStream(stream, ChooseDevice(device, stream)));
            },
            "capacity"_a,
            "device"_a = nb::none(),
            "stream"_a = nb::none()
        )
        .def_prop_ro("id", &FreeList::GetId)
        .def_prop_ro("device", [](const FreeList& list) { return list.GetDevice(); })
        .def_prop_ro("capacity", &FreeList::GetCapacity)
        .def("get_free_count", OnStream(&FreeList::GetFreeCount), "stream"_a = nb::none())
        .def("get_used_count", OnStream(&FreeList::GetUsedCount), "stream"_a = nb::none())
        .def(
            "get_failed_acquire_count",
            OnStream(&FreeList::GetFailedAcquireCount),
            "stream"_a = nb::none()
        )
        .def(
            "get_failed_release_count",
            OnStream(&FreeList::GetFailedReleaseCount),
            "stream"_a = nb::none()
        )
        .def("reset", OnStream(&FreeList::Reset), "stream"_a = nb::none())
        .def("grow", OnStream(&FreeList::Grow), "stream"_a = nb::none())
        .def(
            "acquire",
            [](FreeList& list,
               const Array<int32_t>& indices,
               const ItemCountArgument& index_count,
               const std::optional<Stream>& stream) {
                list.Acquire(
                    indices, ChooseStream(stream, list.GetDevice()), ToItemCount(index_count)
                );
            },
            "indices"_a,
            "index_count"_a = nb::none(),
            "stream"_a = nb::none()
        )
        .def(
            "release",
            [](FreeList& list,
               const Array<int32_t>& indices,
               const ItemCountArgument& index_count,
               const std::optional<Stream>& stream) {
                list.Release(
                    indices, ChooseStream(stream, list.GetDevice()), ToItemCount(index_count)
                );
            },
            "indices"_a,
            "index_count"_a = nb::none(),
            "stream"_a = nb::none()
        );
}

}  // namespace

void BindCollections(nb::module_& module)
{
    BindHashMap(module);
    BindFreeList(module);
}

}  // namespace chrono_compute::python
