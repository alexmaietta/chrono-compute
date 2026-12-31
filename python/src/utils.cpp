// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <optional>
#include <string>
#include <variant>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"
#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/utils/Cast.h"
#include "chrono_compute/runtime/utils/Extrema.h"
#include "chrono_compute/runtime/utils/NodeColoring.h"
#include "chrono_compute/runtime/utils/Reduce.h"
#include "chrono_compute/runtime/utils/ReduceByKey.h"
#include "chrono_compute/runtime/utils/RunLength.h"
#include "chrono_compute/runtime/utils/Scan.h"
#include "chrono_compute/runtime/utils/Scatter.h"
#include "chrono_compute/runtime/utils/Select.h"
#include "chrono_compute/runtime/utils/Sort.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

nb::object ReturnReduction(
    const AnyArray& result,
    std::optional<int32_t> axis,
    const Stream& stream
)
{
    nb::object array = nb::cast(result);
    if (axis)
        return array;

    return array.attr("numpy")(stream)[0];
}

using FindExtreme = AnyArray (*)(
    const AnyArray&,
    const Stream&,
    const std::optional<utils::ItemCount>&,
    std::optional<int32_t>
);
using WriteExtreme = void (*)(
    const AnyArray&,
    const AnyArray&,
    const Stream&,
    const std::optional<utils::ItemCount>&,
    std::optional<int32_t>
);

void BindExtreme(nb::module_& submodule, const char* name, FindExtreme find, WriteExtreme write)
{
    const std::string signature =
        "def " + std::string(name) +
        "(values: chrono_compute._chrono_compute.array, "
        "out: chrono_compute._chrono_compute.array | None = None, "
        "value_count: int | chrono_compute._chrono_compute.array | None = None, "
        "axis: int | None = None, "
        "stream: chrono_compute._chrono_compute.Stream | None = None) -> typing.Any";
    submodule.def(
        name,
        [find, write](
            const AnyArray& values,
            const std::optional<AnyArray>& out,
            const ItemCountArgument& value_count,
            std::optional<int32_t> axis,
            const std::optional<Stream>& stream
        ) {
            const Stream chosen = ChooseStream(stream, values.GetDevice());
            const std::optional<utils::ItemCount> count = ToItemCount(value_count);
            if (!out)
                return ReturnReduction(find(values, chosen, count, axis), axis, chosen);

            write(values, *out, chosen, count, axis);
            return nb::cast(*out);
        },
        "values"_a,
        "out"_a = nb::none(),
        "value_count"_a = nb::none(),
        "axis"_a = nb::none(),
        "stream"_a = nb::none(),
        nb::sig(signature.c_str())
    );
}

template <typename Run>
std::variant<int32_t, AnyArray> CountItems(
    const std::optional<AnyArray>& count,
    const Stream& stream,
    const Run& run
)
{
    if (count)
    {
        run(*count);
        return *count;
    }

    const Array<int32_t> scratch = Empty<int32_t>({1}, stream.GetDevice());
    run(scratch);
    return scratch.List(stream)[0];
}

void BindExtrema(nb::module_& submodule)
{
    BindExtreme(submodule, "array_min", &utils::ArrayMin, &utils::ArrayMin);
    BindExtreme(submodule, "array_max", &utils::ArrayMax, &utils::ArrayMax);
    BindExtreme(submodule, "array_argmin", &utils::ArrayArgMin, &utils::ArrayArgMin);
    BindExtreme(submodule, "array_argmax", &utils::ArrayArgMax, &utils::ArrayArgMax);
}

void BindSelections(nb::module_& submodule)
{
    submodule.def(
        "select",
        [](const AnyArray& values,
           const AnyArray& flags,
           const AnyArray& selected,
           const std::optional<AnyArray>& selected_count,
           const ItemCountArgument& value_count,
           const std::optional<Stream>& stream) {
            const Stream chosen = ChooseStream(stream, values.GetDevice());
            return CountItems(selected_count, chosen, [&](const AnyArray& count) {
                utils::Select(values, flags, selected, count, chosen, ToItemCount(value_count));
            });
        },
        "values"_a,
        "flags"_a,
        "selected"_a,
        "selected_count"_a = nb::none(),
        "value_count"_a = nb::none(),
        "stream"_a = nb::none()
    );
    submodule.def(
        "select",
        [](const std::vector<AnyArray>& values,
           const AnyArray& flags,
           const ItemCountArgument& value_count,
           const std::optional<Stream>& stream) {
            const Stream chosen = ChooseStream(stream, flags.GetDevice());
            return utils::Select(values, flags, chosen, ToItemCount(value_count));
        },
        "values"_a,
        "flags"_a,
        "value_count"_a = nb::none(),
        "stream"_a = nb::none()
    );
    submodule.def(
        "select",
        [](const std::vector<AnyArray>& values,
           const AnyArray& flags,
           const std::vector<AnyArray>& selected,
           const std::optional<AnyArray>& selected_count,
           const ItemCountArgument& value_count,
           const std::optional<Stream>& stream) {
            const Stream chosen = ChooseStream(stream, flags.GetDevice());
            return CountItems(selected_count, chosen, [&](const AnyArray& count) {
                utils::Select(values, flags, selected, count, chosen, ToItemCount(value_count));
            });
        },
        "values"_a,
        "flags"_a,
        "selected"_a,
        "selected_count"_a = nb::none(),
        "value_count"_a = nb::none(),
        "stream"_a = nb::none()
    );
    submodule.def(
        "select_indices",
        [](const AnyArray& flags,
           const AnyArray& indices,
           const std::optional<AnyArray>& selected_count,
           const ItemCountArgument& flag_count,
           const std::optional<Stream>& stream) {
            const Stream chosen = ChooseStream(stream, flags.GetDevice());
            return CountItems(selected_count, chosen, [&](const AnyArray& count) {
                utils::SelectIndices(flags, indices, count, chosen, ToItemCount(flag_count));
            });
        },
        "flags"_a,
        "indices"_a,
        "selected_count"_a = nb::none(),
        "flag_count"_a = nb::none(),
        "stream"_a = nb::none()
    );
    submodule.def(
        "partition",
        [](const AnyArray& values,
           const AnyArray& flags,
           const AnyArray& partitioned,
           const std::optional<AnyArray>& selected_count,
           const ItemCountArgument& value_count,
           const std::optional<Stream>& stream) {
            const Stream chosen = ChooseStream(stream, values.GetDevice());
            return CountItems(selected_count, chosen, [&](const AnyArray& count) {
                utils::Partition(
                    values, flags, partitioned, count, chosen, ToItemCount(value_count)
                );
            });
        },
        "values"_a,
        "flags"_a,
        "partitioned"_a,
        "selected_count"_a = nb::none(),
        "value_count"_a = nb::none(),
        "stream"_a = nb::none()
    );
    submodule.def(
        "unique_consecutive",
        [](const AnyArray& values,
           const AnyArray& unique_values,
           const std::optional<AnyArray>& unique_count,
           const ItemCountArgument& value_count,
           const std::optional<Stream>& stream) {
            const Stream chosen = ChooseStream(stream, values.GetDevice());
            return CountItems(unique_count, chosen, [&](const AnyArray& count) {
                utils::UniqueConsecutive(
                    values, unique_values, count, chosen, ToItemCount(value_count)
                );
            });
        },
        "values"_a,
        "unique_values"_a,
        "unique_count"_a = nb::none(),
        "value_count"_a = nb::none(),
        "stream"_a = nb::none()
    );
}

void BindReduceByKey(nb::module_& submodule)
{
    nb::enum_<utils::ReduceOperation>(submodule, "ReduceOperation")
        .value("ADD", utils::ReduceOperation::Add)
        .value("MIN", utils::ReduceOperation::Min)
        .value("MAX", utils::ReduceOperation::Max);
    submodule.def(
        "reduce_by_key",
        [](const AnyArray& keys,
           const AnyArray& values,
           const AnyArray& reduced_keys,
           const AnyArray& reduced_values,
           const std::optional<AnyArray>& reduced_count,
           utils::ReduceOperation operation,
           const ItemCountArgument& item_count,
           const std::optional<Stream>& stream) {
            const Stream chosen = ChooseStream(stream, values.GetDevice());
            return CountItems(reduced_count, chosen, [&](const AnyArray& count) {
                utils::ReduceByKey(
                    {keys, values},
                    {reduced_keys, reduced_values},
                    count,
                    chosen,
                    operation,
                    ToItemCount(item_count)
                );
            });
        },
        "keys"_a,
        "values"_a,
        "reduced_keys"_a,
        "reduced_values"_a,
        "reduced_count"_a = nb::none(),
        "operation"_a = utils::ReduceOperation::Add,
        "item_count"_a = nb::none(),
        "stream"_a = nb::none()
    );
}

}  // namespace

void BindUtils(nb::module_& module)
{
    nb::module_ utils = module.def_submodule("_utils");
    BindExtrema(utils);
    BindSelections(utils);
    BindReduceByKey(utils);

    utils.def(
        "array_scan",
        [](const AnyArray& in_array,
           const AnyArray& out_array,
           bool inclusive,
           const std::optional<Stream>& stream) {
            const auto kind = inclusive ? utils::ScanKind::Inclusive : utils::ScanKind::Exclusive;
            utils::ArrayScan(in_array, out_array, ChooseStream(stream, in_array.GetDevice()), kind);
        },
        "in_array"_a,
        "out_array"_a,
        "inclusive"_a = true,
        "stream"_a = nb::none()
    );
    utils.def(
        "scatter_add",
        [](const AnyArray& values,
           const AnyArray& indices,
           const AnyArray& out,
           const std::optional<Stream>& stream) {
            utils::ScatterAdd(values, indices, out, ChooseStream(stream, values.GetDevice()));
        },
        "values"_a,
        "indices"_a,
        "out"_a,
        "stream"_a = nb::none()
    );
    utils.def(
        "array_cast",
        [](const AnyArray& in_array,
           const AnyArray& out_array,
           std::optional<int32_t> count,
           const std::optional<Stream>& stream) {
            utils::ArrayCast(
                in_array, out_array, ChooseStream(stream, in_array.GetDevice()), count
            );
        },
        "in_array"_a,
        "out_array"_a,
        "count"_a = nb::none(),
        "stream"_a = nb::none()
    );
    utils.def(
        "array_sum",
        [](const AnyArray& values,
           const std::optional<AnyArray>& out,
           const ItemCountArgument& value_count,
           std::optional<int32_t> axis,
           const std::optional<Stream>& stream) {
            const Stream chosen = ChooseStream(stream, values.GetDevice());
            const std::optional<utils::ItemCount> count = ToItemCount(value_count);
            if (!out)
                return ReturnReduction(utils::ArraySum(values, chosen, count, axis), axis, chosen);

            utils::ArraySum(values, *out, chosen, count, axis);
            return nb::cast(*out);
        },
        "values"_a,
        "out"_a = nb::none(),
        "value_count"_a = nb::none(),
        "axis"_a = nb::none(),
        "stream"_a = nb::none(),
        nb::sig(
            "def array_sum(values: chrono_compute._chrono_compute.array, "
            "out: chrono_compute._chrono_compute.array | None = None, "
            "value_count: int | chrono_compute._chrono_compute.array | None = None, "
            "axis: int | None = None, "
            "stream: chrono_compute._chrono_compute.Stream | None = None) -> typing.Any"
        )
    );
    utils.def(
        "array_inner",
        [](const AnyArray& a,
           const AnyArray& b,
           const std::optional<AnyArray>& out,
           const ItemCountArgument& count,
           std::optional<int32_t> axis,
           const std::optional<Stream>& stream) {
            const Stream chosen = ChooseStream(stream, a.GetDevice());
            const std::optional<utils::ItemCount> item_count = ToItemCount(count);
            if (!out)
                return ReturnReduction(
                    utils::ArrayInner(a, b, chosen, item_count, axis), axis, chosen
                );

            utils::ArrayInner(a, b, *out, chosen, item_count, axis);
            return nb::cast(*out);
        },
        "a"_a,
        "b"_a,
        "out"_a = nb::none(),
        "count"_a = nb::none(),
        "axis"_a = nb::none(),
        "stream"_a = nb::none(),
        nb::sig(
            "def array_inner(a: chrono_compute._chrono_compute.array, "
            "b: chrono_compute._chrono_compute.array, "
            "out: chrono_compute._chrono_compute.array | None = None, "
            "count: int | chrono_compute._chrono_compute.array | None = None, "
            "axis: int | None = None, "
            "stream: chrono_compute._chrono_compute.Stream | None = None) -> typing.Any"
        )
    );
    utils.def(
        "radix_sort_pairs",
        [](const AnyArray& keys,
           const AnyArray& values,
           const std::variant<int32_t, AnyArray>& count,
           int32_t begin_bit,
           std::optional<int32_t> end_bit,
           const std::optional<Stream>& stream) {
            utils::RadixSortPairs(
                keys,
                values,
                ToItemCount(count),
                ChooseStream(stream, keys.GetDevice()),
                begin_bit,
                end_bit
            );
        },
        "keys"_a,
        "values"_a,
        "count"_a,
        "begin_bit"_a = 0,
        "end_bit"_a = nb::none(),
        "stream"_a = nb::none()
    );
    utils.def(
        "segmented_sort_pairs",
        [](const AnyArray& keys,
           const AnyArray& values,
           const std::variant<int32_t, AnyArray>& count,
           const AnyArray& segment_start_indices,
           const std::optional<AnyArray>& segment_end_indices,
           const std::optional<Stream>& stream) {
            utils::SegmentedSortPairs(
                keys,
                values,
                ToItemCount(count),
                segment_start_indices,
                ChooseStream(stream, keys.GetDevice()),
                segment_end_indices
            );
        },
        "keys"_a,
        "values"_a,
        "count"_a,
        "segment_start_indices"_a,
        "segment_end_indices"_a = nb::none(),
        "stream"_a = nb::none()
    );
    utils.def(
        "runlength_encode",
        [](const AnyArray& values,
           const AnyArray& run_values,
           const AnyArray& run_lengths,
           const std::optional<AnyArray>& run_count,
           const ItemCountArgument& value_count,
           const std::optional<Stream>& stream) -> std::variant<int32_t, AnyArray> {
            const Stream chosen = ChooseStream(stream, values.GetDevice());
            if (!run_count)
                return utils::RunlengthEncode(
                    values, run_values, run_lengths, chosen, ToItemCount(value_count)
                );

            utils::RunlengthEncode(
                values, run_values, run_lengths, *run_count, chosen, ToItemCount(value_count)
            );
            return *run_count;
        },
        "values"_a,
        "run_values"_a,
        "run_lengths"_a,
        "run_count"_a = nb::none(),
        "value_count"_a = nb::none(),
        "stream"_a = nb::none()
    );

    nb::enum_<utils::NodeColoringAlgorithm>(utils, "NodeColoringAlgorithm")
        .value("MCS", utils::NodeColoringAlgorithm::Mcs)
        .value("GREEDY", utils::NodeColoringAlgorithm::Greedy);
    utils.def(
        "color_nodes",
        [](const AnyArray& edges,
           const AnyArray& node_colors,
           utils::NodeColoringAlgorithm algorithm,
           const std::optional<Stream>& stream) {
            return utils::ColorNodes(
                edges, node_colors, ChooseStream(stream, edges.GetDevice()), algorithm
            );
        },
        "edges"_a,
        "node_colors"_a,
        "algorithm"_a = utils::NodeColoringAlgorithm::Mcs,
        "stream"_a = nb::none()
    );
    utils.def(
        "balance_node_colors",
        [](const AnyArray& edges,
           const AnyArray& node_colors,
           int32_t color_count,
           float target_max_min_ratio,
           std::optional<int32_t> max_iterations,
           const std::optional<Stream>& stream) {
            return utils::BalanceNodeColors(
                edges,
                node_colors,
                color_count,
                target_max_min_ratio,
                ChooseStream(stream, edges.GetDevice()),
                max_iterations
            );
        },
        "edges"_a,
        "node_colors"_a,
        "color_count"_a,
        "target_max_min_ratio"_a,
        "max_iterations"_a = nb::none(),
        "stream"_a = nb::none()
    );
    utils.def(
        "group_nodes_by_color",
        [](const AnyArray& node_colors, int32_t color_count, const std::optional<Stream>& stream) {
            return utils::GroupNodesByColor(
                node_colors, color_count, ChooseStream(stream, node_colors.GetDevice())
            );
        },
        "node_colors"_a,
        "color_count"_a,
        "stream"_a = nb::none()
    );
}

}  // namespace chrono_compute::python
