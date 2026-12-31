// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/utils/Select.h"

#include <algorithm>

#include "Select_kernels.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/TapeRecording.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/utils/ItemView.h"
#include "chrono_compute/runtime/utils/LimitItems.h"
#include "chrono_compute/runtime/utils/Scan.h"

namespace chrono_compute::utils {

namespace {

void RequireFlagsAndCount(const AnyArray& flags, const AnyArray& count, const Stream& stream)
{
    RequireSameDevice(stream.GetDevice(), flags.GetDevice());
    RequireSameDevice(stream.GetDevice(), count.GetDevice());

    const bool has_flags =
        flags.GetDtype() == dtype_for<int32_t> || flags.GetDtype() == dtype_for<Bool>;
    if (!has_flags)
        throw ArgumentError("Flags are int32 or bool, not {}", flags.GetDtype().GetName());
    if (count.GetDtype() != dtype_for<int32_t> || count.GetSize() == 0)
        throw ArgumentError("The selected count is an int32 array of at least one element");
}

void RequireMovable(const AnyArray& values, const AnyArray& flags, const Stream& stream)
{
    RequireSameDevice(stream.GetDevice(), values.GetDevice());
    RefuseGradients("selections", {values});

    if (values.GetDtype().GetSize() % sizeof(uint32_t) != 0)
        throw ArgumentError(
            "Selecting moves elements of whole 4 byte words, not {}", values.GetDtype().GetName()
        );
    if (flags.GetSize() != values.GetSize())
        throw ArgumentError(
            "Selecting needs one flag for each of its {} values, not {}",
            values.GetSize(),
            flags.GetSize()
        );
}

void RequireTargets(
    const std::vector<AnyArray>& values,
    const std::vector<AnyArray>& targets,
    const Stream& stream
)
{
    if (targets.size() != values.size())
        throw ArgumentError(
            "Selecting from {} arrays needs as many targets, not {}", values.size(), targets.size()
        );

    for (size_t index = 0; index < targets.size(); ++index)
    {
        const AnyArray& target = targets[index];
        RequireSameDevice(stream.GetDevice(), target.GetDevice());
        RefuseGradients("selections", {target});

        const DataType& dtype = values[index].GetDtype();
        if (target.GetDtype() != dtype)
            throw ArgumentError(
                "Selected elements need the dtype of the values, {}, not {}",
                dtype.GetName(),
                target.GetDtype().GetName()
            );

        const bool is_source =
            std::any_of(values.begin(), values.end(), [&](const AnyArray& source) {
                return source.GetSize() > 0 && target.GetPtr() == source.GetPtr();
            });
        if (is_source)
            throw ArgumentError("Selecting needs a target other than its values");
    }
}

Array<int32_t> RankFlags(
    const AnyArray& flags,
    const ItemLimit& items,
    const AnyArray& selected_count,
    const Stream& stream
)
{
    const Array<int32_t> ranks = Empty<int32_t>({items.capacity}, stream.GetDevice());
    const int32_t thread_count = LimitThreadCount(MarkFlags.code, items.capacity);
    const int32_t flag_size = static_cast<int32_t>(flags.GetDtype().GetSize());
    Launch(
        MarkFlags,
        thread_count,
        {ViewItems<uint8_t>(flags), ranks, items, flag_size, thread_count},
        stream
    );
    ArrayScan(ranks, ranks, stream);
    Copy(selected_count, ranks, stream, 0, static_cast<size_t>(items.capacity) - 1, 1);
    return ranks;
}

void ClearCount(const AnyArray& count, const Stream& stream)
{
    const int32_t none = 0;
    count.Write(0, &none, 1, stream);
}

template <typename Parameters>
void MoveElements(
    const TypedKernel<Parameters>& kernel,
    const AnyArray& values,
    const Array<int32_t>& ranks,
    const AnyArray& target,
    const ItemLimit& items,
    const Stream& stream,
    DispatchOrder order = DispatchOrder::AfterPrevious
)
{
    const int32_t thread_count = LimitThreadCount(kernel.code, items.capacity);
    const int32_t word_count = static_cast<int32_t>(values.GetDtype().GetSize() / sizeof(uint32_t));
    const Parameters parameters = {
        ViewItems<uint32_t>(values),
        ranks,
        ViewItems<uint32_t>(target),
        items,
        word_count,
        thread_count
    };
    Launch(kernel.code, thread_count, &parameters, stream, order);
}

void MoveAllSelected(
    const std::vector<AnyArray>& values,
    const Array<int32_t>& ranks,
    const std::vector<AnyArray>& targets,
    const ItemLimit& items,
    const Stream& stream
)
{
    DispatchOrder order = DispatchOrder::AfterPrevious;
    for (size_t index = 0; index < values.size(); ++index)
    {
        MoveElements(MoveSelected, values[index], ranks, targets[index], items, stream, order);
        order = DispatchOrder::WithPrevious;
    }
}

template <typename Run>
int32_t CountSelected(const Stream& stream, const Run& run)
{
    const Array<int32_t> count = Empty<int32_t>({1}, stream.GetDevice());
    run(count);
    return count.ReadItem(stream);
}

}  // namespace

void Select(
    const AnyArray& values,
    const AnyArray& flags,
    const AnyArray& selected,
    const AnyArray& selected_count,
    const Stream& stream,
    const std::optional<ItemCount>& value_count
)
{
    const std::vector<AnyArray> sources = {values};
    const std::vector<AnyArray> targets = {selected};
    Select(sources, flags, targets, selected_count, stream, value_count);
}

int32_t Select(
    const AnyArray& values,
    const AnyArray& flags,
    const AnyArray& selected,
    const Stream& stream,
    const std::optional<ItemCount>& value_count
)
{
    return CountSelected(stream, [&](const AnyArray& count) {
        Select(values, flags, selected, count, stream, value_count);
    });
}

void Select(
    const std::vector<AnyArray>& values,
    const AnyArray& flags,
    const std::vector<AnyArray>& selected,
    const AnyArray& selected_count,
    const Stream& stream,
    const std::optional<ItemCount>& value_count
)
{
    RequireFlagsAndCount(flags, selected_count, stream);
    for (const AnyArray& source : values)
        RequireMovable(source, flags, stream);
    RequireTargets(values, selected, stream);

    const ItemLimit items = LimitItems(value_count, flags.GetSize(), stream);
    if (items.capacity == 0)
    {
        ClearCount(selected_count, stream);
        return;
    }

    const Array<int32_t> ranks = RankFlags(flags, items, selected_count, stream);
    MoveAllSelected(values, ranks, selected, items, stream);
}

std::vector<AnyArray> Select(
    const std::vector<AnyArray>& values,
    const AnyArray& flags,
    const Stream& stream,
    const std::optional<ItemCount>& value_count
)
{
    const Array<int32_t> selected_count = Zeros<int32_t>({1}, stream);
    RequireFlagsAndCount(flags, selected_count, stream);
    for (const AnyArray& source : values)
        RequireMovable(source, flags, stream);

    const ItemLimit items = LimitItems(value_count, flags.GetSize(), stream);
    std::optional<Array<int32_t>> ranks;
    if (items.capacity > 0)
        ranks = RankFlags(flags, items, selected_count, stream);

    const int32_t count = selected_count.ReadItem(stream);
    std::vector<AnyArray> selected;
    for (const AnyArray& source : values)
        selected.push_back(Empty({count}, source.GetDtype(), stream.GetDevice()));

    if (count > 0)
        MoveAllSelected(values, *ranks, selected, items, stream);
    return selected;
}

void SelectIndices(
    const AnyArray& flags,
    const AnyArray& indices,
    const AnyArray& selected_count,
    const Stream& stream,
    const std::optional<ItemCount>& flag_count
)
{
    RequireFlagsAndCount(flags, selected_count, stream);
    RequireSameDevice(stream.GetDevice(), indices.GetDevice());
    if (indices.GetDtype() != dtype_for<int32_t>)
        throw ArgumentError("Selected indices are int32, not {}", indices.GetDtype().GetName());

    const ItemLimit items = LimitItems(flag_count, flags.GetSize(), stream);
    if (items.capacity == 0)
    {
        ClearCount(selected_count, stream);
        return;
    }

    const Array<int32_t> ranks = RankFlags(flags, items, selected_count, stream);
    const int32_t thread_count = LimitThreadCount(ListSelected.code, items.capacity);
    Launch(
        ListSelected,
        thread_count,
        {ranks, ViewItems<int32_t>(indices), items, thread_count},
        stream
    );
}

int32_t SelectIndices(
    const AnyArray& flags,
    const AnyArray& indices,
    const Stream& stream,
    const std::optional<ItemCount>& flag_count
)
{
    return CountSelected(stream, [&](const AnyArray& count) {
        SelectIndices(flags, indices, count, stream, flag_count);
    });
}

void Partition(
    const AnyArray& values,
    const AnyArray& flags,
    const AnyArray& partitioned,
    const AnyArray& selected_count,
    const Stream& stream,
    const std::optional<ItemCount>& value_count
)
{
    RequireFlagsAndCount(flags, selected_count, stream);
    RequireMovable(values, flags, stream);
    RequireTargets({values}, {partitioned}, stream);

    const ItemLimit items = LimitItems(value_count, values.GetSize(), stream);
    if (partitioned.GetSize() < static_cast<size_t>(items.capacity))
        throw ArgumentError(
            "Partitioning {} values needs a target of as many elements, not {}",
            items.capacity,
            partitioned.GetSize()
        );
    if (items.capacity == 0)
    {
        ClearCount(selected_count, stream);
        return;
    }

    const Array<int32_t> ranks = RankFlags(flags, items, selected_count, stream);
    MoveElements(MovePartitioned, values, ranks, partitioned, items, stream);
}

int32_t Partition(
    const AnyArray& values,
    const AnyArray& flags,
    const AnyArray& partitioned,
    const Stream& stream,
    const std::optional<ItemCount>& value_count
)
{
    return CountSelected(stream, [&](const AnyArray& count) {
        Partition(values, flags, partitioned, count, stream, value_count);
    });
}

}  // namespace chrono_compute::utils
