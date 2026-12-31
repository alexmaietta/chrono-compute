// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/utils/Sort.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>

#include "Sort_kernels.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/TapeRecording.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/types/DevicePointer.h"
#include "chrono_compute/runtime/utils/LimitItems.h"
#include "chrono_compute/runtime/utils/Scan.h"
#include "chrono_compute/runtime/utils/SortKeys.h"
#include "chrono_compute/runtime/utils/cpu/CpuSort.h"
#include "chrono_compute/runtime/utils/kernels/SortPass.h"

namespace chrono_compute::utils {

namespace {

int32_t CountWords(const DataType& dtype)
{
    return static_cast<int32_t>(dtype.GetSize() / sizeof(uint32_t));
}

SortPairs LocatePairs(const AnyArray& keys, const AnyArray& values, int32_t first)
{
    return {
        {keys.GetPtr() + keys.GetDtype().GetSize() * first},
        {values.GetPtr() + values.GetDtype().GetSize() * first}
    };
}

void RequireSortable(
    const AnyArray& keys,
    const AnyArray& values,
    int32_t count,
    const Stream& stream
)
{
    RequireSameDevice(stream.GetDevice(), keys.GetDevice());
    RequireSameDevice(stream.GetDevice(), values.GetDevice());
    RefuseGradients("sorts", {keys, values});

    if (!FindKeyKind(keys.GetDtype()))
        throw ArgumentError(
            "Sort keys are 32 or 64 bit scalars, not {}", keys.GetDtype().GetName()
        );

    const size_t value_size = values.GetDtype().GetSize();
    const bool has_word_values = value_size == sizeof(uint32_t) || value_size == sizeof(uint64_t);
    if (!has_word_values)
        throw ArgumentError("Sort values take 4 or 8 bytes, not {}", value_size);

    if (!keys.IsContiguous() || !values.IsContiguous())
        throw ArgumentError("Sorting needs contiguous keys and values");

    const size_t smallest_size = std::min(keys.GetSize(), values.GetSize());
    const bool fits_with_scratch = count >= 0 && static_cast<size_t>(count) <= smallest_size / 2;
    if (!fits_with_scratch)
        throw ArgumentError(
            "Sorting {} pairs needs arrays of twice as many elements, not {}", count, smallest_size
        );
}

int32_t MeasureCapacity(const AnyArray& keys, const AnyArray& values, const ItemCount& count)
{
    const size_t room = std::min(keys.GetSize(), values.GetSize()) / 2;
    return count.GetHostCount().value_or(static_cast<int32_t>(room));
}

void MoveScratchToFront(
    const AnyArray& keys,
    const AnyArray& values,
    int32_t count,
    const Stream& stream
)
{
    Copy(keys, keys, stream, 0, count, count);
    Copy(values, values, stream, 0, count, count);
}

template <typename Histogram, typename TileCount, typename TileScatter>
struct SortKernels {
    TypedKernel<Histogram> count_pass_digits;
    TypedKernel<TileCount> count_tile_digits;
    TypedKernel<TileScatter> scatter_tile;
};

template <typename Histogram, typename TileCount, typename TileScatter>
SortKernels(TypedKernel<Histogram>, TypedKernel<TileCount>, TypedKernel<TileScatter>)
    -> SortKernels<Histogram, TileCount, TileScatter>;

std::array<uint32_t, 3> CoverGroups(int32_t group_count)
{
    return {static_cast<uint32_t>(group_count) * sort_block_size, 1, 1};
}

int32_t CountSortPasses(const SortBits& bits)
{
    return (bits.end - bits.begin - 1) / sort_digit_bits + 1;
}

template <typename Kernels>
void SortByDigits(const Kernels& kernels, SortPass pass, const SortBits& bits, const Stream& stream)
{
    const int32_t pass_count = CountSortPasses(bits);
    const Array<uint32_t> digit_counts = Zeros<uint32_t>({pass_count * sort_digit_count}, stream);
    const Array<uint32_t> tile_digit_starts =
        Empty<uint32_t>({pass.tile_count * sort_digit_count}, stream.GetDevice());

    const int32_t histogram_groups = std::min(pass.tile_count, sort_histogram_group_limit);
    const SortHistogram histogram = {
        pass.source.keys, digit_counts.GetPtr(), pass.items, histogram_groups, bits
    };
    Launch(kernels.count_pass_digits, CoverGroups(histogram_groups), {histogram}, stream);

    pass.tile_digit_starts = tile_digit_starts.GetPtr();
    for (int32_t pass_index = 0; pass_index < pass_count; ++pass_index)
    {
        const uint64_t pass_digit_bytes = sizeof(uint32_t) * sort_digit_count * pass_index;
        pass.digit_counts = {digit_counts.GetPtr().address + pass_digit_bytes};
        pass.first_bit = bits.begin + pass_index * sort_digit_bits;
        pass.bit_count = std::min(sort_digit_bits, bits.end - pass.first_bit);

        Launch(kernels.count_tile_digits, CoverGroups(pass.tile_count), {pass}, stream);
        Launch(PlaceDigitTiles, CoverGroups(sort_digit_count), {pass}, stream);
        Launch(kernels.scatter_tile, CoverGroups(pass.tile_count), {pass}, stream);
        std::swap(pass.source, pass.target);
    }
}

void RequireSegmentIndices(const AnyArray& indices, const Stream& stream)
{
    RequireSameDevice(stream.GetDevice(), indices.GetDevice());

    const bool is_index_list = indices.GetDtype() == dtype_for<int32_t> &&
                               indices.GetShape().size() == 1 && indices.IsContiguous();
    if (!is_index_list)
        throw ArgumentError(
            "Segment indices are a contiguous one dimensional int32 array, not {} with {} "
            "dimensions",
            indices.GetDtype().GetName(),
            indices.GetShape().size()
        );
}

struct SegmentRanges {
    DevicePointer<int32_t> starts;
    DevicePointer<int32_t> ends;
    int32_t count;
};

SegmentRanges LocateSegments(
    const AnyArray& starts,
    const std::optional<AnyArray>& ends,
    const Stream& stream
)
{
    RequireSegmentIndices(starts, stream);

    const int32_t start_count = static_cast<int32_t>(starts.GetSize());
    if (!ends)
    {
        const uint64_t next_starts = starts.GetPtr() + sizeof(int32_t);
        return {{starts.GetPtr()}, {next_starts}, std::max(start_count - 1, 0)};
    }

    RequireSegmentIndices(*ends, stream);
    if (ends->GetSize() != starts.GetSize())
        throw ArgumentError(
            "Segments need as many end indices as their {} start indices, not {}",
            starts.GetSize(),
            ends->GetSize()
        );
    return {{starts.GetPtr()}, {ends->GetPtr()}, start_count};
}

int32_t CountLabelBits(int32_t count)
{
    int32_t bits = 1;
    while ((int64_t{1} << bits) < count)
        ++bits;
    return bits;
}

Array<int32_t> FindOwners(
    const SegmentRanges& segments,
    const ItemLimit& items,
    const Stream& stream
)
{
    const Array<int32_t> boundaries = Zeros<int32_t>({items.capacity + 1}, stream);
    Launch(
        MarkSegments,
        segments.count,
        {segments.starts, segments.ends, segments.count, items, boundaries},
        stream
    );
    ArrayScan(boundaries, boundaries, stream);
    return boundaries;
}

Array<int32_t> OrderBySegment(
    const AnyArray& keys,
    const SegmentRanges& segments,
    const ItemCount& count,
    const ItemLimit& items,
    const Stream& stream
)
{
    const Device& device = stream.GetDevice();
    const int32_t capacity = items.capacity;
    const Array<int32_t> owners = FindOwners(segments, items, stream);
    const Array<int32_t> labels = Empty<int32_t>({capacity}, device);
    const Array<int32_t> order = Empty<int32_t>({2 * capacity}, device);
    Launch(LabelItems, capacity, {owners, labels, order, capacity}, stream);

    const AnyArray order_keys = Empty({2 * capacity}, keys.GetDtype(), device);
    Copy(order_keys, keys, stream, 0, 0, capacity);
    RadixSortPairs(order_keys, order, count, stream);

    const Array<int32_t> sorted_labels = Empty<int32_t>({2 * capacity}, device);
    Launch(GatherLabels, capacity, {labels, order, sorted_labels, items}, stream);
    RadixSortPairs(sorted_labels, order, count, stream, 0, CountLabelBits(capacity));
    return order;
}

void LaunchSortOnCpu(
    const AnyArray& keys,
    const AnyArray& values,
    const ItemLimit& items,
    const SortBits& bits,
    const Stream& stream
)
{
    const SortPairs pairs = LocatePairs(keys, values, 0);
    const size_t key_size = keys.GetDtype().GetSize();
    const size_t value_size = values.GetDtype().GetSize();
    const auto sort = [=](CpuPool& pool) {
        const int32_t count = ReadItemCount(items);
        VisitSortColumns(pairs, key_size, value_size, [&](const auto& columns) {
            SortOnPool(pool, columns, count, bits);
        });
    };
    LaunchOnCpu("SortOnPool", sort, stream);
}

void LaunchSegmentedSortOnCpu(
    const AnyArray& keys,
    const AnyArray& values,
    const ItemLimit& items,
    const SegmentRanges& segments,
    const Stream& stream
)
{
    const SortPairs pairs = LocatePairs(keys, values, 0);
    const size_t key_size = keys.GetDtype().GetSize();
    const size_t value_size = values.GetDtype().GetSize();
    const SortKeyKind key_kind = *FindKeyKind(keys.GetDtype());
    const auto sort = [=](CpuPool& pool) {
        const SegmentBounds bounds = {
            reinterpret_cast<const int32_t*>(segments.starts.address),
            reinterpret_cast<const int32_t*>(segments.ends.address),
            segments.count,
            ReadItemCount(items)
        };
        VisitSortColumns(pairs, key_size, value_size, [&](const auto& columns) {
            SortSegmentsOnPool(pool, columns, columns.Skip(items.capacity), bounds, key_kind);
        });
    };
    LaunchOnCpu("SortSegmentsOnPool", sort, stream);
}

}  // namespace

void RadixSortPairs(
    const AnyArray& keys,
    const AnyArray& values,
    const ItemCount& count,
    const Stream& stream,
    int32_t begin_bit,
    std::optional<int32_t> end_bit
)
{
    const int32_t capacity = MeasureCapacity(keys, values, count);
    RequireSortable(keys, values, capacity, stream);

    constexpr int32_t bits_per_byte = 8;
    const DataType& key_dtype = keys.GetDtype();
    const int32_t key_bits = static_cast<int32_t>(key_dtype.GetSize()) * bits_per_byte;
    const int32_t last_bit = end_bit.value_or(key_bits);
    const bool is_bit_range = 0 <= begin_bit && begin_bit <= last_bit && last_bit <= key_bits;
    if (!is_bit_range)
        throw ArgumentError(
            "The bits {} to {} are not a range of {} bit keys", begin_bit, last_bit, key_bits
        );
    if (capacity == 0 || begin_bit == last_bit)
        return;

    const SortBits bits = {*FindKeyKind(key_dtype), begin_bit, last_bit};
    const ItemLimit items = LimitItems(count, static_cast<size_t>(capacity), stream);
    if (stream.GetDevice().GetBackendKind() == BackendKind::Cpu)
    {
        LaunchSortOnCpu(keys, values, items, bits, stream);
        return;
    }

    const int32_t key_words = CountWords(key_dtype);
    const int32_t tile_size = sort_tile_words / key_words;
    SortPass pass = {};
    pass.source = LocatePairs(keys, values, 0);
    pass.target = LocatePairs(keys, values, capacity);
    pass.items = items;
    pass.tile_count = (capacity - 1) / tile_size + 1;
    pass.value_words = CountWords(values.GetDtype());
    pass.key_kind = bits.key_kind;

    if (key_words == 1)
        SortByDigits(
            SortKernels{CountPassDigits32, CountTileDigits32, ScatterTile32}, pass, bits, stream
        );
    else
        SortByDigits(
            SortKernels{CountPassDigits64, CountTileDigits64, ScatterTile64}, pass, bits, stream
        );

    const bool ends_in_scratch = CountSortPasses(bits) % 2 == 1;
    if (ends_in_scratch)
        MoveScratchToFront(keys, values, capacity, stream);
}

void SegmentedSortPairs(
    const AnyArray& keys,
    const AnyArray& values,
    const ItemCount& count,
    const AnyArray& segment_start_indices,
    const Stream& stream,
    const std::optional<AnyArray>& segment_end_indices
)
{
    const int32_t capacity = MeasureCapacity(keys, values, count);
    RequireSortable(keys, values, capacity, stream);
    const SegmentRanges segments =
        LocateSegments(segment_start_indices, segment_end_indices, stream);
    if (capacity == 0 || segments.count == 0)
        return;

    const ItemLimit items = LimitItems(count, static_cast<size_t>(capacity), stream);
    if (stream.GetDevice().GetBackendKind() == BackendKind::Cpu)
    {
        LaunchSegmentedSortOnCpu(keys, values, items, segments, stream);
        return;
    }

    const Array<int32_t> order = OrderBySegment(keys, segments, count, items, stream);

    const SortPairs source = LocatePairs(keys, values, 0);
    const SortPairs target = LocatePairs(keys, values, capacity);
    const int32_t key_words = CountWords(keys.GetDtype());
    const int32_t value_words = CountWords(values.GetDtype());
    Launch(GatherPairs, capacity, {source, target, order, items, key_words, value_words}, stream);

    MoveScratchToFront(keys, values, capacity, stream);
}

}  // namespace chrono_compute::utils
