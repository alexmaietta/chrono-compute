// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/utils/kernels/SortPass.h"

static const uint word_bits = 32;
static const uint peer_words = sort_block_size / word_bits;
static const int sort_thread_words = sort_tile_words / sort_block_size;

groupshared uint digit_peers[sort_digit_count * peer_words];
groupshared uint digit_totals[sort_digit_count];
groupshared uint tile_digit_starts[sort_digit_count];
groupshared int digit_shifts[sort_digit_count];
groupshared uint scan_slots[sort_block_size];
groupshared uint tile_words[sort_tile_words];

interface SortKey {
    static This Load(DevicePointer<uint32_t> words, int item);
    void Store(DevicePointer<uint32_t> words, int item);
    void Share(int slot);
    static This Fetch(int slot);
    uint ExtractDigit(SortKeyKind kind, int first_bit, int bit_count);
}

uint MaskDigit(uint bits, int bit_count)
{
    return bits & ((1u << uint(bit_count)) - 1u);
}

extension uint : SortKey {
    static uint Load(DevicePointer<uint32_t> words, int item)
    {
        return words[item];
    }

    void Store(DevicePointer<uint32_t> words, int item)
    {
        words[item] = this;
    }

    void Share(int slot)
    {
        tile_words[slot] = this;
    }

    static uint Fetch(int slot)
    {
        return tile_words[slot];
    }

    uint ExtractDigit(SortKeyKind kind, int first_bit, int bit_count)
    {
        static const uint sign = 1u << (word_bits - 1);
        uint ordered = this;
        if (kind == SortKeyKind::Float && (this & sign) != 0)
            ordered = ~this;
        else if (kind != SortKeyKind::Unsigned)
            ordered = this ^ sign;
        return MaskDigit(ordered >> uint(first_bit), bit_count);
    }
}

extension uint64_t : SortKey {
    static uint64_t Load(DevicePointer<uint32_t> words, int item)
    {
        return Ptr<uint64_t>(uint64_t(words))[item];
    }

    void Store(DevicePointer<uint32_t> words, int item)
    {
        Ptr<uint64_t>(uint64_t(words))[item] = this;
    }

    void Share(int slot)
    {
        tile_words[2 * slot] = uint(this);
        tile_words[2 * slot + 1] = uint(this >> word_bits);
    }

    static uint64_t Fetch(int slot)
    {
        return uint64_t(tile_words[2 * slot]) | (uint64_t(tile_words[2 * slot + 1]) << word_bits);
    }

    uint ExtractDigit(SortKeyKind kind, int first_bit, int bit_count)
    {
        static const uint64_t sign = 1ull << (2 * word_bits - 1);
        uint64_t ordered = this;
        if (kind == SortKeyKind::Float && (this & sign) != 0)
            ordered = ~this;
        else if (kind != SortKeyKind::Unsigned)
            ordered = this ^ sign;
        return MaskDigit(uint(ordered >> uint64_t(first_bit)), bit_count);
    }
}

uint ScanBlockExclusive(uint thread, uint value)
{
    scan_slots[thread] = value;
    for (uint width = 1; width < sort_block_size; width *= 2)
    {
        GroupMemoryBarrierWithGroupSync();
        uint lower = thread >= width ? scan_slots[thread - width] : 0;
        GroupMemoryBarrierWithGroupSync();
        scan_slots[thread] += lower;
    }
    GroupMemoryBarrierWithGroupSync();
    return scan_slots[thread] - value;
}

void CountPassDigits<Key : SortKey>(SortHistogram histogram, int group, uint thread)
{
    int pass_count = (histogram.bits.end - histogram.bits.begin - 1) / sort_digit_bits + 1;
    int slot_count = pass_count * sort_digit_count;
    for (int slot = int(thread); slot < slot_count; slot += sort_block_size)
        tile_words[slot] = 0;
    GroupMemoryBarrierWithGroupSync();

    int stride = histogram.group_count * sort_block_size;
    int item_count = CountItems(histogram.items);
    for (int item = group * sort_block_size + int(thread); item < item_count; item += stride)
    {
        Key key = Key.Load(histogram.keys, item);
        for (int pass = 0; pass < pass_count; ++pass)
        {
            int first_bit = histogram.bits.begin + pass * sort_digit_bits;
            int bit_count = min(sort_digit_bits, histogram.bits.end - first_bit);
            uint digit = key.ExtractDigit(histogram.bits.key_kind, first_bit, bit_count);
            InterlockedAdd(tile_words[pass * sort_digit_count + int(digit)], 1);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    for (int slot = int(thread); slot < slot_count; slot += sort_block_size)
    {
        uint count = tile_words[slot];
        if (count != 0)
            InterlockedAdd(histogram.digit_counts[slot], count);
    }
}

struct SortTile {
    int first_item;
    int item_count;

    __init(SortPass pass, int tile, int items_per_thread)
    {
        int tile_size = items_per_thread * sort_block_size;
        first_item = tile * tile_size;
        item_count = min(tile_size, CountItems(pass.items) - first_item);
    }

    bool Holds(int position)
    {
        return position < item_count;
    }
}

int LocateStripe(int item, uint thread)
{
    return item * sort_block_size + int(thread);
}

void CountTileDigits<Key : SortKey, let Items : int>(SortPass pass, int tile, uint thread)
{
    SortTile range = SortTile(pass, tile, Items);
    tile_words[thread] = 0;
    GroupMemoryBarrierWithGroupSync();

    for (int item = 0; item < Items; ++item)
    {
        int position = LocateStripe(item, thread);
        if (!range.Holds(position))
            continue;

        Key key = Key.Load(pass.source.keys, range.first_item + position);
        uint digit = key.ExtractDigit(pass.key_kind, pass.first_bit, pass.bit_count);
        InterlockedAdd(tile_words[digit], 1);
    }
    GroupMemoryBarrierWithGroupSync();

    pass.tile_digit_starts[int(thread) * pass.tile_count + tile] = tile_words[thread];
}

int RankDigit(uint digit, bool is_valid, uint thread)
{
    uint first_word = digit * peer_words;
    uint own_word = first_word + thread / word_bits;
    uint own_bit = 1u << (thread % word_bits);
    if (is_valid)
        InterlockedOr(digit_peers[own_word], own_bit);
    GroupMemoryBarrierWithGroupSync();

    uint earlier_peers = countbits(digit_peers[own_word] & (own_bit - 1u));
    for (uint word = first_word; word < own_word; ++word)
        earlier_peers += countbits(digit_peers[word]);
    uint peers = 0;
    for (uint word = 0; word < peer_words; ++word)
        peers += countbits(digit_peers[first_word + word]);
    uint preceding = digit_totals[digit];
    GroupMemoryBarrierWithGroupSync();

    if (is_valid && earlier_peers == 0)
        digit_totals[digit] = preceding + peers;
    if (is_valid)
        digit_peers[own_word] = 0;
    GroupMemoryBarrierWithGroupSync();
    return int(preceding + earlier_peers);
}

void ScatterTile<Key : SortKey, let Items : int>(SortPass pass, int tile, uint thread)
{
    SortTile range = SortTile(pass, tile, Items);
    digit_totals[thread] = 0;
    for (uint word = 0; word < peer_words; ++word)
        digit_peers[thread * peer_words + word] = 0;

    Key keys[Items];
    for (int item = 0; item < Items; ++item)
    {
        int position = LocateStripe(item, thread);
        if (range.Holds(position))
            keys[item] = Key.Load(pass.source.keys, range.first_item + position);
    }
    GroupMemoryBarrierWithGroupSync();

    int places[Items];
    for (int item = 0; item < Items; ++item)
    {
        bool is_valid = range.Holds(LocateStripe(item, thread));
        uint digit = 0;
        if (is_valid)
            digit = keys[item].ExtractDigit(pass.key_kind, pass.first_bit, pass.bit_count);
        places[item] = RankDigit(digit, is_valid, thread);
    }

    uint tile_start = ScanBlockExclusive(thread, digit_totals[thread]);
    tile_digit_starts[thread] = tile_start;
    uint global_start = pass.tile_digit_starts[int(thread) * pass.tile_count + tile];
    digit_shifts[thread] = int(global_start) - int(tile_start);
    GroupMemoryBarrierWithGroupSync();

    for (int item = 0; item < Items; ++item)
    {
        if (!range.Holds(LocateStripe(item, thread)))
            continue;

        uint digit = keys[item].ExtractDigit(pass.key_kind, pass.first_bit, pass.bit_count);
        places[item] += int(tile_digit_starts[digit]);
        keys[item].Share(places[item]);
    }
    GroupMemoryBarrierWithGroupSync();

    int targets[Items];
    for (int item = 0; item < Items; ++item)
    {
        int position = LocateStripe(item, thread);
        targets[item] = 0;
        if (!range.Holds(position))
            continue;

        Key key = Key.Fetch(position);
        uint digit = key.ExtractDigit(pass.key_kind, pass.first_bit, pass.bit_count);
        targets[item] = digit_shifts[digit] + position;
        key.Store(pass.target.keys, targets[item]);
    }

    for (int word = 0; word < pass.value_words; ++word)
    {
        GroupMemoryBarrierWithGroupSync();
        for (int item = 0; item < Items; ++item)
        {
            int position = LocateStripe(item, thread);
            if (range.Holds(position))
            {
                int source_item = range.first_item + position;
                tile_words[places[item]] = pass.source.values[source_item * pass.value_words + word];
            }
        }
        GroupMemoryBarrierWithGroupSync();

        for (int item = 0; item < Items; ++item)
        {
            int position = LocateStripe(item, thread);
            if (range.Holds(position))
                pass.target.values[targets[item] * pass.value_words + word] = tile_words[position];
        }
    }
}

[shader("compute")]
[numthreads(sort_block_size, 1, 1)]
void CountPassDigits32(uniform SortHistogram histogram,
                       uint3 group: SV_GroupID,
                       uint thread: SV_GroupIndex)
{
    CountPassDigits<uint>(histogram, int(group.x), thread);
}

[shader("compute")]
[numthreads(sort_block_size, 1, 1)]
void CountPassDigits64(uniform SortHistogram histogram,
                       uint3 group: SV_GroupID,
                       uint thread: SV_GroupIndex)
{
    CountPassDigits<uint64_t>(histogram, int(group.x), thread);
}

[shader("compute")]
[numthreads(sort_block_size, 1, 1)]
void CountTileDigits32(uniform SortPass pass, uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    CountTileDigits<uint, sort_thread_words>(pass, int(group.x), thread);
}

[shader("compute")]
[numthreads(sort_block_size, 1, 1)]
void CountTileDigits64(uniform SortPass pass, uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    CountTileDigits<uint64_t, sort_thread_words / 2>(pass, int(group.x), thread);
}

[shader("compute")]
[numthreads(sort_block_size, 1, 1)]
void PlaceDigitTiles(uniform SortPass pass, uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    uint digit = group.x;
    uint digit_start = ScanBlockExclusive(thread, pass.digit_counts[thread]);
    if (thread == digit)
        tile_digit_starts[0] = digit_start;
    GroupMemoryBarrierWithGroupSync();

    uint start = tile_digit_starts[0];
    int first_slot = int(digit) * pass.tile_count;
    for (int first_tile = 0; first_tile < pass.tile_count; first_tile += sort_block_size)
    {
        int tile = first_tile + int(thread);
        bool is_inside = tile < pass.tile_count;
        uint count = is_inside ? pass.tile_digit_starts[first_slot + tile] : 0;
        uint offset = ScanBlockExclusive(thread, count);
        if (is_inside)
            pass.tile_digit_starts[first_slot + tile] = start + offset;
        start += scan_slots[sort_block_size - 1];
        GroupMemoryBarrierWithGroupSync();
    }
}

[shader("compute")]
[numthreads(sort_block_size, 1, 1)]
void ScatterTile32(uniform SortPass pass, uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    ScatterTile<uint, sort_thread_words>(pass, int(group.x), thread);
}

[shader("compute")]
[numthreads(sort_block_size, 1, 1)]
void ScatterTile64(uniform SortPass pass, uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    ScatterTile<uint64_t, sort_thread_words / 2>(pass, int(group.x), thread);
}

void CopyWords(Ptr<uint> source, int source_item, Ptr<uint> target, uint target_item, int words)
{
    for (int word = 0; word < words; ++word)
        target[target_item * words + word] = source[source_item * words + word];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void MarkSegments(uniform DevicePointer<int> starts,
                  uniform DevicePointer<int> ends,
                  uniform int segment_count,
                  uniform ItemLimit items,
                  uniform ArrayView<int> boundaries,
                  uint3 thread: SV_DispatchThreadID)
{
    int segment = int(thread.x);
    if (segment >= segment_count)
        return;

    int start = starts[segment];
    int end = ends[segment];
    bool is_inside = 0 <= start && start < end && end <= CountItems(items);
    if (!is_inside)
        return;

    InterlockedAdd(*boundaries.Locate(start), start + 1);
    InterlockedAdd(*boundaries.Locate(end), -(start + 1));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void LabelItems(uniform ArrayView<int> owners,
                uniform ArrayView<int> labels,
                uniform ArrayView<int> order,
                uniform int item_count,
                uint3 thread: SV_DispatchThreadID)
{
    int item = int(thread.x);
    if (item >= item_count)
        return;

    int owner = owners[item];
    labels[item] = owner > 0 ? owner - 1 : item;
    order[item] = item;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void GatherLabels(uniform ArrayView<int> labels,
                  uniform ArrayView<int> order,
                  uniform ArrayView<int> sorted_labels,
                  uniform ItemLimit items,
                  uint3 thread: SV_DispatchThreadID)
{
    int item = int(thread.x);
    if (item < CountItems(items))
        sorted_labels[item] = labels[order[item]];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void GatherPairs(uniform SortPairs source,
                 uniform SortPairs target,
                 uniform ArrayView<int> order,
                 uniform ItemLimit items,
                 uniform int key_words,
                 uniform int value_words,
                 uint3 thread: SV_DispatchThreadID)
{
    int item = int(thread.x);
    if (item >= items.capacity)
        return;

    int origin = item < CountItems(items) ? order[item] : item;
    CopyWords(source.keys, origin, target.keys, uint(item), key_words);
    CopyWords(source.values, origin, target.values, uint(item), value_words);
}
