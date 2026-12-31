// SPDX-License-Identifier: BSD-3-Clause

#pragma once

namespace chrono_compute {

struct BlockPartition {
    uint subsets;
    uint anchors;
};

static const int partitions_per_count = 64;

static const BlockPartition two_subset_partitions[partitions_per_count] = {
    { 0x50505050, 0x8001 }, { 0x40404040, 0x8001 }, { 0x54545454, 0x8001 }, { 0x54505040, 0x8001 },
    { 0x50404000, 0x8001 }, { 0x55545450, 0x8001 }, { 0x55545040, 0x8001 }, { 0x54504000, 0x8001 },
    { 0x50400000, 0x8001 }, { 0x55555450, 0x8001 }, { 0x55544000, 0x8001 }, { 0x54400000, 0x8001 },
    { 0x55555440, 0x8001 }, { 0x55550000, 0x8001 }, { 0x55555500, 0x8001 }, { 0x55000000, 0x8001 },
    { 0x55150100, 0x8001 }, { 0x00004054, 0x0005 }, { 0x15010000, 0x0101 }, { 0x00405054, 0x0005 },
    { 0x00004050, 0x0005 }, { 0x15050100, 0x0101 }, { 0x05010000, 0x0101 }, { 0x40505054, 0x8001 },
    { 0x00404050, 0x0005 }, { 0x05010100, 0x0101 }, { 0x14141414, 0x0005 }, { 0x05141450, 0x0005 },
    { 0x01155440, 0x0101 }, { 0x00555500, 0x0101 }, { 0x15014054, 0x0005 }, { 0x05414150, 0x0005 },
    { 0x44444444, 0x8001 }, { 0x55005500, 0x8001 }, { 0x11441144, 0x0041 }, { 0x05055050, 0x0101 },
    { 0x05500550, 0x0005 }, { 0x11114444, 0x0101 }, { 0x41144114, 0x8001 }, { 0x44111144, 0x8001 },
    { 0x15055054, 0x0005 }, { 0x01055040, 0x0101 }, { 0x05041050, 0x0005 }, { 0x05455150, 0x0005 },
    { 0x14414114, 0x0005 }, { 0x50050550, 0x8001 }, { 0x41411414, 0x8001 }, { 0x00141400, 0x0041 },
    { 0x00041504, 0x0041 }, { 0x00105410, 0x0005 }, { 0x10541000, 0x0041 }, { 0x04150400, 0x0101 },
    { 0x50410514, 0x8001 }, { 0x41051450, 0x8001 }, { 0x05415014, 0x0005 }, { 0x14054150, 0x0005 },
    { 0x41050514, 0x8001 }, { 0x41505014, 0x8001 }, { 0x40011554, 0x8001 }, { 0x54150140, 0x8001 },
    { 0x50505500, 0x8001 }, { 0x00555050, 0x0005 }, { 0x15151010, 0x0005 }, { 0x54540404, 0x8001 },
};

static const BlockPartition three_subset_partitions[partitions_per_count] = {
    { 0xaa685050, 0x8009 }, { 0x6a5a5040, 0x0109 }, { 0x5a5a4200, 0x8101 }, { 0x5450a0a8, 0x8009 },
    { 0xa5a50000, 0x8101 }, { 0xa0a05050, 0x8009 }, { 0x5555a0a0, 0x8009 }, { 0x5a5a5050, 0x8101 },
    { 0xaa550000, 0x8101 }, { 0xaa555500, 0x8101 }, { 0xaaaa5500, 0x8041 }, { 0x90909090, 0x8041 },
    { 0x94949494, 0x8041 }, { 0xa4a4a4a4, 0x8021 }, { 0xa9a59450, 0x8009 }, { 0x2a0a4250, 0x0109 },
    { 0xa5945040, 0x8009 }, { 0x0a425054, 0x0109 }, { 0xa5a5a500, 0x8101 }, { 0x55a0a0a0, 0x8009 },
    { 0xa8a85454, 0x8009 }, { 0x6a6a4040, 0x0109 }, { 0xa4a45000, 0x8041 }, { 0x1a1a0500, 0x0501 },
    { 0x0050a4a4, 0x0029 }, { 0xaaa59090, 0x8101 }, { 0x14696914, 0x0141 }, { 0x69691400, 0x0441 },
    { 0xa08585a0, 0x8101 }, { 0xaa821414, 0x8021 }, { 0x50a4a450, 0x8401 }, { 0x6a5a0200, 0x8101 },
    { 0xa9a58000, 0x8101 }, { 0x5090a0a8, 0x8009 }, { 0xa8a09050, 0x8009 }, { 0x24242424, 0x0421 },
    { 0x00aa5500, 0x0441 }, { 0x24924924, 0x0501 }, { 0x24499224, 0x0301 }, { 0x50a50a50, 0x8401 },
    { 0x500aa550, 0x8041 }, { 0xaaaa4444, 0x8009 }, { 0x66660000, 0x8101 }, { 0xa5a0a5a0, 0x8021 },
    { 0x50a050a0, 0x8009 }, { 0x69286928, 0x8041 }, { 0x44aaaa44, 0x8041 }, { 0x66666600, 0x8101 },
    { 0xaa444444, 0x8009 }, { 0x54a854a8, 0x8009 }, { 0x95809580, 0x8021 }, { 0x96969600, 0x8021 },
    { 0xa85454a8, 0x8021 }, { 0x80959580, 0x8101 }, { 0xaa141414, 0x8021 }, { 0x96960000, 0x8401 },
    { 0xaaaa1414, 0x8021 }, { 0xa05050a0, 0x8401 }, { 0xa0a5a5a0, 0x8101 }, { 0x96000000, 0xa001 },
    { 0x40804080, 0x8009 }, { 0xa9a8a9a8, 0x9001 }, { 0xaaaaaa44, 0x8009 }, { 0x2a4a5254, 0x0109 },
};

#define FIELD(channel, endpoint, first_bit, bit_count) ((channel) | (endpoint) << 2 | (first_bit) << 4 | (bit_count) << 8)
#define REVERSED(field) ((field) | 1 << 12)
#define RED 0
#define GREEN 1
#define BLUE 2

static const int float_mode_count = 14;
static const int float_field_capacity = 24;

struct FloatBlockMode {
    uint selector;
    int subset_count;
    int base_bits;
    int offset_bits[3];
    bool stores_offsets;
    uint fields[float_field_capacity];
};

static const FloatBlockMode float_modes[float_mode_count] = {
    {
        0, 2, 10, { 5, 5, 5 }, true,
        {
            FIELD(GREEN, 2, 4, 1), FIELD(BLUE, 2, 4, 1), FIELD(BLUE, 3, 4, 1), FIELD(RED, 0, 0, 10),
            FIELD(GREEN, 0, 0, 10), FIELD(BLUE, 0, 0, 10), FIELD(RED, 1, 0, 5), FIELD(GREEN, 3, 4, 1),
            FIELD(GREEN, 2, 0, 4), FIELD(GREEN, 1, 0, 5), FIELD(BLUE, 3, 0, 1), FIELD(GREEN, 3, 0, 4),
            FIELD(BLUE, 1, 0, 5), FIELD(BLUE, 3, 1, 1), FIELD(BLUE, 2, 0, 4), FIELD(RED, 2, 0, 5),
            FIELD(BLUE, 3, 2, 1), FIELD(RED, 3, 0, 5), FIELD(BLUE, 3, 3, 1), 0, 0, 0, 0, 0,
        }
    },
    {
        1, 2, 7, { 6, 6, 6 }, true,
        {
            FIELD(GREEN, 2, 5, 1), FIELD(GREEN, 3, 4, 1), FIELD(GREEN, 3, 5, 1), FIELD(RED, 0, 0, 7),
            FIELD(BLUE, 3, 0, 1), FIELD(BLUE, 3, 1, 1), FIELD(BLUE, 2, 4, 1), FIELD(GREEN, 0, 0, 7),
            FIELD(BLUE, 2, 5, 1), FIELD(BLUE, 3, 2, 1), FIELD(GREEN, 2, 4, 1), FIELD(BLUE, 0, 0, 7),
            FIELD(BLUE, 3, 3, 1), FIELD(BLUE, 3, 5, 1), FIELD(BLUE, 3, 4, 1), FIELD(RED, 1, 0, 6),
            FIELD(GREEN, 2, 0, 4), FIELD(GREEN, 1, 0, 6), FIELD(GREEN, 3, 0, 4), FIELD(BLUE, 1, 0, 6),
            FIELD(BLUE, 2, 0, 4), FIELD(RED, 2, 0, 6), FIELD(RED, 3, 0, 6), 0,
        }
    },
    {
        2, 2, 11, { 5, 4, 4 }, true,
        {
            FIELD(RED, 0, 0, 10), FIELD(GREEN, 0, 0, 10), FIELD(BLUE, 0, 0, 10), FIELD(RED, 1, 0, 5),
            FIELD(RED, 0, 10, 1), FIELD(GREEN, 2, 0, 4), FIELD(GREEN, 1, 0, 4), FIELD(GREEN, 0, 10, 1),
            FIELD(BLUE, 3, 0, 1), FIELD(GREEN, 3, 0, 4), FIELD(BLUE, 1, 0, 4), FIELD(BLUE, 0, 10, 1),
            FIELD(BLUE, 3, 1, 1), FIELD(BLUE, 2, 0, 4), FIELD(RED, 2, 0, 5), FIELD(BLUE, 3, 2, 1),
            FIELD(RED, 3, 0, 5), FIELD(BLUE, 3, 3, 1), 0, 0, 0, 0, 0, 0,
        }
    },
    {
        6, 2, 11, { 4, 5, 4 }, true,
        {
            FIELD(RED, 0, 0, 10), FIELD(GREEN, 0, 0, 10), FIELD(BLUE, 0, 0, 10), FIELD(RED, 1, 0, 4),
            FIELD(RED, 0, 10, 1), FIELD(GREEN, 3, 4, 1), FIELD(GREEN, 2, 0, 4), FIELD(GREEN, 1, 0, 5),
            FIELD(GREEN, 0, 10, 1), FIELD(GREEN, 3, 0, 4), FIELD(BLUE, 1, 0, 4), FIELD(BLUE, 0, 10, 1),
            FIELD(BLUE, 3, 1, 1), FIELD(BLUE, 2, 0, 4), FIELD(RED, 2, 0, 4), FIELD(BLUE, 3, 0, 1),
            FIELD(BLUE, 3, 2, 1), FIELD(RED, 3, 0, 4), FIELD(GREEN, 2, 4, 1), FIELD(BLUE, 3, 3, 1), 0, 0, 0, 0,
        }
    },
    {
        10, 2, 11, { 4, 4, 5 }, true,
        {
            FIELD(RED, 0, 0, 10), FIELD(GREEN, 0, 0, 10), FIELD(BLUE, 0, 0, 10), FIELD(RED, 1, 0, 4),
            FIELD(RED, 0, 10, 1), FIELD(BLUE, 2, 4, 1), FIELD(GREEN, 2, 0, 4), FIELD(GREEN, 1, 0, 4),
            FIELD(GREEN, 0, 10, 1), FIELD(BLUE, 3, 0, 1), FIELD(GREEN, 3, 0, 4), FIELD(BLUE, 1, 0, 5),
            FIELD(BLUE, 0, 10, 1), FIELD(BLUE, 2, 0, 4), FIELD(RED, 2, 0, 4), FIELD(BLUE, 3, 1, 1),
            FIELD(BLUE, 3, 2, 1), FIELD(RED, 3, 0, 4), FIELD(BLUE, 3, 4, 1), FIELD(BLUE, 3, 3, 1), 0, 0, 0, 0,
        }
    },
    {
        14, 2, 9, { 5, 5, 5 }, true,
        {
            FIELD(RED, 0, 0, 9), FIELD(BLUE, 2, 4, 1), FIELD(GREEN, 0, 0, 9), FIELD(GREEN, 2, 4, 1),
            FIELD(BLUE, 0, 0, 9), FIELD(BLUE, 3, 4, 1), FIELD(RED, 1, 0, 5), FIELD(GREEN, 3, 4, 1),
            FIELD(GREEN, 2, 0, 4), FIELD(GREEN, 1, 0, 5), FIELD(BLUE, 3, 0, 1), FIELD(GREEN, 3, 0, 4),
            FIELD(BLUE, 1, 0, 5), FIELD(BLUE, 3, 1, 1), FIELD(BLUE, 2, 0, 4), FIELD(RED, 2, 0, 5),
            FIELD(BLUE, 3, 2, 1), FIELD(RED, 3, 0, 5), FIELD(BLUE, 3, 3, 1), 0, 0, 0, 0, 0,
        }
    },
    {
        18, 2, 8, { 6, 5, 5 }, true,
        {
            FIELD(RED, 0, 0, 8), FIELD(GREEN, 3, 4, 1), FIELD(BLUE, 2, 4, 1), FIELD(GREEN, 0, 0, 8),
            FIELD(BLUE, 3, 2, 1), FIELD(GREEN, 2, 4, 1), FIELD(BLUE, 0, 0, 8), FIELD(BLUE, 3, 3, 1),
            FIELD(BLUE, 3, 4, 1), FIELD(RED, 1, 0, 6), FIELD(GREEN, 2, 0, 4), FIELD(GREEN, 1, 0, 5),
            FIELD(BLUE, 3, 0, 1), FIELD(GREEN, 3, 0, 4), FIELD(BLUE, 1, 0, 5), FIELD(BLUE, 3, 1, 1),
            FIELD(BLUE, 2, 0, 4), FIELD(RED, 2, 0, 6), FIELD(RED, 3, 0, 6), 0, 0, 0, 0, 0,
        }
    },
    {
        22, 2, 8, { 5, 6, 5 }, true,
        {
            FIELD(RED, 0, 0, 8), FIELD(BLUE, 3, 0, 1), FIELD(BLUE, 2, 4, 1), FIELD(GREEN, 0, 0, 8),
            FIELD(GREEN, 2, 5, 1), FIELD(GREEN, 2, 4, 1), FIELD(BLUE, 0, 0, 8), FIELD(GREEN, 3, 5, 1),
            FIELD(BLUE, 3, 4, 1), FIELD(RED, 1, 0, 5), FIELD(GREEN, 3, 4, 1), FIELD(GREEN, 2, 0, 4),
            FIELD(GREEN, 1, 0, 6), FIELD(GREEN, 3, 0, 4), FIELD(BLUE, 1, 0, 5), FIELD(BLUE, 3, 1, 1),
            FIELD(BLUE, 2, 0, 4), FIELD(RED, 2, 0, 5), FIELD(BLUE, 3, 2, 1), FIELD(RED, 3, 0, 5),
            FIELD(BLUE, 3, 3, 1), 0, 0, 0,
        }
    },
    {
        26, 2, 8, { 5, 5, 6 }, true,
        {
            FIELD(RED, 0, 0, 8), FIELD(BLUE, 3, 1, 1), FIELD(BLUE, 2, 4, 1), FIELD(GREEN, 0, 0, 8),
            FIELD(BLUE, 2, 5, 1), FIELD(GREEN, 2, 4, 1), FIELD(BLUE, 0, 0, 8), FIELD(BLUE, 3, 5, 1),
            FIELD(BLUE, 3, 4, 1), FIELD(RED, 1, 0, 5), FIELD(GREEN, 3, 4, 1), FIELD(GREEN, 2, 0, 4),
            FIELD(GREEN, 1, 0, 5), FIELD(BLUE, 3, 0, 1), FIELD(GREEN, 3, 0, 4), FIELD(BLUE, 1, 0, 6),
            FIELD(BLUE, 2, 0, 4), FIELD(RED, 2, 0, 5), FIELD(BLUE, 3, 2, 1), FIELD(RED, 3, 0, 5),
            FIELD(BLUE, 3, 3, 1), 0, 0, 0,
        }
    },
    {
        30, 2, 6, { 6, 6, 6 }, false,
        {
            FIELD(RED, 0, 0, 6), FIELD(GREEN, 3, 4, 1), FIELD(BLUE, 3, 0, 1), FIELD(BLUE, 3, 1, 1),
            FIELD(BLUE, 2, 4, 1), FIELD(GREEN, 0, 0, 6), FIELD(GREEN, 2, 5, 1), FIELD(BLUE, 2, 5, 1),
            FIELD(BLUE, 3, 2, 1), FIELD(GREEN, 2, 4, 1), FIELD(BLUE, 0, 0, 6), FIELD(GREEN, 3, 5, 1),
            FIELD(BLUE, 3, 3, 1), FIELD(BLUE, 3, 5, 1), FIELD(BLUE, 3, 4, 1), FIELD(RED, 1, 0, 6),
            FIELD(GREEN, 2, 0, 4), FIELD(GREEN, 1, 0, 6), FIELD(GREEN, 3, 0, 4), FIELD(BLUE, 1, 0, 6),
            FIELD(BLUE, 2, 0, 4), FIELD(RED, 2, 0, 6), FIELD(RED, 3, 0, 6), 0,
        }
    },
    {
        3, 1, 10, { 10, 10, 10 }, false,
        {
            FIELD(RED, 0, 0, 10), FIELD(GREEN, 0, 0, 10), FIELD(BLUE, 0, 0, 10), FIELD(RED, 1, 0, 10),
            FIELD(GREEN, 1, 0, 10), FIELD(BLUE, 1, 0, 10), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        }
    },
    {
        7, 1, 11, { 9, 9, 9 }, true,
        {
            FIELD(RED, 0, 0, 10), FIELD(GREEN, 0, 0, 10), FIELD(BLUE, 0, 0, 10), FIELD(RED, 1, 0, 9),
            FIELD(RED, 0, 10, 1), FIELD(GREEN, 1, 0, 9), FIELD(GREEN, 0, 10, 1), FIELD(BLUE, 1, 0, 9),
            FIELD(BLUE, 0, 10, 1), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        }
    },
    {
        11, 1, 12, { 8, 8, 8 }, true,
        {
            FIELD(RED, 0, 0, 10), FIELD(GREEN, 0, 0, 10), FIELD(BLUE, 0, 0, 10), FIELD(RED, 1, 0, 8),
            REVERSED(FIELD(RED, 0, 10, 2)), FIELD(GREEN, 1, 0, 8), REVERSED(FIELD(GREEN, 0, 10, 2)),
            FIELD(BLUE, 1, 0, 8), REVERSED(FIELD(BLUE, 0, 10, 2)), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        }
    },
    {
        15, 1, 16, { 4, 4, 4 }, true,
        {
            FIELD(RED, 0, 0, 10), FIELD(GREEN, 0, 0, 10), FIELD(BLUE, 0, 0, 10), FIELD(RED, 1, 0, 4),
            REVERSED(FIELD(RED, 0, 10, 6)), FIELD(GREEN, 1, 0, 4), REVERSED(FIELD(GREEN, 0, 10, 6)),
            FIELD(BLUE, 1, 0, 4), REVERSED(FIELD(BLUE, 0, 10, 6)), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        }
    },
};

#undef FIELD
#undef REVERSED
#undef RED
#undef GREEN
#undef BLUE

}  // namespace chrono_compute
