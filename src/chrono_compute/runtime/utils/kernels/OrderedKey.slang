// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/utils/kernels/ExtremeFormat.h"

namespace chrono_compute {

extension ExtremeFormat {
    uint64_t GetMask()
    {
        return ~uint64_t(0) >> uint64_t(64 - bit_count);
    }

    uint64_t GetSign()
    {
        return uint64_t(1) << uint64_t(bit_count - 1);
    }

    bool HoldsNan(uint64_t bits)
    {
        static const uint64_t float_infinity_bits = 0x7F800000;
        static const uint64_t double_infinity_bits = 0x7FF0000000000000;
        uint64_t infinity = bit_count == 32 ? float_infinity_bits : double_infinity_bits;
        return key_kind == SortKeyKind::Float && (bits & ~GetSign()) > infinity;
    }

    uint64_t MakeKey(uint64_t bits)
    {
        if (HoldsNan(bits))
            return 0;

        uint64_t ordered = bits;
        if (key_kind == SortKeyKind::Float && (bits & GetSign()) != 0)
            ordered = ~bits & GetMask();
        else if (key_kind != SortKeyKind::Unsigned)
            ordered = bits ^ GetSign();
        return seeks_largest != 0 ? ~ordered & GetMask() : ordered;
    }

    uint64_t RestoreBits(uint64_t key)
    {
        uint64_t ordered = seeks_largest != 0 ? ~key & GetMask() : key;
        if (key_kind == SortKeyKind::Unsigned)
            return ordered;
        if (key_kind == SortKeyKind::Float && (ordered & GetSign()) == 0)
            return ~ordered & GetMask();
        return ordered ^ GetSign();
    }

    uint64_t LoadBits(uint64_t address)
    {
        return bit_count == 32 ? uint64_t(*Ptr<uint>(address)) : *Ptr<uint64_t>(address);
    }

    void StoreBits(uint64_t address, uint64_t bits)
    {
        if (bit_count == 32)
            *Ptr<uint>(address) = uint(bits);
        else
            *Ptr<uint64_t>(address) = bits;
    }
}

}  // namespace chrono_compute
