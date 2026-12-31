// SPDX-License-Identifier: BSD-3-Clause

#pragma once

interface IPackedValue
{
    uint2 Pack();
    static This Unpack(uint2 words);
}

extension uint : IPackedValue
{
    uint2 Pack()
    {
        return uint2(this, 0);
    }

    static uint Unpack(uint2 words)
    {
        return words.x;
    }
}

extension float : IPackedValue
{
    uint2 Pack()
    {
        return uint2(asuint(this), 0);
    }

    static float Unpack(uint2 words)
    {
        return asfloat(words.x);
    }
}

extension uint64_t : IPackedValue
{
    uint2 Pack()
    {
        return bit_cast<uint2>(this);
    }

    static uint64_t Unpack(uint2 words)
    {
        return bit_cast<uint64_t>(words);
    }
}

extension double : IPackedValue
{
    uint2 Pack()
    {
        return bit_cast<uint2>(this);
    }

    static double Unpack(uint2 words)
    {
        return bit_cast<double>(words);
    }
}
