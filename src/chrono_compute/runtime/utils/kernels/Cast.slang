// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/Scalar.h"
#include "chrono_compute/runtime/utils/kernels/CastLayout.h"

interface ICastReal : IFloat
{
    static This FromSigned(int64_t integer);
    static This FromUnsigned(uint64_t integer);
    int64_t ToSigned();
    uint64_t ToUnsigned();
    half ToHalf();
    float ToFloat();
}

extension float : ICastReal
{
    static float FromSigned(int64_t integer) { return float(integer); }
    static float FromUnsigned(uint64_t integer) { return float(integer); }
    int64_t ToSigned() { return int64_t(this); }
    uint64_t ToUnsigned() { return uint64_t(this); }
    half ToHalf() { return half(this); }
    float ToFloat() { return this; }
}

extension double : ICastReal
{
    static double FromSigned(int64_t integer) { return double(integer); }
    static double FromUnsigned(uint64_t integer) { return double(integer); }
    int64_t ToSigned() { return int64_t(this); }
    uint64_t ToUnsigned() { return uint64_t(this); }
    half ToHalf() { return half(this); }
    float ToFloat() { return float(this); }
}

struct CastValue<Real : ICastReal> {
    int kind;
    Real real;
    int64_t integer;
};

int64_t LoadInteger(CastLayout layout, uint64_t address)
{
    bool is_signed = layout.scalar_kind == cast_signed;
    switch (layout.scalar_size)
    {
    case 1:
        return is_signed ? int64_t(*Ptr<int8_t>(address)) : int64_t(*Ptr<uint8_t>(address));
    case 2:
        return is_signed ? int64_t(*Ptr<int16_t>(address)) : int64_t(*Ptr<uint16_t>(address));
    case 4:
        return is_signed ? int64_t(*Ptr<int>(address)) : int64_t(*Ptr<uint>(address));
    default:
        return *Ptr<int64_t>(address);
    }
}

Real LoadReal<Real : ICastReal>(CastLayout layout, uint64_t address)
{
    switch (layout.scalar_size)
    {
    case 2:
        return Real(*Ptr<half>(address));
    case 4:
        return Real(*Ptr<float>(address));
    default:
        return *Ptr<Real>(address);
    }
}

CastValue<Real> LoadScalar<Real : ICastReal>(CastLayout layout, uint64_t address)
{
    CastValue<Real> value = { layout.scalar_kind, Real(0), 0 };
    if (layout.scalar_kind == cast_float)
    {
        value.real = LoadReal<Real>(layout, address);
    }
    else if (layout.scalar_kind == cast_bfloat16)
    {
        value.kind = cast_float;
        value.real = Real(float(*Ptr<BFloat16>(address)));
    }
    else
    {
        value.integer = LoadInteger(layout, address);
    }
    return value;
}

Real ConvertToReal<Real : ICastReal>(CastValue<Real> value)
{
    if (value.kind == cast_float)
        return value.real;
    if (value.kind == cast_signed)
        return Real.FromSigned(value.integer);
    return Real.FromUnsigned(uint64_t(value.integer));
}

int64_t ConvertToInteger<Real : ICastReal>(CastValue<Real> value, int target_kind)
{
    if (value.kind != cast_float)
        return value.integer;
    if (target_kind == cast_unsigned)
        return int64_t(value.real.ToUnsigned());
    return value.real.ToSigned();
}

bool IsNonzero<Real : ICastReal>(CastValue<Real> value)
{
    return value.kind == cast_float ? value.real != Real(0) : value.integer != 0;
}

void StoreReal<Real : ICastReal>(CastLayout layout, uint64_t address, Real real)
{
    switch (layout.scalar_size)
    {
    case 2:
        *Ptr<half>(address) = real.ToHalf();
        break;
    case 4:
        *Ptr<float>(address) = real.ToFloat();
        break;
    default:
        *Ptr<Real>(address) = real;
        break;
    }
}

void StoreInteger(CastLayout layout, uint64_t address, int64_t integer)
{
    switch (layout.scalar_size)
    {
    case 1:
        *Ptr<uint8_t>(address) = uint8_t(integer);
        break;
    case 2:
        *Ptr<uint16_t>(address) = uint16_t(integer);
        break;
    case 4:
        *Ptr<uint>(address) = uint(integer);
        break;
    default:
        *Ptr<int64_t>(address) = integer;
        break;
    }
}

void StoreScalar<Real : ICastReal>(CastLayout layout, uint64_t address, CastValue<Real> value)
{
    if (layout.scalar_kind == cast_float)
        StoreReal(layout, address, ConvertToReal(value));
    else if (layout.scalar_kind == cast_bfloat16)
        *Ptr<BFloat16>(address) = BFloat16(ConvertToReal(value).ToFloat());
    else if (layout.scalar_kind == cast_bool)
        *Ptr<uint8_t>(address) = IsNonzero(value) ? uint8_t(1) : uint8_t(0);
    else
        StoreInteger(layout, address, ConvertToInteger(value, layout.scalar_kind));
}

uint64_t LocateComponent(CastLayout layout, int element, int component)
{
    return LocateElement(layout.elements, element) + uint64_t(component * layout.scalar_size);
}

void CastItems<Real : ICastReal>(CastLayout source,
                                 CastLayout target,
                                 int component_count,
                                 int item_count,
                                 int thread_count,
                                 int thread)
{
    for (int item = thread; item < item_count; item += thread_count)
    {
        int element = item / component_count;
        int component = item % component_count;
        CastValue<Real> value = LoadScalar<Real>(source, LocateComponent(source, element, component));
        StoreScalar(target, LocateComponent(target, element, component), value);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void CastScalars(uniform CastLayout source,
                 uniform CastLayout target,
                 uniform int component_count,
                 uniform int item_count,
                 uniform int thread_count,
                 uint3 thread: SV_DispatchThreadID)
{
    CastItems<float>(source, target, component_count, item_count, thread_count, int(thread.x));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void CastDoubles(uniform CastLayout source,
                 uniform CastLayout target,
                 uniform int component_count,
                 uniform int item_count,
                 uniform int thread_count,
                 uint3 thread: SV_DispatchThreadID)
{
    CastItems<double>(source, target, component_count, item_count, thread_count, int(thread.x));
}
