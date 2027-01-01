// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/atomics/ScatterLog.h"
#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

interface IFloatCombination {
    static T Apply<T : __BuiltinFloatingPointType>(T old, T value);
}

struct FloatSum : IFloatCombination {
    static T Apply<T : __BuiltinFloatingPointType>(T old, T value)
    {
        return old + value;
    }
}

struct FloatMinimum : IFloatCombination {
    static T Apply<T : __BuiltinFloatingPointType>(T old, T value)
    {
        return min(old, value);
    }
}

struct FloatMaximum : IFloatCombination {
    static T Apply<T : __BuiltinFloatingPointType>(T old, T value)
    {
        return max(old, value);
    }
}

Ptr<Atomic<T>> AsAtomic<T : IAtomicable, S>(Ptr<S> address)
{
    __target_switch
    {
    case metal:
        static_assert(sizeof(T) == sizeof(uint), "Metal has no 64-bit atomics");
        return Ptr<Atomic<T>>(uint64_t(address));
    default:
        return Ptr<Atomic<T>>(uint64_t(address));
    }
}

bool TryStoreWeakly(Ptr<uint> address, inout uint found, uint value)
{
    __target_switch
    {
    case metal:
        __intrinsic_asm "atomic_compare_exchange_weak_explicit((device atomic_uint*)($0), $1, $2, memory_order_relaxed, memory_order_relaxed)";
    }
}

Word CompareExchangeWord<Word : IBitAtomicable>(Ptr<Atomic<Word>> word, Word compare, Word value)
{
    __target_switch
    {
    case metal:
        uint found = reinterpret<uint>(compare);
        while (!TryStoreWeakly(Ptr<uint>(uint64_t(word)), found, reinterpret<uint>(value)))
        {
            if (found != reinterpret<uint>(compare))
                break;
        }
        return reinterpret<Word>(found);
    default:
        return word.compareExchange(compare, value);
    }
}

S CombineWords<
    S,
    Real : __BuiltinFloatingPointType,
    Word : IBitAtomicable,
    Combination : IFloatCombination>(Ptr<S> address, S value)
{
    Ptr<Atomic<Word>> word = AsAtomic<Word>(address);
    Word old = word.load();
    while (true)
    {
        Real combined = Combination.Apply(reinterpret<Real>(old), reinterpret<Real>(value));
        Word found = CompareExchangeWord(word, old, reinterpret<Word>(combined));
        if (found == old)
            return reinterpret<S>(old);
        old = found;
    }
}

S CombineFloat<S, Combination : IFloatCombination>(Ptr<S> address, S value)
{
    if (S is float)
        return CombineWords<S, float, uint, Combination>(address, value);
    return CombineWords<S, double, uint64_t, Combination>(address, value);
}

S ExchangeWords<S, Word : IBitAtomicable>(Ptr<S> address, S value)
{
    return reinterpret<S>(AsAtomic<Word>(address).exchange(reinterpret<Word>(value)));
}

S CompareExchangeWords<S, Word : IBitAtomicable>(Ptr<S> address, S compare, S value)
{
    Ptr<Atomic<Word>> word = AsAtomic<Word>(address);
    Word found = CompareExchangeWord(word, reinterpret<Word>(compare), reinterpret<Word>(value));
    return reinterpret<S>(found);
}

interface IAtomicOperation {
    static S Apply<S : IArithmeticAtomicable>(Ptr<S> address, S value);
}

struct AddOperation : IAtomicOperation {
    static S Apply<S : IArithmeticAtomicable>(Ptr<S> address, S value)
    {
#ifdef CHRONO_COMPUTE_DETERMINISTIC
        if ((S is float || S is double) && DeferAdd<S>(address, value))
            return *address;
#endif
        if (S is double)
            return CombineFloat<S, FloatSum>(address, value);
        return AsAtomic<S>(address).add(value);
    }
}

struct SubOperation : IAtomicOperation {
    static S Apply<S : IArithmeticAtomicable>(Ptr<S> address, S value)
    {
        if (S is float || S is double)
            return AddOperation.Apply<S>(address, value.neg());
        return AsAtomic<S>(address).sub(value);
    }
}

struct MinOperation : IAtomicOperation {
    static S Apply<S : IArithmeticAtomicable>(Ptr<S> address, S value)
    {
        if (S is float || S is double)
            return CombineFloat<S, FloatMinimum>(address, value);
        return AsAtomic<S>(address).min(value);
    }
}

struct MaxOperation : IAtomicOperation {
    static S Apply<S : IArithmeticAtomicable>(Ptr<S> address, S value)
    {
        if (S is float || S is double)
            return CombineFloat<S, FloatMaximum>(address, value);
        return AsAtomic<S>(address).max(value);
    }
}

struct ExchOperation : IAtomicOperation {
    static S Apply<S : IArithmeticAtomicable>(Ptr<S> address, S value)
    {
        if (S is float)
            return ExchangeWords<S, uint>(address, value);
        if (S is double)
            return ExchangeWords<S, uint64_t>(address, value);
        return AsAtomic<S>(address).exchange(value);
    }
}

S CompareExchange<S : IArithmeticAtomicable>(Ptr<S> address, S compare, S value)
{
    if (sizeof(S) == sizeof(uint))
        return CompareExchangeWords<S, uint>(address, compare, value);
    return CompareExchangeWords<S, uint64_t>(address, compare, value);
}

interface IAtomicBitOperation {
    static S Apply<S : IBitAtomicable>(Ptr<S> address, S value);
}

struct AndOperation : IAtomicBitOperation {
    static S Apply<S : IBitAtomicable>(Ptr<S> address, S value)
    {
        return AsAtomic<S>(address).and(value);
    }
}

struct OrOperation : IAtomicBitOperation {
    static S Apply<S : IBitAtomicable>(Ptr<S> address, S value)
    {
        return AsAtomic<S>(address).or(value);
    }
}

struct XorOperation : IAtomicBitOperation {
    static S Apply<S : IBitAtomicable>(Ptr<S> address, S value)
    {
        return AsAtomic<S>(address).xor(value);
    }
}

}  // namespace chrono_compute
