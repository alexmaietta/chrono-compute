// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/IndexFault.h"
#include "chrono_compute/runtime/types/Matrix.h"
#include "chrono_compute/runtime/types/Transform.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

static const int32_t printf_log_offset = index_fault_scratch_offset + index_fault_scratch_size;
static const int32_t printf_word_capacity = 262144;
static const int32_t printf_count_bits = 16;

static const int32_t print_int32 = 0;
static const int32_t print_uint32 = 1;
static const int32_t print_float32 = 2;
static const int32_t print_int64 = 3;
static const int32_t print_uint64 = 4;
static const int32_t print_float64 = 5;

struct PrintfLogHeader {
    uint32_t word_count;
    uint32_t padding;
};

struct PrintfRecord {
    uint32_t format_hash;
    uint32_t word_count;
};

#if defined(__SLANG__) && defined(CHRONO_COMPUTE_DEBUG)
// clang-format off
interface IPrintScalar
{
    static int GetPrintKind();
    static int CountPrintWords();
    void WritePrintWords(Ptr<uint> words);
}

#define CHRONO_COMPUTE_PRINT_WORD(Scalar, Word, kind) \
    extension Scalar : IPrintScalar \
    { \
        static int GetPrintKind() { return kind; } \
        static int CountPrintWords() { return 1; } \
        void WritePrintWords(Ptr<uint> words) { words[0] = bit_cast<uint>(Word(this)); } \
    }

#define CHRONO_COMPUTE_PRINT_WORD_PAIR(Scalar, kind) \
    extension Scalar : IPrintScalar \
    { \
        static int GetPrintKind() { return kind; } \
        static int CountPrintWords() { return 2; } \
        void WritePrintWords(Ptr<uint> words) \
        { \
            vector<uint, 2> halves = bit_cast<vector<uint, 2>>(this); \
            words[0] = halves.x; \
            words[1] = halves.y; \
        } \
    }

CHRONO_COMPUTE_PRINT_WORD(bool, int, print_int32)
CHRONO_COMPUTE_PRINT_WORD(int8_t, int, print_int32)
CHRONO_COMPUTE_PRINT_WORD(int16_t, int, print_int32)
CHRONO_COMPUTE_PRINT_WORD(int, int, print_int32)
CHRONO_COMPUTE_PRINT_WORD(uint8_t, uint, print_uint32)
CHRONO_COMPUTE_PRINT_WORD(uint16_t, uint, print_uint32)
CHRONO_COMPUTE_PRINT_WORD(uint, uint, print_uint32)
CHRONO_COMPUTE_PRINT_WORD(half, float, print_float32)
CHRONO_COMPUTE_PRINT_WORD(float, float, print_float32)
CHRONO_COMPUTE_PRINT_WORD_PAIR(int64_t, print_int64)
CHRONO_COMPUTE_PRINT_WORD_PAIR(uint64_t, print_uint64)
CHRONO_COMPUTE_PRINT_WORD_PAIR(double, print_float64)

#undef CHRONO_COMPUTE_PRINT_WORD
#undef CHRONO_COMPUTE_PRINT_WORD_PAIR

interface IPrintable
{
    associatedtype Scalar : IPrintScalar;
    static int CountPrintScalars();
    Scalar GetPrintScalar(int index);
}

#define CHRONO_COMPUTE_PRINT_SCALAR(Type) \
    extension Type : IPrintable \
    { \
        typealias Scalar = Type; \
        static int CountPrintScalars() { return 1; } \
        Type GetPrintScalar(int index) { return this; } \
    }

CHRONO_COMPUTE_PRINT_SCALAR(bool)
CHRONO_COMPUTE_PRINT_SCALAR(int8_t)
CHRONO_COMPUTE_PRINT_SCALAR(int16_t)
CHRONO_COMPUTE_PRINT_SCALAR(int)
CHRONO_COMPUTE_PRINT_SCALAR(uint8_t)
CHRONO_COMPUTE_PRINT_SCALAR(uint16_t)
CHRONO_COMPUTE_PRINT_SCALAR(uint)
CHRONO_COMPUTE_PRINT_SCALAR(half)
CHRONO_COMPUTE_PRINT_SCALAR(float)
CHRONO_COMPUTE_PRINT_SCALAR(int64_t)
CHRONO_COMPUTE_PRINT_SCALAR(uint64_t)
CHRONO_COMPUTE_PRINT_SCALAR(double)

#undef CHRONO_COMPUTE_PRINT_SCALAR

extension<T : IPrintScalar, let N : int> vector<T, N> : IPrintable
{
    typealias Scalar = T;
    static int CountPrintScalars() { return N; }
    T GetPrintScalar(int index) { return this[index]; }
}

extension<T : IPrintScalar, let R : int, let C : int> matrix<T, R, C> : IPrintable
{
    typealias Scalar = T;
    static int CountPrintScalars() { return R * C; }
    T GetPrintScalar(int index) { return this[index / C][index % C]; }
}

extension<T : IPrintScalar, let N : int> Vector<T, N> : IPrintable
{
    typealias Scalar = T;
    static int CountPrintScalars() { return N; }
    T GetPrintScalar(int index) { return components[index]; }
}

extension<T : __BuiltinFloatingPointType> Quaternion<T> : IPrintable
    where T : IPrintScalar
{
    typealias Scalar = T;
    static int CountPrintScalars() { return 4; }
    T GetPrintScalar(int index) { return index < 3 ? vector<T, 3>(x, y, z)[index] : w; }
}

extension<T : __BuiltinFloatingPointType> Transformation<T> : IPrintable
    where T : IPrintScalar
{
    typealias Scalar = T;
    static int CountPrintScalars() { return 7; }
    T GetPrintScalar(int index) { return index < 3 ? p[index] : q.GetPrintScalar(index - 3); }
}

int CountArgumentWords<T : IPrintable>()
{
    return 1 + T.CountPrintScalars() * T.Scalar.CountPrintWords();
}

void AddWords(inout int total, int count)
{
    total += count;
}

void WriteArgument<T : IPrintable>(Ptr<uint> record, inout int position, T value)
{
    record[position] = uint(T.Scalar.GetPrintKind() << printf_count_bits) | uint(T.CountPrintScalars());
    for (int index = 0; index < T.CountPrintScalars(); ++index)
        value.GetPrintScalar(index).WritePrintWords(record + position + 1 + index * T.Scalar.CountPrintWords());
    position += CountArgumentWords<T>();
}

struct PrintfFormat
{
    uint hash;

    __init(uint hash) { this.hash = hash; }

    void Write<each T : IPrintable>(expand each T values)
    {
        if (is_backward_pass)
            return;

        static const int header_word_count = 2;
        int word_count = header_word_count;
        expand AddWords(word_count, CountArgumentWords<each T>());

        uint64_t log = index_fault_block[0].address + uint64_t(printf_log_offset);
        if (*Ptr<uint>(log) > uint(printf_word_capacity))
            return;

        uint first;
        InterlockedAdd(*Ptr<uint>(log), uint(word_count), first);
        if (first > uint(printf_word_capacity - word_count))
            return;

        Ptr<uint> record = Ptr<uint>(log + uint64_t(sizeof(PrintfLogHeader))) + first;
        record[0] = hash;
        record[1] = uint(word_count);
        int position = header_word_count;
        expand WriteArgument(record, position, each values);
    }
}
// clang-format on
#elif defined(__SLANG__)
void SkipPrintf() {}
#endif

}  // namespace chrono_compute

#ifdef __SLANG__
#ifdef CHRONO_COMPUTE_DEBUG
#define Printf(format, ...)                                                                        \
    no_diff chrono_compute::PrintfFormat(getStringHash(format)).Write(__VA_ARGS__)
#else
#define Printf(format, ...) chrono_compute::SkipPrintf()
#endif
#endif
