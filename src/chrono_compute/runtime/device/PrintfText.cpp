// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/PrintfText.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <utility>
#include <variant>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/types/Printf.h"

namespace chrono_compute {

namespace {

using PrintedScalar = std::variant<int32_t, uint32_t, float, int64_t, uint64_t, double>;
using PrintedArgument = std::vector<PrintedScalar>;

template <typename T>
PrintedScalar ReadScalar(const uint32_t*& words)
{
    T value;
    std::memcpy(&value, words, sizeof(T));
    words += sizeof(T) / sizeof(uint32_t);
    return value;
}

PrintedScalar ReadScalar(int32_t kind, const uint32_t*& words)
{
    switch (kind)
    {
    case print_int32:
        return ReadScalar<int32_t>(words);
    case print_uint32:
        return ReadScalar<uint32_t>(words);
    case print_float32:
        return ReadScalar<float>(words);
    case print_int64:
        return ReadScalar<int64_t>(words);
    case print_uint64:
        return ReadScalar<uint64_t>(words);
    case print_float64:
        return ReadScalar<double>(words);
    default:
        throw ArgumentError("A kernel printed a value of unknown kind {}", kind);
    }
}

std::vector<PrintedArgument> ReadArguments(const std::vector<uint32_t>& argument_words)
{
    std::vector<PrintedArgument> arguments;
    const uint32_t* words = argument_words.data();
    const uint32_t* end = words + argument_words.size();
    while (words < end)
    {
        const uint32_t header = *words++;
        const int32_t kind = static_cast<int32_t>(header >> printf_count_bits);
        const uint32_t count = header & ((1u << printf_count_bits) - 1);

        PrintedArgument argument;
        for (uint32_t index = 0; index < count; ++index)
            argument.push_back(ReadScalar(kind, words));
        arguments.push_back(std::move(argument));
    }
    return arguments;
}

struct Conversion {
    std::string flags;
    char type;
};

Conversion ReadConversion(const std::string& format, size_t& position)
{
    const size_t flags_end = format.find_first_not_of("-+ #0123456789.", position);
    const size_t type = format.find_first_not_of("hlLjzt", flags_end);
    const bool is_supported =
        type != std::string::npos &&
        std::string("diuoxXcfFeEgGaA").find(format[type]) != std::string::npos;
    if (!is_supported)
        throw ArgumentError("Printf cannot convert values with {}", format.substr(position - 1));

    const Conversion conversion = {format.substr(position, flags_end - position), format[type]};
    position = type + 1;
    return conversion;
}

template <typename T>
std::string Print(const std::string& specifier, T value)
{
    const int size = std::snprintf(nullptr, 0, specifier.c_str(), value);
    std::string text(static_cast<size_t>(size) + 1, '\0');
    std::snprintf(text.data(), text.size(), specifier.c_str(), value);
    text.pop_back();
    return text;
}

template <typename T>
std::string PrintAs(const Conversion& conversion, T value)
{
    const std::string start = "%" + conversion.flags;
    switch (conversion.type)
    {
    case 'c':
        return Print(start + "c", static_cast<int>(value));
    case 'd':
    case 'i':
        return Print(start + "lld", static_cast<long long>(value));
    case 'u':
    case 'o':
    case 'x':
    case 'X': {
        using Bits = std::conditional_t<sizeof(T) == sizeof(uint32_t), uint32_t, uint64_t>;
        const Bits bits = std::is_signed_v<T> ? static_cast<Bits>(static_cast<int64_t>(value))
                                              : static_cast<Bits>(value);
        return Print(start + "ll" + conversion.type, static_cast<unsigned long long>(bits));
    }
    default:
        return Print(start + conversion.type, static_cast<double>(value));
    }
}

std::string PrintArgument(const Conversion& conversion, const PrintedArgument& argument)
{
    std::string text;
    for (const PrintedScalar& scalar : argument)
    {
        text += text.empty() ? "" : ", ";
        text += std::visit([&](auto value) { return PrintAs(conversion, value); }, scalar);
    }
    return argument.size() == 1 ? text : "(" + text + ")";
}

}  // namespace

std::string FormatPrintf(const std::string& format, const std::vector<uint32_t>& argument_words)
{
    const std::vector<PrintedArgument> arguments = ReadArguments(argument_words);

    std::string text;
    size_t used = 0;
    for (size_t position = 0; position < format.size();)
    {
        const size_t percent = std::min(format.find('%', position), format.size());
        text += format.substr(position, percent - position);
        position = percent + 1;
        if (percent == format.size())
            break;

        if (position < format.size() && format[position] == '%')
        {
            text += '%';
            ++position;
            continue;
        }

        const Conversion conversion = ReadConversion(format, position);
        if (used < arguments.size())
            text += PrintArgument(conversion, arguments[used]);
        ++used;
    }

    if (used != arguments.size())
        throw ArgumentError(
            "Printf converts {} values in \"{}\", but got {}", used, format, arguments.size()
        );
    return text;
}

}  // namespace chrono_compute
