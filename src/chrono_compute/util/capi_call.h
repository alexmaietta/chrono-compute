// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "chrono_compute/util/capi.h"
#include "chrono_compute/util/error.h"
#include "chrono_compute/util_export.h"

namespace chrono_compute::capi {

template <class Status> struct StatusCodes {
    Status ok;
    Status error;
    Status invalidArgument;
    Status unsupported;
    Status deviceLost;
    Status outOfMemory;
};

inline constexpr StatusCodes<chrono_compute_status> kStatusCodes{
    CHRONO_COMPUTE_OK,          CHRONO_COMPUTE_ERROR,       CHRONO_COMPUTE_INVALID_ARGUMENT,
    CHRONO_COMPUTE_UNSUPPORTED, CHRONO_COMPUTE_DEVICE_LOST, CHRONO_COMPUTE_OUT_OF_MEMORY};

template <class Exception, class Status> struct Mapping {
    Status status;
};

template <class Exception, class Status> constexpr Mapping<Exception, Status> Map(Status status) {
    return {status};
}

CHRONO_COMPUTE_UTIL_API void RecordError(std::string_view message);

CHRONO_COMPUTE_UTIL_API void ClearError() noexcept;

CHRONO_COMPUTE_UTIL_API const char* LastError() noexcept;

template <class Status> Status Fail(Status status, std::string_view message) {
    RecordError(message);
    return status;
}

template <class Status>
Status TranslateCurrentException(const StatusCodes<Status>& codes) noexcept {
    try {
        throw;
    } catch (const util::DeviceLostError& error) {
        return Fail(codes.deviceLost, error.what());
    } catch (const util::UnsupportedError& error) {
        return Fail(codes.unsupported, error.what());
    } catch (const util::OutOfMemoryError& error) {
        return Fail(codes.outOfMemory, error.what());
    } catch (const std::invalid_argument& error) {
        return Fail(codes.invalidArgument, error.what());
    } catch (const std::bad_alloc&) {
        return Fail(codes.outOfMemory, "out of memory");
    } catch (const std::exception& error) {
        return Fail(codes.error, error.what());
    } catch (...) {
        return Fail(codes.error, "unknown error");
    }
}

template <class Status, class Exception, class... Rest>
Status TranslateCurrentException(const StatusCodes<Status>& codes,
                                 const Mapping<Exception, Status>& first,
                                 const Rest&... rest) noexcept {
    try {
        throw;
    } catch (const Exception& error) {
        return Fail(first.status, error.what());
    } catch (...) {
        return TranslateCurrentException(codes, rest...);
    }
}

template <class Status, class Function, class... Mappings>
Status Call(const StatusCodes<Status>& codes, Function&& function,
            const Mappings&... mappings) noexcept {
    try {
        std::forward<Function>(function)();
        ClearError();
        return codes.ok;
    } catch (...) {
        return TranslateCurrentException(codes, mappings...);
    }
}

template <class Function> chrono_compute_status Call(Function&& function) noexcept {
    return Call(kStatusCodes, std::forward<Function>(function));
}

template <class Handle> Handle& Deref(Handle* handle, const char* what) {
    if (handle == nullptr) {
        throw std::invalid_argument(std::string(what) + " is null");
    }
    return *handle;
}

inline std::string_view RequireText(const char* text, const char* what) {
    if (text == nullptr) {
        throw std::invalid_argument(std::string(what) + " is null");
    }
    return text;
}

} // namespace chrono_compute::capi
