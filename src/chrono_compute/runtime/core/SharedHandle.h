// SPDX-License-Identifier: BSD-3-Clause

#pragma once

namespace chrono_compute {

#if defined(_WIN32)
using NativeSharedHandle = void*;
#else
using NativeSharedHandle = int;
#endif

class SharedHandle {
  public:
    explicit SharedHandle(NativeSharedHandle handle);
    ~SharedHandle();

    SharedHandle(SharedHandle&& other) noexcept;
    SharedHandle(const SharedHandle&) = delete;
    SharedHandle& operator=(const SharedHandle&) = delete;

    NativeSharedHandle Get() const;
    NativeSharedHandle Release();
    SharedHandle Duplicate() const;

  private:
    NativeSharedHandle m_handle;
};

}  // namespace chrono_compute
