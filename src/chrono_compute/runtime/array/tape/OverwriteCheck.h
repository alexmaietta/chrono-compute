// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/device/Stream.h"

namespace chrono_compute {

class OverwriteCheck {
  public:
    OverwriteCheck(const AnyArray& values, std::string name, const Stream& stream);

    void CaptureValues(const Stream& stream) const;
    uint64_t GetRecord() const;
    void CompareEveryElement(const Stream& stream) const;

    std::string DescribeElement(int32_t element) const;

  private:
    AnyArray m_values;
    std::string m_name;
    Buffer m_record;
};

void ResetChecks(const std::vector<OverwriteCheck>& checks, const Stream& stream);
void RequireUnchanged(const std::vector<OverwriteCheck>& checks, const Stream& stream);

}  // namespace chrono_compute
