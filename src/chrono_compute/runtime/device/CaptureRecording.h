// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/backends/IKernel.h"
#include "chrono_compute/runtime/device/InternalMemory.h"
#include "chrono_compute/runtime/device/SubmissionQueue.h"

namespace chrono_compute {

struct CopyKernels {
    const IKernel& words;
    const IKernel& bytes;
};

class CaptureRecording {
  public:
    const IBuffer& Upload(InternalMemory& memory, const void* data, size_t size);
    RetainedResources TakeUploads();

    void BeginConditional(
        ICommandList& commands,
        const ConditionalPredicate& predicate,
        const CopyKernels& copies
    );
    void EndConditional(ICommandList& commands);
    std::optional<ConditionalPredicate> FindPredicate() const;

    void Copy(ICommandList& commands, const BufferCopy& copy) const;
    void DispatchUngated(ICommandList& commands, const KernelDispatch& dispatch) const;

  private:
    struct Conditional {
        ConditionalPredicate predicate;
        CopyKernels copies;
    };

    RetainedResources m_uploads;
    std::vector<Conditional> m_conditionals;
};

}  // namespace chrono_compute
