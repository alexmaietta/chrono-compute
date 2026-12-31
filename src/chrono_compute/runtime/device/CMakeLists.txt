# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PRIVATE
        Allocation.cpp
        Allocation.h
        Buffer.cpp
        Capture.cpp
        CaptureRecording.cpp
        CaptureRecording.h
        Device.cpp
        DeviceHealth.cpp
        DeviceHealth.h
        Event.cpp
        GpuSharing.cpp
        GpuSharing.h
        GpuZone.cpp
        HostTransfers.cpp
        HostTransfers.h
        InternalMemory.cpp
        InternalMemory.h
        KernelLoad.cpp
        KernelLoader.cpp
        KernelLoader.h
        KernelReports.cpp
        KernelReports.h
        Mailbox.cpp
        MemoryLedger.h
        MemoryReport.cpp
        PrintfText.cpp
        PrintfText.h
        Readback.cpp
        StagingRing.cpp
        Stream.cpp
        StreamState.cpp
        SubmissionQueue.cpp
        SubmissionQueue.h
        TypedKernel.cpp
    PUBLIC
        FILE_SET HEADERS
            FILES
                Buffer.h
                Capture.h
                Device.h
                Event.h
                GpuZone.h
                KernelLoad.h
                LaunchSize.h
                Mailbox.h
                MemoryReport.h
                Operation.h
                Readback.h
                Stream.h
                TypedKernel.h
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/Fill.slang
    NAMESPACE chrono_compute
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/StridedCopy.slang
    NAMESPACE chrono_compute
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/Conditional.slang
    NAMESPACE chrono_compute
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/GroupCount.slang
    NAMESPACE chrono_compute
)
