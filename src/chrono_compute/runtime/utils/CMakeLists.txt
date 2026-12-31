# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PRIVATE
        AppendRecords.cpp
        AppendRecords.h
        Cast.cpp
        Extrema.cpp
        ItemCount.cpp
        ItemView.h
        LimitItems.h
        NodeColoring.cpp
        Reduce.cpp
        ReduceByKey.cpp
        Reduction.cpp
        Reduction.h
        RunLength.cpp
        Scan.cpp
        Scatter.cpp
        ScatterRecords.h
        Select.cpp
        Sort.cpp
        SortKeys.h
        cpu/CpuItems.h
        cpu/CpuReduce.h
        cpu/CpuScan.h
        cpu/CpuSort.h
    PUBLIC
        FILE_SET HEADERS
            FILES
                Cast.h
                Extrema.h
                ItemCount.h
                NodeColoring.h
                Reduce.h
                ReduceByKey.h
                RunLength.h
                Scan.h
                Scatter.h
                Search.slang
                Select.h
                Sort.h
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/AppendRecords.slang
    NAMESPACE chrono_compute::utils
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/Cast.slang
    NAMESPACE chrono_compute::utils
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/Extrema.slang
    NAMESPACE chrono_compute::utils
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/Scan.slang
    NAMESPACE chrono_compute::utils
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/Scatter.slang
    NAMESPACE chrono_compute::utils
    SKIP_DETERMINISTIC
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/Reduce.slang
    NAMESPACE chrono_compute::utils
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/Sort.slang
    NAMESPACE chrono_compute::utils
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/RunLength.slang
    NAMESPACE chrono_compute::utils
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/ReduceByKey.slang
    NAMESPACE chrono_compute::utils
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/Select.slang
    NAMESPACE chrono_compute::utils
)
