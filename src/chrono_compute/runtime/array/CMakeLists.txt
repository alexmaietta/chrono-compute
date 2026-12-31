# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PRIVATE
        AnyArray.cpp
        ArrayReadback.cpp
        ArrayViews.cpp
        IndexedArray.cpp
        tape/GradientSums.cpp
        tape/GradientSums.h
        tape/OverwriteCheck.cpp
        tape/Tape.cpp
        tape/TapeRecording.cpp
    PUBLIC
        FILE_SET HEADERS
            FILES
                AnyArray.h
                AppendArrayView.h
                Array.h
                ArrayReadback.h
                GradArrayView.h
                GroupedRows.h
                GroupedRows.slang
                IndexedArray.h
                OverwriteRecord.h
                tape/OverwriteCheck.h
                tape/Tape.h
                tape/TapeRecording.h
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE tape/kernels/Gradient.slang
    NAMESPACE chrono_compute
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE tape/kernels/OverwriteCheck.slang
    NAMESPACE chrono_compute
)
