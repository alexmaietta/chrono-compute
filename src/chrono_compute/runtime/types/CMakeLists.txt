# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PRIVATE
        DataType.cpp
        Scalar.cpp
    PUBLIC
        FILE_SET HEADERS
            FILES
                ArrayView.h
                ElementLayout.h
                IndexFault.h
                DataType.h
                DevicePointer.h
                DoubleFloat.h
                KernelParameter.h
                Matrix.h
                Printf.h
                Prelude.h
                Quaternion.h
                Scalar.h
                Spatial.h
                TextureView.h
                Transform.h
                Vector.h
)
