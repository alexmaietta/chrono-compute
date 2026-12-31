// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/utils/Scan.h"

#include <array>
#include <cstdint>

#include "Scan_kernels.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/TapeRecording.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/utils/ItemView.h"
#include "chrono_compute/runtime/utils/cpu/CpuScan.h"
#include "chrono_compute/runtime/utils/kernels/ScanTile.h"

namespace chrono_compute::utils {

namespace {

template <typename ReduceParameters, typename ScanParameters>
struct ScanKernels {
    TypedKernel<ReduceParameters> reduce;
    TypedKernel<ScanParameters> scan;
};

template <typename ReduceParameters, typename ScanParameters>
ScanKernels(TypedKernel<ReduceParameters>, TypedKernel<ScanParameters>)
    -> ScanKernels<ReduceParameters, ScanParameters>;

template <typename T, typename Kernels>
void ScanTiles(
    const Kernels& kernels,
    const ArrayView<T>& source,
    const ArrayView<T>& target,
    const Stream& stream,
    ScanKind kind
)
{
    const int32_t tile_count = (source.shape[0] - 1) / scan_tile_size + 1;
    const std::array<uint32_t, 3> threads = {
        static_cast<uint32_t>(tile_count) * scan_block_size, 1, 1
    };

    const Array<T> tile_offsets = Zeros<T>({tile_count}, stream);
    if (tile_count > 1)
    {
        Launch(kernels.reduce, threads, {source, tile_offsets}, stream);
        ScanTiles<T>(kernels, tile_offsets, tile_offsets, stream, ScanKind::Exclusive);
    }

    const bool is_inclusive = kind == ScanKind::Inclusive;
    Launch(kernels.scan, threads, {source, target, tile_offsets, is_inclusive}, stream);
}

template <typename T, typename Kernels>
void ScanComponents(
    const Kernels& kernels,
    const AnyArray& in_array,
    const AnyArray& out_array,
    const Stream& stream,
    ScanKind kind
)
{
    for (int32_t component = 0; component < in_array.GetDtype().GetComponentCount(); ++component)
    {
        const size_t component_offset = sizeof(T) * static_cast<size_t>(component);
        const ArrayView<T> source = ViewItems<T>(in_array, component_offset);
        const ArrayView<T> target = ViewItems<T>(out_array, component_offset);
        if (stream.GetDevice().GetBackendKind() == BackendKind::Cpu)
            LaunchOnCpu(
                "ScanOnPool", [=](CpuPool& pool) { ScanOnPool(pool, source, target, kind); }, stream
            );
        else
            ScanTiles(kernels, source, target, stream, kind);
    }
}

}  // namespace

void ArrayScan(
    const AnyArray& in_array,
    const AnyArray& out_array,
    const Stream& stream,
    ScanKind kind
)
{
    RequireSameDevice(stream.GetDevice(), in_array.GetDevice());
    RequireSameDevice(stream.GetDevice(), out_array.GetDevice());
    RefuseGradients("scans", {in_array, out_array});

    const DataType& dtype = in_array.GetDtype();
    const bool matches_input =
        dtype == out_array.GetDtype() && in_array.GetSize() == out_array.GetSize();
    if (!matches_input)
        throw ArgumentError("A scan needs an output of the same dtype and size as its input");

    const bool has_components =
        dtype.kind == ElementKind::Scalar || dtype.kind == ElementKind::Vector;
    if (!has_components)
        throw ArgumentError("Scans take scalars or vectors, not {}", dtype.GetName());
    if (in_array.GetSize() == 0)
        return;

    switch (dtype.scalar_type)
    {
    case ScalarType::Int32:
    case ScalarType::UInt32:
        ScanComponents<uint32_t>(
            ScanKernels{ReduceUintTiles, ScanUintTiles}, in_array, out_array, stream, kind
        );
        return;
    case ScalarType::Int64:
    case ScalarType::UInt64:
        ScanComponents<uint64_t>(
            ScanKernels{ReduceUint64Tiles, ScanUint64Tiles}, in_array, out_array, stream, kind
        );
        return;
    case ScalarType::Float32:
        ScanComponents<float>(
            ScanKernels{ReduceFloatTiles, ScanFloatTiles}, in_array, out_array, stream, kind
        );
        return;
    case ScalarType::Float64:
        ScanComponents<double>(
            ScanKernels{ReduceDoubleTiles, ScanDoubleTiles}, in_array, out_array, stream, kind
        );
        return;
    default:
        throw ArgumentError("Scans take 32 or 64 bit integers or floats, not {}", dtype.GetName());
    }
}

}  // namespace chrono_compute::utils
