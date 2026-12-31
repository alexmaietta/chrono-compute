// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/graphics/kernels/InstanceRecord.h"
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Matrix.h"
#include "chrono_compute/runtime/types/Transform.h"

void WritePlacement(inout InstanceRecord record, Transform pose, Vec3 scale)
{
    Mat44 placement = TransformToMatrix(pose);
    Vec4 column_scales = Vec4(scale, 1.0);
    for (int row = 0; row < 3; ++row)
        record.transform[row] = placement[row] * column_scales;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void WriteInstanceRecords(uniform ArrayView<Transform, 2> poses,
                          uniform ArrayView<Vec3, 2> scales,
                          uniform ArrayView<int32_t, 2> bottom_levels,
                          uniform ArrayView<uint8_t, 2> masks,
                          uniform ArrayView<int32_t, 2> custom_indices,
                          uniform ArrayView<uint8_t, 2> flags,
                          uniform ArrayView<uint64_t> bottom_level_ids,
                          uniform ArrayView<InstanceRecord, 2> records,
                          uint3 thread: SV_DispatchThreadID)
{
    static const uint high_byte_shift = 24u;
    static const uint custom_index_bits = (1u << high_byte_shift) - 1u;

    int instance = int(thread.x);
    int structure = int(thread.y);
    bool is_outside = instance >= poses.shape[1] || structure >= poses.shape[0];
    if (is_outside)
        return;

    int bottom_level = bottom_levels[structure, instance];
    bool is_known = bottom_level >= 0 && bottom_level < bottom_level_ids.shape[0];
    uint mask = is_known ? uint(masks[structure, instance]) : 0u;
    uint custom_index = uint(custom_indices[structure, instance]) & custom_index_bits;

    InstanceRecord record = {};
    WritePlacement(record, poses[structure, instance], scales[structure, instance]);
    record.custom_index_and_mask = custom_index | (mask << high_byte_shift);
    record.binding_offset_and_flags = uint(flags[structure, instance]) << high_byte_shift;
    if (bottom_level_ids.shape[0] > 0)
        record.bottom_level = bottom_level_ids[is_known ? bottom_level : 0];
    records[structure, instance] = record;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void WriteInstancePlacements(uniform ArrayView<Transform, 2> poses,
                             uniform ArrayView<Vec3, 2> scales,
                             uniform ArrayView<InstanceRecord, 2> records,
                             uint3 thread: SV_DispatchThreadID)
{
    int instance = int(thread.x);
    int structure = int(thread.y);
    bool is_outside = instance >= poses.shape[1] || structure >= poses.shape[0];
    if (is_outside)
        return;

    InstanceRecord record = records[structure, instance];
    WritePlacement(record, poses[structure, instance], scales[structure, instance]);
    records[structure, instance] = record;
}
