// SPDX-License-Identifier: BSD-3-Clause

#ifndef __HIP__
SLANG_FORCE_INLINE SLANG_CUDA_CALL ushort ConvertFloatToHalfBits(float value)
{
    ushort bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL float ConvertHalfBitsToFloat(ushort bits)
{
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}
#endif
