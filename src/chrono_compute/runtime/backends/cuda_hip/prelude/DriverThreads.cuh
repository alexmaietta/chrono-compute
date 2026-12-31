// SPDX-License-Identifier: BSD-3-Clause

SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<uint, 3> GetBlockIndex()
{
    return {blockIdx.x, blockIdx.y, blockIdx.z};
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<uint, 3> GetBlockShape()
{
    return {blockDim.x, blockDim.y, blockDim.z};
}

SLANG_FORCE_INLINE SLANG_CUDA_CALL Vector<uint, 3> GetThreadIndex()
{
    return {threadIdx.x, threadIdx.y, threadIdx.z};
}

#define blockIdx GetBlockIndex()
#define blockDim GetBlockShape()
#define threadIdx GetThreadIndex()
