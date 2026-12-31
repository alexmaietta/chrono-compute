// SPDX-License-Identifier: BSD-3-Clause

typedef __device_builtin__ unsigned long long cudaGraphConditionalHandle;

extern "C" __device__ __cudart_builtin__ void cudaGraphSetConditional(
    cudaGraphConditionalHandle condition, unsigned value);

extern "C" __global__ void SetGraphCondition(
    cudaGraphConditionalHandle condition, const unsigned* predicate)
{
    cudaGraphSetConditional(condition, *predicate != 0);
}

struct CUgraphDeviceUpdatableNode_st;
typedef CUgraphDeviceUpdatableNode_st* cudaGraphDeviceNode_t;

extern "C" __device__ __cudart_builtin__ cudaError_t cudaGraphKernelNodeSetEnabled(
    cudaGraphDeviceNode_t node, bool is_enabled);

extern "C" __device__ __cudart_builtin__ cudaError_t cudaGraphKernelNodeSetGridDim(
    cudaGraphDeviceNode_t node, dim3 group_count);

extern "C" __global__ void SetGroupCount(
    cudaGraphDeviceNode_t node, const unsigned* group_count)
{
    bool has_groups = group_count[0] > 0 && group_count[1] > 0 && group_count[2] > 0;

    cudaGraphKernelNodeSetEnabled(node, has_groups);
    if (has_groups)
        cudaGraphKernelNodeSetGridDim(node, dim3(group_count[0], group_count[1], group_count[2]));
}
