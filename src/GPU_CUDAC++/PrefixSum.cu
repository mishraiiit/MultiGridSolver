#ifndef PREFIX_SUM_GPU
#define PREFIX_SUM_GPU
#include <cub/util_allocator.cuh>
#include <cub/device/device_scan.cuh>
#include "GPUDebug.cu"

// BFS needs two prefix sums per level, so the temporary buffer is kept between the calls
// instead of doing cudaMalloc and cudaFree every time.
static void * prefix_sum_buffer = NULL;
static size_t prefix_sum_buffer_size = 0;

void prefixSumGPUFreeBuffer() {
    CHECK_CUDA(cudaFree(prefix_sum_buffer));
    prefix_sum_buffer = NULL;
    prefix_sum_buffer_size = 0;
}

void prefixSumGPUCUB(int * in, int n) {
    size_t required = 0;
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(NULL, required, in, in, n));
    if(required > prefix_sum_buffer_size) {
        prefixSumGPUFreeBuffer();
        CHECK_CUDA(cudaMalloc(&prefix_sum_buffer, required));
        prefix_sum_buffer_size = required;
    }
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(prefix_sum_buffer, required, in, in, n));
}

void prefixSumGPU(int * in, int n) {
    #ifdef BLELLOCH
        prefixSumGPUCUB(in, n);
    #else
        #error "BLELLOCH is not defined, and no fallback prefix sum implementation is available after refactoring."
    #endif
}

#endif
