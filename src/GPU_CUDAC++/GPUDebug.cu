/*
    Description : This file contains some debug functions for the GPU.

    @author : mishraiiit
*/

#ifndef GPU_DEBUG
#define GPU_DEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include "MatrixIO.cu"
#include "MatrixAccess.cu"

// Error checking macros
#define CHECK_CUDA(call) do { \
    cudaError_t cuda_check_error = call; \
    if (cuda_check_error != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(cuda_check_error)); \
        exit(1); \
    } \
} while(0)

#define CHECK_CUSPARSE(call) do { \
    cusparseStatus_t cusparse_check_status = call; \
    if (cusparse_check_status != CUSPARSE_STATUS_SUCCESS) { \
        fprintf(stderr, "cuSPARSE error at %s:%d\n", __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

/*
    Description : Waits for the kernels to finish, and exits if any of them failed.
    Errors in kernels are not reported anywhere else.
*/

#define syncGPU() do { \
    CHECK_CUDA(cudaGetLastError()); \
    CHECK_CUDA(cudaDeviceSynchronize()); \
} while(0)

// Number of blocks required to have at least one thread for each of the n elements.
#ifndef NUMBER_OF_THREADS
#define NUMBER_OF_THREADS 1024
#endif
#define NUMBER_OF_BLOCKS(n) (((n) + NUMBER_OF_THREADS - 1) / NUMBER_OF_THREADS)


/*
    Description : Prints a matrix on GPU, in dense fashion.

    Comments : Launch with kernel parameters <<<1,1>>> and do device
    synchronization after launching.
*/

__global__ void debugCSR(MatrixCSR * matrix) {
    for(int i = 0; i < matrix->rows; i++) {
        for(int j = 0; j < matrix->cols; j++) {
            printf("%lf ", getElementMatrixCSR(matrix, i, j));
        }
        printf("\n");
    }
}

__global__ void debugCSC(MatrixCSC * matrix) {
    for(int i = 0; i < matrix->rows; i++) {
        for(int j = 0; j < matrix->cols; j++) {
            printf("%lf ", getElementMatrixCSC(matrix, i, j));
        }
        printf("\n");
    }
}


/*
    Description : Swaps two variable on GPU.

    Parameters : 
        T & u : first variable to swap.
        T & v : second variable to swap.
*/

template<typename T>
__host__ __device__ void swap_variables(T & u, T & v) {
    T temp = u;
    u = v;
    v = temp;
}


/*
    Description : Can be used to change value at an address on GPU from CPU.

    Parameters : 
        T * node : Address of the variable.
        U value : Value to change it to.
    
    Comments : Launch this kernel with parameters <<<1,1>>>.
*/

template<typename T, typename U>
__global__ void assign(T * node, U value) {
    * node = value;
}

/*
    Description : Assign a value to array on GPU.

    Parameters : 
        int n : Array size.
        T * arr : Array.
        U value : Value to change it to. Should be 0 or -1, because cudaMemset
        sets every byte (so 1 would become 0x01010101).
*/

template<typename T, typename U>
void initialize_array(int n, T * arr, U value) {
    assert(value == 0 || value == -1);
    CHECK_CUDA(cudaMemset(arr, value, sizeof(T) * n));
}

#endif
