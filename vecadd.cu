
#include <cuda_runtime.h>
#include "reCuda.h"

__global__ void vector_add_kernel(float *A, float *B, float *C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}

extern "C" void vector_add(float *A,  float *B, float *C, int N) {
    // Launch kernel
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    vector_add_kernel<<<blocks, threads>>>(A, B, C, N);

    // cudaDeviceSynchronize();
}