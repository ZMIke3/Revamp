#ifndef MEM_H
#define MEM_H

#include <stdlib.h>
#include <math.h>
#include <cuda_runtime_api.h>
#include <stdbool.h>
#include <stdio.h>


#define CUDA_CHECK(call) \
{ \
const cudaError_t error = call; \
if (error != cudaSuccess) { \
    printf("Error: %s:%d, ", __FILE__, __LINE__); \
    printf("code:%d, reason: %s\n", error, cudaGetErrorString(error)); \
    exit(-10*error); \
    } \
}

#define MINIMUM_NUM_BYTES_GPU 512
#define GPU_ARENA_NUM_OF_FREE_BLOCKS 32

typedef struct gpu_mem {
    struct gpu_mem *next;
    void *data_ptr;
    size_t nbytes;
    bool in_use;
}gpu_mem;


typedef struct gpuArena{
    gpu_mem *head;
    gpu_mem *free_mem[GPU_ARENA_NUM_OF_FREE_BLOCKS];
    int free_block_count;
} gpuArena;



gpuArena *gpuArena_init();

gpu_mem *gpuArena_allocate(gpuArena *arena, size_t nbytes);

void gpuArena_deallocate(gpuArena *arena, gpu_mem* to_free);

void gpuArena_free_cache(gpuArena *arena);

void gpuArena_free(gpuArena *arena);



#endif // MEM_H