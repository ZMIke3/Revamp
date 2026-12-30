#include "mem.h"


size_t size_up(size_t nbytes) {
    double _nbytes = ((double)nbytes);

    if (nbytes < MINIMUM_NUM_BYTES_GPU) {
        return MINIMUM_NUM_BYTES_GPU;
    }

    double pwr = ceil(log2(_nbytes));

    return ((size_t) pow(2, pwr));
}

gpu_mem *gpuArena_find_free_mem(gpuArena *arena, size_t size_of, int *idx) {
    if (!arena) {
        printf("gpuArena * is invalid in gpuArena_find_free_mem\n");
        return NULL;
    }

    for (int i = 0; i < arena->free_block_count; i++) {

        gpu_mem *free = arena->free_mem[i];

        if (free->nbytes == size_of) {
            *idx = i;
            return free;
        }
    }

    return NULL;
}

gpu_mem *gpuArena_find_mem_prev_in_list(gpuArena *arena, gpu_mem *memory) {
    if (!arena) {
        printf("gpuArena * is invalid in gpuArena_find_mem_prev_in_list\n");
        return NULL;
    }

    gpu_mem *curr = arena->head;
    gpu_mem *prev = NULL;

    while (curr != NULL) {
        if (curr != memory) {
            prev = curr;
            curr = curr->next;
        } else {
            return prev;
        }
    }

    return NULL;

}

gpu_mem *mem_init(size_t nbytes) {
    gpu_mem *memory = (gpu_mem *) malloc(sizeof(gpu_mem));
    memory->nbytes = nbytes;
    memory->next = NULL;
    memory->in_use = false;
    if (cudaMalloc(&memory->data_ptr, memory->nbytes) != cudaSuccess) {
        printf("Failed to allocate memory in mem_init\n");
        cudaGetLastError();
        free(memory);
        return NULL;
    }
    return memory;
}

void mem_free(gpuArena *arena, gpu_mem *memory) {
    if (!arena) {
        printf("gpuArena * is invalid in mem_free\n");
        return;
    }

    if (!memory) {
        printf("gpu_mem * is invalid in mem_free\n");
        return;
    }

    if (arena->head == memory) {
        arena->head = memory->next;
    } else {
        gpu_mem *prev = gpuArena_find_mem_prev_in_list(arena, memory);

        if (prev == NULL) {
            printf("Could not find gpu_mem * prev in given arena gpu_mem * might have been allocated by a different arena\n");
            return;
        }

        prev->next = memory->next;
    }

    if (cudaFree(memory->data_ptr) != cudaSuccess) {
        printf("Failed to free gpu memory in mem_free\n");
        cudaGetLastError();
    }

    free(memory);

}

void gpuArena_free_cache(gpuArena *arena) {
    if (!arena) {
        printf("gpuArena * is invalid in gpuArena_free_cache\n");
        return;
    }

    for (int i = 0; i < arena->free_block_count; i++) {
        mem_free(arena, arena->free_mem[i]);
    }

    arena->free_block_count = 0;

}

void gpuArena_deallocate(gpuArena *arena, gpu_mem *to_free) {
    if (!arena) {
        printf("gpuArena * is invalid in gpuArena_deallocate\n");
        return;
    }

    for (int i = 0; i < arena->free_block_count; i++) {
        gpu_mem *free = arena->free_mem[i];

        if (free == to_free) {
            free->in_use = false;
            return;
        }
    }

    if (arena->free_block_count < GPU_ARENA_NUM_OF_FREE_BLOCKS) {
        arena->free_mem[arena->free_block_count++] = to_free;
        to_free->in_use = false;
    } else {
        mem_free(arena, to_free);
    }

}

gpuArena *gpuArena_init() {
   
    gpuArena *arena = (gpuArena *) malloc(sizeof(gpuArena));
    if (!arena) {
        printf("Failed to malloc arena in gpuArena_init\n");
        return NULL;
    }
    arena->head = NULL;

    for (int i = 0; i < GPU_ARENA_NUM_OF_FREE_BLOCKS; i++) {
        arena->free_mem[i] = NULL;
    } 

    arena->free_block_count = 0;
    return arena;
}

void gpuArena_free(gpuArena *arena) {
    if (!arena) {
        printf("gpuArena * is invalid in gpuArena_free\n");
        return;
    }

    while(arena->head != NULL) {
        mem_free(arena, arena->head);
    }

    free(arena);
}

gpu_mem *gpuArena_allocate(gpuArena *arena, size_t nbytes) {
    if (!arena) {
        printf("gpuArena is invalid in allocate\n");
        return NULL;
    }

    size_t actual_bytes = size_up(nbytes);
    int idx_of_free;

    gpu_mem *in_free = gpuArena_find_free_mem(arena, actual_bytes, &idx_of_free);

    if (in_free != NULL) {
        in_free->in_use = true;
        arena->free_mem[idx_of_free] = arena->free_mem[arena->free_block_count - 1];
        arena->free_mem[arena->free_block_count - 1] = in_free;
        arena->free_block_count--;
        return in_free;
    }

    gpu_mem *memory = mem_init(actual_bytes);

    if (!memory) {
        gpuArena_free_cache(arena);
        memory = mem_init(actual_bytes);
    }

    if (!memory) {
        printf("Failed to procure memory in gpuArena_allocate\n");
        return NULL;
    }

    memory->in_use = true;

    if (!arena->head && memory != NULL) {
        arena->head = memory;
        return memory;
    } 
    
    memory->next = arena->head;
    arena->head = memory;

    return memory;
    
}



