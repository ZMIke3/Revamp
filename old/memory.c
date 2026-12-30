#include "memory.h"



#define ARENA_ALIGNMENT 8
static size_t arena_align_up(size_t n) {
    return (n + (ARENA_ALIGNMENT - 1)) & ~((size_t)(ARENA_ALIGNMENT - 1));
}

Pool *pool_init(size_t capacity, int alloc_option) {
    Pool *pool = (Pool *) malloc(sizeof(Pool));
    if (!pool) {
        printf("Malloc failed to allocate pool, returning NULL\n");
        return NULL;
    }

    if (alloc_option == 0) {
        pool->mem = malloc(capacity);
    } else if (alloc_option == 1) {
        pool->mem = calloc(1, capacity);
    } else {
        printf("invalid alloc_option %d, options are Malloc=0 or calloc=1, returning NULL\n", alloc_option);
        free(pool);
        return NULL;
    }

    if (!pool->mem) {
        printf("Malloc failed to allocate pool->mem, returning NULL\n");
        free(pool);
        return NULL;
    }
    pool->next = NULL;
    pool->capacity = capacity;
    pool->used = 0;
    return pool;
}

Arena *arena_init(size_t capacity) {
    Arena *arena = (Arena *) malloc(sizeof(Arena));
    size_t min_size_pool = 4096;
    if (!arena) {
        printf("Malloc failed to allocate arena, returning NULL\n");
        return NULL;
    }
    if (capacity < min_size_pool) {
        arena->pools = pool_init(min_size_pool, 0);   
    } else {
        arena->pools = pool_init(capacity, 0);
    }

    if (!arena->pools) {
        printf("Malloc failed to allocate arena->pools, returning NULL\n");
        free(arena);
        return NULL;
    }
    arena->curr = arena->pools;
    return arena;
}

char *arena_strdup(Arena *arena, const char *str) {
    size_t len = strlen(str);
    char *copy = arena_allocate(arena, len + 1);
    if (!copy) return NULL;
    memcpy(copy, str, len + 1);
    return copy;
}

void *arena_allocate(Arena *arena, size_t size) {

    if (!arena) {
        printf("Invalid arena\n");
        return NULL;
    }

    if (size <= 0) {
        printf("cannot allocate memory for size <= 0\n");
        return NULL;
    }

    if (!arena->pools || !arena->curr) {
        printf("Arena has no pools, this should not happen\n");
        return NULL;
    }
    size_t min_size_pool = 4096;
    size_t capacity = 0;
    if (size < min_size_pool) {
        capacity = min_size_pool;
    } else {
        capacity = size;
    }

    if (arena->curr->capacity < arena->curr->used + size) {
        Pool *new_pool = pool_init(capacity, 0);
            
        if (!new_pool) {
            printf("Malloc failed to allocate new pool, returning NULL\n");
            return NULL;
        }

        arena->curr->next = new_pool;
        arena->curr = new_pool;
        arena->curr->used += size;
        return arena->curr->mem;
    } else {
        size_t aligned_used = arena_align_up(arena->curr->used);
        char *mem = (char *) arena->curr->mem + aligned_used;
        arena->curr->used = aligned_used + size;
        return mem;
             
    }
}

void *arena_callocate(Arena *arena, size_t size) {
    void *mem = arena_allocate(arena, size);
    if (!mem) return NULL;
    memset(mem, 0, size);
    return mem;
}
