#ifndef MEMORY_H
#define MEMORY_H

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>


#define ARENA_ALIGNMENT 8
#define MINIMUM_NUM_BYTES_CPU 4096

typedef struct Pool Pool;

typedef struct Pool{
    Pool *next;
    void *mem;
    size_t used;
    size_t capacity;
} Pool;

typedef struct Arena {
    Pool *curr;
    Pool *pools;
}Arena;


Arena *arena_init(size_t capacity);
char *arena_strdup(Arena *arena, const char *str);
void *arena_allocate(Arena *arena, size_t size);
void *arena_callocate(Arena *arena, size_t size);
void arena_free(Arena *arena);



#endif // MEMORY_H
