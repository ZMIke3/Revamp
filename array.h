#ifndef ARRAY_H
#define ARRAY_H

#include <stdbool.h>
#include <stdlib.h>
#include <inttypes.h>
#include <string.h>
#include <stdio.h>
#include "mem.h"

typedef enum dtypes {
    DTYPE_F32,
    DTYPE_COUNT
} dtypes;

//    size_t elesize_in_bytes;

typedef struct Storage {
    gpu_mem *mem_ptr;
    size_t nbytes;
    uint64_t size;
    int64_t refcount; 
}Storage;


typedef struct array {
    Storage *storage;
    gpuArena *arena; // Temp. Only used by ops.c: opsctx_free

    dtypes array_type;

    uint64_t *shape;
    int64_t *stride;

    uint64_t size;
    uint64_t ndim;
    
    int64_t offset;
    bool is_view;
} array;


size_t dtypes_sizeof_type(dtypes type);

array *array_create_array(dtypes type, uint64_t ndim, uint64_t *shape);
// array create view do not consider offset need to implement, contiguous currently not implemented as well
array *array_create_view(array *arr, uint64_t ndim, uint64_t *shape);
array *array_create_view_with_strides(array *arr, uint64_t ndim, uint64_t *shape, int64_t *strides);
array *array_add_data(gpuArena *arena, array *arr, void *data);
array *array_add_buffer(gpuArena *arena, array *arr);

// array *array_set_shape(array *arr, uint64_t *shape);
// array *array_set_stride(array *arr, int64_t *stride);
// array *array_set_ndim(array *arr, uint64_t ndim);
// array *array_set_size(array *arr, uint64_t size);
// array *array_set_elesize(array *arr, size_t elesize);

uint64_t *array_get_shape(array *arr);
int64_t  *array_get_stride(array *arr);
uint64_t array_get_ndim(array *arr);
uint64_t array_get_size(array *arr);
size_t array_get_elesize(array *arr);
dtypes array_get_dtype(array *arr);

void array_free_array(gpuArena *arena, array *arr);
void array_free_array_no_arena(array *arr);
void *array_get_data_ptr(array *arr);
void *array_data_to_cpu(array *arr);

bool array_is_view(array *arr);

int64_t *array_calc_stride(uint64_t ndim, uint64_t *shape, size_t dtype_size);

#endif // ARRAY_H