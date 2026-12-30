#ifndef ARRAY_H
#define ARRAY_H

#include <stdbool.h>
#include <stdlib.h>
#include <inttypes.h>
#include <string.h>
#include <stdio.h>
#include "memory.h"

typedef enum dtypes {
    DTYPE_F32,
    DTYPE_COUNT
} dtypes;

typedef struct Storage {
    char *ptr;
    size_t nbytes;
    int64_t refcount; 
}Storage;


typedef struct array {
    Storage *storage;

    dtypes type_obj;

    uint64_t *shape;
    int64_t *stride;

    uint64_t size;
    uint64_t ndim;
    
    size_t elesize_in_bytes;
    bool owns_data;
    char *data;
} array;


size_t   dtypes_sizeof_type(dtypes type);

array   *array_create_array(Arena *arena, dtypes type, uint64_t ndim, uint64_t *shape);
array   *array_add_data(Arena *arena, array *arr, void *data);
array   *array_add_buffer(Arena *arena, array *arr);

array   *array_set_shape(array *arr, uint64_t *shape);
array   *array_set_stride(array *arr, int64_t *stride);
array   *array_set_ndim(array *arr, uint64_t ndim);
array   *array_set_size(array *arr, uint64_t size);
array   *array_set_elesize(array *arr, size_t elesize);

uint64_t *array_get_shape(array *arr);
int64_t  *array_get_stride(array *arr);
uint64_t  array_get_ndim(array *arr);
uint64_t  array_get_size(array *arr);
size_t    array_get_elesize(array *arr);
dtypes    array_get_dtype(array *arr);

array   *array_free_array(array *arr);

int64_t *array_calc_stride(Arena *arena, uint64_t ndim, uint64_t *shape, size_t dtype_size);

#endif // ARRAY_H