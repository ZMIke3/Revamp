#include "array.h"


size_t dtypes_sizeof_type(dtypes type) {
    switch (type) {
        case DTYPE_F32: return sizeof(float);
        default:
            printf("dtypes_sizeof_type: no such dtype %d\n", (int)type);
            return 0;
    }
}

int64_t *array_calc_stride(Arena *arena, uint64_t ndim, uint64_t *shape, size_t dtype_size) {
    if (!arena || !shape || ndim == 0) {
        printf("array_calc_stride: shape is NULL or ndim == 0\n");
        return NULL;
    }

    int64_t *stride = (int64_t *) arena_allocate(arena, ndim * sizeof(int64_t));
    if (!stride) {
        printf("array_calc_stride: arena failed to allocate %zu bytes\n", ndim * sizeof(int64_t));
        return NULL;
    }

    stride[ndim - 1] = (int64_t) dtype_size;
    for (int64_t i = (int64_t) ndim - 2; i >= 0; i--) {
        stride[i] = stride[i + 1] * (int64_t) shape[i + 1];
    }
    return stride;
}

array *array_create_array(Arena *arena, dtypes type, uint64_t ndim, uint64_t *shape) {
    if (!arena) {
        printf("array_create_array: arena is NULL\n");
        return NULL;
    }
    if (ndim > 0 && !shape) {
        printf("array_create_array: shape is NULL with ndim = %" PRIu64 "\n", ndim);
        return NULL;
    }

    size_t dtype_size = dtypes_sizeof_type(type);
    if (dtype_size == 0) {
        printf("array_create_array: dtypes_sizeof_type failed\n");
        return NULL;
    }

    array *out = (array *) arena_allocate(arena, sizeof(array));
    if (!out) {
        printf("array_create_array: arena failed to allocate %zu bytes for array\n", sizeof(array));
        return NULL;
    }

    out->shape  = NULL;
    out->stride = NULL;
    out->size   = 1;

    if (ndim > 0) {
        out->shape = (uint64_t *) arena_allocate(arena, sizeof(uint64_t) * ndim);
        if (!out->shape) {
            printf("array_create_array: arena failed to allocate %zu bytes for shape\n", sizeof(uint64_t) * ndim);
            return NULL;
        }
        memcpy(out->shape, shape, sizeof(uint64_t) * ndim);

        out->stride = array_calc_stride(arena, ndim, shape, dtype_size);
        if (!out->stride) {
            printf("array_create_array: array_calc_stride failed\n");
            return NULL;
        }

        for (uint64_t dim = 0; dim < ndim; dim++) {
            out->size *= shape[dim];
        }
    }

    out->type_obj = type;
    out->ndim = ndim;
    out->elesize_in_bytes = dtype_size;
    out->owns_data = false;
    out->data = NULL;

    return out;
}

array *array_add_buffer(Arena *arena, array *arr) {
    if (!arena || !arr) {
        printf("array_add_buffer: arena or array is NULL\n");
        return NULL;
    }

    size_t total_bytes = arr->elesize_in_bytes * arr->size;
    if (total_bytes == 0) {
        printf("array_add_buffer: array has 0 bytes of data (size or elesize is 0)\n");
        return NULL;
    }

    arr->data = (char *) arena_callocate(arena, total_bytes);
    if (!arr->data) {
        printf("array_add_buffer: arena failed to allocate %zu bytes for data\n", total_bytes);
        return NULL;
    }
    arr->owns_data = true;
    return arr;
}

array *array_add_data(Arena *arena, array *arr, void *data) {
    if (!data) {
        printf("array_add_data: data is NULL\n");
        return NULL;
    }
    if (!array_add_buffer(arena, arr)) {
        printf("array_add_data: array_add_buffer failed\n");
        return NULL;
    }
    memcpy(arr->data, data, arr->elesize_in_bytes * arr->size);
    return arr;
}


/* ---------- setters: return the array (for chaining) or NULL ---------- */

array *array_set_shape(array *arr, uint64_t *shape) {
    if (!arr || !shape) {
        printf("array_set_shape: array or shape is NULL\n");
        return NULL;
    }
    arr->shape = shape;
    return arr;
}

array *array_set_stride(array *arr, int64_t *stride) {
    if (!arr || !stride) {
        printf("array_set_stride: array or stride is NULL\n");
        return NULL;
    }
    arr->stride = stride;
    return arr;
}

array *array_set_ndim(array *arr, uint64_t ndim) {
    if (!arr) {
        printf("array_set_ndim: array is NULL\n");
        return NULL;
    }
    arr->ndim = ndim;
    return arr;
}

array *array_set_size(array *arr, uint64_t size) {
    if (!arr || size == 0) {
        printf("array_set_size: array is NULL or size == 0\n");
        return NULL;
    }
    arr->size = size;
    return arr;
}

array *array_set_elesize(array *arr, size_t elesize) {
    if (!arr || elesize == 0) {
        printf("array_set_elesize: array is NULL or elesize == 0\n");
        return NULL;
    }
    arr->elesize_in_bytes = elesize;
    return arr;
}

/* ---------- getters: ---------- */

uint64_t *array_get_shape(array *arr) {
    if (!arr) {
        printf("array_get_shape: array is NULL\n");
        return NULL;
    }
    return arr->shape;
}

int64_t *array_get_stride(array *arr) {
    if (!arr) {
        printf("array_get_stride: array is NULL\n");
        return NULL;
    }
    return arr->stride;
}

uint64_t array_get_ndim(array *arr) {
    if (!arr) {
        printf("array_get_ndim: array is NULL\n");
        return 0;
    }
    return arr->ndim;
}

uint64_t array_get_size(array *arr) {
    if (!arr) {
        printf("array_get_size: array is NULL\n");
        return 0;
    }
    return arr->size;
}

size_t array_get_elesize(array *arr) {
    if (!arr) {
        printf("array_get_elesize: array is NULL\n");
        return 0;
    }
    return arr->elesize_in_bytes;
}

dtypes array_get_dtype(array *arr) {
    if (!arr) {
        printf("array_get_dtype: array is NULL\n");
        return DTYPE_COUNT;
    }
    return arr->type_obj;
}

array *array_free_array(array *arr) {
    if (!arr) {
        printf("array_free_array: array is NULL\n");
        return NULL;
    }
    arr->shape     = NULL;
    arr->stride    = NULL;
    arr->data      = NULL;
    arr->owns_data = false;
    arr->size      = 0;
    arr->ndim      = 0;
    return arr;
}