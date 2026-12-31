#include "array.h"


size_t dtypes_sizeof_type(dtypes type) {
    switch (type) {
        case DTYPE_F32: return sizeof(float);
        default:
            printf("dtypes_sizeof_type: no such dtype %d\n", (int)type);
            return 0;
    }
}

int64_t *array_calc_stride(uint64_t ndim, uint64_t *shape, size_t dtype_size) {
    if (!shape || ndim == 0) {
        printf("array_calc_stride: shape is NULL or ndim == 0\n");
        return NULL;
    }

    int64_t *stride = (int64_t *) malloc(ndim * sizeof(int64_t));

    if (!stride) {
        printf("array_calc_stride: failed to malloc %zu bytes\n", ndim * sizeof(int64_t));
        return NULL;
    }

    stride[ndim - 1] = (int64_t) dtype_size;
    for (int64_t i = (int64_t) ndim - 2; i >= 0; i--) {
        stride[i] = stride[i + 1] * (int64_t) shape[i + 1];
    }
    return stride;
}

// Putting this on hold

int64_t array_calc_view_offset(int64_t parent_offset, uint64_t view_ndim, uint64_t *parent_shape, int64_t *parent_strides) {
    if (parent_offset < 0) {
        printf("array_calc_offset: parent_offset cannot be < 0\n");
        return -1;
    }

    if (!parent_shape) {
        printf("array_calc_offset: uint64_t * shape ptr is NULL\n");
        return -1;
    }

    if (!parent_strides) {
        printf("array_calc_offset: int64_t * strides ptr is NULL\n");
        return -1;
    }


}

/* ---------- array setters: return the array (for chaining) or NULL ---------- */

array *array_set_shape(array *arr, uint64_t *shape) {
    if (!arr || arr->shape || !shape) {
        printf("array_set_shape: array * or shape * or arr->shape * is NULL\n");
        return NULL;
    }
    free(arr->shape);
    arr->shape = shape;
    return arr;
}

array *array_set_stride(array *arr, int64_t *stride) {
    if (!arr || arr->stride || !stride) {
        printf("array_set_stride: array * or stride * or arr->stride * is NULL\n");
        return NULL;
    }
    free(arr->stride);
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

/* ---------- array getters: ---------- */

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

int64_t array_get_data_refcount(array *arr) {
    if (!arr) {
        printf("array_free_array: array * is invalid\n");
        return -1;
    }

    if (!arr->storage) {
        printf("array_free_array: array * storage is NULL\n");
        return -1;
    }

    return arr->storage->refcount;
}

int64_t array_get_data_offset(array *arr) {
    if (!arr) {
        printf("array_free_array: array * is invalid\n");
        return -1;
    }

    if (!arr->storage) {
        printf("array_free_array: array * storage is NULL\n");
        return -1;
    }

    return arr->offset;
}

size_t array_get_sizein_bytes(array *arr) {
    if (!arr) {
        printf("array_free_array: array * is invalid\n");
        return -1;
    }

    if (!arr->storage) {
        printf("array_free_array: array * storage is NULL\n");
        return -1;
    }

    return arr->storage->nbytes;
}

dtypes array_get_dtype(array *arr) {
    if (!arr) {
        printf("array_get_dtype: array is NULL\n");
        return DTYPE_COUNT;
    }
    return arr->array_type;
}

Storage *array_get_storage(array *arr) {    
    if (!arr) {
        printf("array_free_array: array * is invalid\n");
        return NULL;
    }

    if (!arr->storage) {
        printf("array_free_array: array * storage is NULL\n");
        return NULL;
    }

    return arr->storage;

}

gpu_mem *array_get_gpu_mem(array *arr) {
    if (!arr) {
        printf("array_free_array: array * is invalid\n");
        return NULL;
    }

    if (!arr->storage) {
        printf("array_free_array: array * storage is NULL\n");
        return NULL;
    }

    if (!arr->storage->mem_ptr) {
        printf("array_free_array: array * gpu_mem is NULL\n");
        return NULL;
    }

    return arr->storage->mem_ptr;
}


/* ---------- array storage: ---------- */

void storage_retain(Storage *storage) {
    
    if (!storage) {
        printf("storage_retain: Storage * us invalid\n");
        return;
    }

    storage->refcount++;
}

void storage_release(Storage *storage, gpuArena *arena) {

    if (!arena) {
        printf("storage_release: gpuArena * is invalid\n");
        return;
    }
    
    if (!storage) {
        printf("storage_release: Storage * us invalid\n");
        return;
    }

    storage->refcount--;

    if (storage->refcount == 0) {
        gpuArena_deallocate(arena, storage->mem_ptr);
        free(storage);
    }
}



/* ---------- array core: ---------- */

array *array_create_array(dtypes type, uint64_t ndim, uint64_t *shape) {
    if (ndim > 0 && !shape) {
        printf("array_create_array: shape is NULL with ndim = %" PRIu64 "\n", ndim);
        return NULL;
    }

    size_t dtype_size = dtypes_sizeof_type(type);

    if (dtype_size == 0) {
        printf("array_create_array: dtypes_sizeof_type failed\n");
        return NULL;
    }

    array *out = (array *) malloc(sizeof(array));

    if (!out) {
        printf("array_create_array: arena failed to allocate %zu bytes for array\n", sizeof(array));
        return NULL;
    }

    out->shape  = NULL;
    out->stride = NULL;
    out->size   = 1;

    if (ndim > 0) {

        out->shape = (uint64_t *) malloc(sizeof(uint64_t) * ndim);

        if (!out->shape) {
            printf("array_create_array: arena failed to allocate %zu bytes for shape\n", sizeof(uint64_t) * ndim);
            return NULL;
        }

        memcpy(out->shape, shape, sizeof(uint64_t) * ndim);

        out->stride = array_calc_stride(ndim, shape, dtype_size);

        if (!out->stride) {
            printf("array_create_array: array_calc_stride failed\n");
            return NULL;
        }

        for (uint64_t dim = 0; dim < ndim; dim++) {
            out->size *= shape[dim];
        }
    }

    out->array_type = type;
    out->ndim = ndim;
    out->storage = NULL;
    out->is_view = false;
    out->offset = 0;

    return out;
}

array *array_create_view(array *arr, uint64_t ndim, uint64_t *shape) {
    if (!arr) {
        printf("array_free_array: array * is invalid\n");
        return NULL;
    }

    if (!arr->storage) {
        printf("array_free_array: array * storage is NULL\n");
        return NULL;
    }

    if (!arr->storage->mem_ptr) {
        printf("array_free_array: array * gpu_mem is NULL\n");
        return NULL;
    }

    if (!arr->storage->mem_ptr->data_ptr) {
        printf("array_free_array: array * data ptr is NULL\n");
        return NULL;
    }

    if (ndim <= 0) {
        printf("array_create_view: ndim must be > 0\n");
        return NULL;
    }

    if (!shape) {
        printf("array_create_view: uint64_t * shape ptr is NULL\n");
        return NULL;
    }

    array *view = array_create_array(array_get_dtype(arr), ndim, shape);

    Storage *storage = array_get_storage(arr);

    storage_retain(storage);

    view->storage = storage;

    view->arena = arr->arena;

    view->is_view = true;

    return view;


}

array *array_create_view_with_strides(array *arr, uint64_t ndim, uint64_t *shape, int64_t *strides) {
    if (!arr) {
        printf("array_free_array: array * is invalid\n");
        return NULL;
    }

    if (!arr->storage) {
        printf("array_free_array: array * storage is NULL\n");
        return NULL;
    }

    if (!arr->storage->mem_ptr) {
        printf("array_free_array: array * gpu_mem is NULL\n");
        return NULL;
    }

    if (!arr->storage->mem_ptr->data_ptr) {
        printf("array_free_array: array * data ptr is NULL\n");
        return NULL;
    }

    if (ndim <= 0) {
        printf("array_create_view: ndim must be > 0\n");
        return NULL;
    }

    if (!shape) {
        printf("array_create_view: uint64_t * shape ptr is NULL\n");
        return NULL;
    }

    if (!strides) {
        printf("array_create_view_with_strides: uint64_t * strides ptr is NULL\n");
        return NULL;
    }

    array *view = array_create_array(array_get_dtype(arr), ndim, shape);

    array_set_stride(view, strides);

    Storage *storage = array_get_storage(arr);

    storage_retain(storage);

    view->storage = storage;

    view->arena = arr->arena;

    view->is_view = true;

    return view;


}

array *array_add_buffer(gpuArena *arena, array *arr) {
    if (!arena || !arr) {
        printf("array_add_buffer: gpuArena * or array is NULL\n");
        return NULL;
    }

    size_t total_bytes = dtypes_sizeof_type(arr->array_type) * arr->size;

    if (total_bytes == 0) {
        printf("array_add_buffer: array has 0 bytes of data (size or elesize is 0)\n");
        return NULL;
    }

    Storage *storage = (Storage *) malloc(sizeof(Storage));

    storage->nbytes = total_bytes;
    storage->size = arr->size;
    storage->mem_ptr = gpuArena_allocate(arena, total_bytes);
    storage->refcount = 1;

    arr->storage = storage;
    arr->arena = arena;

    if (!storage->mem_ptr) {
        printf("array_add_buffer: arena failed to allocate %zu bytes for data\n", total_bytes);
        return NULL;
    }

    return arr;
}

array *array_add_data(gpuArena *arena, array *arr, void *data) {
    
    if (!arena || !arr) {
        printf("array_add_data: gpuArena * or array is NULL\n");
        return NULL;
    }

    if (!data) {
        printf("array_add_data: data is NULL\n");
        return NULL;
    }

    if (!array_add_buffer(arena, arr)) {
        printf("array_add_data: array_add_buffer failed\n");
        return NULL;
    }

    size_t dtypes_size = dtypes_sizeof_type(array_get_dtype(arr));
    
    if (cudaMemcpy(arr->storage->mem_ptr->data_ptr, data, dtypes_size * arr->size, cudaMemcpyHostToDevice) != cudaSuccess) {
        printf("array_add_data: failed to cudaMemcpy data to array buffer\n");
        return NULL;
    }

    return arr;
}

void *array_get_data_ptr(array *arr) {
    if (!arr) {
        printf("array_free_array: array * is invalid\n");
        return NULL;
    }

    if (!arr->storage) {
        printf("array_free_array: array * storage is NULL\n");
        return NULL;
    }

    if (!arr->storage->mem_ptr) {
        printf("array_free_array: array * gpu_mem is NULL\n");
        return NULL;
    }

    if (!arr->storage->mem_ptr->data_ptr) {
        printf("array_free_array: array * data ptr is NULL\n");
        return NULL;
    }

    void *data = ((uint8_t*)arr->storage->mem_ptr->data_ptr) + arr->offset;

    return data;
}

void *array_data_to_cpu(array *arr) {
    if (!arr) {
        printf("array_data_to_cpu: array * is invalid\n");
        return NULL;
    }

    if (!arr->storage) {
        printf("array_data_to_cpu: array * storage is NULL\n");
        return NULL;
    }

    if (!arr->storage->mem_ptr) {
        printf("array_data_to_cpu: array * gpu_mem is NULL\n");
        return NULL;
    }

    if (!arr->storage->mem_ptr->data_ptr) {
        printf("array_data_to_cpu: array * data ptr is NULL\n");
        return NULL;
    }

    size_t dtypes_size = dtypes_sizeof_type(array_get_dtype(arr));
    uint64_t size = array_get_size(arr);
    void *cpu_data = (void *) malloc(dtypes_size * size);

    if (!cpu_data) {
        printf("array_data_to_cpu: failed to allocate memory for data\n");
        return NULL;
    }

    if (cudaMemcpy(cpu_data, array_get_data_ptr(arr), dtypes_size * size, cudaMemcpyDeviceToHost) != cudaSuccess) {
        printf("array_data_to_cpu: failed to copy data from gpu to cpu\n");
        free(cpu_data);
        return NULL;
    }

    return cpu_data;


}

bool array_is_view(array *arr) {
    if (!arr) {
        printf("array_free_array: array * is invalid\n");
        return NULL;
    }

    return arr->is_view;
}

/* ----- array free ----- */

void array_free_array(gpuArena *arena, array *arr) {

    if (!arr) {
        printf("array_free_array: array is NULL\n");
        return;
    }

    arr->arena = NULL;
    storage_release(arr->storage, arena);
    free(arr->shape);
    free(arr->stride);
    free(arr);
}

void array_free_array_no_arena(array *arr) {

    if (!arr) {
        printf("array_free_array: array is NULL\n");
        return;
    }
    
    free(arr->shape);
    free(arr->stride);
    free(arr);
}


