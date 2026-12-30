#include "utils.h"

// These were written by chat
char *array_shape_to_string(array *arr) {
    if (!arr || !arr->shape) {
        return NULL;
    }

    size_t capacity = arr->ndim * 32 + 3;
    char *result = malloc(capacity);

    if (!result) {
        return NULL;
    }

    size_t pos = 0;
    pos += snprintf(result + pos, capacity - pos, "[");

    for (uint64_t i = 0; i < arr->ndim; i++) {
        pos += snprintf(
            result + pos,
            capacity - pos,
            "%s%llu",
            i == 0 ? "" : ", ",
            (unsigned long long)arr->shape[i]
        );
    }

    snprintf(result + pos, capacity - pos, "]");

    return result;
}

char *array_data_to_string(array *arr) {
    if (!arr || !arr->storage || !arr->storage->mem_ptr) {
        return NULL;
    }

    void *cpu_data = array_data_to_cpu(arr);
    if (!cpu_data) {
        return NULL;
    }

    size_t capacity = arr->size * 32 + 3;
    char *result = malloc(capacity);

    if (!result) {
        free(cpu_data);
        return NULL;
    }

    size_t pos = 0;

    pos += snprintf(result + pos, capacity - pos, "[");

    switch (array_get_dtype(arr)) {
        case DTYPE_F32: {
            float *data = (float *)cpu_data;

            for (uint64_t i = 0; i < arr->size; i++) {
                pos += snprintf(
                    result + pos,
                    capacity - pos,
                    "%s%.6g",
                    i == 0 ? "" : ", ",
                    data[i]
                );
            }

            break;
        }

        default:
            free(cpu_data);
            free(result);
            return NULL;
    }

    snprintf(result + pos, capacity - pos, "]");

    free(cpu_data);

    return result;
}

char *append_shape_or_data_string(char *dest, const char *src) {
    if (!dest || !src) {
        return dest;
    }

    size_t dest_len = strlen(dest);
    size_t src_len = strlen(src);

    // Allocate enough space for the new string
    char *new_dest = realloc(dest, dest_len + src_len + 3);

    if (!new_dest) {
        return dest;
    }

    // Insert comma if destination already contains elements
    if (dest_len > 2) {
        new_dest[dest_len - 1] = ',';
        new_dest[dest_len] = ' ';
        strcpy(new_dest + dest_len + 1, src);
        new_dest[dest_len + src_len + 1] = ']';
        new_dest[dest_len + src_len + 2] = '\0';
    } else {
        // Insert first element
        strcpy(new_dest + dest_len - 1, src);
        new_dest[dest_len + src_len - 1] = ']';
        new_dest[dest_len + src_len] = '\0';
    }

    return new_dest;
}
