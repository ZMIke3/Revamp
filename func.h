#ifndef FUNC_H
#define FUNC_H

#include "array.h"
#include "mem.h"
#include "ops.h"


/*

1. How to unify unstrided access and kernels

*/

// Creation

array *array_eye(gpuArena *arena, uint64_t *shape, uint64_t ndim);
array *array_zeros(gpuArena *arena, uint64_t *shape, uint64_t ndim);
array *array_ones(gpuArena *arena, uint64_t *shape, uint64_t ndim);


// Elementwise

array *array_add_mul(gpuArena *arena, array *a, array *b);
array *array_sub(gpuArena *arena, array *a, array *b);
array *array_div(gpuArena *arena, array *a, array *b);


// Linear Algebra 

array *array_matmul(gpuArena *arena, array *a, array *b);


// Reductions

array *array_sum(gpuArena *arena, array *a, uint64_t *shape, uint64_t ndim, uint64_t axis);
array *array_max(gpuArena *arena, array *a, uint64_t *shape, uint64_t ndim, uint64_t axis);
array *array_min(gpuArena *arena, array *a, uint64_t *shape, uint64_t ndim, uint64_t axis);





#endif // FUNC_H