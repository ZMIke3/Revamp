#ifndef OPS_H
#define OPS_H

#include "array.h"
#include "mem.h"

typedef enum {
    OPSCTX_NONE = 0,
    OPSCTX_BROADCAST_SHAPE_ELEMENTWISE_SUCCESSFUL,
    OPSCTX_BROADCAST_STRIDE_ELEMENTWISE_SUCCESSFUL,
    OPSCTX_LAST_FUNCTION_CALL_FAILED,
    OPSCTX_WF_END
}opsctx_working_flags;

typedef enum {
    OPSCTX_OP_TYPE_NONE = 0,
    OPSCTX_OP_ELEMENTWISE,
    OPSCTX_OP_TYPE_END
} opsctx_operation_type;


typedef struct opsctx{
    array *output;
    array **inputs;
    uint64_t *broadcasted_shape;
    uint64_t *broadcasted_strides;
    uint64_t broadcasted_ndim;
    uint64_t numin;
    opsctx_working_flags workflags;
    opsctx_operation_type optype;
    int *view_pos;
}opsctx;


opsctx *opsctx_create();

opsctx *opsctx_add_input(opsctx *ctx, array *input);

array *opsctx_get_output(opsctx *ctx);

uint64_t opsctx_get_broadcasted_ndim(opsctx *ctx);

void opsctx_build(opsctx *ctx);

void opsctx_dispatch(opsctx *ctx);

void opsctx_set_optype(opsctx *ctx);

void *opsctx_get_broadcasted_shape(opsctx *ctx);

void *opsctx_get_broadcasted_strides(opsctx *ctx);

void opsctx_free(opsctx *ctx);


#endif // OPS_H