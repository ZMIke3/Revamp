#include "func.h"



// Elementwise

// Example function flow
array *array_add_mul(gpuArena *arena, array *a, array *b) {

    opsctx *ctx = opsctx_create();

    opsctx_add_input(ctx, a);

    opsctx_add_input(ctx, b);

    opsctx_set_optype(ctx, OPSCTX_OP_ELEMENTWISE);

    opsctx_build(ctx);

    opsctx_dispatch(ctx);

    array *output = ctx->output;

    opsctx_free(ctx);

    return output;

}
