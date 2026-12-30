#include "func.h"



// Elementwise

array *array_add_mul(gpuArena *arena, array *a, array *b) {

    opsctx *ctx = opsctx_create();

    opsctx_add_input(ctx, a);

    opsctx_add_input(ctx, b);

    opsctx_build(ctx);

    opsctx_dispatch(ctx);

    opsctx_free(ctx);

    return ctx->output;

}
