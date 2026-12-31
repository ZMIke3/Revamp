#include "ops.h"

// Switch ops.c to cpu memory arena

bool opsctx_valid_opstype(opsctx_operation_type type) {

    if (type == OPSCTX_OP_TYPE_NONE || type < 0 || type > OPSCTX_OP_TYPE_END) {
        return false;
    }

    return true;
}

bool opsctx_valid_dtype(dtypes type) {

    if (type == DTYPE_COUNT || type < 0 || type > DTYPE_COUNT) {
        return false;
    }

    return true;
}

void opsctx_set_optype(opsctx *ctx, opsctx_operation_type type) {
    if (!ctx) {
        printf("opsctx_set_optype: opsctx * is NULL\n");
        return;
    }

    if (!opsctx_valid_opstype(type)) {
        printf("opsctx_set_optype: opsctx_operation_type is invalid\n");
        return;
    }

    ctx->optype = type;

}

void opsctx_broadcast_shape_elementwise(opsctx *ctx) {
    if (!ctx) {
        printf("opsctx_broadcast_shape_elementwise: opsctx * is NULL\n");
        return;
    }

    if (!ctx->inputs || ctx->numin == 0) {
        ctx->workflags = OPSCTX_LAST_FUNCTION_CALL_FAILED;
        printf("opsctx_broadcast_shape_elementwise: opsctx array ** or numin is invalid\n");
        return;
    }

    array **inputs = ctx->inputs;

    uint64_t broadcasted_ndim = 0;

    for (uint64_t i = 0; i < ctx->numin; i++) {

        if (!inputs[i]) {
            ctx->workflags = OPSCTX_LAST_FUNCTION_CALL_FAILED;
            printf("opsctx_broadcast_shape_elementwise: input array * is NULL\n");
            return;
        }

        if (inputs[i]->ndim > broadcasted_ndim) {
            broadcasted_ndim = inputs[i]->ndim;
        }
    }

    uint64_t *broadcast_shape = calloc(broadcasted_ndim, sizeof(uint64_t));

    if (!broadcast_shape && broadcasted_ndim > 0) {
        ctx->workflags = OPSCTX_LAST_FUNCTION_CALL_FAILED;
        printf("opsctx_broadcast_shape_elementwise: failed to allocate broadcast shape\n");
        return;
    }

    for (uint64_t i = 0; i < broadcasted_ndim; i++) {
        broadcast_shape[i] = 1;
    }

    for (uint64_t i = 0; i < ctx->numin; i++) {

        uint64_t *arr_shape = array_get_shape(inputs[i]);
        uint64_t arr_ndim = array_get_ndim(inputs[i]);

        if (!arr_shape && arr_ndim > 0) {
            ctx->workflags = OPSCTX_LAST_FUNCTION_CALL_FAILED;
            printf("opsctx_broadcast_shape_elementwise: input shape is NULL\n");
            free(broadcast_shape);
            return;
        }
        
        for (uint64_t j = arr_ndim - 1; j >= 0; j--) {

            uint64_t offset = broadcasted_ndim - arr_ndim;

            if (arr_shape[j] == 1) continue;

            if (arr_shape[j] == broadcast_shape[j + offset] || broadcast_shape[j + offset] == 1) {
                broadcast_shape[j + offset] = arr_shape[j];
            } else {
                ctx->workflags = OPSCTX_LAST_FUNCTION_CALL_FAILED;
                printf("opsctx_broadcast_shape_elementwise: Failed to broadcast array * %i with other inputs\n", i);
                free(broadcast_shape);
                return;
            }
        }
   }

   ctx->broadcasted_shape = broadcast_shape;
   ctx->broadcasted_ndim = broadcasted_ndim;
   ctx->workflags = OPSCTX_BROADCAST_SHAPE_ELEMENTWISE_SUCCESSFUL;
}

void opsctx_broadcast_strides_elementwise(opsctx *ctx) {
    if (!ctx) {
        printf("opsctx_broadcast_strides_elementwise: opsctx * is NULL\n");
        return;
    }

    if (!ctx->inputs || ctx->numin == 0) {
        ctx->workflags = OPSCTX_LAST_FUNCTION_CALL_FAILED;
        printf("opsctx_broadcast_strides_elementwise: opsctx array ** or numin is invalid\n");
        return;
    }

    array **inputs = ctx->inputs;

    uint64_t *final_shape = ctx->broadcasted_shape;
    uint64_t final_ndim = ctx->broadcasted_ndim;

    ctx->view_pos = (int *) malloc(sizeof(int) * ctx->numin);

    if (!ctx->view_pos) {
        ctx->workflags = OPSCTX_LAST_FUNCTION_CALL_FAILED;
        printf("opsctx_broadcast_strides_elementwise: failed to allocate memory for view_pos\n");
        return;
    }

    if (!final_shape || final_ndim <= 0) {
        ctx->workflags = OPSCTX_LAST_FUNCTION_CALL_FAILED;
        printf("opsctx_broadcast_strides_elementwise: opsctx broadcasted_shape * or broadcasted_ndim is NULL\n");
        return;
    }

    for (int i = 0; i < ctx->numin; i++) {

        uint64_t arr_dim = array_get_ndim(inputs[i]);
        int64_t *new_strides = (uint64_t *) malloc(final_ndim * sizeof(uint64_t));
        uint64_t *arr_shape = array_get_shape(inputs[i]);
        int64_t *arr_strides = array_get_stride(inputs[i]);
        uint64_t offset = final_ndim - arr_dim;

        for (int k = 0; k < final_ndim; k++) {
            new_strides[k] = 0;
        }

        for (uint64_t j = arr_dim - 1; j >= 0; j--) {

            if (arr_shape[j] == 1) {
                continue;
            }

            if (arr_shape[j] == final_shape[j + offset]) {
                new_strides[j + offset] = arr_strides[j];
            }          
            else {
                ctx->workflags = OPSCTX_LAST_FUNCTION_CALL_FAILED;
                printf("opsctx_broadcast_strides_elementwise: before calling function opsctx_broadcast_shape_elementwise should be called\n");
                return;
            }

        }

        ctx->inputs[i] = array_create_view_with_strides(inputs[i], final_ndim, final_shape, new_strides);
        ctx->view_pos[i] = true;


    }

    ctx->workflags = OPSCTX_BROADCAST_STRIDE_ELEMENTWISE_SUCCESSFUL;

}

void opsctx_broadcast(opsctx *ctx) {
    if (!ctx) {
        printf("opsctx_broadcast: opsctx * is NULL\n");
        return;
    }

    if (!ctx->inputs || ctx->numin == 0) {
        ctx->workflags = OPSCTX_LAST_FUNCTION_CALL_FAILED;
        printf("opsctx_broadcast: opsctx array ** or numin is invalid\n");
        return;
    }

    if (!opsctx_valid_opstype(ctx->optype)) {
        ctx->workflags = OPSCTX_LAST_FUNCTION_CALL_FAILED;
        printf("opsctx_broadcast: invalid optype\n");   
        return;   
    }

    if (ctx->optype == OPSCTX_OP_ELEMENTWISE) {
        opsctx_broadcast_shape_elementwise(ctx);

        if (ctx->workflags == OPSCTX_BROADCAST_SHAPE_ELEMENTWISE_SUCCESSFUL) {
            opsctx_broadcast_strides_elementwise(ctx);
        }

        if (ctx->workflags == OPSCTX_LAST_FUNCTION_CALL_FAILED) {
            printf("opsctx_broadcast: call to opsctx_broadcast_shape_elementwise or opsctx_broadcast_strides_elementwise failed\n");
            return;
        }
    }

}

dtypes opsctx_determine_output_type(opsctx *ctx) {
    return DTYPE_F32;
}

opsctx *opsctx_create() {
    opsctx *ctx = calloc(1, sizeof(opsctx));

    if (!ctx) {
        printf("opsctx_create: opsctx * is NULL\n");
        return NULL;
    }

    ctx->workflags = OPSCTX_NONE;
    return ctx;
}

opsctx *opsctx_add_input(opsctx *ctx, array *input) {

    if (!ctx || !input) {
        printf("opsctx_add_input: opsctx * or array * is NULL\n");
        return NULL;
    }

    array **inputs = realloc(ctx->inputs, (ctx->numin + 1) * sizeof(array *));

    if (!inputs) {
        printf("opsctx_add_input: array ** is NULL\n");
        return NULL;
    }

    ctx->inputs = inputs;
    ctx->inputs[ctx->numin] = input;
    ctx->numin++;

    return ctx;
}

array *opsctx_get_output(opsctx *ctx) {

    if (!ctx) {
        printf("opsctx_get_output: opsctx * is NULL\n");
        return NULL;
    }

    return ctx->output;
}

uint64_t opsctx_get_broadcasted_ndim(opsctx *ctx) {

    if (!ctx) {
        printf("opsctx_get_broadcasted_ndim: opsctx * is NULL\n");
        return -1;
    }

    return ctx->broadcasted_ndim;
}

void opsctx_build(opsctx *ctx) {

    if (!ctx) {
        printf("opsctx_broadcast: opsctx * is NULL\n");
        return;
    }

    opsctx_broadcast(ctx);

    if (ctx->workflags == OPSCTX_LAST_FUNCTION_CALL_FAILED) {
        printf("opsctx_broadcast: Broadcasting failed\n");
        return;
    }

    dtypes type = opsctx_determine_output_type(ctx);

    if (type == DTYPE_COUNT) {
        printf("opsctx_build: output array * type could not be determined\n");
        return;
    }

    array *output = array_create_array(type, ctx->broadcasted_ndim, ctx->broadcasted_shape);

    if (!output) {
        printf("opsctx_build: output array * is invalid\n");
        return;
    }

    ctx->output = output;

}

void *opsctx_get_broadcasted_shape(opsctx *ctx) {

    if (!ctx) {
        printf("opsctx_get_broadcasted_shape: opsctx * is NULL\n");
        return NULL;
    }

    return ctx->broadcasted_shape;
}

void *opsctx_get_broadcasted_strides(opsctx *ctx) {

    if (!ctx) {
        printf("opsctx_get_broadcasted_strides: opsctx * is NULL\n");
        return NULL;
    }

    return ctx->broadcasted_strides;
}

void opsctx_free(opsctx *ctx) {

    if (!ctx) {
        printf("opsctx_free: opsctx * is NULL\n");
        return;
    }

    if (ctx->view_pos != NULL) {
        for (uint64_t i = 0; i < ctx->numin; i++) {
            if (ctx->view_pos[i]) {
                array_free_array(ctx->inputs[i]->arena, ctx->inputs[i]);
            }
        }
    }



    free(ctx->inputs);
    free(ctx->view_pos);
    free(ctx->broadcasted_shape);
    free(ctx->broadcasted_strides);
    free(ctx);
}

