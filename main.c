#include <stdlib.h>
#include <inttypes.h>
#include <string.h>
#include <stdio.h>

void print_shape(uint64_t *shape, uint64_t ndim) {
    for (int i = 0; i < ndim; i++) {
        printf("%llu ", shape[i]);
    }
    printf("\n");

}

void set_1(uint64_t *shape, uint64_t ndim) {
    for (int i = 0; i < ndim; i++) {
        shape[i] = 1;
    }
}

uint64_t *broadcast(uint64_t **shapes, uint64_t *ndims, uint64_t *broadcast_shape, int numin, uint64_t max_dim) {

    for (int i = 0; i < numin; i++) {

        int offset = max_dim - ndims[i];

        for (int j = ndims[i] - 1; j >= 0; j--) {

            if (shapes[i][j] == 1) continue;
            
            if (shapes[i][j] == broadcast_shape[j + offset] || broadcast_shape[j + offset] == 1 || shapes[i][j] == 1) {
                broadcast_shape[j + offset] = shapes[i][j];
            } else {
                printf("Failed. i_idx: %i j_idx: %i, broadcast_idx: %i, shape_value: %i, broadcast_value: %i\n", i, j, j + offset, shapes[i][j], broadcast_shape[j + offset]);
                break;
            }

        }

    }

    return broadcast_shape;

}

int main () {

    uint64_t ndim = 4;
    uint64_t ndims[2] = {4, 3};

    uint64_t **shapes = malloc(2 * sizeof(uint64_t*));
    shapes[0] = (uint64_t *) malloc(sizeof(uint64_t) * ndims[0]);
    shapes[1] = (uint64_t *) malloc(sizeof(uint64_t) * ndims[1]);

    shapes[0][0] = 1;
    shapes[0][1] = 2;
    shapes[0][2] = 3;
    shapes[0][3] = 3;


    shapes[1][0] = 2;
    shapes[1][1] = 1;
    shapes[1][2] = 3;


    uint64_t *broadcast_shape = (uint64_t *) calloc(ndim, sizeof(uint64_t));

    set_1(broadcast_shape, ndim);

    broadcast(shapes, ndims, broadcast_shape, 2, ndim);

    print_shape(broadcast_shape, ndim);



}


int main2 () {

    uint64_t ndim = 4;
    uint64_t ndims[2] = {4, 3};

    uint64_t **shapes = malloc(2 * sizeof(uint64_t*));
    shapes[0] = (uint64_t *) malloc(sizeof(uint64_t) * ndims[0]);
    shapes[1] = (uint64_t *) malloc(sizeof(uint64_t) * ndims[1]);

    shapes[0][0] = 1;
    shapes[0][1] = 2;
    shapes[0][2] = 3;
    shapes[0][3] = 3;


    shapes[1][0] = 2;
    shapes[1][1] = 1;
    shapes[1][2] = 3;


    uint64_t *broadcast_shape = (uint64_t *) calloc(ndim, sizeof(uint64_t));

    set_1(broadcast_shape, ndim);

   for (int i = 0; i < 2; i++) {

        if (ndims[i] == ndim) {
            
            for (int j = ndim - 1; j >= 0; j--) {

                if (shapes[i][j] == broadcast_shape[j] || broadcast_shape[j] == 1) {
                    // if (shapes[i][j] == 0) {
                    //     printf("Shape: i_idx: %i j_idx: %i shape_value: %i, broadcast_value: %i\n", i, j, shapes[i][j]);
                    // }
                    broadcast_shape[j] = shapes[i][j];

                } else if (shapes[i][j] == 1) {
                    continue;
                } else {
                    printf("Failed. i_idx: %i j_idx: %i shape_value: %i, broadcast_value: %i", i, j, shapes[i][j], broadcast_shape[j]);
                    printf("\n");
                }
            }
            printf("==\n");
            print_shape(broadcast_shape, ndim);
        } else {
            printf("!=\n");

            int n_dim = ndim - ndims[i]; // 4 - 3 = 1
            int dim = ndim - n_dim; // 4 - 1 = 3
            // {1, 2, 3, 3}
            //    {2, 1, 3}
            //  {1, 2, 3, 3}
            for (int j = n_dim; j >= 0; j--) {
                if (shapes[i][j] == broadcast_shape[dim] || broadcast_shape[dim] == 1) {
                    printf("Success. i_idx: %i j_idx: %i dim: %i shape_value: %i, broadcast_value: %i\n", i, j, dim, shapes[i][j], broadcast_shape[dim]);
                    broadcast_shape[dim] = shapes[i][j];
                } else if (shapes[i][j] == 1) {
                    dim--;
                    continue;
                } else {
                    printf("Failed. i_idx: %i j_idx: %i dim: %i shape_value: %i, broadcast_value: %i", i, j, dim, shapes[i][j], broadcast_shape[dim]);
                    printf("\n");
                }
                printf("j:%i n_dim: %i dim: %i\n", j, n_dim, dim);
                dim--;

            }
            print_shape(broadcast_shape, ndim);

        }
   }

}

