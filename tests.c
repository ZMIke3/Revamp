#include <stdio.h>
#include <stdlib.h>
#include "mem.h"
#include "array.h"
#include "reJson.h"
#include "utils.h"
#include "reCuda.h"


#define RESULT_T(a) ((a) == 1 ? "PASSED" : "FAILED")
#define RESULT(b) (printf("%s\n", b));

float *gen_test_data(int count) {

    float *test_array = malloc(sizeof(float) * count);

    for (int i = 0; i < count; i++) {
        test_array[i] = i;
    }

    return test_array;
}

int gpuArena_getting_new_block_test() {
    gpuArena *arena = gpuArena_init();
    gpu_mem *mem_1 = gpuArena_allocate(arena, 3000);

  //  printf("mem_1 has %zu bytes allocated\n", mem_1->nbytes);

    gpuArena_deallocate(arena, mem_1);

  //  printf("Deallocated mem_1\n");

    gpu_mem *mem_2 = gpuArena_allocate(arena, 5000);

   // printf("mem_2 has %zu bytes allocated\n", mem_2->nbytes);

    if (mem_1 == mem_2) {
    //    printf("mem_1 * == mem_2 * memory was reused\n");
        gpuArena_deallocate(arena, mem_2);
        gpuArena_free(arena);
        return -1;
    } else{
    //    printf("mem_1 * != mem_2 * new memory was allocated\n");
        gpuArena_deallocate(arena, mem_2);
        gpuArena_free(arena);
        return 1;
    }


}

int gpuArena_reusing_block_test() {
    gpuArena *arena = gpuArena_init();

    gpu_mem *mem_1 = gpuArena_allocate(arena, 3000);

   // printf("mem_1 has %zu bytes allocated\n", mem_1->nbytes);

    gpuArena_deallocate(arena, mem_1);

   // printf("Deallocated mem_1\n");

    gpu_mem *mem_2 = gpuArena_allocate(arena, 3000);

   // printf("mem_2 has %zu bytes allocated\n", mem_2->nbytes);

    if (mem_1 == mem_2) {
    //    printf("mem_1 * == mem_2 * memory was reused\n");
        gpuArena_deallocate(arena, mem_2);
        gpuArena_free(arena);
        return 1;
    } else{
    //    printf("mem_1 * != mem_2 * new memory was allocated\n");
        gpuArena_deallocate(arena, mem_2);
        gpuArena_free(arena);
        return -1;
    }

}

int array_1d_creation_test() {

    array *test = array_create_array(DTYPE_F32, 1, (uint64_t[]){3});

    if (test) {
        array_free_array_no_arena(test);
        return 1;
    } else {
        array_free_array_no_arena(test);
        return -1;
    }
}

int array_2d_creation_test() {

    array *test = array_create_array(DTYPE_F32, 2, (uint64_t[]){2, 3});

    if (test) {
        array_free_array_no_arena(test);
        return 1;
    } else {
        array_free_array_no_arena(test);
        return -1;
    }
}

int array_3d_creation_test() {

    array *test = array_create_array(DTYPE_F32, 3, (uint64_t[]){1, 2, 3});
    
    if (test) {
        array_free_array_no_arena(test);
        return 1;
    } else {
        array_free_array_no_arena(test);
        return -1;
    }
}

int array_add_data_test() {
    
    array *test = array_create_array(DTYPE_F32, 3, (uint64_t[]){1, 2, 3});

    gpuArena *arena = gpuArena_init();
    
    if (!test) {
    //    printf("Failed to create test array\n");
        return -1;
    } 

    float *test_data = gen_test_data(6);

    test = array_add_data(arena, test, (void*)test_data);

    if (!test) {
       // printf("Failed to add data to test array\n");
        free(test_data);
        gpuArena_free(arena);
        return -1;
    } else {
        free(test_data);
        array_free_array(arena, test);
        gpuArena_free(arena);
        return 1;
    }

}

int pytorch_oracle_test() {
    FILE *file = fopen("test.json", "w"); 

    gpuArena *arena = gpuArena_init();

    array *test = array_create_array(DTYPE_F32, 3, (uint64_t[]){1, 2, 3});
    float *test_data = gen_test_data(6);
    test = array_add_data(arena, test, (void *)test_data);


    char *key = "function_test";
    char *key2 = "op";

    char *value = "add";
    char *shapes = malloc(3);
    char *inputs = malloc(3);
    strcpy(shapes, "[]");
    strcpy(inputs, "[]");

    shapes = append_shape_or_data_string(shapes, array_shape_to_string(test));
    shapes = append_shape_or_data_string(shapes, array_shape_to_string(test));
    shapes = append_shape_or_data_string(shapes, array_shape_to_string(test));
    inputs = append_shape_or_data_string(inputs, array_data_to_string(test));
    inputs = append_shape_or_data_string(inputs, array_data_to_string(test));




    // char *shapes = "[[2, 2], [2, 2]]";
    // char *inputs = "[[1, 2, 3, 4], [4, 5, 6, 7]]";
    char *outputs = "[5, 7, 9, 11]";


    write_open_brace(file);
    write_key_value_value_not_string(file, key, "[");
    write_content(file, key2, value, inputs, shapes, outputs);
    // write_content(file, key2, value, inputs, shapes, "null");
    write_close_bracket(file);
    write_close_brace(file);


    return 1;

}

int array_ops_test() {
    FILE *file = fopen("test.json", "w"); 

    gpuArena *arena = gpuArena_init();

    array *test = array_create_array(DTYPE_F32, 3, (uint64_t[]){1, 2, 3});
    array *test2 = array_create_array(DTYPE_F32, 3, (uint64_t[]){1, 2, 3});
    array *out = array_create_array(DTYPE_F32, 3, (uint64_t[]){1, 2, 3});


    float *test_data = gen_test_data(6);
    float *test_data2 = gen_test_data(6);

    test = array_add_data(arena, test, (void *)test_data);
    test2 = array_add_data(arena, test2, (void *)test_data2);
    out = array_add_buffer(arena, out);

    vector_add(array_get_data_ptr(test), array_get_data_ptr(test2), array_get_data_ptr(out), 6);


    char *key = "function_test";
    char *key2 = "op";

    char *value = "add";
    char *shapes = malloc(3);
    char *inputs = malloc(3);
    char *outputs = malloc(3);

    strcpy(shapes, "[]");
    strcpy(inputs, "[]");
    strcpy(outputs, "[]");

    shapes = append_shape_or_data_string(shapes, array_shape_to_string(test));
    shapes = append_shape_or_data_string(shapes, array_shape_to_string(test));
    shapes = append_shape_or_data_string(shapes, array_shape_to_string(test));
    inputs = append_shape_or_data_string(inputs, array_data_to_string(test));
    inputs = append_shape_or_data_string(inputs, array_data_to_string(test));
    outputs = append_shape_or_data_string(outputs, array_data_to_string(out));

    write_open_brace(file);
    write_key_value_value_not_string(file, key, "[");
    write_content(file, key2, value, inputs, shapes, outputs);
    write_close_bracket(file);
    write_close_brace(file);

}


int main(void) {

    printf("Testing GpuArena\n");

    printf("GpuArena Test 1: Reusing block of memory\n");
    RESULT(RESULT_T(gpuArena_reusing_block_test()));

    printf("GpuArena Test 2: Getting new block of memory\n");
    RESULT(RESULT_T(gpuArena_getting_new_block_test()));

    printf("Testing Array Creation\n");

    printf("Array Creation Test 1D\n");
    RESULT(RESULT_T(array_1d_creation_test()));

    printf("Array Creation Test 2D\n");
    RESULT(RESULT_T(array_2d_creation_test()));

    printf("Array Creation Test 3D\n");
    RESULT(RESULT_T(array_3d_creation_test()));

    printf("Array Add Data and Buffer Test\n");
    RESULT(RESULT_T(array_add_data_test()));


    array_ops_test();
    
  
}