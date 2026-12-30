#include "reJson.h"
#include "utils.h"

int main () {

    FILE *file = fopen("test.json", "w");

    char *key = "operation";
    char *value = "add";
    char *shapes = "[[2, 2], [2, 2]]";
    char *inputs = "[[1, 2, 3, 4], [4, 5, 6, 7]]";
    char *outputs = "[5, 7, 9, 11]";

    write_open_brace(file);
    write_key_value_value_not_string(file, key, "[");
    write_content(file, key, value, inputs, shapes, outputs);
    write_close_bracket(file);
    write_close_brace(file);



}