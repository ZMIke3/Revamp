#include "reJson.h"


void write_open_brace(FILE *file) {
    if (!file) {
        printf("FILE * is invalid\n");
        return;
    }
    fprintf(file, "{\n");
}

void write_close_brace(FILE *file) {
    if (!file) {
        printf("FILE * is invalid\n");
        return;
    }
    fprintf(file, "}");
}

void write_open_bracket(FILE *file) {
    if (!file) {
        printf("FILE * is invalid\n");
        return;
    }
    fprintf(file, "[\n");
}

void write_close_bracket(FILE *file) {
    if (!file) {
        printf("FILE * is invalid\n");
        return;
    }
    fprintf(file, "]\n");
}

void write_key_value_value_string(FILE *file, char *key, char *value) {
    if (!file) {
        printf("FILE * is invalid\n");
        return;
    }
    fprintf(file, "\"%s\": \"%s\",\n", key, value);
}

void write_key_value_value_not_string(FILE *file, char *key, char *value) {
    if (!file) {
        printf("FILE * is invalid\n");
        return;
    }
    fprintf(file, "\"%s\":" "%s", key, value);
}

void write_comma(FILE *file) {
    if (!file) {
        printf("FILE * is invalid\n");
        return;
    }

    fprintf(file, ",");
}

void write_newline(FILE *file) {
    if (!file) {
        printf("FILE * is invalid\n");
        return;
    }

    fprintf(file, "\n");
}


void write_content(FILE *file, char *key, char *value, char *inputs, char *shapes, char *outputs) {
    if (!file) {
        printf("FILE * is invalid\n");
        return;
    }

    write_open_brace(file);
    write_key_value_value_string(file, key, value);
    write_key_value_value_not_string(file, "inputs", inputs);
    write_comma(file);
    write_newline(file);
    write_key_value_value_not_string(file, "shapes", shapes);
    write_comma(file);
    write_newline(file);
    write_key_value_value_not_string(file, "outputs", outputs);
    write_close_brace(file);
   // write_newline(file);
    
}

