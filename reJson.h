#ifndef REJSON
#define REJSON
#include <string.h>
#include <stdlib.h>
#include <stdio.h>


void write_open_brace(FILE *file);
void write_open_bracket(FILE *file);

void write_string(FILE *file, char * str);
void write_content(FILE *file, char *key, char *value, char *inputs, char *shapes, char *outputs);
void write_key_value_value_string(FILE *file, char *key, char *value);
void write_key_value_value_not_string(FILE *file, char *key, char *value);

void write_close_brace(FILE *file);
void write_close_bracket(FILE *file);


#endif // REJSON