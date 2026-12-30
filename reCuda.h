#ifndef RECUDA_H
#define RECUDA_H

#ifdef __cplusplus
extern "C" {
#endif

void vector_add(float *a, float *b, float *out, int n);

#ifdef __cplusplus
}
#endif

#endif