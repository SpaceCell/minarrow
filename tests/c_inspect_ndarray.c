/*
 * Matrix and NdArray layout integration tests
 *
 * Reads the values, shape, strides and name of a Rust `Matrix` and `NdArray`.
 *
 * Compiled to a static archive by build.rs.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* The size of the largest storage type is seven words. The pointer and length are
 * in the same place for every type of storage. */
typedef struct Buffer {
    uint8_t storage;
    const double *ptr;
    size_t len;
    size_t rest[4];
} Buffer;

/* The contents of an `Arc` follow its two reference counts. */
typedef struct ArcBuffer {
    size_t strong;
    size_t weak;
    Buffer buffer;
} ArcBuffer;

/* The pointer is null when there is no name. */
typedef struct Name {
    const uint8_t *ptr;
    size_t len;
    size_t cap;
} Name;

typedef struct Matrix {
    size_t n_rows;
    size_t n_cols;
    size_t stride;
    const ArcBuffer *data;
    Name name;
} Matrix;

/* Matrix size on the Rust side, where it is aligned to 64 bytes. */
#define MATRIX_SIZE 64

typedef struct SizeList {
    const size_t *ptr;
    size_t len;
    size_t cap;
} SizeList;

/* `rank` is 0 when the shape and strides are lists. */
typedef struct NdDims {
    uint8_t rank;
    union {
        struct { size_t shape[1]; size_t strides[1]; } d1;
        struct { size_t shape[2]; size_t strides[2]; } d2;
        struct { size_t shape[3]; size_t strides[3]; } d3;
        struct { size_t shape[4]; size_t strides[4]; } d4;
        struct { size_t shape[5]; size_t strides[5]; } d5;
        struct { SizeList shape; SizeList strides; } dn;
    };
} NdDims;

typedef struct NdArray {
    const ArcBuffer *data;
    NdDims dims;
    Name name;
} NdArray;

#define MAX_RANK 8

static int name_matches(const Name *name, const uint8_t *expected, size_t expected_len) {
    if (expected == NULL) return name->ptr == NULL;
    if (name->ptr == NULL || name->len != expected_len) return 0;
    return memcmp(name->ptr, expected, expected_len) == 0;
}

/* Returns 1 when the size, dimensions, stride, name and values all match. The
 * expected values are in column order, without padding. */
int c_matrix_check(const Matrix *matrix, size_t rust_size,
                   size_t n_rows, size_t n_cols, size_t stride,
                   const uint8_t *name, size_t name_len,
                   const double *expected) {
    if (rust_size != MATRIX_SIZE) return 0;
    if (matrix->n_rows != n_rows || matrix->n_cols != n_cols) return 0;
    if (matrix->stride != stride) return 0;
    if (!name_matches(&matrix->name, name, name_len)) return 0;
    if (matrix->data->buffer.len < stride * n_cols) return 0;
    const double *values = matrix->data->buffer.ptr;
    for (size_t col = 0; col < n_cols; col++) {
        for (size_t row = 0; row < n_rows; row++) {
            if (values[col * stride + row] != expected[col * n_rows + row]) return 0;
        }
    }
    return 1;
}

/* Returns 1 when the size, shape, strides, name and values all match. The expected
 * values are in logical order, with the first axis changing fastest. */
int c_ndarray_check(const NdArray *array, size_t rust_size,
                    size_t rank, const size_t *expected_shape, const size_t *expected_strides,
                    const uint8_t *name, size_t name_len,
                    const double *expected, size_t expected_len) {
    if (rust_size != sizeof(NdArray) || rank > MAX_RANK) return 0;
    if (!name_matches(&array->name, name, name_len)) return 0;

    const NdDims *dims = &array->dims;
    const size_t *shape;
    const size_t *strides;
    switch (dims->rank) {
        case 1: shape = dims->d1.shape; strides = dims->d1.strides; break;
        case 2: shape = dims->d2.shape; strides = dims->d2.strides; break;
        case 3: shape = dims->d3.shape; strides = dims->d3.strides; break;
        case 4: shape = dims->d4.shape; strides = dims->d4.strides; break;
        case 5: shape = dims->d5.shape; strides = dims->d5.strides; break;
        case 0:
            if (dims->dn.shape.len != rank || dims->dn.strides.len != rank) return 0;
            shape = dims->dn.shape.ptr;
            strides = dims->dn.strides.ptr;
            break;
        default: return 0;
    }
    if (dims->rank != 0 && dims->rank != rank) return 0;
    for (size_t d = 0; d < rank; d++) {
        if (shape[d] != expected_shape[d] || strides[d] != expected_strides[d]) return 0;
    }

    const double *values = array->data->buffer.ptr;
    size_t index[MAX_RANK] = {0};
    for (size_t i = 0; i < expected_len; i++) {
        size_t offset = 0;
        for (size_t d = 0; d < rank; d++) offset += index[d] * strides[d];
        if (offset >= array->data->buffer.len) return 0;
        if (values[offset] != expected[i]) return 0;
        for (size_t d = 0; d < rank; d++) {
            if (++index[d] < shape[d]) break;
            index[d] = 0;
        }
    }
    return 1;
}
