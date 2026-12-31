/*
 * Buffer layout integration tests
 *
 * Reads the values of Rust arrays in place through the C layout of `Buffer`.
 *
 * Compiled to a static archive by build.rs.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct SharedBuffer {
    const uint8_t *ptr;
    size_t len;
    void *data;
    const void *vtable;
} SharedBuffer;

/* The pointer and length are in the same position for every type of storage. */
typedef struct Buffer {
    uint8_t storage;
    union {
        struct { const void *ptr; size_t len; } values;
        struct { void *ptr; size_t len; size_t cap; } owned;
        struct { const void *ptr; size_t len; SharedBuffer owner; } shared;
        struct { void *ptr; size_t len; } unsafe_mut;
    };
} Buffer;

/* The null mask is omitted, as its layout is not C-ABI compatible. */
typedef struct IntegerArray {
    Buffer data;
} IntegerArray;

typedef struct StringArray {
    Buffer offsets;
    Buffer data;
} StringArray;

/* Array sizes on the Rust side, including the null mask. */
#define INTEGER_ARRAY_SIZE 128
#define STRING_ARRAY_SIZE 192

/* Returns 1 when the size, storage, length and values all match. */
int c_integer_check(const IntegerArray *array, size_t rust_size, uint8_t storage,
                    const int64_t *expected, size_t expected_len) {
    if (rust_size != INTEGER_ARRAY_SIZE) return 0;
    if (array->data.storage != storage) return 0;
    if (array->data.values.ptr == NULL) return 0;
    if (array->data.values.len != expected_len) return 0;
    const int64_t *values = array->data.values.ptr;
    for (size_t i = 0; i < expected_len; i++) {
        if (values[i] != expected[i]) return 0;
    }
    return 1;
}

/* Returns 1 when the size, storage and the text of the row all match. */
int c_string_check(const StringArray *array, size_t rust_size, uint8_t storage,
                   size_t row, const uint8_t *expected, size_t expected_len) {
    if (rust_size != STRING_ARRAY_SIZE) return 0;
    if (array->offsets.storage != storage || array->data.storage != storage) return 0;
    const uint32_t *offsets = array->offsets.values.ptr;
    const uint8_t *text = array->data.values.ptr;
    if (offsets[row + 1] - offsets[row] != expected_len) return 0;
    if (offsets[row + 1] > array->data.values.len) return 0;
    return memcmp(text + offsets[row], expected, expected_len) == 0;
}
