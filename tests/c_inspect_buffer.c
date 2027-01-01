/*
 * Buffer layout integration tests
 *
 * Reads the values of Rust arrays.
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

typedef struct Bitmask {
    _Alignas(64) Buffer bits;
    size_t len;
} Bitmask;

/* The length of the null mask is zero when there is no null mask. Float arrays share this
 * layout. */
typedef struct IntegerArray {
    _Alignas(64) Buffer data;
    Bitmask null_mask;
} IntegerArray;

typedef struct DecimalArray {
    _Alignas(64) Buffer data;
    uint8_t precision;
    int8_t scale;
    Bitmask null_mask;
} DecimalArray;

typedef struct StringArray {
    _Alignas(64) Buffer offsets;
    Buffer data;
    Bitmask null_mask;
} StringArray;

/* The temporal type is four words, and is not read here. */
typedef struct DatetimeArray {
    _Alignas(64) Buffer data;
    size_t dtype[4];
    Bitmask null_mask;
} DatetimeArray;

typedef struct BooleanArray {
    Bitmask data;
    size_t len;
    Bitmask null_mask;
} BooleanArray;

/* Array sizes on the Rust side, including the null mask. They are multiples of 64 bytes, and
 * the two buffers of a string array fit in one with 32-bit pointers. */
#define INTEGER_ARRAY_SIZE 128
#define STRING_ARRAY_SIZE (sizeof(void *) == 8 ? 192 : 128)

_Static_assert(sizeof(IntegerArray) == INTEGER_ARRAY_SIZE, "IntegerArray size");
_Static_assert(sizeof(StringArray) == STRING_ARRAY_SIZE, "StringArray size");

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

/* Returns 1 when the length and bits of the null mask match. */
static int null_mask_matches(const Bitmask *mask, const uint8_t *expected, size_t expected_len) {
    if (mask->len != expected_len) return 0;
    const uint8_t *bits = mask->bits.values.ptr;
    for (size_t i = 0; i < expected_len; i++) {
        if (((bits[i / 8] >> (i % 8)) & 1) != expected[i]) return 0;
    }
    return 1;
}

int c_integer_null_mask(const IntegerArray *array, const uint8_t *expected, size_t len) {
    return null_mask_matches(&array->null_mask, expected, len);
}

int c_decimal_null_mask(const DecimalArray *array, const uint8_t *expected, size_t len) {
    return null_mask_matches(&array->null_mask, expected, len);
}

int c_string_null_mask(const StringArray *array, const uint8_t *expected, size_t len) {
    return null_mask_matches(&array->null_mask, expected, len);
}

int c_datetime_null_mask(const DatetimeArray *array, const uint8_t *expected, size_t len) {
    return null_mask_matches(&array->null_mask, expected, len);
}

int c_boolean_null_mask(const BooleanArray *array, const uint8_t *expected, size_t len) {
    return null_mask_matches(&array->null_mask, expected, len);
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
