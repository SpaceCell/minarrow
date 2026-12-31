/*
 * Array layout integration tests
 *
 * Reads the variant numbers of a Rust `Array` in place through its C layout.
 *
 * Compiled to a static archive by build.rs.
 */
#include <stddef.h>
#include <stdint.h>

/* The numeric, text and temporal arrays all share this layout. */
typedef struct InnerArray {
    _Alignas(64) uint8_t number;
    const void *array;
} InnerArray;

typedef struct Array {
    _Alignas(64) uint8_t number;
    union {
        InnerArray inner;
        const void *boolean;
    } value;
} Array;

_Static_assert(sizeof(InnerArray) == 64, "InnerArray size");
_Static_assert(sizeof(Array) == 128, "Array size");

/* Returns the variant number of the `Array`. */
uint8_t c_array_number(const Array *array) { return array->number; }

/* Returns the variant number of the numeric, text or temporal array inside. */
uint8_t c_inner_array_number(const Array *array) {
    return array->value.inner.number;
}
