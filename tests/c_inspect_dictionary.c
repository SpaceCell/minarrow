/*
 * Categorical dictionary layout integration tests
 *
 * Reads the codes, strings and null mask of a Rust `CategoricalArray` in place.
 *
 * Compiled to a static archive by build.rs.
 */
#include <stddef.h>
#include <stdint.h>

/* Pairs with the release stores that publish strings in Rust. Volatile reads have this
 * order in MSVC on x86-64. */
#if defined(_MSC_VER)
#define LOAD_ACQUIRE(pointer) (*(pointer))
#else
#define LOAD_ACQUIRE(pointer) __atomic_load_n(pointer, __ATOMIC_ACQUIRE)
#endif

typedef struct String {
    const uint8_t *ptr;
    size_t len;
    size_t cap;
} String;

typedef struct Text {
    const uint8_t *ptr;
    size_t len;
} Text;

/* The pointer and length are in the same place for owned and shared memory. */
typedef struct Buffer {
    uint8_t storage;
    const void *ptr;
    size_t len;
    size_t other[4];
} Buffer;

typedef struct Bitmask {
    _Alignas(64) Buffer bits;
    size_t len;
} Bitmask;

uint32_t c_categorical_code(const Buffer *codes, size_t row) {
    return ((const uint32_t *)codes->ptr)[row];
}

/* The reference counts come before the value that an `Arc` points to. */
typedef struct ArcDictionary {
    size_t strong;
    size_t weak;
    struct {
        _Alignas(64) const String *ptr;
        size_t capacity;
        size_t allocated;
        volatile size_t published;
    } values;
} ArcDictionary;

typedef struct Categorical {
    _Alignas(64) Buffer codes;
    const ArcDictionary *dictionary;
    Bitmask null_mask;
} Categorical;

_Static_assert(sizeof(Categorical) == 128, "array size");
_Static_assert(offsetof(ArcDictionary, values) == 64, "values offset");
_Static_assert(offsetof(ArcDictionary, values.published) == 64 + 3 * sizeof(void *),
               "published offset");

size_t c_dictionary_len(const Categorical *array) {
    return LOAD_ACQUIRE(&array->dictionary->values.published);
}

/* The code must be less than a length that was read before. */
Text c_dictionary_get(const Categorical *array, size_t code) {
    const String *value = &array->dictionary->values.ptr[code];
    return (Text){value->ptr, value->len};
}

/* Returns 1 when the length and bits of the null mask match. The length is zero when there
 * is no null mask. */
int c_null_mask(const Categorical *array, const uint8_t *expected, size_t expected_len) {
    const Bitmask *mask = &array->null_mask;
    if (mask->len != expected_len) return 0;
    const uint8_t *bits = mask->bits.ptr;
    for (size_t i = 0; i < expected_len; i++) {
        if (((bits[i / 8] >> (i % 8)) & 1) != expected[i]) return 0;
    }
    return 1;
}
