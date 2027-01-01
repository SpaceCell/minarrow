/*
 * Categorical dictionary layout integration tests
 *
 * Reads the codes and strings of a Rust `CategoricalArray` in place, with and without
 * a shared dictionary.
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

/* The codes are in the same place in both builds. */
uint32_t c_categorical_code(const Buffer *codes, size_t row) {
    return ((const uint32_t *)codes->ptr)[row];
}

/* Without the `shared_dict` feature */

typedef struct OwnedCategorical {
    _Alignas(64) Buffer codes;
    struct { const String *ptr; size_t len; size_t cap; } unique_values;
} OwnedCategorical;

size_t c_owned_dictionary_len(const OwnedCategorical *array) {
    return array->unique_values.len;
}

Text c_owned_dictionary_get(const OwnedCategorical *array, size_t code) {
    const String *value = &array->unique_values.ptr[code];
    return (Text){value->ptr, value->len};
}

/* With the `shared_dict` feature */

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

typedef struct SharedCategorical {
    _Alignas(64) Buffer codes;
    const ArcDictionary *dictionary;
} SharedCategorical;

_Static_assert(offsetof(ArcDictionary, values) == 64, "values offset");
_Static_assert(offsetof(ArcDictionary, values.published) == 64 + 3 * sizeof(void *),
               "published offset");

size_t c_shared_dictionary_len(const SharedCategorical *array) {
    return LOAD_ACQUIRE(&array->dictionary->values.published);
}

/* The code must be less than a length that was read before. */
Text c_shared_dictionary_get(const SharedCategorical *array, size_t code) {
    const String *value = &array->dictionary->values.ptr[code];
    return (Text){value->ptr, value->len};
}
