/*
 * Categorical dictionary layout integration tests
 *
 * Reads the codes and strings of a Rust `CategoricalArray` in place.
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

uint32_t c_categorical_code(const Buffer *codes, size_t row) {
    return ((const uint32_t *)codes->ptr)[row];
}

/* One buffer of strings. Strings below `published` can be read. */
typedef struct Values {
    _Alignas(64) const String *ptr;
    size_t capacity;
    size_t allocated;
    volatile size_t published;
    _Alignas(64) size_t reserved;
    _Alignas(64) size_t marks[64];
    const struct Values *previous;
} Values;

/* The reference counts come before the value that an `Arc` points to. */
typedef struct ArcDictionary {
    size_t strong;
    size_t weak;
    /* Every string below `len` can be read through `ptr`. Later ones are in `values`. */
    _Alignas(64) const String *volatile ptr;
    volatile size_t len;
    _Alignas(64) uint64_t index[72];
    uint32_t index_state;
    uint32_t rebuild_lock;
    const Values *volatile values;
    const Values *volatile next;
} ArcDictionary;

typedef struct Categorical {
    _Alignas(64) Buffer codes;
    const ArcDictionary *dictionary;
} Categorical;

_Static_assert(offsetof(ArcDictionary, ptr) == 64, "ptr offset");
_Static_assert(offsetof(ArcDictionary, len) == 64 + sizeof(void *), "len offset");
_Static_assert(offsetof(ArcDictionary, values) == 64 + 648, "values offset");
_Static_assert(offsetof(ArcDictionary, next) == 64 + 656, "next offset");
_Static_assert(offsetof(Values, published) == 3 * sizeof(void *), "published offset");
_Static_assert(offsetof(Values, previous) == 128 + 64 * sizeof(size_t), "previous offset");

/* Number of strings in the current buffer. */
size_t c_dictionary_len(const Categorical *array) {
    const Values *values = LOAD_ACQUIRE(&array->dictionary->values);
    return LOAD_ACQUIRE(&values->published);
}

static Text text(const Values *values, size_t code) {
    const String *value = &values->ptr[code];
    return (Text){value->ptr, value->len};
}

/* Returns a null pointer if there is no string for the code. */
Text c_dictionary_get(const Categorical *array, size_t code) {
    const ArcDictionary *dictionary = array->dictionary;
    if (code < LOAD_ACQUIRE(&dictionary->len)) {
        const String *value = &LOAD_ACQUIRE(&dictionary->ptr)[code];
        return (Text){value->ptr, value->len};
    }
    for (;;) {
        const Values *values = LOAD_ACQUIRE(&dictionary->values);
        if (code < LOAD_ACQUIRE(&values->published)) {
            return text(values, code);
        }
        /* While a full buffer is replaced, later codes are in the replacement. Its first
         * strings may not be copied yet. */
        const Values *next = LOAD_ACQUIRE(&dictionary->next);
        if (next != values && code >= next->previous->capacity) {
            if (code < LOAD_ACQUIRE(&next->published)) {
                return text(next, code);
            }
            return (Text){NULL, 0};
        }
        if (next == values || code < values->capacity) {
            return (Text){NULL, 0};
        }
        /* The buffer was replaced since `values` was read. */
    }
}
