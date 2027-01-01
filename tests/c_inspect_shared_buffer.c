/*
 * SharedBuffer layout integration tests
 *
 * Copies and frees a Rust `SharedBuffer` through its function table.
 *
 * Compiled to a static archive by build.rs.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct SharedBuffer SharedBuffer;

/* The parts of a `Vec<u8>` or a `Vec64<u8>`. */
typedef struct VecParts {
    uint8_t *ptr;
    size_t len;
    size_t cap;
} VecParts;

typedef struct Vtable {
    SharedBuffer (*clone)(void *const *data, const uint8_t *ptr, size_t len);
    void (*drop)(void **data, const uint8_t *ptr, size_t len);
    bool (*is_unique)(void *const *data);
    VecParts (*to_vec)(void *const *data, const uint8_t *ptr, size_t len);
    VecParts (*to_vec64)(void *const *data, const uint8_t *ptr, size_t len);
    int32_t (*memfd_fd)(void *const *data);
} Vtable;

struct SharedBuffer {
    const uint8_t *ptr;
    size_t len;
    void *data;
    const Vtable *vtable;
};

void c_free(SharedBuffer *buffer) {
    buffer->vtable->drop(&buffer->data, buffer->ptr, buffer->len);
}

int c_is_unique(const SharedBuffer *buffer) {
    return buffer->vtable->is_unique(&buffer->data);
}

int32_t c_memfd_fd(const SharedBuffer *buffer) {
    return buffer->vtable->memfd_fd(&buffer->data);
}

/* Returns 1 when the copy shares the memory of the original and the bytes match. */
int c_copy_and_free_copy(const SharedBuffer *buffer, const uint8_t *expected,
                         size_t expected_len) {
    SharedBuffer copy = buffer->vtable->clone(&buffer->data, buffer->ptr, buffer->len);
    int ok = copy.ptr == buffer->ptr && copy.len == expected_len
        && memcmp(copy.ptr, expected, expected_len) == 0;
    c_free(&copy);
    return ok;
}
