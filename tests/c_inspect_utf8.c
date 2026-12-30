/*
 * Utf8 layout integration tests
 *
 * Reads the text of a Rust `Utf8` in place through its C layout.
 *
 * Compiled to a static archive by build.rs.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct Utf8 {
    const uint8_t *ptr;
    size_t len;
    size_t cap;
} Utf8;

/* Returns 1 when the size, length, capacity and text all match. */
int c_utf8_check(const Utf8 *text, size_t rust_size, const uint8_t *expected,
                 size_t expected_len, size_t expected_cap) {
    if (sizeof(Utf8) != rust_size) return 0;
    if (text->ptr == NULL) return 0;
    if (text->len != expected_len) return 0;
    if (text->cap != expected_cap) return 0;
    return memcmp(text->ptr, expected, expected_len) == 0;
}
