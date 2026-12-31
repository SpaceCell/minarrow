/*
 * CTextMap layout integration tests
 *
 * Reads the entries of a Rust `CTextMap` in place through its C layout.
 *
 * Compiled to a static archive by build.rs.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define B 6
#define CAPACITY (2 * B - 1)

typedef struct Utf8 {
    const uint8_t *ptr;
    size_t len;
    size_t cap;
} Utf8;

struct InternalNode;

typedef struct LeafNode {
    const struct InternalNode *parent;
    uint16_t parent_idx; /* only set when parent is not NULL */
    uint16_t len;
    Utf8 keys[CAPACITY]; /* the first len are set */
    Utf8 vals[CAPACITY];
} LeafNode;

typedef struct InternalNode {
    LeafNode data;
    const LeafNode *edges[2 * B]; /* the first len + 1 are set */
} InternalNode;

typedef struct CTextMap {
    const LeafNode *root; /* NULL when nothing is allocated */
    size_t height;        /* 0 when the root is a leaf */
    size_t length;
} CTextMap;

typedef struct Text {
    const uint8_t *ptr;
    size_t len;
} Text;

static int same(const Utf8 *actual, const Text *expected) {
    return actual->len == expected->len &&
           memcmp(actual->ptr, expected->ptr, expected->len) == 0;
}

static const LeafNode *leftmost_leaf(const LeafNode *node, size_t height) {
    while (height > 0) {
        node = ((const InternalNode *)node)->edges[0];
        height--;
    }
    return node;
}

/* Returns 1 when every entry matches the expected keys and values, in order. */
int c_ctext_map_check(const CTextMap *map, size_t rust_size, const Text *keys,
                     const Text *vals, size_t n_expected) {
    if (sizeof(CTextMap) != rust_size) return 0;
    if (map->length != n_expected) return 0;
    if (map->root == NULL) return n_expected == 0;
    if (map->root->parent != NULL) return 0;

    const LeafNode *node = leftmost_leaf(map->root, map->height);
    size_t height = 0;
    size_t idx = 0;
    size_t n_read = 0;

    for (;;) {
        /* Move up while every entry of the node has been read. */
        while (idx == node->len) {
            if (node->parent == NULL) return height == map->height && n_read == n_expected;
            idx = node->parent_idx;
            node = &node->parent->data;
            height++;
        }

        if (n_read == n_expected) return 0;
        if (!same(&node->keys[idx], &keys[n_read])) return 0;
        if (!same(&node->vals[idx], &vals[n_read])) return 0;
        n_read++;
        idx++;

        /* The next entry after one in an internal node is in the leaf to its right. */
        if (height > 0) {
            node = leftmost_leaf(((const InternalNode *)node)->edges[idx], height - 1);
            height = 0;
            idx = 0;
        }
    }
}
