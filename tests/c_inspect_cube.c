/*
 * Cube layout integration tests
 *
 * Reads the name, tables, third dimension index and name index of a Rust `Cube` in place.
 *
 * Compiled to a static archive by build.rs.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct Text {
    const uint8_t *ptr;
    size_t len;
} Text;

typedef struct String {
    const uint8_t *ptr;
    size_t len;
    size_t cap;
} String;

/* Only the fields that the tests read are declared, as tables are behind a pointer. */
typedef struct Table {
    _Alignas(64) const void *cols;
    size_t n_cols;
    size_t cols_cap;
    size_t n_rows;
    String name;
} Table;

/* The reference counts come before the value that an `Arc` points to. */
typedef struct ArcTable {
    size_t strong;
    size_t weak;
    Table value;
} ArcTable;

typedef struct Cube {
    _Alignas(64) const ArcTable *const *tables;
    size_t n_tables;
    size_t tables_cap;
    String name;
    const String *third_dim_index; /* Null without an index */
    size_t n_third_dim_index;
    size_t third_dim_index_cap;
    const uint64_t *index;
    size_t n_slots;
    size_t index_cap;
} Cube;

static int same(const String *actual, const Text *expected) {
    return actual->len == expected->len &&
           memcmp(actual->ptr, expected->ptr, expected->len) == 0;
}

/* Returns 1 when the size, cube name, and the name and number of rows of every table match. */
int c_cube_check(const Cube *cube, size_t rust_size, const Text *name, const Text *table_names,
                 const size_t *n_rows, size_t n_tables) {
    if (sizeof(Cube) != rust_size || !same(&cube->name, name)) return 0;
    if (cube->n_tables != n_tables) return 0;
    for (size_t i = 0; i < n_tables; i++) {
        const Table *table = &cube->tables[i]->value;
        if (!same(&table->name, &table_names[i]) || table->n_rows != n_rows[i]) return 0;
    }
    return 1;
}

/* Returns 1 when the third dimension index has the expected columns. */
int c_cube_third_dim_index_check(const Cube *cube, const Text *cols, size_t n_cols) {
    if (cube->third_dim_index == NULL || cube->n_third_dim_index != n_cols) return 0;
    for (size_t i = 0; i < n_cols; i++) {
        if (!same(&cube->third_dim_index[i], &cols[i])) return 0;
    }
    return 1;
}

/* Returns 1 when the cube has no third dimension index. */
int c_cube_has_no_third_dim_index(const Cube *cube) { return cube->third_dim_index == NULL; }

/* Returns 1 when the name index contains the position of every table. */
int c_cube_index_check(const Cube *cube) {
    for (size_t i = 0; i < cube->n_tables; i++) {
        size_t slot = 0;
        while (slot < cube->n_slots && (uint32_t)cube->index[slot] != i + 1) slot++;
        if (slot == cube->n_slots) return 0;
    }
    return 1;
}

/* Returns a table of the cube. */
const Table *c_cube_table(const Cube *cube, size_t i) { return &cube->tables[i]->value; }
