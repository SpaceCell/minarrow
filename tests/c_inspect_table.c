/*
 * Table layout integration tests
 *
 * Reads the name, columns, metadata and values of a Rust `Table` in place.
 *
 * Compiled to a static archive by build.rs, which defines MINARROW_DATETIME,
 * MINARROW_DECIMAL and MINARROW_TABLE_METADATA when Rust is built with those features.
 */
#include <stdbool.h>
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

typedef struct CTMap {
    const void *root;
    size_t height;
    size_t length;
} CTMap;

typedef struct ArrowType {
    uint8_t number;
    union {
        uint8_t index_type;
#ifdef MINARROW_DECIMAL
        struct { uint8_t precision; int8_t scale; } decimal;
#endif
#ifdef MINARROW_DATETIME
        struct {
            uint8_t number;
            union {
                uint8_t unit;
                struct { uint8_t unit; String timezone; } timestamp;
            };
        } datetime;
#endif
    };
} ArrowType;

typedef struct Field {
    String name;
    ArrowType dtype;
    bool nullable;
    CTMap metadata;
} Field;

/* The reference counts come before the value that an `Arc` points to. */
typedef struct ArcField {
    size_t strong;
    size_t weak;
    Field value;
} ArcField;

/* The pointer and length are in the same place for owned and shared memory. */
typedef struct Buffer {
    uint8_t storage;
    const void *ptr;
    size_t len;
    size_t other[4];
} Buffer;

/* The null masks are left out, as they do not have a C layout. */
typedef struct ArcIntegerArray {
    size_t strong;
    size_t weak;
    _Alignas(64) Buffer data;
} ArcIntegerArray;

typedef struct ArcStringArray {
    size_t strong;
    size_t weak;
    _Alignas(64) Buffer offsets;
    Buffer data;
} ArcStringArray;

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

typedef struct FieldArray {
    Array array;
    const ArcField *field;
    size_t null_count;
} FieldArray;

typedef struct Table {
    _Alignas(64) const FieldArray *cols;
    size_t n_cols;
    size_t cols_cap;
    size_t n_rows;
    String name;
#ifdef MINARROW_TABLE_METADATA
    CTMap metadata;
#endif
} Table;

#define ARRAY_NUMERIC 1
#define ARRAY_TEXT 2
#define NUMERIC_INT64 4
#define TEXT_STRING32 1

_Static_assert(sizeof(Buffer) == 7 * sizeof(void *), "Buffer size");
_Static_assert(sizeof(FieldArray) == 192, "FieldArray size");

static int same(const String *actual, const Text *expected) {
    return actual->len == expected->len &&
           memcmp(actual->ptr, expected->ptr, expected->len) == 0;
}

/* Returns 1 when the sizes, table name, column names and number of rows all match. */
int c_table_check(const Table *table, size_t rust_table_size, size_t rust_field_size,
                  const Text *name, const Text *col_names, size_t n_cols, size_t n_rows) {
    if (sizeof(Table) != rust_table_size || sizeof(Field) != rust_field_size) return 0;
    if (!same(&table->name, name)) return 0;
    if (table->n_cols != n_cols || table->n_rows != n_rows) return 0;
    for (size_t i = 0; i < n_cols; i++) {
        if (!same(&table->cols[i].field->value.name, &col_names[i])) return 0;
    }
    return 1;
}

/* Returns 1 when the type, nullability and null count of the column all match. */
int c_column_check(const Table *table, size_t col, uint8_t dtype_number, bool nullable,
                   size_t null_count) {
    const FieldArray *column = &table->cols[col];
    const Field *field = &column->field->value;
    return field->dtype.number == dtype_number && field->nullable == nullable &&
           column->null_count == null_count;
}

/* Returns 1 when the column is an int64 array with the expected values. */
int c_int64_column_check(const Table *table, size_t col, const int64_t *expected) {
    const Array *array = &table->cols[col].array;
    if (array->number != ARRAY_NUMERIC || array->value.inner.number != NUMERIC_INT64) return 0;
    const ArcIntegerArray *integers = array->value.inner.array;
    if (integers->data.len != table->n_rows) return 0;
    return table->n_rows == 0 ||
           memcmp(integers->data.ptr, expected, table->n_rows * sizeof(int64_t)) == 0;
}

/* Returns 1 when the column is a string array with the expected text. */
int c_string_column_check(const Table *table, size_t col, const Text *expected) {
    const Array *array = &table->cols[col].array;
    if (array->number != ARRAY_TEXT || array->value.inner.number != TEXT_STRING32) return 0;
    const ArcStringArray *strings = array->value.inner.array;
    if (strings->offsets.len != table->n_rows + 1) return 0;
    const uint32_t *offsets = strings->offsets.ptr;
    const uint8_t *text = strings->data.ptr;
    for (size_t row = 0; row < table->n_rows; row++) {
        size_t len = offsets[row + 1] - offsets[row];
        if (len != expected[row].len) return 0;
        if (memcmp(text + offsets[row], expected[row].ptr, len) != 0) return 0;
    }
    return 1;
}

/* Returns the metadata of the column's field. */
const CTMap *c_field_metadata(const Table *table, size_t col) {
    return &table->cols[col].field->value.metadata;
}

#ifdef MINARROW_TABLE_METADATA
/* Returns the metadata of the table. */
const CTMap *c_table_metadata(const Table *table) { return &table->metadata; }
#endif
