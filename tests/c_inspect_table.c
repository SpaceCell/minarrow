/*
 * Table layout integration tests
 *
 * Reads the name, columns, metadata and values of a Rust `Table` in place, the batches
 * of a `SuperTable`, and the rows of a `TableV`.
 *
 * Compiled to a static archive by build.rs, which defines MINARROW_DATETIME,
 * MINARROW_DECIMAL, MINARROW_TABLE_METADATA and MINARROW_SELECT when Rust is built with
 * those features.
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

/* The number of the variant comes first in every member of these unions. */
#ifdef MINARROW_DATETIME
typedef union Dt {
    uint8_t number;
    struct { uint8_t number; uint8_t unit; } time;
    struct { uint8_t number; uint8_t unit; String timezone; } timestamp;
} Dt;
#endif

typedef union ArrowType {
    uint8_t number;
    struct { uint8_t number; uint8_t index_type; } dictionary;
#ifdef MINARROW_DECIMAL
    struct { uint8_t number; uint8_t precision; int8_t scale; } decimal;
#endif
#ifdef MINARROW_DATETIME
    struct { uint8_t number; Dt dtype; } datetime;
#endif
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

typedef struct ArcTable {
    size_t strong;
    size_t weak;
    Table value;
} ArcTable;

/* The shared dictionaries come last and are left out, as they do not have a C layout. */
typedef struct SuperTable {
    const ArcTable *const *batches;
    size_t n_batches;
    size_t batches_cap;
    const ArcField *const *schema;
    size_t n_cols;
    size_t schema_cap;
    size_t n_rows;
    String name;
} SuperTable;

typedef struct ArrayV {
    Array array;
    size_t offset;
    size_t len;
    size_t null_count;
} ArrayV;

typedef struct TableV {
    String name;
    const ArcField *const *fields;
    size_t n_fields;
    size_t fields_cap;
    const ArrayV *cols;
    size_t n_cols;
    size_t cols_cap;
    size_t offset;
    size_t len;
#ifdef MINARROW_SELECT
    /* The pointer is null when no selection has been made. */
    const size_t *selection;
    size_t n_selected;
    size_t selection_cap;
#endif
} TableV;

#define ARRAY_NUMERIC 1
#define ARRAY_TEXT 2
#define NUMERIC_INT64 4
#define TEXT_STRING32 1
#define DTYPE_DATETIME 12
#define DT_TIMESTAMP 6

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

#ifdef MINARROW_DATETIME
/* Returns 1 when the column is a timestamp with the expected time unit and timezone. */
int c_timestamp_dtype_check(const Table *table, size_t col, uint8_t unit, const Text *timezone) {
    const ArrowType *dtype = &table->cols[col].field->value.dtype;
    return dtype->number == DTYPE_DATETIME && dtype->datetime.dtype.number == DT_TIMESTAMP &&
           dtype->datetime.dtype.timestamp.unit == unit &&
           same(&dtype->datetime.dtype.timestamp.timezone, timezone);
}
#endif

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

/* Returns 1 when the name, column names, number of batches and number of rows all match. */
int c_super_table_check(const SuperTable *table, const Text *name, const Text *col_names,
                        size_t n_cols, size_t n_batches, size_t n_rows) {
    if (!same(&table->name, name)) return 0;
    if (table->n_cols != n_cols || table->n_batches != n_batches) return 0;
    for (size_t i = 0; i < n_cols; i++) {
        if (!same(&table->schema[i]->value.name, &col_names[i])) return 0;
    }
    size_t rows = 0;
    for (size_t i = 0; i < n_batches; i++) rows += table->batches[i]->value.n_rows;
    return rows == n_rows && table->n_rows == n_rows;
}

/* Returns the batch at the given position, or null when there are fewer batches. */
const Table *c_super_table_batch(const SuperTable *table, size_t batch) {
    return batch < table->n_batches ? &table->batches[batch]->value : NULL;
}

/* Returns 1 when the size, name, column names and window all match. */
int c_view_check(const TableV *view, size_t rust_size, const Text *name, const Text *col_names,
                 size_t n_cols, size_t offset, size_t len) {
    if (sizeof(TableV) != rust_size || !same(&view->name, name)) return 0;
    if (view->n_fields != n_cols || view->n_cols != n_cols) return 0;
    if (view->offset != offset || view->len != len) return 0;
    for (size_t i = 0; i < n_cols; i++) {
        if (!same(&view->fields[i]->value.name, &col_names[i])) return 0;
        if (view->cols[i].offset != offset || view->cols[i].len != len) return 0;
    }
    return 1;
}

/* Returns 1 when the window covers the expected values of an int64 array. */
int c_view_int64_check(const TableV *view, size_t col, const int64_t *expected) {
    const ArrayV *window = &view->cols[col];
    const InnerArray *inner = &window->array.value.inner;
    if (window->array.number != ARRAY_NUMERIC || inner->number != NUMERIC_INT64) return 0;
    const ArcIntegerArray *integers = inner->array;
    const int64_t *values = integers->data.ptr;
    if (window->offset + window->len > integers->data.len) return 0;
    return memcmp(values + window->offset, expected, window->len * sizeof(int64_t)) == 0;
}

/* Returns 1 when the window covers the expected text of a string array. */
int c_view_string_check(const TableV *view, size_t col, const Text *expected) {
    const ArrayV *window = &view->cols[col];
    const InnerArray *inner = &window->array.value.inner;
    if (window->array.number != ARRAY_TEXT || inner->number != TEXT_STRING32) return 0;
    const ArcStringArray *strings = inner->array;
    if (window->offset + window->len >= strings->offsets.len) return 0;
    const uint32_t *offsets = (const uint32_t *)strings->offsets.ptr + window->offset;
    const uint8_t *text = strings->data.ptr;
    for (size_t row = 0; row < window->len; row++) {
        size_t len = offsets[row + 1] - offsets[row];
        if (len != expected[row].len) return 0;
        if (memcmp(text + offsets[row], expected[row].ptr, len) != 0) return 0;
    }
    return 1;
}

#ifdef MINARROW_SELECT
/* Returns 1 when the selected columns match, or when neither side has a selection. */
int c_view_selection_check(const TableV *view, const size_t *expected, size_t n_expected) {
    if (view->selection == NULL || expected == NULL) return view->selection == expected;
    if (view->n_selected != n_expected) return 0;
    for (size_t i = 0; i < n_expected; i++) {
        if (view->selection[i] != expected[i]) return 0;
    }
    return 1;
}
#endif
