// Copyright 2025-2027 Peter G. Bower. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! # **Table Module** - *Standard Table ("RecordBatch") for Columnar Analytics and Data Engineering*
//!
//! Columnar data container pairing a fixed-length set of rows
//! with named, typed `FieldArray` columns.
//!
//! Equivalent in role to Apache Arrow’s `RecordBatch`, with
//! guaranteed column length consistency and optional table name.
//!
//! Great for in-memory analytics, transformation pipelines,
//! and zero-copy FFI interchange.
//!
//! Cast into *Polars* dataframe via `.to_polars()` or *Apache Arrow* RecordBatch via `.to_apache_arrow()`,
//! zero-copy, via the `cast_polars` and `cast_arrow` features. Round-trip the
//! other direction with `Table::from_polars(&df)` or `Table::from_apache_arrow(&rb)`,
//! or call `(&df).into()` / `(&rb).into()`. Each has a `try_*` sibling returning
//! `Result<_, MinarrowError>`.

use std::fmt::{Display, Formatter};
use std::mem::offset_of;
#[cfg(feature = "chunked")]
use std::slice::from_ref;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(feature = "cast_arrow")]
use arrow::array::RecordBatch;
use crate::log::warn;
#[cfg(feature = "cast_polars")]
use polars_core::frame::DataFrame;
#[cfg(feature = "cast_polars")]
use polars_core::prelude::Column;
#[cfg(feature = "parallel_proc")]
use rayon::iter::{IntoParallelRefIterator, IntoParallelRefMutIterator};

use super::field_array::FieldArray;
#[cfg(all(feature = "views", feature = "select"))]
use crate::ArrayV;
use crate::Array;
#[cfg(feature = "table_metadata")]
use crate::CTMap;
use crate::Field;
#[cfg(feature = "scalar_type")]
use crate::Scalar;
#[cfg(feature = "chunked")]
use crate::SuperTable;
use crate::Vec64;
use crate::enums::{error::MinarrowError, shape_dim::ShapeDim};
#[cfg(feature = "chunked")]
use crate::structs::dictionary::CategoryManagerT;
use crate::structs::utf8::Utf8;
#[cfg(feature = "chunked")]
use crate::traits::consolidate::Consolidate;
#[cfg(all(feature = "views", feature = "select"))]
use crate::traits::selection::{ColumnSelection, DataSelector, FieldSelector, RowSelection};
use crate::traits::{
    concatenate::Concatenate,
    print::{preview_rows, print_ellipsis_row, print_header_row, print_rule, value_to_string},
    shape::Shape,
};
#[cfg(all(feature = "views", feature = "select"))]
use crate::Bitmask;
#[cfg(all(feature = "views", feature = "chunked", feature = "size"))]
use crate::{ByteSize, SuperTableV};
#[cfg(feature = "views")]
use crate::{BitmaskV, NumericArrayV, TableV, TextArrayV};

// Global counter for unnamed table instances
static UNNAMED_COUNTER: AtomicUsize = AtomicUsize::new(1);

/// # Table
///
/// # Description
/// - Standard columnar table with named columns (`FieldArray`),
/// a fixed number of rows, and an optional logical table name.
/// - All columns are required to be equal length and have consistent schema.
/// - Supports zero-copy slicing, efficient iteration, and bulk operations.
/// - Equivalent to the `RecordBatch` in *Apache Arrow*.
///
/// # Structure
/// - `cols`: A vector of `FieldArray`, each representing a column with metadata and data.
/// - `n_rows`: The logical number of rows (guaranteed equal for all columns).
/// - `name`: Optional logical name or alias for this table instance.
///
/// # Usage
/// - Use `Table` as a general-purpose, in-memory columnar data container.
/// - Good for analytics, and transformation pipelines.
/// - For batched/partitioned tables, see [`SuperTable`] or windowed/chunked abstractions.
/// - Cast into *Polars* dataframe via `.to_polars()` or *Apache Arrow* via `.to_apache_arrow()`
/// - FFI-compatible
///
/// # Notes
/// - Table instances are typically lightweight to clone and pass by value.
/// - For mutation, construct a new table or replace individual columns as needed.
/// - There is an alias `RecordBatch` under [crate::aliases::RecordBatch]
///
/// # Example
/// ```rust
/// use minarrow::{fa_i32, fa_str32, Print, Table};
///
/// let col1 = fa_i32!("numbers", 1, 2, 3);
/// let col2 = fa_str32!("letters", "x", "y", "z");
///
/// let mut tbl = Table::new("Demo", vec![col1, col2].into());
/// tbl.print();
/// ```
#[repr(C, align(64))]
#[derive(Default, PartialEq, Clone, Debug)]
pub struct Table {
    /// FieldArrays representing named columns.
    pub cols: Vec64<FieldArray>,
    /// Number of rows in the table.
    pub n_rows: usize,
    /// Table name
    pub(crate) name: Utf8,
    /// Schema-level metadata as key-value pairs.
    /// Captures metadata that Arrow producers like PyArrow embed
    /// in the top-level ArrowSchema.metadata, e.g. pandas categorical ordering.
    #[cfg(feature = "table_metadata")]
    metadata: CTMap,
}

// Compile-time checks for the C-ABI compatible layout.
const _: () = {
    assert!(offset_of!(Table, cols) == 0);
    assert!(offset_of!(Table, n_rows) == 3 * size_of::<usize>());
    assert!(offset_of!(Table, name) == 4 * size_of::<usize>());
    #[cfg(feature = "table_metadata")]
    assert!(offset_of!(Table, metadata) == 7 * size_of::<usize>());
    assert!(align_of::<Table>() == 64);
};

impl Table {
    /// Internal constructor handling the conditional metadata field.
    /// All code paths that build a `Table` from parts should go through here
    /// so the `#[cfg]` lives in one place.
    #[inline(always)]
    pub(crate) fn build(cols: Vec<FieldArray>, n_rows: usize, name: String) -> Self {
        Self {
            cols: cols.into(),
            n_rows,
            name: name.into(),
            #[cfg(feature = "table_metadata")]
            metadata: CTMap::new(),
        }
    }

    /// Constructs a new Table with a specified name and optional columns.
    /// If `cols` is provided, the number of rows is inferred from the first
    /// column that is not `Array::Null`, or 0 when there is none.
    pub fn new(name: impl Into<String>, cols: Option<Vec<FieldArray>>) -> Self {
        let name = name.into();
        let cols = cols.unwrap_or_else(Vec::new);
        let n_rows = cols
            .iter()
            .find(|col| !matches!(col.array, Array::Null))
            .map(|col| col.len())
            .unwrap_or(0);

        let name = if name.trim().is_empty() {
            let id = UNNAMED_COUNTER.fetch_add(1, Ordering::Relaxed);
            format!("UnnamedTable{}", id)
        } else {
            name
        };

        Self::build(cols, n_rows, name)
    }

    /// Constructs a new Table with schema-level metadata.
    ///
    /// Use this when importing data from Arrow producers that embed metadata
    /// in the top-level schema, e.g. pandas categorical ordering via PyArrow.
    #[cfg(feature = "table_metadata")]
    pub fn new_with_metadata(
        name: impl Into<String>,
        cols: Option<Vec<FieldArray>>,
        metadata: CTMap,
    ) -> Self {
        let mut table = Self::new(name, cols);
        table.metadata = metadata;
        table
    }

    /// Returns a reference to the schema-level metadata.
    #[cfg(feature = "table_metadata")]
    pub fn metadata(&self) -> &CTMap {
        &self.metadata
    }

    /// Returns a mutable reference to the schema-level metadata.
    #[cfg(feature = "table_metadata")]
    pub fn metadata_mut(&mut self) -> &mut CTMap {
        &mut self.metadata
    }

    /// Constructs a new, empty Table with a globally unique name.
    pub fn new_empty() -> Self {
        let id = UNNAMED_COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!("UnnamedTable{}", id);
        Self::build(Vec::new(), 0, name)
    }

    /// Build a Table from an Arena and its collected array regions.
    ///
    /// Freezes the arena into a SharedBuffer, then reconstructs each
    /// column as a zero-copy view into the shared allocation. This is
    /// the read-side complement to `Arena::write_slices` and friends.
    ///
    /// Typical use: IPC or streaming ingestion where batch sizes are
    /// known from message headers, allowing a single arena allocation
    /// per batch.
    #[cfg(feature = "arena")]
    pub fn from_arena(
        name: impl Into<String>,
        schema: &[Arc<Field>],
        arena: crate::structs::arena::Arena,
        regions: Vec<crate::structs::arena::AAMaker>,
        n_rows: usize,
    ) -> Self {
        let shared = arena.freeze();
        let cols: Vec<FieldArray> = schema
            .iter()
            .zip(regions)
            .map(|(field, region)| {
                let array = region.to_array(&field.dtype, &shared, n_rows);
                let null_count = array.null_count();
                FieldArray {
                    field: field.clone(),
                    array,
                    null_count,
                }
            })
            .collect();

        Self::build(cols, n_rows, name.into())
    }

    /// Adds a column with a name.
    pub fn add_col(&mut self, field_array: FieldArray) {
        let array_len = field_array.len();
        if self.cols.is_empty() {
            self.n_rows = array_len;
        } else {
            assert!(self.n_rows == array_len, "Column length mismatch");
        }
        self.cols.push(field_array);
    }

    /// Builds a schema via the underlying field arrays
    pub fn schema(&self) -> Vec<Arc<Field>> {
        let mut vec = Vec::new();
        for fa in &self.cols {
            vec.push(fa.field.clone())
        }
        vec
    }

    /// Returns the number of columns.
    pub fn n_cols(&self) -> usize {
        self.cols.len()
    }

    /// Returns the number of rows.
    #[inline]
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Returns true if the table is empty (no columns or no rows).
    pub fn is_empty(&self) -> bool {
        self.n_cols() == 0 || self.n_rows == 0
    }

    /// Returns the list of column names.
    pub fn col_names(&self) -> Vec<&str> {
        self.cols.iter().map(|fa| fa.field.name()).collect()
    }

    /// Rename columns in place. Each pair is (old_name, new_name).
    ///
    /// Returns an error if any old name is not found.
    /// This is metadata-only - array data is not touched.
    pub fn rename_columns(&mut self, mapping: &[(&str, &str)]) -> Result<(), MinarrowError> {
        for &(old, _) in mapping {
            if !self.cols.iter().any(|fa| fa.field.name() == old) {
                return Err(MinarrowError::IndexError(format!(
                    "rename_columns: column '{}' not found",
                    old
                )));
            }
        }
        for col in &mut self.cols {
            for &(old, new) in mapping {
                if col.field.name() == old {
                    let f = &col.field;
                    col.field = Arc::new(Field::new(
                        new,
                        f.dtype.clone(),
                        f.nullable,
                        if f.metadata().is_empty() {
                            None
                        } else {
                            Some(f.metadata().clone())
                        },
                    ));
                    break;
                }
            }
        }
        Ok(())
    }

    /// Returns the index of a column by name.
    pub fn col_name_index(&self, name: &str) -> Option<usize> {
        self.cols.iter().position(|fa| fa.field.name() == name)
    }

    /// Resolve a named column to a `NumericArrayV`.
    #[cfg(feature = "views")]
    pub fn col_numeric(&self, name: &str) -> Result<NumericArrayV, MinarrowError> {
        let idx = self
            .col_name_index(name)
            .ok_or_else(|| MinarrowError::IndexError(format!("column '{}' not found", name)))?;
        let num = self.cols[idx].array.try_num()?;
        Ok(NumericArrayV::from(num))
    }

    /// Resolve a named column to a `TextArrayV`.
    #[cfg(feature = "views")]
    pub fn col_text(&self, name: &str) -> Result<TextArrayV, MinarrowError> {
        let idx = self
            .col_name_index(name)
            .ok_or_else(|| MinarrowError::IndexError(format!("column '{}' not found", name)))?;
        let ta = self.cols[idx].array.try_str()?;
        Ok(TextArrayV::from(ta))
    }

    /// Resolve a named column to a `BitmaskV`.
    #[cfg(feature = "views")]
    pub fn col_bitmask(&self, name: &str) -> Result<BitmaskV<'_>, MinarrowError> {
        let idx = self
            .col_name_index(name)
            .ok_or_else(|| MinarrowError::IndexError(format!("column '{}' not found", name)))?;
        match &self.cols[idx].array {
            Array::BooleanArray(arc) => Ok(BitmaskV::new(&arc.data, 0, arc.len())),
            _ => Err(MinarrowError::TypeError {
                from: "Array",
                to: "BitmaskV",
                message: Some(format!("column '{}' is not a BooleanArray", name)),
            }),
        }
    }

    /// Removes the rows in `[start, end)` from every column, shifting later
    /// rows left.
    ///
    /// Columns delete in place through `Vec64::delete_range`.
    /// Shared columns and shared buffers are cloned first i.e. copy-on-write.
    ///
    /// # Panics
    /// Panics if `start > end` or `end > n_rows`.
    pub fn delete_range(&mut self, start: usize, end: usize) {
        assert!(
            start <= end,
            "Table::delete_range: start ({start}) > end ({end})"
        );
        assert!(
            end <= self.n_rows,
            "Table::delete_range: end ({end}) > n_rows ({})",
            self.n_rows
        );
        if start == end {
            return;
        }
        for col in &mut self.cols {
            col.delete_range(start, end);
        }
        self.n_rows -= end - start;
    }

    /// Removes a column by name.
    pub fn remove_col(&mut self, name: &str) -> bool {
        if let Some(idx) = self.col_name_index(name) {
            self.cols.remove(idx);
            self.recalc_n_rows();
            true
        } else {
            false
        }
    }

    /// Removes a column by index.
    pub fn remove_col_at(&mut self, idx: usize) -> bool {
        if idx < self.cols.len() {
            self.cols.remove(idx);
            self.recalc_n_rows();
            true
        } else {
            false
        }
    }

    /// Clears all columns and resets row count.
    pub fn clear(&mut self) {
        self.cols.clear();
        self.n_rows = 0;
    }

    /// Checks if a column with the given name exists.
    pub fn has_col(&self, name: &str) -> bool {
        self.col_name_index(name).is_some()
    }

    /// Returns all columns as a slice.
    pub fn cols(&self) -> &[FieldArray] {
        &self.cols
    }

    /// Returns mutable reference to all columns.
    pub fn cols_mut(&mut self) -> &mut [FieldArray] {
        &mut self.cols
    }

    // Keeps total rows cache up to date
    fn recalc_n_rows(&mut self) {
        if let Some(col) = self.cols.first() {
            self.n_rows = col.len();
        } else {
            self.n_rows = 0;
        }
    }

    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, FieldArray> {
        self.cols.iter()
    }
    #[inline]
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, FieldArray> {
        self.cols.iter_mut()
    }

    /// Returns the name of the `Table`.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Sets the name of the `Table`.
    #[inline]
    pub fn set_name(&mut self, name: impl Into<String>) {
        self.name = Utf8::from(name.into());
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.n_rows()
    }

    /// Returns a new owned `Table` containing rows `[offset, offset+len)`.
    ///
    /// All columns are deeply copied, but only for the affected row(s).
    pub fn slice_clone(&self, offset: usize, len: usize) -> Self {
        assert!(offset <= self.n_rows, "offset out of bounds");
        assert!(offset + len <= self.n_rows, "slice window out of bounds");
        let cols: Vec<FieldArray> = self
            .cols
            .iter()
            .map(|fa| fa.slice_clone(offset, len))
            .collect();
        let name = format!("{}[{}, {})", self.name, offset, offset + len);
        #[allow(unused_mut)]
        let mut table = Table::build(cols, len, name);
        #[cfg(feature = "table_metadata")]
        {
            table.metadata = self.metadata.clone();
        }
        table
    }

    /// Converts each column's owned buffers to shared storage using
    /// [`Array::into_shared`].
    ///
    /// A column with a single strong reference to its array reuses its existing
    /// allocations. A column with owned buffers and multiple strong references
    /// to its array is cloned before conversion.
    ///
    /// With the `views` feature, `table.slice(offset, len).to_table()` can reuse
    /// the shared column buffers. For partial slices, Boolean values and null
    /// masks are shared when the starting row is a multiple of 512, which starts
    /// the mask on a 64-byte boundary, and copied otherwise. String offsets are
    /// copied and rebased to zero.
    pub fn into_shared(self) -> Table {
        let cols = self
            .cols
            .into_iter()
            .map(|fa| FieldArray {
                array: fa.array.into_shared(),
                ..fa
            })
            .collect();
        Table { cols, ..self }
    }

    /// Returns a zero-copy view over rows `[offset, offset+len)`.
    /// This view borrows from the parent table and does not copy data.
    #[cfg(feature = "views")]
    pub fn slice(&self, offset: usize, len: usize) -> TableV {
        assert!(offset <= self.n_rows, "offset out of bounds");
        assert!(offset + len <= self.n_rows, "slice window out of bounds");
        TableV::from_table(self.clone(), offset, len)
    }

    /// Splits this table into a [`SuperTableV`] of zero-copy row views
    /// sized towards `target_bytes` each.
    ///
    /// The row count per view derives from the table's average bytes per
    /// row via [`ByteSize::est_bytes`]. Views carry row bounds rather
    /// than buffers, so no column data moves and the parent's buffers
    /// stay untouched. The final view holds the remaining rows, and a
    /// table that fits within `target_bytes` returns a single view.
    ///
    /// `target_bytes` is a sizing target rather than a strict bound, as
    /// a view's actual bytes follow its rows' variable-width content.
    #[cfg(all(feature = "views", feature = "chunked", feature = "size"))]
    pub fn get_views_for_target_batch_size(&self, target_bytes: usize) -> SuperTableV {
        let rows = self.n_rows;
        if rows == 0 {
            return SuperTableV::from_slices(vec![self.slice(0, 0)]);
        }
        let per_row = (self.est_bytes() / rows).max(1);
        let stride = (target_bytes / per_row).clamp(1, rows);
        let mut slices = Vec::with_capacity(rows.div_ceil(stride));
        let mut offset = 0;
        while offset < rows {
            let len = stride.min(rows - offset);
            slices.push(self.slice(offset, len));
            offset += stride;
        }
        SuperTableV::from_slices(slices)
    }

    /// Gather the rows at the given indices into a new materialised Table.
    #[cfg(all(feature = "views", feature = "select"))]
    pub fn gather_rows(&self, indices: &[usize]) -> Table {
        self.slice(0, self.n_rows).gather_rows(indices)
    }

    /// Gather the rows at set mask bits into a new materialised Table.
    ///
    /// The mask must match the row count.
    #[cfg(all(feature = "views", feature = "select"))]
    pub fn gather_rows_mask(&self, mask: &Bitmask) -> Table {
        self.slice(0, self.n_rows).gather_rows_mask(mask)
    }

    /// Maps a function over a single column by name, returning the result.
    /// Returns None if the column doesn't exist.
    pub fn map_col<T, F>(&self, col_name: &str, func: F) -> Option<T>
    where
        F: FnOnce(&FieldArray) -> T,
    {
        self.cols
            .iter()
            .find(|c| c.field.name() == col_name)
            .map(func)
    }

    /// Maps a function over multiple columns by name, returning a Vec of results.
    /// Warns if any requested columns are missing.
    pub fn map_cols_by_name<T, F>(&self, col_names: &[&str], mut func: F) -> Vec<T>
    where
        F: FnMut(&FieldArray) -> T,
    {
        let mut results = Vec::with_capacity(col_names.len());
        for name in col_names {
            match self.cols.iter().find(|c| c.field.name() == *name) {
                Some(col) => results.push(func(col)),
                None => {
                    warn!("Column '{}' not found in table '{}'", name, self.name);
                }
            }
        }
        results
    }

    /// Maps a function over multiple columns by index, returning a Vec of results.
    /// Warns if any requested indices are out of bounds.
    pub fn map_cols_by_index<T, F>(&self, indices: &[usize], mut func: F) -> Vec<T>
    where
        F: FnMut(&FieldArray) -> T,
    {
        let mut results = Vec::with_capacity(indices.len());
        for &idx in indices {
            match self.cols.get(idx) {
                Some(col) => results.push(func(col)),
                None => {
                    warn!(
                        "Column index {} out of bounds in table '{}' (has {} columns)",
                        idx,
                        self.name,
                        self.n_cols()
                    );
                }
            }
        }
        results
    }

    /// Maps a function over all columns, returning a Vec of results.
    pub fn map_all_cols<T, F>(&self, func: F) -> Vec<T>
    where
        F: FnMut(&FieldArray) -> T,
    {
        self.cols.iter().map(func).collect()
    }

    /// Apply a transformation to each column, producing a new table.
    ///
    /// The closure receives each FieldArray and returns a transformed FieldArray.
    /// To pass a column through unchanged, clone it. The closure can dispatch
    /// on `Array` variant to handle numeric, text, temporal, and boolean columns
    /// differently.
    pub fn apply_cols<E>(
        &self,
        mut f: impl FnMut(&FieldArray) -> Result<FieldArray, E>,
    ) -> Result<Table, E> {
        let cols = self
            .cols
            .iter()
            .map(|fa| f(fa))
            .collect::<Result<Vec<_>, E>>()?;
        Ok(Table::new(self.name.clone(), Some(cols)))
    }

    /// Inserts rows from another table at the specified index.
    ///
    /// This is an **O(n)** operation where n is the number of rows after the insertion point.
    ///
    /// # Arguments
    /// * `index` - Position before which to insert (0 = prepend, n_rows = append)
    /// * `other` - Table to insert
    ///
    /// # Requirements
    /// - Both tables must have the same number of columns
    /// - Column names, types, and nullability must match in order
    /// - `index` must be <= `self.n_rows()`
    ///
    /// # Errors
    /// - `IndexError` if index > n_rows
    /// - `IncompatibleTypeError` if column schemas don't match
    pub fn insert_rows(&mut self, index: usize, other: &Self) -> Result<(), MinarrowError> {
        // Validate index
        if index > self.n_rows {
            return Err(MinarrowError::IndexError(format!(
                "Index {} out of bounds for table with {} rows",
                index, self.n_rows
            )));
        }

        // Check column count
        if self.n_cols() != other.n_cols() {
            return Err(MinarrowError::IncompatibleTypeError {
                from: "Table",
                to: "Table",
                message: Some(format!(
                    "Cannot insert tables with different column counts: {} vs {}",
                    self.n_cols(),
                    other.n_cols()
                )),
            });
        }

        // If both tables are empty, nothing to do
        if self.n_cols() == 0 {
            return Ok(());
        }

        // Validate column schemas and insert into each column
        for (col_idx, (self_col, other_col)) in
            self.cols.iter_mut().zip(other.cols.iter()).enumerate()
        {
            // Check field compatibility
            if self_col.field.name() != other_col.field.name() {
                return Err(MinarrowError::IncompatibleTypeError {
                    from: "Table",
                    to: "Table",
                    message: Some(format!(
                        "Column {} name mismatch: '{}' vs '{}'",
                        col_idx, self_col.field.name(), other_col.field.name()
                    )),
                });
            }

            if self_col.field.dtype != other_col.field.dtype {
                return Err(MinarrowError::IncompatibleTypeError {
                    from: "Table",
                    to: "Table",
                    message: Some(format!(
                        "Column '{}' type mismatch: {:?} vs {:?}",
                        self_col.field.name(), self_col.field.dtype, other_col.field.dtype
                    )),
                });
            }

            if self_col.field.nullable != other_col.field.nullable {
                return Err(MinarrowError::IncompatibleTypeError {
                    from: "Table",
                    to: "Table",
                    message: Some(format!(
                        "Column '{}' nullable mismatch: {} vs {}",
                        self_col.field.name(), self_col.field.nullable, other_col.field.nullable
                    )),
                });
            }

            // Insert into this column's array
            self_col.array.insert_rows(index, &other_col.array)?;

            // Update null count
            self_col.null_count = self_col.array.null_count();
        }

        // Update row count
        self.n_rows += other.n_rows;

        Ok(())
    }

    /// Splits the Table at the specified row index, consuming self and returning a SuperTable
    /// with two Table batches.
    ///
    /// Splits the underlying buffers, allocating new storage for the second half of owned
    /// buffers. Shared buffers split into windows over the same allocation, see [`Array::split`].
    #[cfg(feature = "chunked")]
    pub fn split(self, index: usize) -> Result<SuperTable, MinarrowError> {
        if index == 0 || index >= self.n_rows {
            return Err(MinarrowError::IndexError(format!(
                "Split index {} out of valid range (0, {})",
                index, self.n_rows
            )));
        }

        // Split each column
        let mut left_cols = Vec::with_capacity(self.cols.len());
        let mut right_cols = Vec::with_capacity(self.cols.len());

        for col in self.cols {
            let split_result = col.array.split(index, &col.field)?;
            let field = col.field.clone();

            // Extract the two arrays from the SuperArray
            let mut chunks = split_result.into_chunks();
            let right_array = chunks.pop().expect("split should produce 2 chunks");
            let left_array = chunks.pop().expect("split should produce 2 chunks");

            // Reconstruct FieldArrays with the original field
            let left_field = FieldArray {
                field: field.clone(),
                array: left_array,
                null_count: 0, // Will be recomputed if needed
            };
            let right_field = FieldArray {
                field,
                array: right_array,
                null_count: 0, // Will be recomputed if needed
            };

            left_cols.push(left_field);
            right_cols.push(right_field);
        }

        let left_table = Table::build(left_cols, index, format!("{}_left", self.name));
        let right_table = Table::build(
            right_cols,
            self.n_rows - index,
            format!("{}_right", self.name),
        );
        #[cfg(feature = "table_metadata")]
        let left_table = {
            let mut t = left_table;
            t.metadata = self.metadata.clone();
            t
        };
        #[cfg(feature = "table_metadata")]
        let right_table = {
            let mut t = right_table;
            t.metadata = self.metadata.clone();
            t
        };

        Ok(SuperTable::from_batches(
            vec![Arc::new(left_table), Arc::new(right_table)],
            Some(self.name.into()),
        ))
    }
}

impl Table {
    #[cfg(feature = "parallel_proc")]
    #[inline]
    pub fn par_iter(&self) -> rayon::slice::Iter<'_, FieldArray> {
        self.cols.par_iter()
    }

    #[cfg(feature = "parallel_proc")]
    #[inline]
    pub fn par_iter_mut(&mut self) -> rayon::slice::IterMut<'_, FieldArray> {
        self.cols.par_iter_mut()
    }

    /// Export each column to arrow-rs `ArrayRef` and build a `RecordBatch`.
    ///
    /// The Arrow schema is derived from the imported array dtypes while
    /// preserving the original field names and nullability flags.
    ///
    /// Panics on FFI failure or empty table. For a fallible variant, see
    /// [`Table::try_to_apache_arrow`].
    #[cfg(feature = "cast_arrow")]
    #[inline]
    pub fn to_apache_arrow(&self) -> RecordBatch {
        self.try_to_apache_arrow()
            .expect("Table::to_apache_arrow failed")
    }

    /// Fallible variant of [`Table::to_apache_arrow`].
    #[cfg(feature = "cast_arrow")]
    pub fn try_to_apache_arrow(&self) -> Result<RecordBatch, MinarrowError> {
        use arrow::array::ArrayRef;
        if self.cols.is_empty() {
            return Err(MinarrowError::ShapeError {
                message: "cannot build RecordBatch from an empty Table".to_string(),
            });
        }

        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(self.cols.len());
        for col in &self.cols {
            arrays.push(col.try_to_apache_arrow()?);
        }

        let mut fields = Vec::with_capacity(self.cols.len());
        for (i, col) in self.cols.iter().enumerate() {
            let dt = arrays[i].data_type().clone();
            fields.push(arrow_schema::Field::new(
                col.field.name(),
                dt,
                col.field.nullable,
            ));
        }
        let schema = Arc::new(arrow_schema::Schema::new(fields));

        Ok(RecordBatch::try_new(schema, arrays)?)
    }

    // ** The below polars function is tested tests/polars.rs **

    /// Casts the table to a Polars DataFrame.
    ///
    /// Panics on FFI failure. For a fallible variant, see
    /// [`Table::try_to_polars`].
    #[cfg(feature = "cast_polars")]
    pub fn to_polars(&self) -> DataFrame {
        self.try_to_polars().expect("Table::to_polars failed")
    }

    /// Fallible variant of [`Table::to_polars`].
    #[cfg(feature = "cast_polars")]
    pub fn try_to_polars(&self) -> Result<DataFrame, MinarrowError> {
        let mut cols = Vec::with_capacity(self.cols.len());
        for fa in &self.cols {
            let series = fa.try_to_polars()?;
            cols.push(Column::new(fa.field.name().into(), series));
        }
        Ok(DataFrame::new(self.n_rows, cols)?)
    }

    // ===========================================================
    // Apache Arrow / Polars import (`from_*`)
    // ===========================================================

    /// Build a `Table` from an arrow-rs `RecordBatch`. Column names, dtypes,
    /// nullability, and any custom field metadata are recovered from the
    /// RecordBatch schema. The Table name will be empty; assign one via
    /// `Table::new` if needed.
    ///
    /// Panics on FFI failure. For a fallible variant, see
    /// [`Table::try_from_apache_arrow`].
    #[cfg(feature = "cast_arrow")]
    #[inline]
    pub fn from_apache_arrow(rb: &RecordBatch) -> Table {
        Self::try_from_apache_arrow(rb).expect("Table::from_apache_arrow failed")
    }

    /// Fallible variant of [`Table::from_apache_arrow`].
    #[cfg(feature = "cast_arrow")]
    pub fn try_from_apache_arrow(rb: &RecordBatch) -> Result<Table, MinarrowError> {
        let schema = rb.schema();
        let mut cols = Vec::with_capacity(rb.num_columns());
        for (i, col) in rb.columns().iter().enumerate() {
            let arr_field = schema.field(i);
            let fa = FieldArray::try_from_apache_arrow(arr_field.name(), col)?;
            cols.push(fa);
        }
        Ok(Table::new(String::new(), Some(cols)))
    }

    /// Build a `Table` from a Polars `DataFrame`.
    ///
    /// A polars `DataFrame` has columns that are inherently multi-chunked;
    /// the canonical mapping is `DataFrame` <-> [`crate::SuperTable`]. This
    /// helper routes through [`crate::SuperTable::from_polars`] and then
    /// **consolidates** the batches into a single contiguous `Table` with
    /// 64-byte aligned column buffers.
    ///
    /// Column names, dtypes, nullability, and any custom Series metadata
    /// are recovered.
    ///
    /// ## Performance note
    /// Two separate costs to be aware of:
    ///
    /// 1. **Alignment copy**: Polars data is typically 8-byte aligned (per
    ///    the Arrow spec default), while Minarrow uses 64-byte aligned
    ///    `Vec64<T>` buffers for SIMD. Most of the time this results in a
    ///    memory copy to realign on import, unless the source data happens
    ///    to be pre-aligned to 64 bytes. The FFI hand-off itself is
    ///    pointer-level zero-copy; the realignment is done by
    ///    `Buffer::from_shared` when the source isn't 64-byte aligned.
    ///
    /// 2. **Consolidation copy**: Multi-chunk columns are merged into a
    ///    single contiguous buffer per column, which is a second O(n)
    ///    allocation and copy pass. Single-chunk DataFrames (e.g. after
    ///    `df.align_chunks_par()` then `df.rechunk()` on the caller side)
    ///    skip this step. The consolidation itself is cheap on Linux when
    ///    the `vmap64` feature is enabled.
    ///
    /// In practice you should expect at least one full allocation + copy
    /// when importing a polars DataFrame into a `Table`. If you would like
    /// to preserve the original chunk boundaries and avoid the
    /// consolidation step, use [`crate::SuperTable::from_polars`]
    /// directly - though the alignment copy will still occur per chunk
    /// that isn't pre-aligned.
    ///
    /// Panics on FFI failure. For a fallible variant, see
    /// [`Table::try_from_polars`].
    #[cfg(feature = "cast_polars")]
    #[inline]
    pub fn from_polars(df: &DataFrame) -> Table {
        Self::try_from_polars(df).expect("Table::from_polars failed")
    }

    /// Fallible variant of [`Table::from_polars`].
    #[cfg(feature = "cast_polars")]
    pub fn try_from_polars(df: &DataFrame) -> Result<Table, MinarrowError> {
        use crate::traits::consolidate::Consolidate;
        Ok(SuperTable::try_from_polars(df)?.consolidate())
    }
}

#[cfg(feature = "cast_arrow")]
impl From<&RecordBatch> for Table {
    fn from(rb: &RecordBatch) -> Self {
        Table::from_apache_arrow(rb)
    }
}

#[cfg(feature = "cast_polars")]
impl From<&DataFrame> for Table {
    fn from(df: &DataFrame) -> Self {
        Table::from_polars(df)
    }
}

impl<'a> IntoIterator for &'a Table {
    type Item = &'a FieldArray;
    type IntoIter = std::slice::Iter<'a, FieldArray>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.cols.iter()
    }
}

impl<'a> IntoIterator for &'a mut Table {
    type Item = &'a mut FieldArray;
    type IntoIter = std::slice::IterMut<'a, FieldArray>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.cols.iter_mut()
    }
}

impl IntoIterator for Table {
    type Item = FieldArray;
    type IntoIter = <Vec64<FieldArray> as IntoIterator>::IntoIter;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.cols.into_iter()
    }
}

impl Shape for Table {
    fn shape(&self) -> ShapeDim {
        ShapeDim::Rank2 {
            rows: self.n_rows(),
            cols: self.n_cols(),
        }
    }
}

impl Concatenate for Table {
    /// Concatenates two tables vertically (row-wise).
    ///
    /// # Requirements
    /// - Both tables must have the same number of columns
    /// - Column names, types, and nullability must match in order
    ///
    /// # Returns
    /// A new Table with rows from `self` followed by rows from `other`.
    /// Tables with the same name keep that name, and otherwise the result
    /// is named `"{self}+{other}"`.
    ///
    /// # Errors
    /// - `IncompatibleTypeError` if column schemas don't match
    fn concat(self, other: Self) -> Result<Self, MinarrowError> {
        // Check column count
        if self.n_cols() != other.n_cols() {
            return Err(MinarrowError::IncompatibleTypeError {
                from: "Table",
                to: "Table",
                message: Some(format!(
                    "Cannot concatenate tables with different column counts: {} vs {}",
                    self.n_cols(),
                    other.n_cols()
                )),
            });
        }

        // If both tables are empty, return empty table
        if self.n_cols() == 0 {
            return Ok(Table::new(format!("{}+{}", self.name, other.name), None));
        }

        // Validate column schemas match and concatenate arrays
        let mut result_cols = Vec::with_capacity(self.n_cols());

        for (col_idx, (self_col, other_col)) in self
            .cols
            .into_iter()
            .zip(other.cols.into_iter())
            .enumerate()
        {
            // Check field compatibility
            if self_col.field.name() != other_col.field.name() {
                return Err(MinarrowError::IncompatibleTypeError {
                    from: "Table",
                    to: "Table",
                    message: Some(format!(
                        "Column {} name mismatch: '{}' vs '{}'",
                        col_idx, self_col.field.name(), other_col.field.name()
                    )),
                });
            }

            if self_col.field.dtype != other_col.field.dtype {
                return Err(MinarrowError::IncompatibleTypeError {
                    from: "Table",
                    to: "Table",
                    message: Some(format!(
                        "Column '{}' type mismatch: {:?} vs {:?}",
                        self_col.field.name(), self_col.field.dtype, other_col.field.dtype
                    )),
                });
            }

            if self_col.field.nullable != other_col.field.nullable {
                return Err(MinarrowError::IncompatibleTypeError {
                    from: "Table",
                    to: "Table",
                    message: Some(format!(
                        "Column '{}' nullable mismatch: {} vs {}",
                        self_col.field.name(), self_col.field.nullable, other_col.field.nullable
                    )),
                });
            }

            // Concatenate arrays
            let concatenated_array = self_col.array.concat(other_col.array)?;
            let null_count = concatenated_array.null_count();

            // Create new FieldArray with concatenated data
            result_cols.push(FieldArray {
                field: self_col.field.clone(),
                array: concatenated_array,
                null_count,
            });
        }

        // Create result table
        let n_rows = result_cols.first().map(|c| c.len()).unwrap_or(0);
        // Appending batches of one table keeps that table's name rather than
        // repeating it.
        let name = if self.name == other.name {
            self.name.into()
        } else {
            format!("{}+{}", self.name, other.name)
        };
        let table = Table::build(result_cols, n_rows, name);
        #[cfg(feature = "table_metadata")]
        let table = {
            let mut t = table;
            t.metadata = self.metadata;
            t
        };

        Ok(table)
    }
}

#[cfg(feature = "chunked")]
impl Consolidate for Vec<Table> {
    type Output = Table;

    /// Consolidate a vector of tables with the same schema into a single table.
    ///
    /// Returns an empty table if the input is empty. For a single table,
    /// returns it directly without copying.
    ///
    /// When the `arena` feature is enabled, all column buffers are written
    /// into a single allocation then sliced into typed views, reducing
    /// allocation count from O(columns) to O(1). The resulting buffers
    /// are SharedBuffer-backed; mutations trigger copy-on-write.
    ///
    /// Without the `arena` feature, falls back to per-column concat.
    ///
    /// Categorical columns are merged into the dictionaries of the first table, remapping
    /// their codes. If the values of a column do not fit, that column uses a new dictionary.
    ///
    /// # Panics
    /// Panics if the unique values of a categorical column exceed the number of codes that
    /// its code type can represent, such as 256 for `u8`.
    fn consolidate(mut self) -> Table {
        if self.is_empty() {
            return Table::new_empty();
        }
        if self.len() == 1 {
            return self.into_iter().next().unwrap();
        }

        // Tables whose columns are consecutive windows over one allocation
        // join without copying. Cloning the first table's columns shares
        // their buffers.
        let mut cols = self[0].cols.to_vec();
        let adjacent = self[1..].iter().all(|table| {
            table.cols.len() == cols.len()
                && cols.iter_mut().zip(&table.cols).all(|(col, next)| {
                    match col.array.adjacent_window(&next.array) {
                        Some(array) => {
                            col.array = array;
                            col.null_count += next.null_count;
                            true
                        }
                        None => false,
                    }
                })
        });
        if adjacent {
            let n_rows = self.iter().map(|table| table.n_rows).sum();
            let table = Table::build(cols, n_rows, self[0].name.clone());
            #[cfg(feature = "table_metadata")]
            let table = {
                let mut t = table;
                t.metadata = self[0].metadata.clone();
                t
            };
            return table;
        }

        // Merge the dictionaries first, as the tables can have different ones.
        for col_idx in 0..self[0].cols.len() {
            let (first, rest) = self.split_at_mut(1);
            let first = from_ref(&first[0].cols[col_idx].array);
            let merged = rest.iter_mut().try_for_each(|table| {
                CategoryManagerT::merge_into(first, &mut table.cols[col_idx].array)
            });
            if merged.is_err() {
                // The dictionary of the first table is full.
                CategoryManagerT::merge_new(
                    self.iter_mut().map(|table| &mut table.cols[col_idx].array).collect(),
                );
            }
        }

        #[cfg(feature = "arena")]
        {
            let name = self[0].name.clone();
            let refs: Vec<&Table> = self.iter().collect();
            crate::structs::arena::consolidate_tables_arena(&refs, name)
        }
        #[cfg(not(feature = "arena"))]
        {
            consolidate_vec_concat(self)
        }
    }
}

#[cfg(feature = "chunked")]
#[cfg(not(feature = "arena"))]
fn consolidate_vec_concat(tables: Vec<Table>) -> Table {
    let n_cols = tables[0].cols.len();
    let mut unified_cols = Vec::with_capacity(n_cols);

    for col_idx in 0..n_cols {
        let field = tables[0].cols[col_idx].field.clone();
        let mut arr = tables[0].cols[col_idx].array.clone();
        for table in tables.iter().skip(1) {
            arr.concat_array(&table.cols[col_idx].array);
        }
        let null_count = arr.null_count();
        unified_cols.push(FieldArray {
            field,
            array: arr,
            null_count,
        });
    }

    let n_rows = unified_cols.first().map(|c| c.len()).unwrap_or(0);
    let name = tables[0].name.clone();
    let table = Table::build(unified_cols, n_rows, name);
    #[cfg(feature = "table_metadata")]
    {
        let mut t = table;
        t.metadata = tables[0].metadata.clone();
        t
    }
    #[cfg(not(feature = "table_metadata"))]
    table
}

impl Display for Table {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        if self.cols.is_empty() {
            return writeln!(f, "Table  \"{}\" [0 rows × 0 cols] – empty", self.name);
        }

        // Gather column metadata & cell strings (with null handling)
        let row_indices = preview_rows(f, self.n_rows);

        // column header strings and tracked widths
        let mut headers: Vec<String> = Vec::with_capacity(self.cols.len());
        let mut widths: Vec<usize> = Vec::with_capacity(self.cols.len());

        for col in &self.cols {
            let hdr = format!("{}:{}", col.field.name(), col.field.dtype);
            widths.push(hdr.len());
            headers.push(hdr);
        }

        // matrix of cell strings
        let mut rows: Vec<Vec<String>> = Vec::with_capacity(row_indices.len());

        for &row_idx in &row_indices {
            let mut row: Vec<String> = Vec::with_capacity(self.cols.len());

            for (col_idx, col) in self.cols.iter().enumerate() {
                let val = value_to_string(&col.array, row_idx);
                widths[col_idx] = widths[col_idx].max(val.len());
                row.push(val);
            }
            rows.push(row);
        }

        // row-index column (“idx”)
        let idx_width = usize::max(
            3, // “idx”
            ((self.n_rows.saturating_sub(1)) as f64).log10().floor() as usize + 1,
        );

        // Render header
        writeln!(
            f,
            "Table \"{}\" [{} rows × {} cols]",
            self.name,
            self.n_rows,
            self.cols.len()
        )?;
        print_rule(f, idx_width, &widths)?;
        print_header_row(f, idx_width, &headers, &widths)?;
        print_rule(f, idx_width, &widths)?;

        // Render body
        for (logical_row, cells) in rows.iter().enumerate() {
            let physical_row = row_indices[logical_row];
            write!(f, "| {idx:^w$} |", idx = physical_row, w = idx_width)?;
            for (col_idx, cell) in cells.iter().enumerate() {
                write!(f, " {val:^w$} |", val = cell, w = widths[col_idx])?;
            }
            writeln!(f)?;
            if logical_row == 9 && row_indices.len() < self.n_rows {
                print_ellipsis_row(f, idx_width, &widths)?;
            }
        }
        print_rule(f, idx_width, &widths)
    }
}

// ===== Selection Trait Implementations =====

#[cfg(all(feature = "views", feature = "select"))]
impl ColumnSelection for Table {
    type View = TableV;
    type ColumnView = ArrayV;
    type ColumnOwned = FieldArray;

    fn c<S: FieldSelector>(&self, selection: S) -> TableV {
        let all_fields: Vec<Arc<Field>> = self.cols.iter().map(|fa| fa.field.clone()).collect();
        let col_indices = selection.resolve_fields(&all_fields);

        // If selecting all columns in table order, create a full view without filtering
        if col_indices.iter().copied().eq(0..all_fields.len()) {
            let cols = self.cols.iter().map(|fa| ArrayV::from(fa.clone())).collect();
            return TableV::new(self.name.clone(), all_fields, cols, 0, self.n_rows);
        }

        // Create a view with only the selected columns
        let selected_fields: Vec<Arc<Field>> = col_indices
            .iter()
            .filter_map(|&i| self.cols.get(i).map(|fa| fa.field.clone()))
            .collect();
        let selected_cols: Vec<ArrayV> = col_indices
            .iter()
            .filter_map(|&i| self.cols.get(i).map(|fa| ArrayV::from(fa.clone())))
            .collect();

        TableV::new(self.name.clone(), selected_fields, selected_cols, 0, self.n_rows)
    }

    fn get(&self, field: &str) -> Option<FieldArray> {
        self.col_name_index(field).map(|idx| self.cols[idx].clone())
    }

    fn col_ix(&self, idx: usize) -> Option<ArrayV> {
        self.cols.get(idx).map(|fa| ArrayV::from(fa.clone()))
    }

    fn col_vec(&self) -> Vec<ArrayV> {
        self.cols
            .iter()
            .map(|fa| ArrayV::from(fa.clone()))
            .collect()
    }

    fn get_cols(&self) -> Vec<Arc<Field>> {
        self.cols.iter().map(|fa| fa.field.clone()).collect()
    }
}

#[cfg(all(feature = "views", feature = "select"))]
impl RowSelection for Table {
    type View = TableV;

    fn r<S: DataSelector>(&self, selection: S) -> TableV {
        if selection.is_contiguous() {
            let (offset, len) = selection.resolve_range(self.n_rows);
            if len == 0 {
                return TableV::from_table(self.clone(), 0, 0);
            }
            TableV::from_table(self.clone(), offset, len)
        } else if let Some(positions) = selection.resolve_positions(self.n_rows) {
            TableV::from(TableV::from(self.clone()).gather_rows(&positions))
        } else {
            let mask = selection.resolve_mask(self.n_rows);
            let table_v = TableV::from(self.clone());
            let materialised_table = table_v.gather_rows_mask(&mask);
            TableV::from(materialised_table)
        }
    }

    fn get_row_count(&self) -> usize {
        self.n_rows
    }
}

/// Ergonomic constructor for a [`Table`] from named columns.
///
/// The first argument is the table name. Subsequent arguments are
/// `FieldArray` columns, comma-separated. An empty table is built when
/// only a name is provided.
///
/// # Example
/// ```
/// use minarrow::{fa_f64, fa_i32, tbl};
///
/// let t = tbl!("orders",
///     fa_i32!("id", 1, 2, 3),
///     fa_f64!("qty", 10.0, 20.0, 30.0),
/// );
/// assert_eq!(t.name(), "orders");
/// assert_eq!(t.cols.len(), 2);
/// assert_eq!(t.n_rows, 3);
/// ```
#[macro_export]
macro_rules! tbl {
    ($name:expr, $($col:expr),+ $(,)?) => {
        $crate::Table::new(
            ::std::string::String::from($name),
            ::std::option::Option::Some(::std::vec::Vec::from([$($col),+])),
        )
    };
    ($name:expr) => {
        $crate::Table::new(::std::string::String::from($name), ::std::option::Option::None)
    };
}

impl From<Array> for Table {
    /// Presents a single array as a one-column table, naming the column by
    /// position since a standalone array carries no field of its own.
    fn from(value: Array) -> Self {
        Table::new("array".to_string(), Some(vec![FieldArray::from_arr("column_0", value)]))
    }
}

impl TryFrom<Vec<Table>> for Table {
    type Error = MinarrowError;

    /// Joins a sequence of tables end to end by rows.
    ///
    /// The pieces must share a schema, which the join itself enforces. An
    /// empty sequence yields the typed-empty table.
    fn try_from(value: Vec<Table>) -> Result<Self, Self::Error> {
        let mut pieces = value.into_iter();
        let Some(mut joined) = pieces.next() else {
            return Ok(Table::new_empty());
        };
        for next in pieces {
            joined = joined.concat(next)?;
        }
        Ok(joined)
    }
}

impl TryFrom<Table> for Array {
    type Error = MinarrowError;

    /// Converts a one-column table to its array.
    ///
    /// One-column projections produce tables of this form. Tables with more
    /// than one column return `MinarrowError::TypeError` with the column count.
    fn try_from(value: Table) -> Result<Self, Self::Error> {
        match value.n_cols() {
            1 => Ok(value.cols()[0].array.clone()),
            n => Err(MinarrowError::TypeError {
                from: "Table",
                to: "Array",
                message: Some(format!("Expected a table with one column, found {n} columns")),
            }),
        }
    }
}

impl TryFrom<Table> for FieldArray {
    type Error = MinarrowError;

    /// Converts a one-column table to its `FieldArray`, including the field.
    ///
    /// Tables with more than one column return `MinarrowError::TypeError` with
    /// the column count.
    fn try_from(value: Table) -> Result<Self, Self::Error> {
        match value.n_cols() {
            1 => Ok(value.cols()[0].clone()),
            n => Err(MinarrowError::TypeError {
                from: "Table",
                to: "FieldArray",
                message: Some(format!("Expected a table with one column, found {n} columns")),
            }),
        }
    }
}

#[cfg(feature = "scalar_type")]
impl TryFrom<Table> for Scalar {
    type Error = MinarrowError;

    /// Converts a table with one column and one row to the `Scalar` it holds.
    ///
    /// Null cells convert to `Scalar::Null`. Tables of any other shape return
    /// `MinarrowError::TypeError` with their column and row counts.
    fn try_from(value: Table) -> Result<Self, Self::Error> {
        match (value.n_cols(), value.n_rows) {
            (1, 1) => Ok(value.cols()[0].array.get_scalar(0).unwrap_or(Scalar::Null)),
            (cols, rows) => Err(MinarrowError::TypeError {
                from: "Table",
                to: "Scalar",
                message: Some(format!(
                    "Expected a table with one column and one row, found {cols} columns and {rows} rows"
                )),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structs::field_array::field_array;
    use crate::traits::masked_array::MaskedArray;
    #[cfg(all(feature = "views", feature = "select"))]
    use crate::traits::selection::ColumnSelection;
    use crate::{Array, BooleanArray, IntegerArray, NumericArray};
    use crate::ArrowType;
    #[cfg(all(feature = "views", feature = "chunked", feature = "size"))]
    use crate::{ByteSize, FloatArray, StringArray};
    use crate::{fa_bool, fa_i32, fa_i64, fa_u32};
    #[cfg(feature = "chunked")]
    use crate::{CategoricalArray, Dictionary, fa_cat32, fa_cat32_opt};
    #[cfg(all(feature = "chunked", feature = "default_categorical_8"))]
    use crate::{fa_cat8, fa_cat8_opt};
    #[cfg(all(feature = "chunked", feature = "default_categorical_8"))]
    use std::ops::Range;

    fn null_column(name: &str) -> FieldArray {
        FieldArray::new(Field::new(name, ArrowType::Null, true, None), Array::Null)
    }

    #[test]
    fn null_columns_do_not_set_the_row_count() {
        let null_last = Table::new("null_last", Some(vec![fa_i64!("values", 1, 2, 3), null_column("empty")]));
        assert_eq!(null_last.n_rows(), 3);
        let null_first = Table::new("null_first", Some(vec![null_column("empty"), fa_i64!("values", 1, 2, 3)]));
        assert_eq!(null_first.n_rows(), 3);
    }

    #[test]
    fn a_table_of_null_columns_has_no_rows() {
        let table = Table::new("only_null", Some(vec![null_column("a"), null_column("b")]));
        assert_eq!(table.n_rows(), 0);
    }

    #[cfg(all(feature = "views", feature = "chunked", feature = "size"))]
    fn view_batch_table(rows: usize) -> Table {
        let ids: Vec<i32> = (0..rows as i32).collect();
        let values: Vec<f64> = (0..rows).map(|i| i as f64 * 0.5).collect();
        let labels: Vec<String> = (0..rows).map(|i| format!("row_{}", i)).collect();
        let label_refs: Vec<&str> = labels.iter().map(|s| s.as_str()).collect();
        Table::new(
            "bench".to_string(),
            Some(vec![
                FieldArray::from_arr("ids", IntegerArray::<i32>::from_slice(&ids)),
                FieldArray::from_arr("values", FloatArray::<f64>::from_slice(&values)),
                FieldArray::from_arr("labels", StringArray::<u32>::from_slice(&label_refs)),
            ]),
        )
    }

    #[test]
    fn one_column_table_converts_to_its_field_array() {
        let t = crate::tbl!("single", crate::fa_i32!("x", 1, 2, 3));
        let column = FieldArray::try_from(t).unwrap();
        assert_eq!(column.field.name(), "x");
        assert_eq!(column.len(), 3);
    }

    #[test]
    fn wider_table_does_not_convert_to_a_field_array() {
        let t = crate::tbl!("pair", crate::fa_i32!("x", 1), crate::fa_i32!("y", 2));
        assert!(FieldArray::try_from(t).is_err());
    }

    #[cfg(feature = "scalar_type")]
    #[test]
    fn one_cell_table_converts_to_its_scalar() {
        let t = crate::tbl!("cell", crate::fa_i32!("x", 7));
        assert_eq!(Scalar::try_from(t).unwrap(), Scalar::Int32(7));
    }

    #[cfg(feature = "scalar_type")]
    #[test]
    fn table_with_several_rows_does_not_convert_to_a_scalar() {
        let t = crate::tbl!("rows", crate::fa_i32!("x", 1, 2));
        assert!(Scalar::try_from(t).is_err());
    }

    #[test]
    #[cfg(all(feature = "views", feature = "chunked", feature = "size"))]
    fn views_tile_the_table_with_a_remainder() {
        let rows = 1300;
        let table = view_batch_table(rows);
        let per_row = (table.est_bytes() / rows).max(1);
        let st = table.get_views_for_target_batch_size(500 * per_row);
        let counts: Vec<usize> = st.slices.iter().map(|s| s.len).collect();
        assert_eq!(counts, vec![500, 500, 300]);
        assert_eq!(st.len, rows);
        let offsets: Vec<usize> = st.slices.iter().map(|s| s.offset).collect();
        assert_eq!(offsets, vec![0, 500, 1000]);
    }

    #[test]
    #[cfg(all(feature = "views", feature = "chunked", feature = "size"))]
    fn views_read_the_parent_rows_in_place() {
        let rows = 1200;
        let table = view_batch_table(rows);
        let per_row = (table.est_bytes() / rows).max(1);
        let st = table.get_views_for_target_batch_size(500 * per_row);
        let parent_ptr = match &table.cols[0].array {
            Array::NumericArray(NumericArray::Int32(a)) => a.data.as_slice().as_ptr(),
            _ => panic!("expected Int32 column"),
        };
        let mut row = 0usize;
        for view in &st.slices {
            // The view's array is the parent array behind a reference
            // count, so its buffer pointer matches the parent's.
            let (array, offset, len) = view.cols[0].as_tuple_ref();
            assert_eq!(offset, row);
            match array {
                Array::NumericArray(NumericArray::Int32(a)) => {
                    assert_eq!(a.data.as_slice().as_ptr(), parent_ptr);
                    for i in 0..len {
                        assert_eq!(a.data.as_slice()[offset + i], (row + i) as i32);
                    }
                }
                _ => panic!("expected Int32 column"),
            }
            for i in 0..view.len {
                assert_eq!(
                    view.cols[2].get_str(i).unwrap(),
                    format!("row_{}", row + i)
                );
            }
            row += view.len;
        }
        assert_eq!(row, rows);
    }

    #[test]
    #[cfg(all(feature = "views", feature = "chunked", feature = "size"))]
    fn table_within_target_returns_one_view() {
        let rows = 700;
        let table = view_batch_table(rows);
        let st = table.get_views_for_target_batch_size(usize::MAX);
        assert_eq!(st.slices.len(), 1);
        assert_eq!(st.slices[0].len, rows);
        assert_eq!(st.len, rows);
    }

    #[test]
    #[cfg(all(feature = "views", feature = "chunked", feature = "size"))]
    fn empty_table_returns_one_empty_view() {
        let table = Table::new("empty".to_string(), None);
        let st = table.get_views_for_target_batch_size(1024);
        assert_eq!(st.slices.len(), 1);
        assert_eq!(st.len, 0);
    }

    #[test]
    fn test_new_table() {
        let t = Table::new_empty();
        assert_eq!(t.n_cols(), 0);
        assert_eq!(t.n_rows(), 0);
        assert!(t.is_empty());
    }

    #[test]
    fn test_add_and_get_columns() {
        let mut t = Table::new_empty();
        t.add_col(fa_i32!("ints", 1, 2));
        t.add_col(fa_bool!("bools", true, false));

        assert_eq!(t.n_cols(), 2);
        assert_eq!(t.n_rows(), 2);
        assert!(!t.is_empty());

        // Test column access via cols()
        assert!(t.cols().get(0).is_some());
        assert!(t.cols().get(1).is_some());
        assert!(t.cols().get(2).is_none());
        assert_eq!(t.col_names(), vec!["ints", "bools"]);

        // Test column by name via col_name_index
        let idx = t.col_name_index("ints").unwrap();
        let col = t.cols().get(idx).unwrap();
        match &col.array {
            Array::NumericArray(NumericArray::Int32(a)) => assert_eq!(a.len(), 2),
            _ => panic!("ints column type mismatch"),
        }
    }

    #[cfg(all(feature = "views", feature = "select"))]
    #[test]
    fn test_column_selection_trait() {
        let mut t = Table::new_empty();
        t.add_col(fa_i32!("ints", 1, 2));
        t.add_col(fa_bool!("bools", true, false));

        // Test ColumnSelection trait methods
        assert!(t.col_ix(0).is_some());
        assert!(t.col_ix(1).is_some());
        assert!(t.col_ix(2).is_none());

        // col() returns TableV, col_ix(0) gets the single column as ArrayV
        let col_view = t.col("ints");
        assert_eq!(col_view.cols.len(), 1); // Column found
        let av = col_view.col_ix(0).unwrap();
        assert_eq!(col_view.fields[0].name(), "ints");
        match &av.array {
            Array::NumericArray(NumericArray::Int32(a)) => assert_eq!(a.len(), 2),
            _ => panic!("ints column type mismatch"),
        }
    }

    #[cfg(all(feature = "views", feature = "select"))]
    #[test]
    fn test_column_selection_of_every_column_keeps_the_selection_order() {
        let mut t = Table::new_empty();
        t.add_col(fa_i32!("ints", 1, 2));
        t.add_col(fa_bool!("bools", true, false));

        let view = t.c(vec!["bools", "ints"]);
        let names: Vec<&str> = view.fields.iter().map(|f| f.name()).collect();
        assert_eq!(names, ["bools", "ints"]);
        assert!(matches!(&view.col_ix(0).unwrap().array, Array::BooleanArray(_)));
    }

    #[test]
    #[should_panic(expected = "Column length mismatch")]
    fn test_column_length_mismatch_panics() {
        let mut t = Table::new_empty();
        t.add_col(fa_i32!("ints", 1, 2, 3));
        // This should panic due to mismatched row count
        t.add_col(fa_bool!("bools", true, false));
    }

    #[test]
    fn test_column_index_and_has_column() {
        let mut t = Table::new_empty();
        t.add_col(fa_i64!("foo"));
        assert_eq!(t.col_name_index("foo"), Some(0));
        assert_eq!(t.col_name_index("bar"), None);
        assert!(t.has_col("foo"));
        assert!(!t.has_col("bar"));
    }

    #[test]
    fn test_remove_column_by_name_and_index() {
        let mut t = Table::new_empty();
        t.add_col(fa_u32!("a", 10, 20));
        t.add_col(fa_bool!("b", true, false));

        assert!(t.remove_col("a"));
        assert!(!t.has_col("a"));
        assert_eq!(t.n_cols(), 1);

        assert!(t.remove_col_at(0));
        assert_eq!(t.n_cols(), 0);
        assert_eq!(t.n_rows(), 0);

        // Removing non-existent column
        assert!(!t.remove_col("not_there"));
        assert!(!t.remove_col_at(5));
    }

    #[test]
    fn test_clear() {
        let mut t = Table::new_empty();
        t.add_col(fa_i32!("x", 42));
        assert!(!t.is_empty());
        t.clear();
        assert!(t.is_empty());
        assert_eq!(t.n_cols(), 0);
        assert_eq!(t.n_rows(), 0);
    }

    #[test]
    fn test_columns() {
        let mut t = Table::new_empty();
        t.add_col(fa_i32!("c", 7));
        {
            let cols = t.cols();
            assert_eq!(cols.len(), 1);
        }
    }

    #[test]
    fn test_table_iter() {
        let mut t = Table::new_empty();
        t.add_col(fa_i32!("a", 1));
        t.add_col(fa_bool!("b", true));

        let names: Vec<_> = t.iter().map(|fa| fa.field.name()).collect();
        assert_eq!(names, ["a", "b"]);

        let names2: Vec<_> = (&t).into_iter().map(|fa| fa.field.name()).collect();
        assert_eq!(names2, ["a", "b"]);
    }

    #[cfg(feature = "views")]
    #[test]
    fn test_table_slice_and_slice() {
        let mut t = Table::new("foo", None);
        t.add_col(fa_i32!("ints", 1, 2, 3));
        t.add_col(fa_bool!("bools", true, false, true));

        let sliced = t.slice_clone(1, 2);
        assert_eq!(sliced.n_rows(), 2);
        // Access column by name index
        let idx = sliced.col_name_index("ints").unwrap();
        assert_eq!(sliced.cols().get(idx).unwrap().array.len(), 2);

        let view = t.slice(1, 2);
        assert_eq!(view.n_rows(), 2);
        // TableV is a zero-copy view - underlying array still has full length
        // The view's logical length is accessed via n_rows()
        assert!(view.col_name_index("bools").is_some());

        // // Zero-copy: view.table == &t via the underlying arrays
        // for (orig, sliced) in t.cols.iter().zip(view.cols.iter()) {
        //     use std::sync::Arc;

        //     assert!(Arc::ptr_eq(&orig.field, &sliced.field), "FieldArc pointer mismatch");
        // }
    }

    #[test]
    fn test_map_cols_by_name() {
        let mut t = Table::new_empty();
        t.add_col(fa_i32!("a", 1, 2));
        t.add_col(fa_i32!("b", 3, 4));

        // Test with all valid names
        let results = t.map_cols_by_name(&["a", "b"], |fa| fa.field.name().to_string());
        assert_eq!(results, vec!["a", "b"]);

        // Test with missing column (will warn but skip)
        let results = t.map_cols_by_name(&["a", "missing", "b"], |fa| fa.field.name().to_string());
        assert_eq!(results, vec!["a", "b"]);
    }

    #[test]
    fn test_map_cols_by_index() {
        let mut t = Table::new_empty();
        t.add_col(fa_i32!("a", 1, 2));
        t.add_col(fa_i32!("b", 3, 4));

        // Test with all valid indices
        let results = t.map_cols_by_index(&[0, 1], |fa| fa.field.name().to_string());
        assert_eq!(results, vec!["a", "b"]);

        // Test with out-of-bounds index (will warn but skip)
        let results = t.map_cols_by_index(&[0, 5, 1], |fa| fa.field.name().to_string());
        assert_eq!(results, vec!["a", "b"]);
    }

    #[test]
    fn test_table_insert_rows_prepend() {
        let mut t1 = Table::new_empty();
        t1.add_col(fa_i32!("a", 1, 2));
        t1.add_col(fa_i32!("b", 10, 20));

        let mut t2 = Table::new_empty();
        t2.add_col(fa_i32!("a", 99));
        t2.add_col(fa_i32!("b", 88));

        t1.insert_rows(0, &t2).unwrap();

        assert_eq!(t1.n_rows(), 3);
        match &t1.cols[0].array {
            Array::NumericArray(NumericArray::Int32(arr)) => {
                assert_eq!(arr.data.as_slice(), &[99, 1, 2]);
            }
            _ => panic!("wrong type"),
        }
        match &t1.cols[1].array {
            Array::NumericArray(NumericArray::Int32(arr)) => {
                assert_eq!(arr.data.as_slice(), &[88, 10, 20]);
            }
            _ => panic!("wrong type"),
        }
    }

    #[test]
    fn test_table_insert_rows_middle() {
        let mut t1 = Table::new_empty();
        t1.add_col(fa_i32!("a", 1, 2, 3));
        t1.add_col(fa_i32!("b", 10, 20, 30));

        let mut t2 = Table::new_empty();
        t2.add_col(fa_i32!("a", 99, 88));
        t2.add_col(fa_i32!("b", 77, 66));

        t1.insert_rows(1, &t2).unwrap();

        assert_eq!(t1.n_rows(), 5);
        match &t1.cols[0].array {
            Array::NumericArray(NumericArray::Int32(arr)) => {
                assert_eq!(arr.data.as_slice(), &[1, 99, 88, 2, 3]);
            }
            _ => panic!("wrong type"),
        }
        match &t1.cols[1].array {
            Array::NumericArray(NumericArray::Int32(arr)) => {
                assert_eq!(arr.data.as_slice(), &[10, 77, 66, 20, 30]);
            }
            _ => panic!("wrong type"),
        }
    }

    #[test]
    fn test_table_insert_rows_append() {
        let mut t1 = Table::new_empty();
        t1.add_col(fa_i32!("a", 1, 2));

        let mut t2 = Table::new_empty();
        t2.add_col(fa_i32!("a", 3, 4));

        t1.insert_rows(2, &t2).unwrap();

        assert_eq!(t1.n_rows(), 4);
        match &t1.cols[0].array {
            Array::NumericArray(NumericArray::Int32(arr)) => {
                assert_eq!(arr.data.as_slice(), &[1, 2, 3, 4]);
            }
            _ => panic!("wrong type"),
        }
    }

    #[test]
    fn test_table_insert_rows_schema_mismatch() {
        let mut t1 = Table::new_empty();
        t1.add_col(fa_i32!("a"));

        let mut t2 = Table::new_empty();
        t2.add_col(fa_i32!("b"));

        let result = t1.insert_rows(0, &t2);
        assert!(result.is_err());
    }

    #[test]
    fn test_table_insert_rows_out_of_bounds() {
        let mut t1 = Table::new_empty();
        t1.add_col(fa_i32!("a", 1));

        let t2 = Table::new_empty();
        let result = t1.insert_rows(10, &t2);
        assert!(result.is_err());
    }

    // Decimal columns rebuilt from scalars carry the full column type

    #[cfg(all(feature = "decimal", feature = "scalar_type"))]
    #[test]
    fn test_table_concat_decimal_column_rebuilt_from_scalars() {
        use crate::ffi::arrow_dtype::ArrowType;
        use crate::{DecimalArray, MaskedArray, Scalar};

        let mut target = Table::new_empty();
        target.add_col(fa_i64!("id", 1, 2));
        target.add_col(FieldArray::from_arr(
            "price",
            Array::from_decimal64(DecimalArray::<i64>::from_slice(&[10050, 20075], 18, 4)),
        ));

        let mut added = Table::new_empty();
        added.add_col(fa_i64!("id", 3));
        added.add_col(FieldArray::from_arr(
            "price",
            Array::from_scalars(&[Scalar::Decimal64(30010, 18, 4)]),
        ));
        assert_eq!(added.cols[1].field.dtype, ArrowType::Decimal64(18, 4));

        let combined = target.concat(added).unwrap();
        assert_eq!(combined.n_rows(), 3);
        assert_eq!(combined.cols[1].field.dtype, ArrowType::Decimal64(18, 4));
        match &combined.cols[1].array {
            Array::NumericArray(NumericArray::Decimal64(arr)) => {
                assert_eq!(arr.precision, 18);
                assert_eq!(arr.scale, 4);
                assert_eq!(arr.get(2), Some(30010));
            }
            other => panic!("Expected Decimal64 array, got {:?}", other),
        }
    }

    #[cfg(all(feature = "decimal", feature = "scalar_type"))]
    #[test]
    fn test_table_concat_scalar_rebuilt_decimal_column_first_operand() {
        use crate::ffi::arrow_dtype::ArrowType;
        use crate::{DecimalArray, Scalar};

        let mut rebuilt = Table::new_empty();
        rebuilt.add_col(FieldArray::from_arr(
            "price",
            Array::from_scalars(&[Scalar::Decimal64(30010, 18, 4)]),
        ));

        let mut typed = Table::new_empty();
        typed.add_col(FieldArray::from_arr(
            "price",
            Array::from_decimal64(DecimalArray::<i64>::from_slice(&[10050], 18, 4)),
        ));

        let combined = rebuilt.concat(typed).unwrap();
        assert_eq!(combined.n_rows(), 2);
        assert_eq!(combined.cols[0].field.dtype, ArrowType::Decimal64(18, 4));
        match &combined.cols[0].array {
            Array::NumericArray(NumericArray::Decimal64(arr)) => assert_eq!(arr.precision, 18),
            other => panic!("Expected Decimal64 array, got {:?}", other),
        }
    }

    #[cfg(feature = "decimal")]
    #[test]
    fn test_table_concat_differing_decimal_precision_is_a_type_mismatch() {
        use crate::DecimalArray;

        let mut t1 = Table::new_empty();
        t1.add_col(FieldArray::from_arr(
            "price",
            Array::from_decimal64(DecimalArray::<i64>::from_slice(&[10050], 18, 4)),
        ));

        let mut t2 = Table::new_empty();
        t2.add_col(FieldArray::from_arr(
            "price",
            Array::from_decimal64(DecimalArray::<i64>::from_slice(&[20075], 12, 4)),
        ));

        let err = t1.concat(t2).unwrap_err();
        assert!(
            format!("{}", err).contains("type mismatch"),
            "Expected type mismatch error, got: {}",
            err
        );
    }

    #[cfg(all(feature = "decimal", feature = "scalar_type"))]
    #[test]
    fn test_table_insert_rows_decimal_rows_rebuilt_from_scalars() {
        use crate::ffi::arrow_dtype::ArrowType;
        use crate::{DecimalArray, Scalar};

        let mut typed = Table::new_empty();
        typed.add_col(FieldArray::from_arr(
            "price",
            Array::from_decimal64(DecimalArray::<i64>::from_slice(&[10050], 18, 4)),
        ));

        let mut rebuilt = Table::new_empty();
        rebuilt.add_col(FieldArray::from_arr(
            "price",
            Array::from_scalars(&[Scalar::Decimal64(20075, 18, 4)]),
        ));

        typed.insert_rows(1, &rebuilt).unwrap();
        assert_eq!(typed.n_rows(), 2);
        assert_eq!(typed.cols[0].field.dtype, ArrowType::Decimal64(18, 4));
    }

    #[cfg(all(feature = "decimal", feature = "scalar_type"))]
    #[test]
    fn test_table_insert_rows_decimal_precision_mismatch_is_a_type_mismatch() {
        use crate::{DecimalArray, Scalar};

        let mut typed = Table::new_empty();
        typed.add_col(FieldArray::from_arr(
            "price",
            Array::from_decimal64(DecimalArray::<i64>::from_slice(&[10050], 18, 4)),
        ));

        let mut narrower = Table::new_empty();
        narrower.add_col(FieldArray::from_arr(
            "price",
            Array::from_scalars(&[Scalar::Decimal64(20075, 12, 4)]),
        ));

        assert!(typed.insert_rows(1, &narrower).is_err());
    }

    #[cfg(feature = "chunked")]
    #[test]
    fn test_table_split_basic() {
        let mut t = Table::new_empty();
        t.add_col(fa_i32!("a", 1, 2, 3, 4));
        t.add_col(fa_i32!("b", 10, 20, 30, 40));

        let super_table = t.split(2).unwrap();

        assert_eq!(super_table.n_batches(), 2);
        assert_eq!(super_table.batches[0].n_rows(), 2);
        assert_eq!(super_table.batches[1].n_rows(), 2);

        match &super_table.batches[0].cols[0].array {
            Array::NumericArray(NumericArray::Int32(arr)) => {
                assert_eq!(arr.data.as_slice(), &[1, 2]);
            }
            _ => panic!("wrong type"),
        }

        match &super_table.batches[1].cols[0].array {
            Array::NumericArray(NumericArray::Int32(arr)) => {
                assert_eq!(arr.data.as_slice(), &[3, 4]);
            }
            _ => panic!("wrong type"),
        }
    }

    #[cfg(feature = "chunked")]
    #[test]
    fn test_table_split_invalid_index() {
        let mut t1 = Table::new_empty();
        t1.add_col(fa_i32!("a", 1, 2));
        assert!(t1.split(0).is_err());

        let mut t2 = Table::new_empty();
        t2.add_col(fa_i32!("a", 1, 2));
        assert!(t2.split(2).is_err());

        let mut t3 = Table::new_empty();
        t3.add_col(fa_i32!("a", 1, 2));
        assert!(t3.split(10).is_err());
    }

    #[cfg(feature = "chunked")]
    #[test]
    fn consolidate_remaps_codes_from_other_dictionaries() {
        let tables = vec![
            tbl!("t", fa_i32!("id", 1, 2), fa_cat32!("city", "Perth", "Sydney")),
            tbl!("t", fa_i32!("id", 3, 4), fa_cat32_opt!("city", Some("Hobart"), None::<&str>)),
            tbl!("t", fa_i32!("id", 5, 6), fa_cat32!("city", "Sydney", "Hobart")),
        ];
        let first = CategoryManagerT::install_from(&tables[0].cols[1].array).unwrap();
        let others = tables[1..].to_vec();

        let table = tables.consolidate();
        let expected =
            [Some("Perth"), Some("Sydney"), Some("Hobart"), None, Some("Sydney"), Some("Hobart")];
        let city = table.cols[1].array.str().cat32();
        assert_eq!(city.iter_str_opt().collect::<Vec<_>>(), expected);
        assert_eq!(table.cols[1].null_count(), 1);
        assert_eq!(table.cols[0].array.clone().num().i32().data.as_slice(), &[1, 2, 3, 4, 5, 6]);
        assert!(first.shares_with(&table.cols[1].array));

        // Copies of the tables are not affected.
        assert_eq!(others[0].cols[1].array.str().cat32().get_str(0), Some("Hobart"));
        assert_eq!(others[1].cols[1].array.str().cat32().get_str(0), Some("Sydney"));
    }

    #[cfg(all(feature = "chunked", feature = "default_categorical_8"))]
    #[test]
    fn consolidate_remaps_u8_codes_from_other_dictionaries() {
        let tables = vec![
            tbl!("t", fa_cat8!("city", "Perth", "Sydney")),
            tbl!("t", fa_cat8_opt!("city", Some("Hobart"), None::<&str>, Some("Sydney"))),
        ];
        let table = tables.consolidate();
        let expected = [Some("Perth"), Some("Sydney"), Some("Hobart"), None, Some("Sydney")];
        assert_eq!(table.cols[0].array.str().cat8().iter_str_opt().collect::<Vec<_>>(), expected);
    }

    #[cfg(feature = "chunked")]
    #[test]
    fn consolidate_keeps_a_dictionary_that_the_tables_share() {
        let table = tbl!("t", fa_cat32!("city", "Perth", "Sydney", "Hobart"));
        let source = table.cols[0].array.str().cat32();
        let result = vec![table.clone(), table].consolidate();
        let city = result.cols[0].array.str().cat32();
        assert_eq!(city.indices(), &[0, 1, 2, 0, 1, 2]);
        assert!(city.dictionary.shares_with(&source.dictionary));
        assert_eq!(source.dictionary.len(), 3);
    }

    #[cfg(all(feature = "chunked", feature = "views"))]
    #[test]
    fn consolidate_joins_consecutive_categorical_windows_without_copying() {
        let table = tbl!("t", fa_cat32!("city", "Perth", "Sydney", "Hobart", "Perth")).into_shared();
        let source = table.cols[0].array.str().cat32();
        let windows = vec![table.slice(0, 1).to_table(), table.slice(1, 3).to_table()];
        let result = windows.consolidate();
        let city = result.cols[0].array.str().cat32();
        assert_eq!(city.iter_str().collect::<Vec<_>>(), ["Perth", "Sydney", "Hobart", "Perth"]);
        assert_eq!(city.indices().as_ptr(), source.indices().as_ptr());
        assert!(city.dictionary.shares_with(&source.dictionary));
    }

    // Only the column that does not fit uses a new dictionary.
    #[cfg(feature = "chunked")]
    #[test]
    fn consolidate_uses_a_new_dictionary_when_the_first_is_full() {
        let mut city = CategoricalArray::new_existing_dict(
            Vec64::<u32>::new(),
            Arc::new(Dictionary::with_capacity(2)),
            None,
        );
        city.extend(["Perth", "Sydney"].into_iter());
        let city = FieldArray::from_arr("city", Array::from_categorical32(city));
        let tables = vec![
            tbl!("t", city, fa_cat32!("state", "WA", "NSW")),
            tbl!("t", fa_cat32!("city", "Sydney", "Hobart"), fa_cat32!("state", "NSW", "TAS")),
            tbl!("t", fa_cat32!("city", "Darwin", "Perth"), fa_cat32!("state", "NT", "WA")),
        ];
        let first = tables[0].clone();

        let table = tables.consolidate();
        let cities = table.cols[0].array.str().cat32();
        let states = table.cols[1].array.str().cat32();
        assert_eq!(
            cities.iter_str().collect::<Vec<_>>(),
            ["Perth", "Sydney", "Sydney", "Hobart", "Darwin", "Perth"]
        );
        assert_eq!(states.iter_str().collect::<Vec<_>>(), ["WA", "NSW", "NSW", "TAS", "NT", "WA"]);
        assert!(!CategoryManagerT::ptr_eq(&first.cols[0].array, &table.cols[0].array));
        assert!(CategoryManagerT::ptr_eq(&first.cols[1].array, &table.cols[1].array));

        // The copy of the first table is not affected.
        let city = first.cols[0].array.str().cat32();
        assert_eq!(city.iter_str().collect::<Vec<_>>(), ["Perth", "Sydney"]);
        assert_eq!(city.unique_values().len(), 2);
    }

    #[cfg(all(feature = "chunked", feature = "default_categorical_8"))]
    #[test]
    #[should_panic(expected = "The categorical values exceed the 256 codes of u8")]
    fn consolidate_panics_beyond_the_code_width() {
        let table = |range: Range<usize>| {
            let values: Vec<String> = range.map(|i| i.to_string()).collect();
            let values: Vec64<&str> = values.iter().map(String::as_str).collect();
            tbl!("t", fa_cat8!("id", @vec64 values))
        };
        vec![table(0..200), table(200..400)].consolidate();
    }

    #[cfg(all(feature = "views", feature = "select"))]
    #[test]
    fn test_row_selection_to_table_column_lengths() {
        use crate::traits::selection::RowSelection;

        let mut ids = IntegerArray::<i32>::default();
        let mut flags = BooleanArray::default();
        for i in 0..10 {
            ids.push(i + 1);
            flags.push(i % 2 == 0);
        }

        let mut t = Table::new_empty();
        t.add_col(field_array("ids", Array::from_int32(ids)));
        t.add_col(field_array("flags", Array::from_bool(flags)));
        assert_eq!(t.n_rows(), 10);

        // Contiguous range selection via r()
        let result = t.r(0..5).to_table();
        assert_eq!(result.n_rows(), 5);
        for col in &result.cols {
            assert_eq!(
                col.array.len(),
                5,
                "Column '{}' has {} elements after r(0..5), expected 5",
                col.field.name(),
                col.array.len()
            );
        }

        // Offset range
        let result = t.r(3..7).to_table();
        assert_eq!(result.n_rows(), 4);
        for col in &result.cols {
            assert_eq!(col.array.len(), 4);
        }
        // Verify values: ids should be [4, 5, 6, 7]
        match &result.cols[0].array {
            Array::NumericArray(NumericArray::Int32(a)) => {
                let vals: Vec<i32> = (0..a.len()).map(|i| a.get(i).unwrap()).collect();
                assert_eq!(vals, vec![4, 5, 6, 7]);
            }
            _ => panic!("unexpected type"),
        }

        // Equivalence with slice
        let via_r = t.r(2..8).to_table();
        let via_slice = t.slice(2, 6).to_table();
        assert_eq!(via_r.n_rows(), via_slice.n_rows());
        for (r_col, s_col) in via_r.cols.iter().zip(via_slice.cols.iter()) {
            assert_eq!(r_col.array.len(), s_col.array.len());
        }

        // Empty selection
        let result = t.r(0..0).to_table();
        assert_eq!(result.n_rows(), 0);
        for col in &result.cols {
            assert_eq!(col.array.len(), 0);
        }
    }

    // --- Table::from_arena tests ---

    #[cfg(feature = "arena")]
    mod arena_tests {
        use crate::Bitmask;
        use crate::ffi::arrow_dtype::ArrowType;
        use crate::structs::arena::{AAMaker, Arena};
        use crate::structs::field::Field;
        use crate::structs::table::Table;
        use crate::traits::masked_array::MaskedArray;
        use std::sync::Arc;

        #[test]
        fn test_from_arena_integer_and_float() {
            let ids: Vec<i32> = vec![10, 20, 30];
            let prices: Vec<f64> = vec![1.5, 2.5, 3.5];

            let mut arena = Arena::with_capacity(4096);
            let r_ids = arena.push_slice(&ids);
            let r_prices = arena.push_slice(&prices);

            let schema = vec![
                Arc::new(Field::new("id", ArrowType::Int32, false, None)),
                Arc::new(Field::new("price", ArrowType::Float64, false, None)),
            ];
            let regions = vec![
                AAMaker::Primitive {
                    data: r_ids,
                    mask: None,
                },
                AAMaker::Primitive {
                    data: r_prices,
                    mask: None,
                },
            ];

            let table = Table::from_arena("test", &schema, arena, regions, 3);
            assert_eq!(table.n_rows(), 3);
            assert_eq!(table.n_cols(), 2);
            assert_eq!(table.cols[0].field.name(), "id");
            assert_eq!(table.cols[1].field.name(), "price");

            // Verify values
            if let crate::Array::NumericArray(crate::NumericArray::Int32(a)) = &table.cols[0].array
            {
                assert_eq!(a.get(0), Some(10));
                assert_eq!(a.get(2), Some(30));
            } else {
                panic!("Expected Int32 array");
            }

            if let crate::Array::NumericArray(crate::NumericArray::Float64(a)) =
                &table.cols[1].array
            {
                assert_eq!(a.get(0), Some(1.5));
                assert_eq!(a.get(2), Some(3.5));
            } else {
                panic!("Expected Float64 array");
            }
        }

        #[test]
        fn test_from_arena_string_columns() {
            let strings = ["hello", "world", "foo"];
            let mut offsets: Vec<u32> = Vec::with_capacity(4);
            let mut data: Vec<u8> = Vec::new();
            offsets.push(0);
            for s in &strings {
                data.extend_from_slice(s.as_bytes());
                offsets.push(data.len() as u32);
            }

            let mut arena = Arena::with_capacity(4096);
            let r_offsets = arena.push_slice(&offsets);
            let r_data = arena.push_slice(&data);

            let schema = vec![Arc::new(Field::new("text", ArrowType::String, true, None))];
            let regions = vec![AAMaker::String {
                offsets: r_offsets,
                data: r_data,
                mask: None,
            }];

            let table = Table::from_arena("str_test", &schema, arena, regions, 3);
            assert_eq!(table.n_rows(), 3);

            if let crate::Array::TextArray(
                crate::enums::collections::text_array::TextArray::String32(a),
            ) = &table.cols[0].array
            {
                assert_eq!(a.get_str(0), Some("hello"));
                assert_eq!(a.get_str(1), Some("world"));
                assert_eq!(a.get_str(2), Some("foo"));
            } else {
                panic!("Expected String32 array");
            }
        }

        #[test]
        fn test_from_arena_nullable_columns() {
            let values: Vec<i64> = vec![100, 200, 300, 400];
            let mut mask = Bitmask::new_set_all(4, true);
            mask.set(1, false); // second value is null
            mask.set(3, false); // fourth value is null

            let mut arena = Arena::with_capacity(4096);
            let r_data = arena.push_slice(&values);
            let r_mask = arena.push_bitmask(&mask);

            let schema = vec![Arc::new(Field::new("vals", ArrowType::Int64, true, None))];
            let regions = vec![AAMaker::Primitive {
                data: r_data,
                mask: Some(r_mask),
            }];

            let table = Table::from_arena("nullable", &schema, arena, regions, 4);
            assert_eq!(table.n_rows(), 4);
            assert_eq!(table.cols[0].null_count, 2);

            if let crate::Array::NumericArray(crate::NumericArray::Int64(a)) = &table.cols[0].array
            {
                assert_eq!(a.get(0), Some(100));
                assert_eq!(a.get(1), None);
                assert_eq!(a.get(2), Some(300));
                assert_eq!(a.get(3), None);
            } else {
                panic!("Expected Int64 array");
            }
        }

        #[test]
        fn test_from_arena_boolean_and_categorical() {
            use crate::ffi::arrow_dtype::CategoricalIndexType;
            use vec64::Vec64;

            // Boolean column: true, false, true
            let mut bool_data = Bitmask::new_set_all(3, true);
            bool_data.set(1, false);

            let mut arena = Arena::with_capacity(4096);
            let r_bool = arena.push_bitmask(&bool_data);

            // Categorical column
            let indices: Vec<u32> = vec![0, 1, 0];
            let r_cat_idx = arena.push_slice(&indices);

            let mut unique = Vec64::new();
            unique.push("cat_a".to_string());
            unique.push("cat_b".to_string());

            let schema = vec![
                Arc::new(Field::new("flag", ArrowType::Boolean, false, None)),
                Arc::new(Field::new(
                    "category",
                    ArrowType::Dictionary(CategoricalIndexType::UInt32),
                    false,
                    None,
                )),
            ];
            let regions = vec![
                AAMaker::Boolean {
                    data: r_bool,
                    mask: None,
                },
                AAMaker::Categorical {
                    indices: r_cat_idx,
                    mask: None,
                    unique_values: unique,
                },
            ];

            let table = Table::from_arena("mixed", &schema, arena, regions, 3);
            assert_eq!(table.n_rows(), 3);
            assert_eq!(table.n_cols(), 2);

            if let crate::Array::BooleanArray(a) = &table.cols[0].array {
                assert_eq!(a.get(0), Some(true));
                assert_eq!(a.get(1), Some(false));
                assert_eq!(a.get(2), Some(true));
            } else {
                panic!("Expected BooleanArray");
            }

            if let crate::Array::TextArray(
                crate::enums::collections::text_array::TextArray::Categorical32(a),
            ) = &table.cols[1].array
            {
                assert_eq!(a.get_str(0), Some("cat_a"));
                assert_eq!(a.get_str(1), Some("cat_b"));
                assert_eq!(a.get_str(2), Some("cat_a"));
            } else {
                panic!("Expected Categorical32 array");
            }
        }

        #[test]
        fn test_from_arena_shared_buffer_backed() {
            let col1: Vec<i32> = vec![1, 2, 3];
            let col2: Vec<f64> = vec![4.0, 5.0, 6.0];

            let mut arena = Arena::with_capacity(4096);
            let r1 = arena.push_slice(&col1);
            let r2 = arena.push_slice(&col2);

            let schema = vec![
                Arc::new(Field::new("a", ArrowType::Int32, false, None)),
                Arc::new(Field::new("b", ArrowType::Float64, false, None)),
            ];
            let regions = vec![
                AAMaker::Primitive {
                    data: r1,
                    mask: None,
                },
                AAMaker::Primitive {
                    data: r2,
                    mask: None,
                },
            ];

            let table = Table::from_arena("shared", &schema, arena, regions, 3);

            // Verify all buffers are SharedBuffer-backed
            if let crate::Array::NumericArray(crate::NumericArray::Int32(a)) = &table.cols[0].array
            {
                assert!(a.data.is_shared());
            } else {
                panic!("Expected Int32");
            }
            if let crate::Array::NumericArray(crate::NumericArray::Float64(a)) =
                &table.cols[1].array
            {
                assert!(a.data.is_shared());
            } else {
                panic!("Expected Float64");
            }
        }
    }

    #[cfg(feature = "views")]
    mod into_shared {
        use std::mem::size_of;

        use super::*;
        use crate::{Buffer, CategoricalArray, FloatArray, StringArray, TextArray, Vec64};
        #[cfg(feature = "decimal")]
        use crate::DecimalArray;
        #[cfg(feature = "datetime")]
        use crate::{DatetimeArray, Dt, TemporalArray, TimeUnit};

        const ROWS: usize = 600;

        fn null_mask() -> Bitmask {
            let bits: Vec<bool> = (0..ROWS).map(|i| i % 3 != 0).collect();
            Bitmask::from_bools(&bits)
        }

        fn owned<T>(values: impl Iterator<Item = T>) -> Buffer<T> {
            Buffer::from(values.collect::<Vec64<T>>())
        }

        // Each enabled value type is represented by a nullable column with owned buffers.
        fn every_type_table() -> Table {
            macro_rules! numeric {
                ($name:literal, $variant:ident, $array:ident, $t:ty) => {
                    FieldArray::from_arr(
                        $name,
                        Array::NumericArray(NumericArray::$variant(Arc::new($array::<$t>::new(
                            owned((0..ROWS).map(|i| i as $t)),
                            Some(null_mask()),
                        )))),
                    )
                };
            }
            macro_rules! categorical {
                ($name:literal, $variant:ident, $t:ty) => {{
                    let codes: Vec<$t> = (0..ROWS).map(|i| (i % 3) as $t).collect();
                    let dictionary = ["x", "y", "z"].map(String::from);
                    let array = CategoricalArray::<$t>::from_slices(&codes, &dictionary);
                    FieldArray::from_arr(
                        $name,
                        Array::TextArray(TextArray::$variant(Arc::new(CategoricalArray {
                            null_mask: Some(null_mask()),
                            ..array
                        }))),
                    )
                }};
            }
            macro_rules! string {
                ($name:literal, $variant:ident, $t:ty) => {{
                    let words: Vec<String> = (0..ROWS).map(|i| "w".repeat(i % 4)).collect();
                    let refs: Vec<&str> = words.iter().map(String::as_str).collect();
                    let array = StringArray::<$t>::from_vec(refs, Some(null_mask()));
                    FieldArray::from_arr($name, Array::TextArray(TextArray::$variant(Arc::new(array))))
                }};
            }

            let bools: Vec<bool> = (0..ROWS).map(|i| i % 5 < 2).collect();
            #[allow(unused_mut)]
            let mut cols = vec![
                numeric!("i32", Int32, IntegerArray, i32),
                numeric!("i64", Int64, IntegerArray, i64),
                numeric!("u32", UInt32, IntegerArray, u32),
                numeric!("u64", UInt64, IntegerArray, u64),
                numeric!("f32", Float32, FloatArray, f32),
                numeric!("f64", Float64, FloatArray, f64),
                string!("str32", String32, u32),
                categorical!("cat32", Categorical32, u32),
                FieldArray::from_arr(
                    "bool",
                    BooleanArray::new(Bitmask::from_bools(&bools), Some(null_mask())),
                ),
            ];
            #[cfg(feature = "extended_numeric_types")]
            cols.extend([
                numeric!("i8", Int8, IntegerArray, i8),
                numeric!("i16", Int16, IntegerArray, i16),
                numeric!("u8", UInt8, IntegerArray, u8),
                numeric!("u16", UInt16, IntegerArray, u16),
            ]);
            #[cfg(feature = "large_string")]
            cols.push(string!("str64", String64, u64));
            #[cfg(feature = "default_categorical_8")]
            cols.push(categorical!("cat8", Categorical8, u8));
            #[cfg(feature = "extended_categorical")]
            cols.extend([
                categorical!("cat16", Categorical16, u16),
                categorical!("cat64", Categorical64, u64),
            ]);
            #[cfg(feature = "decimal")]
            cols.extend([
                FieldArray::from_arr(
                    "dec32",
                    Array::NumericArray(NumericArray::Decimal32(Arc::new(DecimalArray::new(
                        owned((0..ROWS).map(|i| i as i32 * 25)),
                        Some(null_mask()),
                        9,
                        2,
                    )))),
                ),
                FieldArray::from_arr(
                    "dec64",
                    Array::NumericArray(NumericArray::Decimal64(Arc::new(DecimalArray::new(
                        owned((0..ROWS).map(|i| i as i64 * 125)),
                        Some(null_mask()),
                        18,
                        3,
                    )))),
                ),
                FieldArray::from_arr(
                    "dec128",
                    Array::NumericArray(NumericArray::Decimal128(Arc::new(DecimalArray::new(
                        owned((0..ROWS).map(|i| i as i128 * 625)),
                        Some(null_mask()),
                        30,
                        4,
                    )))),
                ),
            ]);
            #[cfg(feature = "datetime")]
            cols.extend([
                FieldArray::from_arr(
                    "date32",
                    Array::TemporalArray(TemporalArray::Datetime32(Arc::new(DatetimeArray::new(
                        owned((0..ROWS).map(|i| 19_000 + i as i32)),
                        Some(null_mask()),
                        Dt::Date32,
                    )))),
                ),
                FieldArray::from_arr(
                    "ts64",
                    Array::TemporalArray(TemporalArray::Datetime64(Arc::new(DatetimeArray::new(
                        owned((0..ROWS).map(|i| 1_000_000 + i as i64)),
                        Some(null_mask()),
                        Dt::Timestamp(TimeUnit::Microseconds, None),
                    )))),
                ),
            ]);
            Table::new("every_type", Some(cols))
        }

        fn fixed<T>(data: &Buffer<T>, row: usize) -> (*const u8, usize, bool) {
            (data.as_slice().as_ptr().cast(), row * size_of::<T>(), data.is_shared())
        }

        // Returns the value buffer's base pointer, the row's byte offset,
        // and the buffer's shared storage status.
        fn values(array: &Array, row: usize) -> (*const u8, usize, bool) {
            match array {
                Array::NumericArray(inner) => match inner {
                    #[cfg(feature = "extended_numeric_types")]
                    NumericArray::Int8(a) => fixed(&a.data, row),
                    #[cfg(feature = "extended_numeric_types")]
                    NumericArray::Int16(a) => fixed(&a.data, row),
                    NumericArray::Int32(a) => fixed(&a.data, row),
                    NumericArray::Int64(a) => fixed(&a.data, row),
                    #[cfg(feature = "extended_numeric_types")]
                    NumericArray::UInt8(a) => fixed(&a.data, row),
                    #[cfg(feature = "extended_numeric_types")]
                    NumericArray::UInt16(a) => fixed(&a.data, row),
                    NumericArray::UInt32(a) => fixed(&a.data, row),
                    NumericArray::UInt64(a) => fixed(&a.data, row),
                    NumericArray::Float32(a) => fixed(&a.data, row),
                    NumericArray::Float64(a) => fixed(&a.data, row),
                    #[cfg(feature = "decimal")]
                    NumericArray::Decimal32(a) => fixed(&a.data, row),
                    #[cfg(feature = "decimal")]
                    NumericArray::Decimal64(a) => fixed(&a.data, row),
                    #[cfg(feature = "decimal")]
                    NumericArray::Decimal128(a) => fixed(&a.data, row),
                    NumericArray::Null => unreachable!(),
                },
                Array::TextArray(inner) => match inner {
                    TextArray::String32(a) => {
                        (a.data.as_slice().as_ptr(), a.offsets[row] as usize, a.data.is_shared())
                    }
                    #[cfg(feature = "large_string")]
                    TextArray::String64(a) => {
                        (a.data.as_slice().as_ptr(), a.offsets[row] as usize, a.data.is_shared())
                    }
                    #[cfg(feature = "default_categorical_8")]
                    TextArray::Categorical8(a) => fixed(&a.data, row),
                    #[cfg(feature = "extended_categorical")]
                    TextArray::Categorical16(a) => fixed(&a.data, row),
                    TextArray::Categorical32(a) => fixed(&a.data, row),
                    #[cfg(feature = "extended_categorical")]
                    TextArray::Categorical64(a) => fixed(&a.data, row),
                    TextArray::Null => unreachable!(),
                },
                #[cfg(feature = "datetime")]
                Array::TemporalArray(inner) => match inner {
                    TemporalArray::Datetime32(a) => fixed(&a.data, row),
                    TemporalArray::Datetime64(a) => fixed(&a.data, row),
                    TemporalArray::Null => unreachable!(),
                },
                Array::BooleanArray(a) => {
                    (a.data.bits.as_slice().as_ptr(), row / 8, a.data.bits.is_shared())
                }
                Array::Null => unreachable!(),
            }
        }

        fn mask_bytes(array: &Array) -> &Buffer<u8> {
            &array.null_mask().expect("nullable column").bits
        }

        fn column<'a>(table: &'a Table, name: &str) -> &'a Array {
            &table.cols.iter().find(|c| c.field.name() == name).unwrap().array
        }

        #[test]
        fn into_shared_keeps_the_buffers_of_a_uniquely_owned_table() {
            let table = every_type_table();
            let before: Vec<(*const u8, *const u8)> = table
                .cols
                .iter()
                .map(|c| {
                    assert!(!values(&c.array, 0).2, "{} starts owned", c.field.name());
                    (values(&c.array, 0).0, mask_bytes(&c.array).as_slice().as_ptr())
                })
                .collect();

            let shared = table.into_shared();
            for (col, (data, mask)) in shared.cols.iter().zip(before) {
                let name = col.field.name();
                let (ptr, _, is_shared) = values(&col.array, 0);
                assert!(is_shared, "{name} values are shared");
                assert_eq!(ptr, data, "{name} values keep their address");
                assert!(mask_bytes(&col.array).is_shared(), "{name} mask is shared");
                assert_eq!(mask_bytes(&col.array).as_slice().as_ptr(), mask, "{name} mask keeps its address");
            }
        }

        #[test]
        fn string_offsets_move_into_shared_storage() {
            let table = every_type_table();
            let Array::TextArray(TextArray::String32(before)) = column(&table, "str32") else {
                unreachable!()
            };
            let offsets = before.offsets.as_slice().as_ptr();

            let shared = table.into_shared();
            let Array::TextArray(TextArray::String32(a)) = column(&shared, "str32") else {
                unreachable!()
            };
            assert!(a.offsets.is_shared());
            assert_eq!(a.offsets.as_slice().as_ptr(), offsets);
        }

        #[test]
        fn windows_share_the_column_buffers_at_their_offset() {
            let shared = every_type_table().into_shared();
            let window = shared.slice(512, 20).to_table();
            let copied = shared.slice_clone(512, 20);

            for ((col, win), copy) in shared.cols.iter().zip(&window.cols).zip(&copied.cols) {
                let name = col.field.name();
                let (base, pos, _) = values(&col.array, 512);
                let (ptr, _, is_shared) = values(&win.array, 0);
                assert!(is_shared, "{name} window values are shared");
                assert_eq!(ptr, base.wrapping_add(pos), "{name} window starts at row 512");
                assert!(mask_bytes(&win.array).is_shared(), "{name} window mask is shared");
                assert_eq!(
                    mask_bytes(&win.array).as_slice().as_ptr(),
                    mask_bytes(&col.array).as_slice().as_ptr().wrapping_add(64),
                    "{name} window mask starts at byte 64"
                );
                // Copy the window to clear any trailing bits in its final mask byte
                // before comparing it with the independently copied slice.
                assert_eq!(win.array.slice_clone(0, 20), copy.array, "{name} window holds the copied values");
                assert_eq!(win.null_count, (512..532).filter(|i| i % 3 == 0).count());
            }
        }

        #[test]
        fn null_masks_share_bytes_only_at_64_byte_boundaries() {
            let shared = every_type_table().into_shared();
            for (offset, shares) in [(0, true), (512, true), (8, false), (24, false), (3, false), (13, false)] {
                let window = shared.slice(offset, 12).to_table();
                let expected: Vec<bool> = (offset..offset + 12).map(|i| i % 3 != 0).collect();
                for col in &window.cols {
                    let name = col.field.name();
                    let mask = col.array.null_mask().unwrap();
                    assert_eq!(mask.bits.is_shared(), shares, "{name} at offset {offset}");
                    assert_eq!(mask.bits.as_slice().as_ptr() as usize % 64, 0, "{name} at offset {offset}");
                    let got: Vec<bool> = (0..12).map(|i| mask.get(i)).collect();
                    assert_eq!(got, expected, "{name} at offset {offset}");
                }
            }
        }

        #[test]
        fn arrays_with_other_references_are_copied_once() {
            let table = every_type_table();
            let held = table.clone();
            let shared = table.into_shared();

            for (col, original) in shared.cols.iter().zip(&held.cols) {
                let name = col.field.name();
                let (ptr, _, is_shared) = values(&col.array, 0);
                let (held_ptr, _, held_shared) = values(&original.array, 0);
                assert!(is_shared, "{name} copy is shared");
                assert!(!held_shared, "{name} held array stays owned");
                assert_ne!(ptr, held_ptr, "{name} is copied");
                assert_eq!(col.array, original.array, "{name} copy holds the same values");
            }

            // Verify that each slice points into the converted column's value buffer.
            let window = shared.slice(512, 16).to_table();
            for (col, win) in shared.cols.iter().zip(&window.cols) {
                let (base, pos, _) = values(&col.array, 512);
                assert_eq!(values(&win.array, 0).0, base.wrapping_add(pos), "{}", col.field.name());
            }
        }

        #[test]
        fn shared_columns_are_unchanged() {
            let shared = every_type_table().into_shared();
            let before: Vec<(*const u8, *const u8)> = shared
                .cols
                .iter()
                .map(|c| (values(&c.array, 0).0, mask_bytes(&c.array).as_slice().as_ptr()))
                .collect();

            // Retain a second strong reference to each array during conversion.
            let held = shared.clone();
            let again = shared.into_shared();
            for (col, (data, mask)) in again.cols.iter().zip(before) {
                let name = col.field.name();
                assert_eq!(values(&col.array, 0).0, data, "{name} values are unchanged");
                assert_eq!(mask_bytes(&col.array).as_slice().as_ptr(), mask, "{name} mask is unchanged");
            }
            drop(held);
        }

    }
}

#[cfg(test)]
#[cfg(feature = "parallel_proc")]
mod parallel_column_tests {
    use rayon::prelude::*;

    use super::*;
    use crate::{fa_bool, fa_i32};

    #[test]
    fn test_table_par_iter_column_names() {
        let mut table = Table::new_empty();
        table.add_col(fa_i32!("id", 1));
        table.add_col(fa_bool!("flag", true));

        let mut names: Vec<&str> = table.par_iter().map(|fa| fa.field.name()).collect();
        names.sort_unstable(); // Ensure deterministic order for assert
        assert_eq!(names, vec!["flag", "id"]);
    }
}

#[cfg(test)]
mod tbl_macro_tests {
    use crate::{fa_f64, fa_i32};

    #[test]
    fn tbl_builds_two_column_table() {
        let t = tbl!(
            "orders",
            fa_i32!("id", 1, 2, 3),
            fa_f64!("qty", 10.0, 20.0, 30.0),
        );
        assert_eq!(t.name, "orders");
        assert_eq!(t.cols.len(), 2);
        assert_eq!(t.n_rows, 3);
        assert_eq!(t.cols[0].field.name(), "id");
        assert_eq!(t.cols[1].field.name(), "qty");
    }

    #[test]
    fn tbl_accepts_string_name() {
        let name: String = "owned".into();
        let t = tbl!(name, fa_i32!("x", 1, 2));
        assert_eq!(t.name, "owned");
        assert_eq!(t.cols.len(), 1);
    }

    #[test]
    fn tbl_name_only_builds_empty_table() {
        let t = tbl!("scratch");
        assert_eq!(t.name, "scratch");
        assert_eq!(t.cols.len(), 0);
        assert_eq!(t.n_rows, 0);
    }

    #[test]
    fn tbl_trailing_comma_accepted() {
        let t = tbl!("orders", fa_i32!("id", 1, 2), fa_f64!("qty", 5.0, 6.0),);
        assert_eq!(t.cols.len(), 2);
    }

    #[test]
    fn tbl_single_column() {
        let t = tbl!("single", fa_i32!("x", 1, 2, 3));
        assert_eq!(t.cols.len(), 1);
        assert_eq!(t.n_rows, 3);
    }
}
