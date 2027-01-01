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

//! # **TableV Module** - *Windowed View over a Table*
//!
//! `TableV` is a **row-aligned, zero-copy view** over a `Table`, holding the
//! window `[offset .. offset+len)` across all columns.
//!
//! ## Purpose
//! - Stream or batch rows without copying full columns.
//! - Do per-partition / per-window work with stable schema metadata (`Field`s).
//! - Glue for chunked processing alongside `SuperTableV` and `ArrayV`, but focused
//! on windowed zero-copy access within a single Table batch.
//!
//! ## Behaviour
//! - Columns are exposed as `ArrayV` windows with the same `(offset, len)`.
//! - Schema (`Field`s) is retained and shared; column data is not copied.
//! - Slicing a `TableV` (`from_self`) is O(1) - metadata-only.
//! - `to_table()` materialises an owned `Table` copy of the window.
//!
//! ## When to use
//! - Sliding windows, micro-batching, streaming sinks/sources.
//! - Thread-local views where each worker consumes a row range.
//! - Building higher-level chunked tables (`SuperTableV`) from base tables.
//!
//! ## Example
//! ```rust
//! use minarrow::{Table, TableV, fa_i32};
//! use minarrow::ColumnSelection;  // Re-exported at crate root
//! use std::sync::Arc;
//!
//! // Build a simple 2-column table
//! let a = fa_i32!("a", 1, 2, 3, 4, 5);
//! let b = fa_i32!("b", 10, 20, 30, 40, 50);
//! let mut tbl = Table::new("T".to_string(), vec![a,b].into());
//!
//! // View rows 1..4 (3 rows total)
//! let tv = TableV::from_table(tbl, 1, 3);
//! assert_eq!(tv.n_rows(), 3);
//! assert_eq!(tv.n_cols(), 2);
//! // Access a column window via ColumnSelection trait
//! let col0 = tv.col_ix(0).unwrap();
//! assert_eq!(col0.get::<minarrow::IntegerArray<i32>>(0), Some(2));
//!
//! // Materialise the window as an owned Table copy
//! let owned = tv.to_table();
//! assert_eq!(owned.n_rows, 3);
//! ```

use std::fmt::{Display, Formatter};
use std::mem::offset_of;
use std::sync::Arc;

use ::vec64::CVec;
#[cfg(feature = "select")]
use crate::Array;
#[cfg(feature = "views")]
use crate::ArrayV;
use crate::enums::error::MinarrowError;
use crate::enums::shape_dim::ShapeDim;
use crate::structs::utf8::Utf8;
use crate::traits::concatenate::Concatenate;
use crate::traits::print::{preview_rows, print_ellipsis_row, print_header_row, print_rule};
#[cfg(feature = "select")]
use crate::traits::selection::{ColumnSelection, DataSelector, FieldSelector, RowSelection};
use crate::traits::shape::Shape;
use crate::{Field, FieldArray, Table};

/// # TableView
///
/// Row-aligned view into a `Table` over `[offset .. offset+len)`.
///
/// ## Fields
/// - `name`: table name, propagated from the parent `Table`.
/// - `fields`: shared schema, one `Arc<Field>` per column.
/// - `cols`: column windows as `ArrayV`, all with the same `(offset, len)`.
/// - `offset`: starting row, relative to parent table.
/// - `len`: number of rows in the window.
/// - `active_col_selection`: optional column selection indices for lazy
///   column filtering. When set, access methods transparently return only
///   the selected columns. Row windowing is handled by `offset`/`len`.
///
/// ## Notes
/// - Construction from a `Table`/`Arc<Table>` is zero-copy for column data.
/// - Use `from_self` to take sub-windows cheaply.
/// - Use `to_table()` to materialise an owned copy of just this window.
/// - Column helpers (`col`, `col_ix`, `col_vec`) provide ergonomic access.
/// - When `active_col_selection` is set, all access methods filter transparently.
///   The underlying `fields` and `cols` vectors retain the full schema so that
///   selections can be composed or cleared without reallocating.
#[repr(C)]
#[derive(Debug, Clone, PartialEq)]
pub struct TableV {
    /// Table name
    name: Utf8,
    /// Full schema - one entry per column in the parent table
    pub fields: CVec<Arc<Field>>,
    /// Full column windows - one ArrayV per column, all with the same (offset, len)
    pub cols: CVec<ArrayV>,
    /// Row offset from start of parent table
    pub offset: usize,
    /// Number of rows in the window
    pub len: usize,
    /// Lazy column selection. When Some, only these indices into `fields`/`cols`
    /// are considered active. Access methods, iteration, and materialisation
    /// all filter through this selection transparently.
    #[cfg(feature = "select")]
    pub active_col_selection: Option<CVec<usize>>,
}

// Compile-time checks for the C-ABI compatible layout.
const _: () = {
    assert!(offset_of!(TableV, name) == 0);
    assert!(offset_of!(TableV, fields) == 3 * size_of::<usize>());
    assert!(offset_of!(TableV, cols) == 6 * size_of::<usize>());
    assert!(offset_of!(TableV, offset) == 9 * size_of::<usize>());
    assert!(offset_of!(TableV, len) == 10 * size_of::<usize>());
    #[cfg(feature = "select")]
    assert!(offset_of!(TableV, active_col_selection) == 11 * size_of::<usize>());
    #[cfg(feature = "select")]
    assert!(size_of::<TableV>() == 14 * size_of::<usize>());
    #[cfg(not(feature = "select"))]
    assert!(size_of::<TableV>() == 11 * size_of::<usize>());
    assert!(align_of::<TableV>() == align_of::<usize>());
};

impl TableV {
    /// Constructs a new TableV from its fields and columns, with every column active.
    ///
    /// Each entry in `cols` is a window of `len` rows for the field in the same position.
    #[inline]
    pub fn new(
        name: impl Into<String>,
        fields: Vec<Arc<Field>>,
        cols: Vec<ArrayV>,
        offset: usize,
        len: usize,
    ) -> Self {
        let mut view = Self {
            name: Default::default(),
            fields: fields.into(),
            cols: cols.into(),
            offset,
            len,
            #[cfg(feature = "select")]
            active_col_selection: None,
        };
        view.set_name(name);
        view
    }

    /// Returns one view spanning `self` followed by `other` when both view
    /// the same table and `other` starts where `self` ends.
    ///
    /// Consolidating consecutive windows avoids incurring a memory copy, as
    /// the joined view widens the row range over the same columns.
    pub fn adjacent_window(&self, other: &Self) -> Option<Self> {
        if self.offset + self.len != other.offset || self.cols.len() != other.cols.len() {
            return None;
        }
        #[cfg(feature = "select")]
        if self.active_col_selection != other.active_col_selection {
            return None;
        }
        let cols = self
            .cols
            .iter()
            .zip(&other.cols)
            .map(|(a, b)| a.adjacent_window(b))
            .collect::<Option<Vec<ArrayV>>>()?;
        let (name, fields) = (self.name.clone(), self.fields.clone());
        #[cfg_attr(not(feature = "select"), allow(unused_mut))]
        let mut view = Self::new(name, fields, cols, self.offset, self.len + other.len);
        #[cfg(feature = "select")]
        view.active_col_selection.clone_from(&self.active_col_selection);
        Some(view)
    }

    /// Creates a new `TableView` over `table[offset .. offset+len)`.
    /// Provides a non-owning view into a subrange of the table.
    #[inline]
    pub fn from_table(table: Table, offset: usize, len: usize) -> Self {
        let mut fields = Vec::with_capacity(table.cols.len());
        let mut cols = Vec::with_capacity(table.cols.len());

        for fa in &table.cols {
            fields.push(fa.field.clone());
            cols.push(ArrayV::new(fa.array.clone(), offset, len));
        }

        Self::new(table.name().to_string(), fields, cols, offset, len)
    }

    /// Creates a new `TableView` over `table[offset .. offset+len)`.
    /// Provides a non-owning view into a subrange of the table.
    #[inline]
    pub fn from_arc_table(table: Arc<Table>, offset: usize, len: usize) -> Self {
        let mut fields = Vec::with_capacity(table.cols.len());
        let mut cols = Vec::with_capacity(table.cols.len());

        for fa in &table.cols {
            fields.push(fa.field.clone());
            cols.push(ArrayV::new(fa.array.clone(), offset, len));
        }

        Self::new(table.name().to_string(), fields, cols, offset, len)
    }

    /// Derives a subwindow from this `TableView`, adjusted by `offset` and `len`.
    /// Preserves the active column selection from the parent view.
    #[inline]
    pub fn from_self(&self, offset: usize, len: usize) -> Self {
        assert!(
            len <= self.len && offset <= self.len - len,
            "TableView::from_self: slice out of bounds (offset = {offset}, len = {len}, view len = {})",
            self.len
        );

        let mut fields = Vec::with_capacity(self.cols.len());
        let mut cols = Vec::with_capacity(self.cols.len());

        for (field, array_window) in self.fields.iter().zip(self.cols.iter()) {
            let w = array_window.as_tuple();
            fields.push(field.clone());
            cols.push(ArrayV::new(
                w.0,          // &Array
                w.1 + offset, // adjusted offset
                len,          // subwindow length
            ));
        }

        #[cfg_attr(not(feature = "select"), allow(unused_mut))]
        let mut view = Self::new(self.name.clone(), fields, cols, self.offset + offset, len);
        #[cfg(feature = "select")]
        view.active_col_selection.clone_from(&self.active_col_selection);
        view
    }

    /// Sets the active columns, using their indices in `fields` and `cols`.
    #[cfg(feature = "select")]
    #[inline]
    pub fn set_col_selection(&mut self, indices: Vec<usize>) {
        self.active_col_selection = Some(indices.into());
    }

    /// Clear the active column selection, making all columns active again.
    #[cfg(feature = "select")]
    #[inline]
    pub fn clear_col_selection(&mut self) {
        self.active_col_selection = None;
    }

    /// Returns the active column indices, or all indices if no selection is set.
    #[inline]
    pub fn active_col_indices(&self) -> Vec<usize> {
        #[cfg(feature = "select")]
        if let Some(indices) = &self.active_col_selection {
            return indices.clone();
        }
        (0..self.fields.len()).collect()
    }

    /// Returns true if a column selection is active.
    #[inline]
    pub fn has_col_selection(&self) -> bool {
        #[cfg(feature = "select")]
        {
            self.active_col_selection.is_some()
        }
        #[cfg(not(feature = "select"))]
        {
            false
        }
    }

    /// Resolve an active column index to the raw index into fields/cols.
    /// When no selection is active, the index is used directly.
    #[inline]
    pub(crate) fn resolve_col_index(&self, idx: usize) -> Option<usize> {
        #[cfg(feature = "select")]
        if let Some(indices) = &self.active_col_selection {
            return indices.get(idx).copied();
        }
        if idx < self.fields.len() {
            Some(idx)
        } else {
            None
        }
    }

    /// Returns true if the window contains no rows.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n_rows() == 0
    }

    /// True when the view spans the entirety of its backing table:
    /// every column window spans its backing array (offset == 0, length
    /// matches), and no column projection is active. When true,
    /// `to_table()` produces an Arc-bumped Table with no per-column
    /// buffer copy. When false the view is genuinely windowed or
    /// projected and `to_table()` reallocates each column buffer.
    #[inline]
    pub fn spans_backing(&self) -> bool {
        #[cfg(feature = "select")]
        {
            if self.active_col_selection.is_some() {
                return false;
            }
        }
        self.cols.iter().all(|c| c.spans_backing())
    }

    /// Returns the exclusive end row index of the window.
    #[inline]
    pub fn end(&self) -> usize {
        self.offset + self.len
    }

    /// Returns the number of active columns in the table window.
    #[inline]
    pub fn n_cols(&self) -> usize {
        #[cfg(feature = "select")]
        if let Some(indices) = &self.active_col_selection {
            return indices.len();
        }
        self.cols.len()
    }

    /// Returns the number of rows in the window.
    #[inline]
    pub fn n_rows(&self) -> usize {
        self.len
    }

    /// Returns the number of rows in the window.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns the name of the `TableV`.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Sets the name of the `TableV`.
    #[inline]
    pub fn set_name(&mut self, name: impl Into<String>) {
        self.name = Utf8::from(name.into());
    }

    /// Returns the names of all active columns.
    #[inline]
    pub fn col_names(&self) -> Vec<&str> {
        #[cfg(feature = "select")]
        if let Some(indices) = &self.active_col_selection {
            return indices
                .iter()
                .filter_map(|&i| self.fields.get(i).map(|f| f.name()))
                .collect();
        }
        self.fields.iter().map(|f| f.name()).collect()
    }

    /// Rename columns in place. Each pair is (old_name, new_name).
    ///
    /// Only searches active columns when a selection is set.
    /// Returns an error if any old name is not found among active columns.
    /// This is metadata-only - array data is not touched.
    #[cfg(feature = "select")]
    pub fn rename_columns(&mut self, mapping: &[(&str, &str)]) -> Result<(), MinarrowError> {
        let active = self.active_col_indices();
        for &(old, _) in mapping {
            if !active
                .iter()
                .any(|&i| self.fields.get(i).is_some_and(|f| f.name() == old))
            {
                return Err(MinarrowError::IndexError(format!(
                    "rename_columns: column '{}' not found",
                    old
                )));
            }
        }
        for &idx in &active {
            if let Some(field_arc) = self.fields.get_mut(idx) {
                for &(old, new) in mapping {
                    if field_arc.name() == old {
                        match Arc::get_mut(field_arc) {
                            Some(f) => f.set_name(new),
                            None => {
                                let f = field_arc.as_ref();
                                *field_arc = Arc::new(Field::new(
                                    new,
                                    f.dtype.clone(),
                                    f.nullable,
                                    if f.metadata().is_empty() {
                                        None
                                    } else {
                                        Some(f.metadata().clone())
                                    },
                                ));
                            }
                        }
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    /// Returns the position of a column by name within the active selection.
    #[inline]
    pub fn col_name_index(&self, name: &str) -> Option<usize> {
        #[cfg(feature = "select")]
        if let Some(indices) = &self.active_col_selection {
            return indices
                .iter()
                .position(|&i| self.fields.get(i).is_some_and(|f| f.name() == name));
        }
        self.fields.iter().position(|f| f.name() == name)
    }

    /// Returns the window of the column at the given active index.
    #[inline]
    pub fn col_window(&self, idx: usize) -> Option<ArrayV> {
        let raw = self.resolve_col_index(idx)?;
        self.cols.get(raw).map(|av| {
            let (array, offset, len) = &av.as_tuple();
            ArrayV::new(array.clone(), *offset, *len)
        })
    }

    /// Returns the name of the column at the given active index.
    #[inline]
    pub fn col_name(&self, idx: usize) -> Option<&str> {
        let raw = self.resolve_col_index(idx)?;
        self.fields.get(raw).map(|f| f.name())
    }

    /// Returns a `Vec<bool>` indicating which active columns are nullable.
    #[inline]
    pub fn nullable_cols(&self) -> Vec<bool> {
        self.active_col_indices()
            .iter()
            .filter_map(|&i| self.fields.get(i).map(|f| f.nullable))
            .collect()
    }

    /// Materialise the view into an owned Table. Respects active column selection.
    ///
    /// Each column is materialised through `ArrayV::to_array()`, which avoids a
    /// buffer copy when the column window spans its full backing array or when
    /// the column's buffers are shared. Other columns are copied through
    /// `slice_clone`.
    pub fn to_table(&self) -> Table {
        let col_indices = self.active_col_indices();
        let cols: Vec<_> = col_indices
            .iter()
            .filter_map(|&col_idx| {
                let field = self.fields.get(col_idx)?;
                let window = self.cols.get(col_idx)?;

                let array = window.to_array();
                let null_count = array.null_count();

                Some(FieldArray {
                    field: field.clone(),
                    array,
                    null_count,
                })
            })
            .collect();

        let n_rows = self.len;
        Table::build(cols, n_rows, self.name.clone())
    }

    /// Apply a transformation to each active column view, producing a new table.
    ///
    /// The closure receives the field and column view directly without
    /// materialisation. To pass a column through unchanged, materialise
    /// with `view.to_array()`. To transform, operate on the view and
    /// return the result as a FieldArray.
    pub fn apply_cols<E>(
        &self,
        mut f: impl FnMut(&Arc<Field>, &ArrayV) -> Result<FieldArray, E>,
    ) -> Result<Table, E> {
        let indices = self.active_col_indices();
        let cols = indices
            .iter()
            .filter_map(|&i| {
                let field = self.fields.get(i)?;
                let col_view = self.cols.get(i)?;
                Some(f(field, col_view))
            })
            .collect::<Result<Vec<_>, E>>()?;
        Ok(Table::new(self.name.clone(), Some(cols)))
    }

    /// Gather specific rows from an ArrayV window.
    ///
    /// Delegates to [`ArrayV::gather_indices`], whose typed per-column
    /// loops carry the cost, and reads its `Array::Null` result as a
    /// column with nothing to gather.
    #[cfg(feature = "select")]
    fn gather_rows_from_window(&self, window: &ArrayV, row_indices: &[usize]) -> Option<Array> {
        match window.gather_indices(row_indices) {
            Array::Null => None,
            arr => Some(arr),
        }
    }

    /// Converts a column window into an owned `FieldArray`, slicing the array and copying data.
    /// Copies the data.
    pub fn extract_column(field: &Field, window: &ArrayV) -> FieldArray {
        let w = window.as_tuple();
        let sliced = w.0.slice_clone(w.1, w.2);
        let null_count = sliced.null_count();
        FieldArray {
            field: field.clone().into(),
            array: sliced,
            null_count,
        }
    }

    /// Gather specific row indices from this view into a materialised Table.
    /// Indices are relative to this view's window.
    #[cfg(feature = "select")]
    pub fn gather_rows(&self, indices: &[usize]) -> Table {
        if indices.is_empty() {
            return Table::new(self.name.clone(), Some(vec![]));
        }

        let active = self.active_col_indices();
        let cols: Vec<_> = active
            .iter()
            .filter_map(|&col_idx| {
                let field = self.fields.get(col_idx)?;
                let window = self.cols.get(col_idx)?;
                let gathered_array = self.gather_rows_from_window(window, indices)?;
                let null_count = gathered_array.null_count();

                Some(FieldArray {
                    field: field.clone(),
                    array: gathered_array,
                    null_count,
                })
            })
            .collect();

        Table::build(cols, indices.len(), self.name.clone())
    }

    /// Gather the rows at set mask bits from this view into a materialised Table.
    ///
    /// The mask is relative to this view's window and must match its row count.
    /// Every column gathers through the one bit-packed selection, so the result
    /// stays rectangular and no index list is materialised. Columns keep their
    /// schema when the mask keeps no rows.
    #[cfg(feature = "select")]
    pub fn gather_rows_mask(&self, mask: &crate::Bitmask) -> Table {
        use crate::Array;

        assert_eq!(
            mask.len(),
            self.n_rows(),
            "TableV::gather_rows_mask: mask length {} does not match row count {}",
            mask.len(),
            self.n_rows()
        );
        let kept = mask.count_ones();

        let active = self.active_col_indices();
        let cols: Vec<_> = active
            .iter()
            .filter_map(|&col_idx| {
                let field = self.fields.get(col_idx)?;
                let window = self.cols.get(col_idx)?;
                let gathered_array = window.gather_mask(mask);
                if matches!(gathered_array, Array::Null) {
                    return None;
                }
                let null_count = gathered_array.null_count();

                Some(FieldArray {
                    field: field.clone(),
                    array: gathered_array,
                    null_count,
                })
            })
            .collect();

        Table::build(cols, kept, self.name.clone())
    }
}

impl Display for TableV {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let n_rows = self.n_rows();
        let n_cols = self.n_cols();

        if n_cols == 0 {
            return writeln!(f, "TableView \"{}\" [0 rows × 0 cols] – empty", self.name);
        }

        // Determine which rows to display
        let row_indices = preview_rows(f, n_rows);

        // Respect the active column selection and its order
        let col_indices = self.active_col_indices();

        // Build column headers and track widths
        let mut headers: Vec<String> = Vec::with_capacity(n_cols);
        let mut widths: Vec<usize> = Vec::with_capacity(n_cols);

        for &col_idx in &col_indices {
            if let Some(_col_view) = self.cols.get(col_idx) {
                let hdr = if let Some(f) = self.fields.get(col_idx) {
                    format!("{}:{}", f.name(), f.dtype)
                } else {
                    "unknown".to_string()
                };
                widths.push(hdr.len());
                headers.push(hdr);
            }
        }

        // Build matrix of cell strings
        let mut rows: Vec<Vec<String>> = Vec::with_capacity(row_indices.len());

        for &row_idx in &row_indices {
            let mut row: Vec<String> = Vec::with_capacity(n_cols);

            for (pos, &col_idx) in col_indices.iter().enumerate() {
                if let Some(col_view) = self.cols.get(col_idx) {
                    let val = col_view.value_to_string(row_idx);
                    widths[pos] = widths[pos].max(val.len());
                    row.push(val);
                } else {
                    row.push("·".to_string());
                }
            }
            rows.push(row);
        }

        // Calculate idx column width
        let max_idx = n_rows.saturating_sub(1);
        let idx_width = usize::max(
            3, // "idx"
            (max_idx as f64).log10().floor() as usize + 1,
        );

        // Render header
        writeln!(
            f,
            "TableView \"{}\" [{} rows × {} cols]",
            self.name, n_rows, n_cols
        )?;
        print_rule(f, idx_width, &widths)?;
        print_header_row(f, idx_width, &headers, &widths)?;
        print_rule(f, idx_width, &widths)?;

        // Render body
        for (i, cells) in rows.iter().enumerate() {
            let row_idx = row_indices[i];

            write!(f, "| {idx:>w$} |", idx = row_idx, w = idx_width)?;
            for (col_idx, cell) in cells.iter().enumerate() {
                write!(f, " {val:^w$} |", val = cell, w = widths[col_idx])?;
            }
            writeln!(f)?;
            if i == 9 && row_indices.len() < n_rows {
                print_ellipsis_row(f, idx_width, &widths)?;
            }
        }
        print_rule(f, idx_width, &widths)
    }
}

impl Shape for TableV {
    fn shape(&self) -> ShapeDim {
        ShapeDim::Rank2 {
            rows: self.n_rows(),
            cols: self.n_cols(),
        }
    }
}

impl Concatenate for TableV {
    /// Concatenates two table views by materialising both to owned tables,
    /// concatenating them, and wrapping the result back in a view.
    ///
    /// # Notes
    /// - Consecutive views of one table join through
    ///   [`adjacent_window`](TableV::adjacent_window) without copying.
    /// - Otherwise this operation copies data from both views to create owned tables.
    /// - The resulting view has offset=0 and length equal to the combined length.
    fn concat(self, other: Self) -> Result<Self, MinarrowError> {
        if let Some(joined) = self.adjacent_window(&other) {
            return Ok(joined);
        }

        // Materialise both views to owned tables
        let self_table = self.to_table();
        let other_table = other.to_table();

        // Concatenate the owned tables
        let concatenated = self_table.concat(other_table)?;

        // Wrap the result in a new view
        Ok(TableV::from(concatenated))
    }
}

// From implementations for conversion between Table and TableV

/// Table -> TableV conversion
impl From<Table> for TableV {
    fn from(table: Table) -> Self {
        let fields: Vec<Arc<Field>> = table.cols.iter().map(|fa| fa.field.clone()).collect();

        let cols: Vec<ArrayV> = table.cols.into_iter().map(|fa| ArrayV::from(fa)).collect();

        TableV::new(table.name, fields, cols, 0, table.n_rows)
    }
}

/// Arc<Table> -> TableV conversion. Creates a zero-copy view over the Arc'd table.
impl From<Arc<Table>> for TableV {
    fn from(table: Arc<Table>) -> Self {
        let fields: Vec<Arc<Field>> = table.cols.iter().map(|fa| fa.field.clone()).collect();
        let cols: Vec<ArrayV> = table.cols.iter().map(|fa| ArrayV::from(fa)).collect();
        let len = table.n_rows;

        TableV::new(table.name(), fields, cols, 0, len)
    }
}

/// TableV -> Table conversion. Respects active column selection.
impl From<TableV> for Table {
    fn from(view: TableV) -> Self {
        view.to_table()
    }
}

// ===== Selection Trait Implementations =====

#[cfg(feature = "select")]
impl ColumnSelection for TableV {
    type View = TableV;
    type ColumnView = ArrayV;
    type ColumnOwned = FieldArray;

    fn c<S: FieldSelector>(&self, selection: S) -> TableV {
        // Resolve against the full field set so indices are always raw
        let resolved = selection.resolve_fields(&self.fields);

        // Compose with existing selection if present
        let new_selection = match &self.active_col_selection {
            Some(current) => {
                let current_set: std::collections::HashSet<usize> =
                    current.iter().copied().collect();
                resolved
                    .into_iter()
                    .filter(|i| current_set.contains(i))
                    .collect()
            }
            None => resolved,
        };

        let (fields, cols) = (self.fields.clone(), self.cols.clone());
        let mut view = TableV::new(self.name.clone(), fields, cols, self.offset, self.len);
        view.set_col_selection(new_selection);
        view
    }

    fn get(&self, field: &str) -> Option<FieldArray> {
        let idx = self.col_name_index(field)?;
        let raw = self.resolve_col_index(idx)?;
        let col = self.cols.get(raw)?;
        let field_ref = self.fields.get(raw)?;
        // If the view covers the full array, use it without copying
        if col.offset == 0 && col.len() == col.array.len() {
            Some(FieldArray::new_arc(field_ref.clone(), col.array.clone()))
        } else {
            // Is a subview - we need to materialise
            Some(FieldArray::new_arc(field_ref.clone(), col.to_array()))
        }
    }

    fn col_ix(&self, idx: usize) -> Option<ArrayV> {
        let raw = self.resolve_col_index(idx)?;
        self.cols.get(raw).cloned()
    }

    fn col_vec(&self) -> Vec<ArrayV> {
        self.active_col_indices()
            .iter()
            .filter_map(|&i| self.cols.get(i).cloned())
            .collect()
    }

    fn get_cols(&self) -> Vec<Arc<Field>> {
        self.active_col_indices()
            .iter()
            .filter_map(|&i| self.fields.get(i).cloned())
            .collect()
    }
}

#[cfg(feature = "select")]
impl RowSelection for TableV {
    type View = TableV;

    fn r<S: DataSelector>(&self, selection: S) -> TableV {
        if selection.is_contiguous() {
            let (start, len) = selection.resolve_range(self.len);
            if len == 0 {
                return self.from_self(0, 0);
            }
            self.from_self(start, len)
        } else if let Some(positions) = selection.resolve_positions(self.len) {
            TableV::from(self.gather_rows(&positions))
        } else {
            let mask = selection.resolve_mask(self.len);
            let materialised_table = self.gather_rows_mask(&mask);
            TableV::from(materialised_table)
        }
    }

    fn get_row_count(&self) -> usize {
        self.len
    }
}

impl std::ops::Index<&str> for TableV {
    type Output = ArrayV;

    /// Returns the `ArrayV` for the named column, or panics if the column is not found.
    fn index(&self, name: &str) -> &ArrayV {
        let active_idx = self
            .col_name_index(name)
            .unwrap_or_else(|| panic!("column '{}' not found in TableV", name));
        let raw = self
            .resolve_col_index(active_idx)
            .unwrap_or_else(|| panic!("column index {} out of range", active_idx));
        &self.cols[raw]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structs::table::Table;
    use crate::{fa_i32, fa_i32_opt, tbl};
    #[cfg(feature = "select")]
    use crate::traits::selection::ColumnSelection;
    #[cfg(feature = "select")]
    use crate::arr_i32;

    #[test]
    fn test_table_slice_from_table_and_access() {
        let fa_a = fa_i32!("a", 1, 2, 3, 4, 5);
        let fa_b = fa_i32!("b", 10, 20, 30, 40, 50);

        let mut tbl = Table::new_empty();
        tbl.add_col(fa_a);
        tbl.add_col(fa_b);
        tbl.set_name("TestTable");

        // Slice rows 1..4 (offset 1, len 3)
        let slice = TableV::from_table(tbl, 1, 3);

        assert_eq!(slice.offset, 1);
        assert_eq!(slice.len, 3);
        assert_eq!(slice.n_rows(), 3);
        assert_eq!(slice.n_cols(), 2);
        assert_eq!(slice.name(), "TestTable");
        assert_eq!(slice.fields[0].name(), "a");
        assert_eq!(slice.fields[1].name(), "b");
        assert_eq!(slice.col_names(), vec!["a", "b"]);
        assert_eq!(slice.col_name_index("b"), Some(1));
        assert!(!slice.is_empty());
        assert_eq!(slice.end(), 4);
    }

    #[cfg(feature = "select")]
    #[test]
    fn test_table_view_selection_trait() {
        let fa_a = fa_i32!("a", 1, 2, 3, 4, 5);

        let mut tbl = Table::new_empty();
        tbl.add_col(fa_a);

        let slice = TableV::from_table(tbl, 0, 5);

        // Test ColumnSelection trait methods
        assert_eq!(slice.col("a").n_cols(), 1);
        assert_eq!(slice.col("nonexistent").n_cols(), 0);
    }

    #[cfg(feature = "select")]
    fn three_col_view() -> TableV {
        TableV::from(tbl!(
            "t",
            fa_i32!("a", 1, 2, 3),
            fa_i32!("b", 10, 20, 30),
            fa_i32!("c", 100, 200, 300),
        ))
    }

    #[cfg(feature = "select")]
    #[test]
    fn get_returns_first_selected_column() {
        let col = three_col_view().c(&["b", "c"]).get("b").unwrap();
        assert_eq!(col.field.name(), "b");
        assert_eq!(col.array, arr_i32!(10, 20, 30));
    }

    #[cfg(feature = "select")]
    #[test]
    fn get_returns_last_selected_column() {
        let col = three_col_view().c(&["b", "c"]).get("c").unwrap();
        assert_eq!(col.field.name(), "c");
        assert_eq!(col.array, arr_i32!(100, 200, 300));
    }

    #[cfg(feature = "select")]
    #[test]
    fn get_returns_none_outside_the_selection() {
        assert!(three_col_view().c(&["b", "c"]).get("a").is_none());
    }

    #[cfg(feature = "select")]
    #[test]
    fn get_without_a_selection_shares_the_array() {
        let view = three_col_view();
        let col = view.get("b").unwrap();
        assert_eq!(col.field.name(), "b");
        assert_eq!(col.array, arr_i32!(10, 20, 30));
        assert!(col.array.ptr_eq(&view.cols[1].array));
    }

    #[cfg(feature = "select")]
    #[test]
    fn get_with_a_reordered_selection() {
        let view = three_col_view().c(&["c", "a"]);
        assert_eq!(view.col_names(), vec!["c", "a"]);

        let c = view.get("c").unwrap();
        assert_eq!(c.field.name(), "c");
        assert_eq!(c.array, arr_i32!(100, 200, 300));

        let a = view.get("a").unwrap();
        assert_eq!(a.field.name(), "a");
        assert_eq!(a.array, arr_i32!(1, 2, 3));
    }

    #[cfg(feature = "select")]
    #[test]
    fn get_from_a_window_above_row_zero() {
        let window = three_col_view().from_self(1, 2);
        assert_eq!(window.get("b").unwrap().array, arr_i32!(20, 30));

        let selected = window.c(&["b", "c"]);
        assert_eq!(selected.get("b").unwrap().array, arr_i32!(20, 30));
        assert_eq!(selected.get("c").unwrap().array, arr_i32!(200, 300));
    }

    #[test]
    fn test_table_slice_empty() {
        let tbl = Table::new_empty();
        let slice = TableV::from_table(tbl, 0, 0);
        assert_eq!(slice.n_cols(), 0);
        assert_eq!(slice.n_rows(), 0);
        assert!(slice.is_empty());
    }

    #[cfg(feature = "select")]
    #[test]
    fn test_tablev_row_selection_to_table_column_lengths() {
        use crate::{NumericArray, traits::selection::RowSelection};

        let fa_a = fa_i32!("a", 1, 2, 3, 4, 5, 6, 7, 8, 9, 10);
        let fa_b = fa_i32!("b", 10, 20, 30, 40, 50, 60, 70, 80, 90, 100);

        let mut tbl = Table::new_empty();
        tbl.add_col(fa_a);
        tbl.add_col(fa_b);

        // Create a view of the full table, then select rows via r()
        let full_view = TableV::from_table(tbl, 0, 10);

        // Select first 5 rows from view
        let selected = full_view.r(0..5);
        assert_eq!(selected.len(), 5);
        let result = selected.to_table();
        assert_eq!(result.n_rows(), 5);
        for col in &result.cols {
            assert_eq!(
                col.array.len(),
                5,
                "Column '{}' should have 5 elements",
                col.field.name()
            );
        }

        // Select from an already-sliced view
        let partial_view = TableV::from_table(result.clone(), 0, 5);
        let sub_selected = partial_view.r(1..4);
        assert_eq!(sub_selected.len(), 3);
        let sub_result = sub_selected.to_table();
        assert_eq!(sub_result.n_rows(), 3);
        for col in &sub_result.cols {
            assert_eq!(col.array.len(), 3);
        }
        // Verify values: column "a" should be [2, 3, 4]
        match &sub_result.cols[0].array {
            Array::NumericArray(NumericArray::Int32(a)) => {
                let vals: Vec<i32> = (0..a.len()).map(|i| *a.get(i).unwrap()).collect();
                assert_eq!(vals, vec![2, 3, 4]);
            }
            _ => panic!("unexpected type"),
        }

        // Chained selection: view.r().r() should work correctly
        let chained = full_view.r(2..8).r(1..4);
        assert_eq!(chained.len(), 3);
        let chained_result = chained.to_table();
        assert_eq!(chained_result.n_rows(), 3);
        for col in &chained_result.cols {
            assert_eq!(col.array.len(), 3);
        }
        // Values: indices 2..8 gives [3,4,5,6,7,8], then 1..4 gives [4,5,6]
        match &chained_result.cols[0].array {
            Array::NumericArray(NumericArray::Int32(a)) => {
                let vals: Vec<i32> = (0..a.len()).map(|i| *a.get(i).unwrap()).collect();
                assert_eq!(vals, vec![4, 5, 6]);
            }
            _ => panic!("unexpected type"),
        }

        // Empty selection
        let empty = full_view.r(0..0);
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.to_table().n_rows(), 0);
    }

    /// Pull out the inner `Arc<IntegerArray<i32>>` from a column for pointer-identity
    /// checks. Asserts the column is the expected variant.
    #[cfg(test)]
    fn i32_arc(table: &Table, col_idx: usize) -> Arc<crate::IntegerArray<i32>> {
        use crate::NumericArray;
        match &table.cols[col_idx].array {
            Array::NumericArray(NumericArray::Int32(arc)) => arc.clone(),
            other => panic!("expected Int32 column, got {:?}", other),
        }
    }

    #[test]
    fn test_to_table_full_coverage_shares_arc() {
        let fa_a = fa_i32!("a", 1, 2, 3, 4, 5);
        let fa_b = fa_i32!("b", 10, 20, 30, 40, 50);

        let mut tbl = Table::new_empty();
        tbl.add_col(fa_a);
        tbl.add_col(fa_b);

        let src_a = i32_arc(&tbl, 0);
        let src_b = i32_arc(&tbl, 1);

        // Full-coverage view: offset=0, len matches each column's full length.
        let view = TableV::from_table(tbl, 0, 5);
        let materialised = view.to_table();

        let out_a = i32_arc(&materialised, 0);
        let out_b = i32_arc(&materialised, 1);

        // Same allocation reused, not a fresh buffer copy.
        assert!(
            Arc::ptr_eq(&src_a, &out_a),
            "column a should share the underlying Arc on full-coverage to_table"
        );
        assert!(
            Arc::ptr_eq(&src_b, &out_b),
            "column b should share the underlying Arc on full-coverage to_table"
        );
    }

    #[test]
    fn test_to_table_row_windowed_copies() {
        let fa_a = fa_i32!("a", 1, 2, 3, 4, 5);

        let mut tbl = Table::new_empty();
        tbl.add_col(fa_a);

        let src_a = i32_arc(&tbl, 0);

        // Genuine row window forces per-column slice_clone (no fast path).
        let view = TableV::from_table(tbl, 1, 3);
        let materialised = view.to_table();
        let out_a = i32_arc(&materialised, 0);

        assert!(
            !Arc::ptr_eq(&src_a, &out_a),
            "row-windowed to_table must not alias the source buffer"
        );
        assert_eq!(materialised.n_rows(), 3);
    }

    #[cfg(feature = "select")]
    #[test]
    fn test_to_table_column_projection_kept_columns_share_arc() {
        let fa_a = fa_i32!("a", 1, 2, 3, 4, 5);
        let fa_b = fa_i32!("b", 10, 20, 30, 40, 50);
        let fa_c = fa_i32!("c", 100, 200, 300, 400, 500);

        let mut tbl = Table::new_empty();
        tbl.add_col(fa_a);
        tbl.add_col(fa_b);
        tbl.add_col(fa_c);

        let src_a = i32_arc(&tbl, 0);
        let src_c = i32_arc(&tbl, 2);

        // Drop column "b" via projection. Rows are still full coverage on the kept
        // columns, so a and c should both bypass the buffer copy.
        let view = TableV::from_table(tbl, 0, 5).c(vec!["a", "c"]);
        let materialised = view.to_table();

        assert_eq!(materialised.n_cols(), 2);
        let out_a = i32_arc(&materialised, 0);
        let out_c = i32_arc(&materialised, 1);

        assert!(
            Arc::ptr_eq(&src_a, &out_a),
            "kept column a should share Arc under projection"
        );
        assert!(
            Arc::ptr_eq(&src_c, &out_c),
            "kept column c should share Arc under projection"
        );
    }

    #[cfg(feature = "select")]
    #[test]
    fn test_gather_rows_mask() {
        use crate::{Bitmask, NumericArray, fa_str32};

        // 130 rows cross a word boundary so the walk covers a run word, a
        // partial word and the tail.
        let ids: Vec<i32> = (0..130).collect();
        let names: Vec<String> = (0..130).map(|i| format!("r{i}")).collect();
        let name_refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();

        let mut tbl = Table::new_empty();
        tbl.add_col(crate::fa_i32!("id", @slice ids.as_slice()));
        tbl.add_col(fa_str32!("name", @slice name_refs.as_slice()));

        let mut mask = Bitmask::new_set_all(130, false);
        for i in (0..130).step_by(3) {
            mask.set(i, true);
        }

        let view = TableV::from_table(tbl, 0, 130);
        let result = view.gather_rows_mask(&mask);

        let expected: Vec<i32> = (0..130).step_by(3).collect();
        assert_eq!(result.n_rows, expected.len());
        let Array::NumericArray(NumericArray::Int32(out_ids)) = &result.cols[0].array else {
            panic!("Expected Int32 id column");
        };
        assert_eq!(out_ids.data.as_slice(), expected.as_slice());
        let Array::TextArray(crate::TextArray::String32(out_names)) = &result.cols[1].array
        else {
            panic!("Expected String32 name column");
        };
        assert_eq!(out_names.get_str(1), Some("r3"));
        assert_eq!(out_names.get_str(43), Some("r129"));

        // An all-false mask keeps the schema at zero rows.
        let empty = view.gather_rows_mask(&Bitmask::new_set_all(130, false));
        assert_eq!(empty.n_rows, 0);
        assert_eq!(empty.n_cols(), 2);
    }

    #[test]
    fn consecutive_views_of_one_table_join_without_copying() {
        let table = Table::new(
            "t".to_string(),
            Some(vec![fa_i32!("a", 1, 2, 3, 4, 5), fa_i32!("b", 10, 20, 30, 40, 50)]),
        );
        let first = TableV::from_table(table.clone(), 0, 2);
        let second = TableV::from_table(table.clone(), 2, 3);
        let joined = first.adjacent_window(&second).expect("the views are consecutive");
        assert_eq!((joined.offset, joined.len), (0, 5));
        assert_eq!(joined.to_table(), table);
        // The joined view reads the parent's columns in place.
        assert!(joined.cols[0].array.ptr_eq(&table.cols[0].array));

        // Out of order, overlapping, and equal data from another table do
        // not join.
        assert!(second.adjacent_window(&first).is_none());
        assert!(first.adjacent_window(&TableV::from_table(table.clone(), 1, 3)).is_none());
        let copy = Table::new(
            "t".to_string(),
            Some(vec![fa_i32!("a", 1, 2, 3, 4, 5), fa_i32!("b", 10, 20, 30, 40, 50)]),
        );
        assert!(first.adjacent_window(&TableV::from_table(copy, 2, 3)).is_none());

        // Concatenation takes the join.
        let concatenated = first.concat(second).unwrap();
        assert_eq!((concatenated.offset, concatenated.len), (0, 5));
        assert!(concatenated.cols[1].array.ptr_eq(&table.cols[1].array));
    }

    /// Returns the header and row cells of a printed table.
    fn printed_cells(table: &impl Display) -> Vec<Vec<String>> {
        table
            .to_string()
            .lines()
            .filter(|line| line.starts_with('|'))
            .map(|line| line.trim_matches('|').split('|').map(|cell| cell.trim().into()).collect())
            .collect()
    }

    #[test]
    fn test_display_row_window() {
        let table = tbl!(
            "t",
            fa_i32!("id", 0, 1, 2, 3),
            fa_i32_opt!("x", Some(10), Some(20), None::<i32>, Some(40)),
        );
        let view = table.slice(2, 2);
        let printed = printed_cells(&view);
        assert_eq!(printed, [["#", "id:Int32", "x:Int32"], ["0", "2", "null"], ["1", "3", "40"]]);
        assert_eq!(printed, printed_cells(&view.to_table()));
    }

    #[test]
    fn test_display_long_row_window() {
        let ids: Vec<i32> = (0..100).collect();
        let view = tbl!("t", fa_i32!("id", @slice ids.as_slice())).slice(20, 60);
        let printed = printed_cells(&view);

        // The header, the first ten rows, the ellipsis and the last ten rows.
        assert_eq!(printed.len(), 22);
        assert_eq!(printed[1], ["0", "20"]);
        assert_eq!(printed[10..13], [["9", "29"], ["…", "…"], ["50", "70"]]);
        assert_eq!(printed[21], ["59", "79"]);
        assert_eq!(printed, printed_cells(&view.to_table()));
    }

    #[cfg(feature = "select")]
    #[test]
    fn test_display_column_selection() {
        let view = tbl!(
            "t",
            fa_i32!("a", 0, 1, 2),
            fa_i32!("b", 10, 11, 12),
            fa_i32!("c", 20, 21, 22),
        )
        .slice(0, 3);

        let one = view.c(&["b"]);
        assert_eq!(printed_cells(&one), [["#", "b:Int32"], ["0", "10"], ["1", "11"], ["2", "12"]]);

        let reordered = view.c(&["c", "a"]);
        assert_eq!(
            printed_cells(&reordered),
            [["#", "c:Int32", "a:Int32"], ["0", "20", "0"], ["1", "21", "1"], ["2", "22", "2"]]
        );

        let windowed = view.from_self(1, 2).c(&["c", "a"]);
        assert_eq!(
            printed_cells(&windowed),
            [["#", "c:Int32", "a:Int32"], ["0", "21", "1"], ["1", "22", "2"]]
        );

        for view in [one, reordered, windowed] {
            assert_eq!(printed_cells(&view), printed_cells(&view.to_table()));
        }
    }
}
