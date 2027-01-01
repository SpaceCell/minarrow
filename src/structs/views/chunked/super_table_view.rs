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

//! # **SuperTableView Module** - *Chunked, Windowed View over 1:M Tables*
//!
//! `SuperTableV` is a **borrowed, zero-copy view** over a row range
//! `[offset .. offset + len)` from a [`SuperTable`], potentially spanning
//! multiple underlying `Table` batches.
//!
//! ## Role
//! - Similar in structure to [`SuperTable`], but semantically a *windowed view*
//!   over one **logical table** instead of an owned multi-batch table.
//! - Represents a *mini-batch* within one `Table` (or one batch of a `SuperTable`).
//! - Useful when cached statistics (e.g. null counts) are tied to batch or region
//!   boundaries and should be preserved while slicing.
//!
//! ## Interop
//! - Built by higher-level slicing APIs (`SuperTable::view` / `SuperTable::slice`).
//! - Can be materialised into a single contiguous [`Table`] with
//!   [`to_table`](SuperTableV::to_table).
//!
//! ## Features
//! - Zero-copy traversal of the constituent [`TableV`] slices via
//!   [`chunks`](SuperTableV::chunks) / [`iter`](SuperTableV::iter).
//! - Random access to a single row: [`row`](SuperTableV::row) or
//!   [`row_slice`](SuperTableV::row_slice).
//! - Sub-windowing into another borrowed view with [`slice`](SuperTableV::slice).
//!
//! ## Performance Notes
//! - Iterating across slices is efficient but may span non-contiguous memory.
//!   For dense, contiguous runs, consider materialising with [`to_table`](SuperTableV::to_table).
//!
//! ## Invariants
//! - `len` is the logical number of rows in this view.
//! - `slices` are ordered, non-overlapping, and each covers a contiguous region
//!   within its underlying table batch.

use std::fmt::{self, Display, Formatter};
use std::sync::Arc;

use ::vec64::CVec;
use crate::enums::error::MinarrowError;
use crate::enums::shape_dim::ShapeDim;
#[cfg(feature = "arena")]
use crate::structs::arena::consolidate_windows_arena;
use crate::structs::chunked::super_table::SuperTable;
#[cfg(feature = "shared_dict")]
use crate::structs::dictionary::CategoryManagerT;
use crate::traits::concatenate::Concatenate;
use crate::traits::consolidate::Consolidate;
use crate::traits::print::nested_text;
use crate::traits::shape::Shape;
#[cfg(not(feature = "arena"))]
use crate::FieldArray;
#[cfg(feature = "shared_dict")]
use crate::ArrayV;
use crate::{Field, Table, TableV};

/// # SuperTableView
///
/// Borrowed view over `[offset .. offset + len)` rows from a [`SuperTable`],
/// potentially spanning multiple table batches (`TableV` slices).
///
/// ## Purpose
/// - Mini-batch representation of a single logical `Table` or `SuperTable` batch.
/// - Allows preserving cached metadata (e.g. null counts) across multiple regions
///   without merging or cloning data.
///
/// ## Fields
/// - `slices`: constituent [`TableV`] slices covering the window.
/// - `len`: logical row count of this view.
///
/// ## Notes
/// - Use [`chunks`](Self::chunks) / [`iter`](Self::iter) for slice-level access.
/// - Random row access via [`row`](Self::row) / [`row_slice`](Self::row_slice).
/// - Create smaller windows via [`slice`](Self::slice) without data copies.
#[derive(Debug, Clone)]
pub struct SuperTableV {
    pub slices: CVec<TableV>,
    pub len: usize,
}

impl SuperTableV {
    /// Builds a chunked view from table windows, in order.
    ///
    /// The length is the total number of rows in `slices`.
    pub fn from_slices(slices: Vec<TableV>) -> Self {
        let len = slices.iter().map(|slice| slice.len).sum();
        SuperTableV { slices: slices.into(), len }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    #[inline]
    pub fn n_slices(&self) -> usize {
        self.slices.len()
    }

    // TODO: Add test, confirm null case

    /// Returns the columns of the Super Table
    ///
    /// Holds an assumption that all inner tables have the same fields
    #[inline]
    pub fn cols(&self) -> Vec<Arc<Field>> {
        self.slices[0].fields.iter().map(|x| x.clone()).collect()
    }

    // TODO: Must respect active selections

    /// Iterator over slice‐level `TableSlice`s.
    #[inline]
    pub fn chunks(&self) -> impl Iterator<Item = &TableV> {
        self.slices.iter()
    }

    /// Returns a sub-window of this chunked slice object as a new ChunkedTableSlice.
    #[inline]
    pub fn slice(&self, mut offset: usize, mut len: usize) -> Self {
        assert!(offset + len <= self.len, "slice out of bounds");
        let mut slices = Vec::new();
        for slice in &self.slices {
            if offset >= slice.len {
                offset -= slice.len;
                continue;
            }
            let take = (slice.len - offset).min(len);
            slices.push(slice.from_self(offset, take));
            len -= take;
            if len == 0 {
                break;
            }
            offset = 0;
        }
        SuperTableV::from_slices(slices)
    }

    /// Random-access a single row (as a zero-copy TableSlice of length 1).
    #[inline]
    pub fn row(&self, mut row_idx: usize) -> TableV {
        for slice in &self.slices {
            if row_idx < slice.len {
                return slice.from_self(row_idx, 1);
            }
            row_idx -= slice.len;
        }
        panic!("row index out of bounds");
    }

    /// Iterate through all `TableSlice`s in this slice.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = TableV> + '_ {
        self.slices.iter().cloned()
    }

    /// Locate (chunked_idx,row_inside_chunked) for a global row index.
    #[inline]
    fn locate(&self, row: usize) -> (usize, usize) {
        assert!(row < self.len, "row out of bounds");
        let mut acc = 0;
        for (ci, p) in self.slices.iter().enumerate() {
            if row < acc + p.len {
                return (ci, row - acc);
            }
            acc += p.len;
        }
        unreachable!()
    }

    /// Return a zero-copy TableSlice of exactly one row by global row index.
    #[inline]
    pub fn row_slice(&self, row: usize) -> TableV {
        let (ci, ri) = self.locate(row);
        self.slices[ci].from_self(ri, 1)
    }

    /// Returns the total number of rows in the Super table across all chunks
    #[inline]
    pub fn n_rows(&self) -> usize {
        self.len
    }

    /// Returns the number of columns in the Super table.
    ///
    /// Assumes that every chunk has the same column schema as per
    /// the semantic requirement.
    #[inline]
    pub fn n_cols(&self) -> usize {
        let n_batches = self.slices.len();
        if n_batches > 0 {
            self.slices[0].fields.len()
        } else {
            0
        }
    }
}

impl Shape for SuperTableV {
    fn shape(&self) -> ShapeDim {
        ShapeDim::Rank2 {
            rows: self.n_rows(),
            cols: self.n_cols(),
        }
    }
}

impl Consolidate for SuperTableV {
    type Output = Table;

    /// Consolidates all view slices into a single contiguous `Table`.
    ///
    /// Writes each slice's window into the output without building a `Table`
    /// per slice. Column selections apply, and the output schema is that of the
    /// first slice. Single slices are materialised through
    /// [`TableV::to_table`], which shares its buffers where possible.
    ///
    /// When the `arena` feature is enabled, all column buffers are written
    /// into a single allocation. Otherwise, each column is appended separately,
    /// and consecutive windows over one shared allocation join without copying.
    ///
    /// Under `shared_dict`, categorical slices are merged into the dictionary of
    /// the first slice, remapping their codes before they are written.
    ///
    /// The result table is named "part" to indicate it's a partial/consolidated view.
    ///
    /// # Panics
    /// Panics if the slices differ in their number of columns or column types.
    ///
    /// Panics under `shared_dict` when the combined values of a categorical
    /// column do not fit the first slice's dictionary.
    fn consolidate(self) -> Table {
        if self.slices.is_empty() {
            return Table::default();
        }
        let name = "part".to_string();
        if self.slices.len() == 1 {
            let mut table = self.slices[0].to_table();
            table.name = name;
            return table;
        }

        #[cfg_attr(not(feature = "shared_dict"), allow(unused_mut))]
        let mut slices = self.slices;
        let n_cols = slices[0].n_cols();
        for slice in &slices {
            assert_eq!(slice.n_cols(), n_cols, "Batch column-count mismatch");
        }

        // Category codes are only comparable against one dictionary, therefore
        // merge each differing dictionary into that of the first slice.
        #[cfg(feature = "shared_dict")]
        {
            let mut managers: Vec<Option<CategoryManagerT>> = vec![None; n_cols];
            for slice in &mut slices {
                for (i, manager) in managers.iter_mut().enumerate() {
                    let col = slice.resolve_col_index(i).unwrap();
                    let window = &mut slice.cols[col];
                    if !window.array.is_categorical_array() {
                        continue;
                    }
                    match manager {
                        Some(manager) if manager.shares_with(&window.array) => {}
                        Some(manager) => {
                            let mut array = window.to_array();
                            manager.add_remap_cat(&mut array);
                            assert!(
                                manager.shares_with(&array),
                                "Failed to concatenate arrays: {:?}",
                                MinarrowError::DictionaryOverflow
                            );
                            *window = ArrayV::new(array, 0, window.len());
                        }
                        None => *manager = CategoryManagerT::install_from(&mut window.array),
                    }
                }
            }
        }

        let schema: Vec<Arc<Field>> = (0..n_cols)
            .map(|i| slices[0].fields[slices[0].resolve_col_index(i).unwrap()].clone())
            .collect();
        let n_rows = slices.iter().map(|slice| slice.len).sum();

        #[cfg(feature = "arena")]
        {
            let window = |col_idx: usize, slice_idx: usize| {
                let slice = &slices[slice_idx];
                slice.cols[slice.resolve_col_index(col_idx).unwrap()].as_tuple_ref()
            };
            consolidate_windows_arena(&schema, slices.len(), window, n_rows, name)
        }
        #[cfg(not(feature = "arena"))]
        {
            let cols = schema
                .into_iter()
                .enumerate()
                .map(|(i, field)| {
                    let mut windows = slices
                        .iter()
                        .map(|slice| &slice.cols[slice.resolve_col_index(i).unwrap()]);
                    let mut unified = windows.next().unwrap().to_array();
                    for window in windows {
                        let (array, offset, len) = window.as_tuple_ref();
                        // Consecutive windows over one shared allocation join
                        // without copying. String offsets are rebased in each
                        // window, which prevents strings from joining.
                        let shared = if window.spans_backing() {
                            Some(array.clone())
                        } else if array.is_string_array() {
                            None
                        } else {
                            array.shared_window(offset, len)
                        };
                        match shared {
                            Some(shared) => unified.concat_array(&shared),
                            None => unified
                                .concat_array_range(array, offset, len)
                                .expect("Slices must have matching column types"),
                        }
                    }
                    let null_count = unified.null_count();
                    FieldArray {
                        field,
                        array: unified,
                        null_count,
                    }
                })
                .collect();
            Table::build(cols, n_rows, name)
        }
    }
}

impl Concatenate for SuperTableV {
    /// Concatenates two super table views by materialising both to owned tables,
    /// concatenating them, and wrapping the result back in a view.
    ///
    /// # Notes
    /// - This operation copies data from both views to create owned tables.
    /// - The resulting view contains a single slice wrapping the concatenated table.
    fn concat(self, other: Self) -> Result<Self, MinarrowError> {
        // Materialise both views to owned tables
        let self_table = self.consolidate();
        let other_table = other.consolidate();

        // Concatenate the owned tables
        let concatenated = self_table.concat(other_table)?;

        // Wrap the result in a new view with a single slice
        Ok(SuperTableV::from_slices(vec![TableV::from(concatenated)]))
    }
}

#[cfg(feature = "chunked")]
impl From<SuperTable> for SuperTableV {
    fn from(super_table: SuperTable) -> Self {
        if super_table.is_empty() {
            return SuperTableV::from_slices(Vec::new());
        }
        super_table.view(0, super_table.n_rows())
    }
}

/// Consolidates all view slices into a single `TableV`.
///
/// Empty views produce an empty `TableV` via `Table::default`.
impl From<SuperTableV> for TableV {
    fn from(view: SuperTableV) -> Self {
        TableV::from(view.consolidate())
    }
}

impl Display for SuperTableV {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "SuperTableView [{} rows, {} columns, {} slices]",
            self.len, self.n_cols(), self.n_slices()
        )?;
        for (i, slice) in self.slices.iter().enumerate() {
            writeln!(
                f,
                "  ├─ Slice {i}: {} rows, {} columns",
                slice.n_rows(), slice.n_cols()
            )?;
            let indent = "    │ ";
            for line in nested_text(f, slice).lines() {
                writeln!(f, "{indent}{line}")?;
            }
        }
        Ok(())
    }
}

#[cfg(feature = "views")]
#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::arrow_dtype::ArrowType;
    use crate::{Array, Field, FieldArray, IntegerArray, NumericArray, Table, Vec64};
    use crate::{
        fa_bool, fa_bool_opt, fa_cat32, fa_cat32_opt, fa_f32, fa_f32_opt, fa_f64, fa_f64_opt,
        fa_i32, fa_i32_opt, fa_i64, fa_i64_opt, fa_str32, fa_str32_opt, fa_u32, fa_u32_opt, fa_u64,
        fa_u64_opt,
    };
    #[cfg(feature = "shared_dict")]
    use crate::arr_cat32_opt;
    #[cfg(feature = "decimal")]
    use crate::arr_dec64;
    #[cfg(feature = "select")]
    use crate::arr_i32;
    #[cfg(feature = "datetime")]
    use crate::ffi::arrow_dtype::Dt;
    #[cfg(feature = "datetime")]
    use crate::{fa_dt64, fa_dt64_opt};
    #[cfg(feature = "extended_numeric_types")]
    use crate::{fa_i16, fa_i16_opt, fa_u8, fa_u8_opt, vec64};
    #[cfg(feature = "large_string")]
    use crate::{fa_str64, fa_str64_opt};

    /// Build a `FieldArray` containing an Int32 column with the given values
    fn fa_i32(name: &str, vals: &[i32]) -> FieldArray {
        let arr = Array::from_int32(IntegerArray::<i32>::from_slice(vals));
        let field = Field::new(name, ArrowType::Int32, false, None);
        FieldArray::new(field, arr)
    }

    /// One-column `Table` with Int32 data
    fn table(name: &str, vals: &[i32]) -> Table {
        Table::build(vec![fa_i32(name, vals)], vals.len(), name.to_string())
    }
    /// Handy lens into the first column of a 1-column table
    fn col_vals(t: &Table) -> Vec<i32> {
        if let Array::NumericArray(NumericArray::Int32(a)) = &t.cols[0].array {
            a.data.as_slice().to_vec()
        } else {
            unreachable!()
        }
    }

    #[test]
    fn slice_basic_properties() {
        // batch 1: 2 rows; batch 2: 3 rows
        let b1 = table("t", &[1, 2]);
        let b2 = table("t", &[3, 4, 5]);

        let big_slice = SuperTableV::from_slices(vec![TableV::from_table(b1, 0, 2), TableV::from_table(b2, 0, 3)]);

        assert!(!big_slice.is_empty());
        assert_eq!(big_slice.n_slices(), 2);
        assert_eq!(big_slice.len, 5);

        // materialise
        let tbl = big_slice.consolidate();
        assert_eq!(tbl.n_rows, 5);
        assert_eq!(col_vals(&tbl), vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn subslice_and_row_access() {
        let big = table("x", &[10, 11, 12, 13, 14]);
        let full = SuperTableV::from_slices(vec![TableV::from_table(big, 0, 5)]);

        // Sub-slice  [1 .. 4)  =>  rows 11,12,13
        let sub = full.slice(1, 3);
        assert_eq!(sub.len, 3); // The slice window length, not parent len

        // row() - convert row TableSlice to Table, then inspect row 0
        let row_ts = sub.row(1);
        assert_eq!(row_ts.n_rows(), 1);
        let row_tbl = row_ts.to_table();
        assert_eq!(col_vals(&row_tbl)[0], 12);

        // row_slice() - convert to Table, then inspect row 0
        let single = sub.row_slice(2);
        assert_eq!(single.len, 1);
        let single_tbl = single.to_table();
        assert_eq!(col_vals(&single_tbl)[0], 13);

        // Now consolidate (consumes sub)
        let sub_tbl = sub.consolidate();
        assert_eq!(col_vals(&sub_tbl), vec![11, 12, 13]);
    }

    #[test]
    fn iterate_slices_and_iters() {
        let b1 = table("c", &[0, 1]);
        let b2 = table("c", &[2]);
        let slice = SuperTableV::from_slices(vec![TableV::from_table(b1, 0, 2), TableV::from_table(b2, 0, 1)]);

        // chunks()
        let pcs: Vec<_> = slice.chunks().collect();
        assert_eq!(pcs.len(), 2);
        assert_eq!(pcs[0].n_rows(), 2);
        assert_eq!(pcs[1].n_rows(), 1);

        // iter()
        let collected: Vec<_> = slice.iter().collect();
        assert_eq!(collected.len(), 2);
        assert_eq!(collected[0].offset, 0);
    }

    #[test]
    #[should_panic(expected = "row index out of bounds")]
    fn row_oob_panics() {
        let t = table("q", &[1, 2]);
        let slice = SuperTableV::from_slices(vec![TableV::from_table(t, 0, 2)]);
        // This should panic
        let _ = slice.row(5);
    }

    #[test]
    #[should_panic(expected = "slice out of bounds")]
    fn subslice_oob_panics() {
        let t = table("p", &[1, 2, 3]);
        let slice = SuperTableV::from_slices(vec![TableV::from_table(t, 0, 3)]);
        // slice end exceeds original
        let _ = slice.slice(2, 5);
    }

    // ---- Consolidation of windows ----

    #[test]
    fn consolidate_windows_of_every_type() {
        // Ten rows, so that windows can start within a byte of the null mask
        #[allow(unused_mut)]
        let mut nullable = vec![
            fa_i32_opt!("i32", Some(1), None::<i32>, Some(3), Some(4), None::<i32>, Some(6), Some(7), Some(8), None::<i32>, Some(10)),
            fa_i64_opt!("i64", None::<i64>, Some(-2), Some(-3), None::<i64>, Some(-5), Some(-6), Some(-7), None::<i64>, Some(-9), Some(-10)),
            fa_u32_opt!("u32", Some(1), Some(2), None::<u32>, Some(4), Some(5), Some(6), None::<u32>, Some(8), Some(9), Some(10)),
            fa_u64_opt!("u64", Some(1), Some(2), Some(3), None::<u64>, None::<u64>, Some(6), Some(7), Some(8), Some(9), None::<u64>),
            fa_f32_opt!("f32", Some(0.5), None::<f32>, Some(2.5), Some(3.5), Some(4.5), None::<f32>, Some(6.5), Some(7.5), Some(8.5), Some(9.5)),
            fa_f64_opt!("f64", None::<f64>, Some(1.5), Some(2.5), Some(3.5), None::<f64>, Some(5.5), Some(6.5), Some(7.5), None::<f64>, Some(9.5)),
            fa_bool_opt!("bool", Some(true), Some(false), None::<bool>, Some(true), Some(true), Some(false), Some(true), None::<bool>, Some(false), Some(true)),
            fa_str32_opt!("str32", Some("a"), Some(""), None::<&str>, Some("dé"), Some("eee"), None::<&str>, Some("g"), Some("hh"), Some("i"), None::<&str>),
            fa_cat32_opt!("cat32", Some("x"), Some("y"), Some("x"), None::<&str>, Some("y"), Some("y"), None::<&str>, Some("x"), Some("x"), Some("y")),
        ];
        #[allow(unused_mut)]
        let mut plain = vec![
            fa_i32!("i32", 11, 12, 13),
            fa_i64!("i64", -11, -12, -13),
            fa_u32!("u32", 11, 12, 13),
            fa_u64!("u64", 11, 12, 13),
            fa_f32!("f32", 10.5, 11.5, 12.5),
            fa_f64!("f64", 10.5, 11.5, 12.5),
            fa_bool!("bool", false, true, true),
            fa_str32!("str32", "kkk", "é", "mm"),
            fa_cat32!("cat32", "x", "y", "x"),
        ];
        #[cfg(feature = "large_string")]
        {
            nullable.push(fa_str64_opt!("str64", Some("a"), None::<&str>, Some("ccc"), Some("dé"), None::<&str>, Some(""), Some("g"), Some("hh"), Some("i"), Some("j")));
            plain.push(fa_str64!("str64", "kkk", "é", "mm"));
        }
        #[cfg(feature = "extended_numeric_types")]
        {
            nullable.push(fa_u8_opt!("u8", Some(1), None::<u8>, Some(3), Some(4), None::<u8>, Some(6), Some(7), Some(8), None::<u8>, Some(10)));
            plain.push(fa_u8!("u8", 11, 12, 13));
            nullable.push(fa_i16_opt!("i16", Some(1), Some(2), None::<i16>, Some(4), Some(5), None::<i16>, Some(7), Some(8), Some(9), Some(10)));
            plain.push(fa_i16!("i16", 11, 12, 13));
        }
        #[cfg(feature = "decimal")]
        {
            nullable.push(FieldArray::from_arr("dec64", arr_dec64!(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 18, 2)));
            plain.push(FieldArray::from_arr("dec64", arr_dec64!(&[11, 12, 13], 18, 2)));
        }
        #[cfg(feature = "datetime")]
        {
            nullable.push(fa_dt64_opt!("dt64", Dt::Date64; Some(1), Some(2), None::<i64>, Some(4), Some(5), Some(6), None::<i64>, Some(8), Some(9), Some(10)));
            plain.push(fa_dt64!("dt64", Dt::Date64; 11, 12, 13));
        }
        let nullable = Table::new("nullable", Some(nullable));
        let plain = Table::new("plain", Some(plain));
        // Under the `arena` feature, all columns of `joined` are windows on one allocation
        let joined = vec![nullable.clone(), plain.clone()].consolidate();

        for (nullable, plain) in [
            (nullable.clone(), plain.clone()),
            (nullable.into_shared(), plain.into_shared()),
        ] {
            for windows in [
                vec![(&nullable, 3, 6), (&plain, 1, 2)],
                vec![(&plain, 1, 2), (&nullable, 3, 7), (&nullable, 0, 10)],
                vec![(&nullable, 5, 0), (&nullable, 9, 1), (&plain, 3, 0)],
                vec![(&plain, 0, 3), (&plain, 0, 2)],
                vec![(&joined, 4, 8), (&nullable, 2, 5), (&joined, 12, 1)],
            ] {
                let slices = windows
                    .iter()
                    .map(|&(table, offset, len)| TableV::from_table(table.clone(), offset, len))
                    .collect();
                let len = windows.iter().map(|window| window.2).sum();
                let out = SuperTableV::from_slices(slices).consolidate();
                assert_eq!((out.name.as_str(), out.n_rows), ("part", len));

                let rows = windows
                    .iter()
                    .flat_map(|&(table, offset, len)| (offset..offset + len).map(move |row| (table, row)));
                for (out_row, (table, row)) in rows.enumerate() {
                    for (col, source) in out.cols.iter().zip(&table.cols) {
                        assert!(
                            col.array.value_eq(out_row, &source.array, row),
                            "{} row {out_row}",
                            col.field.name
                        );
                    }
                }
                for col in &out.cols {
                    assert_eq!(col.null_count, col.array.null_count());
                }
            }
        }
    }

    #[test]
    fn consolidate_null_mask_windows_around_64_byte_boundaries() {
        // Row 512 starts the second 64 bytes of the null mask
        let ids = (0..1100).map(|i| (i % 3 != 0).then_some(i)).collect::<Vec64<_>>();
        let table = Table::new("t", Some(vec![fa_i32_opt!("id", @vec64 ids)]));
        for table in [table.clone(), table.into_shared()] {
            let slices = vec![
                TableV::from_table(table.clone(), 511, 514),
                TableV::from_table(table.clone(), 512, 512),
                TableV::from_table(table.clone(), 1, 1099),
            ];
            let out = SuperTableV::from_slices(slices).consolidate();
            for (out_row, row) in (511..1025).chain(512..1024).chain(1..1100).enumerate() {
                assert!(out.cols[0].array.value_eq(out_row, &table.cols[0].array, row), "row {out_row}");
            }
        }
    }

    #[test]
    fn consolidate_no_slices_and_one_slice() {
        let empty = SuperTableV::from_slices(vec![]);
        assert_eq!(empty.consolidate(), Table::default());

        let slices = vec![TableV::from_table(table("t", &[1, 2, 3, 4]), 1, 2)];
        let out = SuperTableV::from_slices(slices).consolidate();
        assert_eq!(col_vals(&out), [2, 3]);
        assert_eq!((out.name.as_str(), out.n_rows), ("part", 2));
    }

    /// Only the categories within the windows are merged, into the dictionary
    /// of the first slice.
    #[cfg(feature = "shared_dict")]
    #[test]
    fn consolidate_merges_differing_dictionaries() {
        let first = Table::new("t", Some(vec![fa_cat32!("side", "a", "b", "c")]));
        let second = Table::new(
            "t",
            Some(vec![fa_cat32_opt!("side", Some("outside"), Some("d"), None::<&str>, Some("b"))]),
        );
        let expected = arr_cat32_opt!(Some("b"), Some("c"), Some("d"), None::<&str>, Some("b"));

        let slices = vec![TableV::from_table(first.clone(), 1, 2), TableV::from_table(second, 1, 3)];
        let out = SuperTableV::from_slices(slices).consolidate();
        for row in 0..5 {
            assert!(out.cols[0].array.value_eq(row, &expected, row), "row {row}");
        }

        let source = first.cols[0].array.clone().str().cat32();
        let merged = out.cols[0].array.clone().str().cat32();
        assert!(merged.dictionary.shares_with(&source.dictionary));
        assert_eq!(merged.dictionary.values(), ["a", "b", "c", "d"]);
    }

    // Tests that an overflow panics instead of returning the wrong strings.
    #[cfg(feature = "shared_dict")]
    #[test]
    #[should_panic(expected = "Failed to concatenate arrays: DictionaryOverflow")]
    fn consolidate_panics_when_the_dictionary_overflows() {
        use crate::{CategoricalArray, Dictionary};

        let dictionary: Dictionary<u32> = Dictionary::with_capacity(2);
        let codes = ["a", "b"].map(|s| dictionary.add_cat(s).unwrap());
        let codes = CategoricalArray::new_existing_dict(Vec64::from_slice(&codes), dictionary, None);
        let first = FieldArray::from_arr("side", Array::from_categorical32(codes));
        let slices = [first, fa_cat32!("side", "x", "y")]
            .map(|col| TableV::from(Table::new("t", Some(vec![col]))))
            .to_vec();
        SuperTableV::from_slices(slices).consolidate();
    }

    #[test]
    fn consolidate_excludes_text_outside_the_windows() {
        let text = Table::new("t", Some(vec![fa_str32!("text", "before", "one", "two", "three", "after")]));
        for text in [text.clone(), text.into_shared()] {
            let slices = vec![TableV::from_table(text.clone(), 2, 1), TableV::from_table(text, 1, 3)];
            let out = SuperTableV::from_slices(slices).consolidate();
            let out = out.cols[0].array.clone().str().str32();
            assert_eq!(out.offsets.as_slice(), [0, 3, 6, 9, 14]);
            assert_eq!(out.data.as_slice(), b"twoonetwothree");
        }
    }

    #[cfg(feature = "select")]
    #[test]
    fn consolidate_applies_column_selections() {
        let first = Table::new(
            "t",
            Some(vec![fa_i32!("id", 1, 2, 3), fa_bool!("flag", true, false, true), fa_i32!("negated", -1, -2, -3)]),
        );
        let second = Table::new(
            "t",
            Some(vec![fa_i32!("id", 4, 5, 6), fa_bool!("flag", true, false, true), fa_i32!("negated", -4, -5, -6)]),
        );
        let mut slices = vec![TableV::from_table(first, 1, 2), TableV::from_table(second, 0, 2)];
        for slice in &mut slices {
            slice.set_col_selection(vec![2, 0]);
        }
        let out = SuperTableV::from_slices(slices).consolidate();
        assert_eq!(out.col_names(), ["negated", "id"]);
        assert_eq!(out.cols[0].array, arr_i32![-2, -3, -4, -5]);
        assert_eq!(out.cols[1].array, arr_i32![2, 3, 4, 5]);
    }

    #[test]
    #[should_panic(expected = "Batch column-count mismatch")]
    fn consolidate_differing_column_counts_panics() {
        let one = Table::new("t", Some(vec![fa_i32!("a", 1, 2)]));
        let two = Table::new("t", Some(vec![fa_i32!("a", 1, 2), fa_i32!("b", 1, 2)]));
        let slices = vec![TableV::from_table(one, 0, 1), TableV::from_table(two, 0, 1)];
        SuperTableV::from_slices(slices).consolidate();
    }

    /// Consecutive windows over one shared allocation keep that allocation.
    #[cfg(not(feature = "arena"))]
    #[test]
    fn consolidate_joins_consecutive_shared_windows_without_copying() {
        let table = table("t", &[1, 2, 3, 4, 5, 6]).into_shared();
        let source = table.cols[0].array.clone().num().i32();
        let slices = vec![TableV::from_table(table.clone(), 1, 2), TableV::from_table(table, 3, 3)];
        let out = SuperTableV::from_slices(slices).consolidate();
        assert_eq!(col_vals(&out), [2, 3, 4, 5, 6]);
        let out = out.cols[0].array.clone().num().i32();
        assert_eq!(out.data.as_ptr(), source.data[1..].as_ptr());
    }
}
