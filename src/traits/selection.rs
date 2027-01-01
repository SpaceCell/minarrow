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

//! # **Selection Traits** - *Selection across dimensions*
//!
//! Traits for field and data selection that enable polymorphic methods
//! across Table, TableV, Cube, and future types.
//!
//! ## Architecture
//! - **FieldSelector**: Input types that can specify field selection (e.g., `&str`, `usize`)
//! - **DataSelector**: Input types that can specify data selection (e.g., `usize`, ranges)
//! - **FieldSelection**: Capability trait for types that support field selection
//! - **DataSelection**: Capability trait for types that support data selection
//! - **Selection2D**: Combined 2D selection (FieldSelection + DataSelection)
//! - **Selection3D**: Future Extension for 3D selection
//! - **Selection4D**: Future Extension for 4D selection

use crate::{Bitmask, Field};
use std::ops::{Range, RangeFrom, RangeFull, RangeInclusive, RangeTo};
use std::sync::Arc;

// Input types that can be passed to selection methods
// ===================================================
// These traits are implemented on user-facing input types like `&str`, `usize`, and ranges.
// They convert user input (e.g., `table.f("name")` or `table.d(0..10)`) into index vectors.
// These are "what the user writes" when selecting.

/// Trait for types that can specify a field selection (named/schema dimension)
pub trait FieldSelector {
    /// Resolve this selection to field indices for the given fields
    fn resolve_fields(&self, fields: &[Arc<Field>]) -> Vec<usize>;

    /// Produce an owned version of this selector.
    fn to_owned(&self) -> Box<dyn FieldSelector + Send + Sync>;
}

/// Trait for types that can specify a data selection (index-based dimension)
pub trait DataSelector {
    /// Resolve this selection to a bitmask with the selected positions set.
    fn resolve_mask(&self, count: usize) -> Bitmask;

    /// Resolve the start offset and length of a contiguous selection.
    ///
    /// Only valid when [`is_contiguous`](Self::is_contiguous) returns true.
    /// The default panics because non-contiguous selectors have no single
    /// range representation.
    fn resolve_range(&self, _count: usize) -> (usize, usize) {
        panic!("resolve_range called on a non-contiguous selector")
    }

    /// Returns true if this selector represents a contiguous range.
    /// Range types (Range, RangeFrom, etc.) return true.
    /// Index arrays (&[usize], Vec<usize>) return false.
    fn is_contiguous(&self) -> bool {
        false // Default: assume non-contiguous
    }

    /// Resolve this selector against one axis of `dim_size`, producing a
    /// `(start, end, collapse)` span. Ranges window the axis and a single
    /// index collapses it. Panics when the selection falls outside the
    /// axis. Index arrays have no strided-view representation, so they
    /// are rejected - gather through [`RowSelection::r`] instead.
    #[cfg(feature = "ndarray")]
    fn resolve_axis(&self, dim_size: usize) -> (usize, usize, bool) {
        let mask = self.resolve_mask(dim_size);
        let n = mask.count_ones();
        assert_eq!(
            n, 1,
            "axis selection: index arrays take a single index or a contiguous range; gather with r() instead"
        );
        let idx = mask.iter_set().next().unwrap();
        (idx, idx + 1, true)
    }

    /// Returns explicit indices in the order they should be gathered.
    /// Return `None` to use [`resolve_mask`](Self::resolve_mask).
    fn resolve_positions(&self, _count: usize) -> Option<Vec<usize>> {
        None
    }

    /// Produce an owned version of this selector.
    fn to_owned(&self) -> Box<dyn DataSelector + Send + Sync>;
}

// These traits are implemented on structures like Table, ArrayV, etc.
// They define what selection methods are available on each structure.
// These are "what the structure can do" for selection operations.

/// Trait for types that support field/column selection
///
/// Associated types determine what each access pattern returns:
/// - `View`: multi-field selection result, e.g. TableV for Table, Cube for Cube
/// - `DataView`: single column by index, e.g. ArrayV
/// - `Field`: single field by name via `.get()`, e.g. FieldArray for Table, Arc<Table> for Cube
pub trait ColumnSelection {
    /// The view type returned by multi-field selection e.g. TableV
    type View;
    /// A single column view by index e.g. ArrayV
    type ColumnView;
    /// An owned single field by name via `.get()` e.g. FieldArray for Table, Arc<Table> for Cube
    type ColumnOwned;

    /// Select fields/columns by name, index, or range
    ///
    /// Shorthand alias for `col`
    ///
    /// # Examples
    /// ```ignore
    /// table.c("age")           // single column by name
    /// table.c(["a", "b"])       // multiple columns by name
    /// table.c(&["a", "b"])     // multiple columns by name, by reference
    /// table.c(0)               // single column by index
    /// table.c(0..3)            // columns by range
    /// ```
    fn c<S: FieldSelector>(&self, selection: S) -> Self::View;

    /// Select a single column by name
    ///
    /// Named form of `c` - use `c` for selection by index, range,
    /// or multiple names.
    ///
    /// # Examples
    /// ```ignore
    /// table.col("age")         // single column by name
    /// table.c(["a", "b"])       // multiple columns by name
    /// table.c(&["a", "b"])     // multiple columns by name, by reference
    /// table.c(0)               // single column by index
    /// table.c(0..3)            // columns by range
    /// ```
    fn col(&self, name: &str) -> Self::View {
        self.c(name)
    }

    /// Get a single field by name, returning an owned value.
    fn get(&self, field: &str) -> Option<Self::ColumnOwned>;

    /// Get a single column view by index
    fn col_ix(&self, idx: usize) -> Option<Self::ColumnView>;

    /// Get all columns as views
    fn col_vec(&self) -> Vec<Self::ColumnView>;

    /// Get the fields for field resolution
    fn get_cols(&self) -> Vec<Arc<Field>>;
}

/// Trait for types that support row/data selection
pub trait RowSelection {
    /// The view type returned by selection operations
    type View;

    /// Select rows by index or range
    ///
    /// Shorthand alias for `row`
    ///
    /// # Examples
    /// ```ignore
    /// table.r(5)               // single row
    /// table.r([1, 3, 5])       // specific rows
    /// table.r(&[1, 3, 5])      // specific rows, by reference
    /// table.r(0..10)           // row range
    /// ```
    fn r<S: DataSelector>(&self, selection: S) -> Self::View;

    /// Select a single row by index
    ///
    /// Named form of `r` - use `r` for selection by range or
    /// index array.
    ///
    /// # Examples
    /// ```ignore
    /// table.row(5)             // single row
    /// table.r([1, 3, 5])       // specific rows
    /// table.r(&[1, 3, 5])      // specific rows, by reference
    /// table.r(0..10)           // row range
    /// ```
    fn row(&self, idx: usize) -> Self::View {
        self.r(idx)
    }

    /// Get the count for data resolution
    fn get_row_count(&self) -> usize;
}

/// Trait for types that support selection across any axis combination.
///
/// The N-dimensional member of the selection family, alongside
/// [`ColumnSelection`] and [`RowSelection`]. Each axis takes any
/// [`DataSelector`] - a single index collapses the dimension, and a
/// contiguous range keeps it.
///
/// # Examples
/// ```ignore
/// arr.s(&[&(1..4), &2])        // rows 1..4 of column 2 (2D)
/// arr.s(nd![1..4, 2])          // the same through the nd! macro
/// arr.s(nd![0..2, 1, 0..3])    // mixed selection (3D)
/// ```
#[cfg(feature = "ndarray")]
pub trait AxisSelection {
    /// The view type returned by axis selection e.g. NdArrayV
    type View;

    /// Select along every axis at once, one [`DataSelector`] per axis
    ///
    /// Shorthand alias for `select`
    ///
    /// A single index collapses its dimension, and a contiguous range
    /// keeps it.
    ///
    /// # Examples
    /// ```ignore
    /// arr.s(nd![1..4, 2])          // rows 1..4 of column 2 (2D)
    /// arr.s(nd![0..2, 1, 0..3])    // mixed selection (3D)
    /// arr.s(nd![.., 5])            // full range on axis 0
    /// arr.s(&[&(1..4), &2])        // without the nd! macro
    /// ```
    fn s(&self, selection: &[&dyn DataSelector]) -> Self::View;

    /// Select along every axis at once, one [`DataSelector`] per axis
    ///
    /// A single index collapses its dimension, and a contiguous range
    /// keeps it.
    ///
    /// # Examples
    /// ```ignore
    /// arr.select(nd![1..4, 2])          // rows 1..4 of column 2 (2D)
    /// arr.select(nd![0..2, 1, 0..3])    // mixed selection (3D)
    /// arr.select(nd![.., 5])            // full range on axis 0
    /// ```
    fn select(&self, selection: &[&dyn DataSelector]) -> Self::View {
        self.s(selection)
    }

    /// Get the axis count for selection resolution
    fn get_axis_count(&self) -> usize;
}

/// Combined trait for 2D selection (field + data dimensions)
///
/// This trait is automatically implemented for any type that implements
/// both `ColumnSelection` and `RowSelection` with the same `View` type.
pub trait Selection2D: ColumnSelection + RowSelection {}

/// Blanket implementation for any type that implements both traits
impl<T> Selection2D for T where
    T: ColumnSelection + RowSelection<View = <T as ColumnSelection>::View>
{
}

// These allow users to pass names, indices, and ranges when selecting fields.
// For example: table.c("age"), table.c(["name", "age"]), table.c(&["name", "age"]), table.c(0..3)

/// Single field by name
impl FieldSelector for &str {
    fn resolve_fields(&self, fields: &[Arc<Field>]) -> Vec<usize> {
        fields
            .iter()
            .position(|f| f.name() == *self)
            .into_iter()
            .collect()
    }
    fn to_owned(&self) -> Box<dyn FieldSelector + Send + Sync> {
        Box::new(vec![self.to_string()])
    }
}

/// Multiple fields by names
impl FieldSelector for &[&str] {
    fn resolve_fields(&self, fields: &[Arc<Field>]) -> Vec<usize> {
        self.iter()
            .filter_map(|name| fields.iter().position(|f| f.name() == *name))
            .collect()
    }
    fn to_owned(&self) -> Box<dyn FieldSelector + Send + Sync> {
        Box::new(self.iter().map(|s| s.to_string()).collect::<Vec<String>>())
    }
}

/// Multiple fields by names (array reference)
impl<const N: usize> FieldSelector for &[&str; N] {
    fn resolve_fields(&self, fields: &[Arc<Field>]) -> Vec<usize> {
        self.iter()
            .filter_map(|name| fields.iter().position(|f| f.name() == *name))
            .collect()
    }
    fn to_owned(&self) -> Box<dyn FieldSelector + Send + Sync> {
        Box::new(self.iter().map(|s| s.to_string()).collect::<Vec<String>>())
    }
}

/// Multiple fields by names (array)
impl<const N: usize> FieldSelector for [&str; N] {
    fn resolve_fields(&self, fields: &[Arc<Field>]) -> Vec<usize> {
        self.iter()
            .filter_map(|name| fields.iter().position(|f| f.name() == *name))
            .collect()
    }
    fn to_owned(&self) -> Box<dyn FieldSelector + Send + Sync> {
        Box::new(self.iter().map(|s| s.to_string()).collect::<Vec<String>>())
    }
}

/// Multiple fields by names (Vec of borrowed str)
impl FieldSelector for Vec<&str> {
    fn resolve_fields(&self, fields: &[Arc<Field>]) -> Vec<usize> {
        self.iter()
            .filter_map(|name| fields.iter().position(|f| f.name() == *name))
            .collect()
    }
    fn to_owned(&self) -> Box<dyn FieldSelector + Send + Sync> {
        Box::new(self.iter().map(|s| s.to_string()).collect::<Vec<String>>())
    }
}

/// Multiple fields by names (Vec of owned String)
impl FieldSelector for Vec<String> {
    fn resolve_fields(&self, fields: &[Arc<Field>]) -> Vec<usize> {
        self.iter()
            .filter_map(|name| fields.iter().position(|f| f.name() == name.as_str()))
            .collect()
    }
    fn to_owned(&self) -> Box<dyn FieldSelector + Send + Sync> {
        Box::new(self.clone())
    }
}

/// Single field by index
impl FieldSelector for usize {
    fn resolve_fields(&self, fields: &[Arc<Field>]) -> Vec<usize> {
        if *self < fields.len() {
            vec![*self]
        } else {
            Vec::new()
        }
    }
    fn to_owned(&self) -> Box<dyn FieldSelector + Send + Sync> {
        Box::new(vec![*self])
    }
}

/// Multiple fields by indices
impl FieldSelector for &[usize] {
    fn resolve_fields(&self, fields: &[Arc<Field>]) -> Vec<usize> {
        self.iter()
            .copied()
            .filter(|&idx| idx < fields.len())
            .collect()
    }
    fn to_owned(&self) -> Box<dyn FieldSelector + Send + Sync> {
        Box::new(self.to_vec())
    }
}

/// Multiple fields by indices (array reference)
impl<const N: usize> FieldSelector for &[usize; N] {
    fn resolve_fields(&self, fields: &[Arc<Field>]) -> Vec<usize> {
        self.iter()
            .copied()
            .filter(|&idx| idx < fields.len())
            .collect()
    }
    fn to_owned(&self) -> Box<dyn FieldSelector + Send + Sync> {
        Box::new(self.to_vec())
    }
}

/// Multiple fields by indices (array)
impl<const N: usize> FieldSelector for [usize; N] {
    fn resolve_fields(&self, fields: &[Arc<Field>]) -> Vec<usize> {
        self.iter()
            .copied()
            .filter(|&idx| idx < fields.len())
            .collect()
    }
    fn to_owned(&self) -> Box<dyn FieldSelector + Send + Sync> {
        Box::new(self.to_vec())
    }
}

/// Multiple fields by indices (Vec)
impl FieldSelector for Vec<usize> {
    fn resolve_fields(&self, fields: &[Arc<Field>]) -> Vec<usize> {
        self.iter()
            .copied()
            .filter(|&idx| idx < fields.len())
            .collect()
    }
    fn to_owned(&self) -> Box<dyn FieldSelector + Send + Sync> {
        Box::new(self.clone())
    }
}

/// Field range selection
impl FieldSelector for Range<usize> {
    fn resolve_fields(&self, fields: &[Arc<Field>]) -> Vec<usize> {
        let end = self.end.min(fields.len());
        (self.start..end).collect()
    }
    fn to_owned(&self) -> Box<dyn FieldSelector + Send + Sync> {
        Box::new(self.clone())
    }
}

/// Field range from selection
impl FieldSelector for RangeFrom<usize> {
    fn resolve_fields(&self, fields: &[Arc<Field>]) -> Vec<usize> {
        (self.start..fields.len()).collect()
    }
    fn to_owned(&self) -> Box<dyn FieldSelector + Send + Sync> {
        Box::new(self.clone())
    }
}

/// Field range to selection
impl FieldSelector for RangeTo<usize> {
    fn resolve_fields(&self, fields: &[Arc<Field>]) -> Vec<usize> {
        let end = self.end.min(fields.len());
        (0..end).collect()
    }
    fn to_owned(&self) -> Box<dyn FieldSelector + Send + Sync> {
        Box::new(self.clone())
    }
}

/// Field full range selection
impl FieldSelector for RangeFull {
    fn resolve_fields(&self, fields: &[Arc<Field>]) -> Vec<usize> {
        (0..fields.len()).collect()
    }
    fn to_owned(&self) -> Box<dyn FieldSelector + Send + Sync> {
        Box::new(..)
    }
}

/// Field inclusive range selection
impl FieldSelector for RangeInclusive<usize> {
    fn resolve_fields(&self, fields: &[Arc<Field>]) -> Vec<usize> {
        let start = *self.start();
        let end = (*self.end() + 1).min(fields.len());
        (start..end).collect()
    }
    fn to_owned(&self) -> Box<dyn FieldSelector + Send + Sync> {
        Box::new(self.clone())
    }
}

/// Boxed field selector for owned selection
impl FieldSelector for Box<dyn FieldSelector + Send + Sync> {
    fn resolve_fields(&self, fields: &[Arc<Field>]) -> Vec<usize> {
        (**self).resolve_fields(fields)
    }
    fn to_owned(&self) -> Box<dyn FieldSelector + Send + Sync> {
        (**self).to_owned()
    }
}

// These allow users to pass indices and ranges when selecting data (rows, time, etc.).
// For example: table.r(5), table.r([1, 3, 5]), table.r(&[1, 3, 5]), table.r(0..10)

/// Single data index
impl DataSelector for usize {
    fn resolve_mask(&self, count: usize) -> Bitmask {
        let mut mask = Bitmask::new_set_all(count, false);
        if *self < count {
            mask.set_true(*self);
        }
        mask
    }

    fn resolve_range(&self, count: usize) -> (usize, usize) {
        if *self < count { (*self, 1) } else { (0, 0) }
    }

    /// A single index is a contiguous window of length one.
    fn is_contiguous(&self) -> bool {
        true
    }

    #[cfg(feature = "ndarray")]
    fn resolve_axis(&self, dim_size: usize) -> (usize, usize, bool) {
        assert!(
            *self < dim_size,
            "axis selection: index {} out of bounds (size {})", self, dim_size
        );
        (*self, *self + 1, true)
    }

    fn to_owned(&self) -> Box<dyn DataSelector + Send + Sync> {
        Box::new(*self)
    }
}

// Negative indices count from the end and clamp at zero.
fn position(index: i32, count: usize) -> usize {
    if index < 0 { count.saturating_sub(index.unsigned_abs() as usize) } else { index as usize }
}

/// Selects one element by index. Negative indices count from the end.
/// An out-of-bounds index yields an empty selection.
impl DataSelector for i32 {
    fn resolve_mask(&self, count: usize) -> Bitmask {
        let mut mask = Bitmask::new_set_all(count, false);
        let (start, len) = self.resolve_range(count);
        if len == 1 {
            mask.set_true(start);
        }
        mask
    }

    fn resolve_range(&self, count: usize) -> (usize, usize) {
        let in_range = if *self < 0 { self.unsigned_abs() as usize <= count } else { (*self as usize) < count };
        if in_range { (position(*self, count), 1) } else { (0, 0) }
    }

    /// A single index is a contiguous window of length one.
    fn is_contiguous(&self) -> bool {
        true
    }

    #[cfg(feature = "ndarray")]
    fn resolve_axis(&self, dim_size: usize) -> (usize, usize, bool) {
        assert!(
            *self >= 0 && (*self as usize) < dim_size,
            "axis selection: index {} out of bounds (size {})", self, dim_size
        );
        (*self as usize, *self as usize + 1, true)
    }

    fn to_owned(&self) -> Box<dyn DataSelector + Send + Sync> {
        Box::new(*self)
    }
}

/// Multiple data indices
impl DataSelector for &[usize] {
    fn resolve_mask(&self, count: usize) -> Bitmask {
        let mut mask = Bitmask::new_set_all(count, false);
        for &idx in self.iter() {
            if idx < count {
                mask.set_true(idx);
            }
        }
        mask
    }

    fn to_owned(&self) -> Box<dyn DataSelector + Send + Sync> {
        Box::new(self.to_vec())
    }
}

/// Multiple data indices (array reference)
impl<const N: usize> DataSelector for &[usize; N] {
    fn resolve_mask(&self, count: usize) -> Bitmask {
        let mut mask = Bitmask::new_set_all(count, false);
        for &idx in self.iter() {
            if idx < count {
                mask.set_true(idx);
            }
        }
        mask
    }

    fn to_owned(&self) -> Box<dyn DataSelector + Send + Sync> {
        Box::new(self.to_vec())
    }
}

/// Multiple data indices (array)
impl<const N: usize> DataSelector for [usize; N] {
    fn resolve_mask(&self, count: usize) -> Bitmask {
        let mut mask = Bitmask::new_set_all(count, false);
        for &idx in self.iter() {
            if idx < count {
                mask.set_true(idx);
            }
        }
        mask
    }

    fn to_owned(&self) -> Box<dyn DataSelector + Send + Sync> {
        Box::new(self.to_vec())
    }
}

/// Multiple data indices (Vec)
impl DataSelector for Vec<usize> {
    fn resolve_mask(&self, count: usize) -> Bitmask {
        let mut mask = Bitmask::new_set_all(count, false);
        for &idx in self.iter() {
            if idx < count {
                mask.set_true(idx);
            }
        }
        mask
    }

    fn to_owned(&self) -> Box<dyn DataSelector + Send + Sync> {
        Box::new(self.clone())
    }
}

/// Data range selection
impl DataSelector for Range<usize> {
    fn resolve_mask(&self, count: usize) -> Bitmask {
        let mut mask = Bitmask::new_set_all(count, false);
        let end = self.end.min(count);
        if self.start < end {
            mask.set_range(self.start, end, true);
        }
        mask
    }

    fn resolve_range(&self, count: usize) -> (usize, usize) {
        let end = self.end.min(count);
        if self.start < end { (self.start, end - self.start) } else { (0, 0) }
    }

    fn is_contiguous(&self) -> bool {
        true
    }

    #[cfg(feature = "ndarray")]
    fn resolve_axis(&self, dim_size: usize) -> (usize, usize, bool) {
        assert!(
            self.start <= self.end && self.end <= dim_size,
            "axis selection: range {}..{} out of bounds (size {})",
            self.start, self.end, dim_size
        );
        (self.start, self.end, false)
    }

    fn to_owned(&self) -> Box<dyn DataSelector + Send + Sync> {
        Box::new(self.clone())
    }
}

/// Selects a half-open range. Negative bounds count from the end.
/// Bounds are clamped to `0..=count`.
impl DataSelector for Range<i32> {
    fn resolve_mask(&self, count: usize) -> Bitmask {
        let mut mask = Bitmask::new_set_all(count, false);
        let (start, len) = self.resolve_range(count);
        if len > 0 {
            mask.set_range(start, start + len, true);
        }
        mask
    }

    fn resolve_range(&self, count: usize) -> (usize, usize) {
        let start = position(self.start, count).min(count);
        let end = position(self.end, count).min(count);
        if start < end { (start, end - start) } else { (0, 0) }
    }

    fn is_contiguous(&self) -> bool {
        true
    }

    #[cfg(feature = "ndarray")]
    fn resolve_axis(&self, dim_size: usize) -> (usize, usize, bool) {
        assert!(
            self.start >= 0 && self.end >= self.start && (self.end as usize) <= dim_size,
            "axis selection: range {}..{} out of bounds (size {})",
            self.start, self.end, dim_size
        );
        (self.start as usize, self.end as usize, false)
    }

    fn to_owned(&self) -> Box<dyn DataSelector + Send + Sync> {
        Box::new(self.clone())
    }
}

/// Data range from selection
impl DataSelector for RangeFrom<usize> {
    fn resolve_mask(&self, count: usize) -> Bitmask {
        let mut mask = Bitmask::new_set_all(count, false);
        if self.start < count {
            mask.set_range(self.start, count, true);
        }
        mask
    }

    fn resolve_range(&self, count: usize) -> (usize, usize) {
        if self.start < count { (self.start, count - self.start) } else { (0, 0) }
    }

    fn is_contiguous(&self) -> bool {
        true
    }

    #[cfg(feature = "ndarray")]
    fn resolve_axis(&self, dim_size: usize) -> (usize, usize, bool) {
        assert!(
            self.start <= dim_size,
            "axis selection: range {}.. out of bounds (size {})", self.start, dim_size
        );
        (self.start, dim_size, false)
    }

    fn to_owned(&self) -> Box<dyn DataSelector + Send + Sync> {
        Box::new(self.clone())
    }
}

/// Selects from the start index to the end of the data.
/// A negative start counts from the end.
impl DataSelector for RangeFrom<i32> {
    fn resolve_mask(&self, count: usize) -> Bitmask {
        let start = position(self.start, count);
        let mut mask = Bitmask::new_set_all(count, false);
        if start < count {
            mask.set_range(start, count, true);
        }
        mask
    }

    fn resolve_range(&self, count: usize) -> (usize, usize) {
        let start = position(self.start, count);
        if start < count { (start, count - start) } else { (0, 0) }
    }

    fn is_contiguous(&self) -> bool {
        true
    }

    #[cfg(feature = "ndarray")]
    fn resolve_axis(&self, dim_size: usize) -> (usize, usize, bool) {
        assert!(
            self.start >= 0 && (self.start as usize) <= dim_size,
            "axis selection: range {}.. out of bounds (size {})", self.start, dim_size
        );
        (self.start as usize, dim_size, false)
    }

    fn to_owned(&self) -> Box<dyn DataSelector + Send + Sync> {
        Box::new(self.clone())
    }
}

/// Data range to selection
impl DataSelector for RangeTo<usize> {
    fn resolve_mask(&self, count: usize) -> Bitmask {
        let end = self.end.min(count);
        let mut mask = Bitmask::new_set_all(count, false);
        if end > 0 {
            mask.set_range(0, end, true);
        }
        mask
    }

    fn resolve_range(&self, count: usize) -> (usize, usize) {
        let end = self.end.min(count);
        (0, end)
    }

    fn is_contiguous(&self) -> bool {
        true
    }

    #[cfg(feature = "ndarray")]
    fn resolve_axis(&self, dim_size: usize) -> (usize, usize, bool) {
        assert!(
            self.end <= dim_size,
            "axis selection: range ..{} out of bounds (size {})", self.end, dim_size
        );
        (0, self.end, false)
    }

    fn to_owned(&self) -> Box<dyn DataSelector + Send + Sync> {
        Box::new(self.clone())
    }
}

/// Selects up to the exclusive end index. A negative end counts from the end.
impl DataSelector for RangeTo<i32> {
    fn resolve_mask(&self, count: usize) -> Bitmask {
        let end = position(self.end, count).min(count);
        let mut mask = Bitmask::new_set_all(count, false);
        if end > 0 {
            mask.set_range(0, end, true);
        }
        mask
    }

    fn resolve_range(&self, count: usize) -> (usize, usize) {
        let end = position(self.end, count).min(count);
        (0, end)
    }

    fn is_contiguous(&self) -> bool {
        true
    }

    #[cfg(feature = "ndarray")]
    fn resolve_axis(&self, dim_size: usize) -> (usize, usize, bool) {
        assert!(
            self.end >= 0 && (self.end as usize) <= dim_size,
            "axis selection: range ..{} out of bounds (size {})", self.end, dim_size
        );
        (0, self.end as usize, false)
    }

    fn to_owned(&self) -> Box<dyn DataSelector + Send + Sync> {
        Box::new(self.clone())
    }
}

/// Data full range selection
impl DataSelector for RangeFull {
    fn resolve_mask(&self, count: usize) -> Bitmask {
        Bitmask::new_set_all(count, true)
    }

    fn resolve_range(&self, count: usize) -> (usize, usize) {
        (0, count)
    }

    fn is_contiguous(&self) -> bool {
        true
    }

    #[cfg(feature = "ndarray")]
    fn resolve_axis(&self, dim_size: usize) -> (usize, usize, bool) {
        (0, dim_size, false)
    }

    fn to_owned(&self) -> Box<dyn DataSelector + Send + Sync> {
        Box::new(self.clone())
    }
}

/// Data inclusive range selection
impl DataSelector for RangeInclusive<usize> {
    fn resolve_mask(&self, count: usize) -> Bitmask {
        let start = *self.start();
        let end = (*self.end() + 1).min(count);
        let mut mask = Bitmask::new_set_all(count, false);
        if start < end {
            mask.set_range(start, end, true);
        }
        mask
    }

    fn resolve_range(&self, count: usize) -> (usize, usize) {
        let start = *self.start();
        let end = (*self.end() + 1).min(count);
        if start < end { (start, end - start) } else { (0, 0) }
    }

    fn is_contiguous(&self) -> bool {
        true
    }

    #[cfg(feature = "ndarray")]
    fn resolve_axis(&self, dim_size: usize) -> (usize, usize, bool) {
        assert!(
            self.start() <= self.end() && *self.end() < dim_size,
            "axis selection: range {}..={} out of bounds (size {})",
            self.start(), self.end(), dim_size
        );
        (*self.start(), *self.end() + 1, false)
    }

    fn to_owned(&self) -> Box<dyn DataSelector + Send + Sync> {
        Box::new(self.clone())
    }
}

/// Selects an inclusive range. Negative bounds count from the end.
impl DataSelector for RangeInclusive<i32> {
    fn resolve_mask(&self, count: usize) -> Bitmask {
        let mut mask = Bitmask::new_set_all(count, false);
        let (start, len) = self.resolve_range(count);
        if len > 0 {
            mask.set_range(start, start + len, true);
        }
        mask
    }

    fn resolve_range(&self, count: usize) -> (usize, usize) {
        let last = *self.end();
        // Clamping an end before the first element would include that element.
        if last < 0 && last.unsigned_abs() as usize > count {
            return (0, 0);
        }
        let start = position(*self.start(), count).min(count);
        let end = (position(last, count) + 1).min(count);
        if start < end { (start, end - start) } else { (0, 0) }
    }

    fn is_contiguous(&self) -> bool {
        true
    }

    #[cfg(feature = "ndarray")]
    fn resolve_axis(&self, dim_size: usize) -> (usize, usize, bool) {
        assert!(
            *self.start() >= 0 && self.start() <= self.end() && (*self.end() as usize) < dim_size,
            "axis selection: range {}..={} out of bounds (size {})",
            self.start(), self.end(), dim_size
        );
        (*self.start() as usize, *self.end() as usize + 1, false)
    }

    fn to_owned(&self) -> Box<dyn DataSelector + Send + Sync> {
        Box::new(self.clone())
    }
}

/// Bitmask as a data selector, returned as-is.
impl DataSelector for Bitmask {
    fn resolve_mask(&self, count: usize) -> Bitmask {
        assert_eq!(
            self.len(), count,
            "Bitmask::resolve_mask: mask length {} does not match count {}",
            self.len(), count
        );
        self.to_owned_copy()
    }

    fn to_owned(&self) -> Box<dyn DataSelector + Send + Sync> {
        Box::new(self.to_owned_copy())
    }
}

/// Boxed data selector for owned selection
impl DataSelector for Box<dyn DataSelector + Send + Sync> {
    fn resolve_mask(&self, count: usize) -> Bitmask {
        (**self).resolve_mask(count)
    }

    fn resolve_range(&self, count: usize) -> (usize, usize) {
        (**self).resolve_range(count)
    }

    fn is_contiguous(&self) -> bool {
        (**self).is_contiguous()
    }

    #[cfg(feature = "ndarray")]
    fn resolve_axis(&self, dim_size: usize) -> (usize, usize, bool) {
        (**self).resolve_axis(dim_size)
    }

    fn resolve_positions(&self, count: usize) -> Option<Vec<usize>> {
        (**self).resolve_positions(count)
    }

    fn to_owned(&self) -> Box<dyn DataSelector + Send + Sync> {
        (**self).to_owned()
    }
}

/// A Python-style `start:stop:step` range. The start and stop are optional,
/// and the stop is exclusive.
///
/// Negative bounds count from the end. Out-of-range bounds are clamped.
/// A negative step reverses the selection. Resolving a range with a zero step panics.
///
/// Written by callers as a range paired with a step, such as `(.., -1)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StepRange {
    start: Option<i32>,
    stop: Option<i32>,
    step: i32,
}

impl StepRange {

    fn positions(&self, count: usize) -> Vec<usize> {
        assert!(self.step != 0, "step cannot be zero");
        let count = count as i64;
        let step = self.step as i64;
        let (lower, upper) = if step > 0 { (0, count) } else { (-1, count - 1) };
        let bound = |value: Option<i32>, default: i64| match value {
            None => default,
            Some(v) if v < 0 => (v as i64 + count).max(lower),
            Some(v) => (v as i64).min(upper),
        };
        let start = bound(self.start, if step > 0 { lower } else { upper });
        let stop = bound(self.stop, if step > 0 { upper } else { lower });
        let mut positions = Vec::new();
        let mut at = start;
        while (step > 0 && at < stop) || (step < 0 && at > stop) {
            positions.push(at as usize);
            at += step;
        }
        positions
    }
}

impl DataSelector for StepRange {
    fn resolve_mask(&self, count: usize) -> Bitmask {
        let mut mask = Bitmask::new_set_all(count, false);
        for at in self.positions(count) {
            mask.set_true(at);
        }
        mask
    }

    fn resolve_range(&self, count: usize) -> (usize, usize) {
        let positions = self.positions(count);
        match (positions.first(), positions.len()) {
            (Some(&start), len) => (start, len),
            (None, _) => (0, 0),
        }
    }

    fn is_contiguous(&self) -> bool {
        self.step == 1
    }

    fn resolve_positions(&self, count: usize) -> Option<Vec<usize>> {
        (self.step != 1).then(|| self.positions(count))
    }

    fn to_owned(&self) -> Box<dyn DataSelector + Send + Sync> {
        Box::new(*self)
    }
}

// Stepped selection from a range and a step, as Python writes `start:stop:step`,
// for example `r((.., 2))` or `r((.., -1))`.
macro_rules! impl_stepped_range {
    ($($range:ty => |$r:ident| $bounds:expr),+ $(,)?) => {$(
        impl DataSelector for ($range, i32) {
            fn resolve_mask(&self, count: usize) -> Bitmask {
                self.step_range().resolve_mask(count)
            }

            fn resolve_range(&self, count: usize) -> (usize, usize) {
                self.step_range().resolve_range(count)
            }

            fn is_contiguous(&self) -> bool {
                self.1 == 1
            }

            fn resolve_positions(&self, count: usize) -> Option<Vec<usize>> {
                self.step_range().resolve_positions(count)
            }

            fn to_owned(&self) -> Box<dyn DataSelector + Send + Sync> {
                Box::new(self.step_range())
            }
        }

        impl StepRangeOf for ($range, i32) {
            fn step_range(&self) -> StepRange {
                let $r = &self.0;
                let (start, stop) = $bounds;
                StepRange { start, stop, step: self.1 }
            }
        }
    )+};
}

/// Converts a range and step pair into its step range.
trait StepRangeOf {
    fn step_range(&self) -> StepRange;
}

impl_stepped_range! {
    RangeFull => |_r| (None, None),
    Range<i32> => |r| (Some(r.start), Some(r.end)),
    RangeFrom<i32> => |r| (Some(r.start), None),
    RangeTo<i32> => |r| (None, Some(r.end)),
}
