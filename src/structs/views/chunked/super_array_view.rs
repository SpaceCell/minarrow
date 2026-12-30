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

//! # **SuperArrayView Module** - *Chunked, Windowed View over 1:M Arrays*
//!
//! `SuperArrayV` is a **borrowed, chunked view** over a single logical array,
//! exposing an arbitrary `[offset .. offset + len)` window that may span
//! multiple underlying chunks. It presents those chunks as one continuous
//! logical range without copying the underlying memory.
//!
//! ## Role
//! - Represents a *mini-batch* window for one `Array` (or one entry inside a
//!   `SuperArray`), useful for streaming, batching, or region-wise processing.
//! - Similar in shape to `SuperArray`, but semantically a **view** over a single
//!   column’s region rather than a bag of heterogeneous columns.
//!
//! ## Interop
//! - Constructed by higher-level chunked containers (`SuperArray::slice`).
//! - Can be materialised to a contiguous `Array` via [`SuperArrayV::consolidate`].
//! - Preserves schema via an optional `Arc<Field>`; no schema cloning per row.
//!
//! ## Features
//! - Zero-copy iteration over chunks: [`chunks`](SuperArrayV::chunks) / [`iter`](SuperArrayV::iter).
//! - Row-wise logical iteration: [`iter_rows`](SuperArrayV::iter_rows) and
//!   random access via [`row_slice`](SuperArrayV::row_slice) / [`get_value`](SuperArrayV::get_value).
//! - Sub-windowing: [`slice`](SuperArrayV::slice) returns another borrowed view.
//!
//! ## Performance Notes
//! - Iterating rows may touch non-contiguous memory if the window crosses chunk
//!   boundaries. For hot loops, prefer contiguous runs or materialise with
//!   `consolidate()`.
//!
//! ## Invariants
//! - `len` is the logical row count of this view.
//! - `slices` are ordered, non-overlapping, and cover at most `len` rows.
//! - `field`, when present, is the schema for the underlying array and
//!   describes every slice. Under the `allow_mixed_array_batches` feature,
//!   slices of different types are held without a field, matching `SuperArray`.
use std::fmt::{self, Display, Formatter};
use std::sync::Arc;

use crate::{
    Array, ArrayV, ArrayVT, BooleanArray, BooleanArrayV, Field, NumericArray, NumericArrayV,
    StringArray, SuperArray, TextArray, TextArrayV,
    enums::error::MinarrowError,
    enums::shape_dim::ShapeDim,
    traits::{concatenate::Concatenate, consolidate::Consolidate, print::nested_text, shape::Shape},
};
#[cfg(feature = "datetime")]
use crate::{TemporalArray, TemporalArrayV};

/// # SuperArrayView
///
/// Borrowed view over an arbitrary `[offset .. offset+len)` window of a `ChunkedArray`.
/// The window may span multiple internal chunks, presenting them as a unified logical view.
///
/// ## Purpose
/// A mini-batch of **one** array (or one `SuperArray` entry). Handy when you’ve
/// cached null counts / stats over regions and want to operate on those regions
/// without materialising the whole column.
///
/// ## Fields
/// - `slices`: constituent `ArrayView` pieces spanning the window.
/// - `len`: total logical row count for this view.
/// - `field`: optional schema field associated with the array (shared).
///   Fields describe every slice, and slices of different types under the
///   `allow_mixed_array_batches` feature have no field, as with `SuperArray`.
///
/// ## Notes
/// - Use [`chunks`](Self::chunks) / [`iter`](Self::iter) to walk chunk pieces,
///   or [`iter_rows`](Self::iter_rows) to traverse row-by-row across chunks.
/// - For hot paths, prefer contiguous (memory) windows; otherwise consider
///   [`consolidate`](Self::consolidate) to materialise a single buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct SuperArrayV {
    pub slices: Vec<ArrayV>,
    pub len: usize,
    pub field: Option<Arc<Field>>,
}

impl SuperArrayV {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn n_slices(&self) -> usize {
        self.slices.len()
    }

    /// Iterator over the underlying `ArraySlice`s
    #[inline]
    pub fn chunks(&self) -> impl Iterator<Item = &ArrayV> {
        self.slices.iter()
    }

    /// Reports whether every slice has the same `ArrowType`, and the field's
    /// type when a field is present.
    ///
    /// The fields on this struct are public, so a view can be assembled by
    /// hand. This method verifies uniformity for callers that require it
    /// (such as consolidation and FFI export) before proceeding. Returns `true` for
    /// an empty view.
    #[cfg(feature = "allow_mixed_array_batches")]
    pub fn check_type_uniformity(&self) -> bool {
        let dtype = match (&self.field, self.slices.first()) {
            (Some(field), _) => field.dtype.clone(),
            (None, Some(first)) => first.array.arrow_type(),
            (None, None) => return true,
        };
        self.slices
            .iter()
            .all(|slice| slice.array.arrow_type() == dtype)
    }

    /// Resolves every slice to the view's target dtype using
    /// `Array::check_unify_batch_dtype`.
    ///
    /// ## Behaviour
    /// - The target dtype is the Field when present. Without a Field, the
    ///   target starts at the first slice's type and widens through
    ///   `ArrowType::upcast` with each later slice that shares a common type
    ///   with it, matching `SuperArray::resolve_batches`. Slices with no
    ///   common type keep the target unchanged and become null when
    ///   converted.
    /// - The result keeps the view's field, or remains without a Field.
    /// - Slices that already match the target pass through without copying.
    /// - Merges categorical dictionaries after converting each slice.
    #[cfg(feature = "allow_mixed_array_batches")]
    pub fn resolve_batches(self) -> SuperArrayV {
        if self.slices.is_empty() {
            return self;
        }

        // Target dtype is the Field when present, otherwise the first slice's
        // type widened by the later slices that share a common type with it.
        let dtype = match self.field.as_ref() {
            Some(field) => field.dtype.clone(),
            None => self.slices[1..].iter().fold(self.slices[0].array.arrow_type(), |dtype, slice| {
                dtype.upcast(&slice.array.arrow_type()).unwrap_or(dtype)
            }),
        };

        // Fast path: all slices already match the target.
        if self.slices.iter().all(|slice| slice.array.arrow_type() == dtype) {
            return self;
        }

        let field = self.field;
        let mut arrays: Vec<Array> = self
            .slices
            .into_iter()
            .map(|slice| Array::check_unify_batch_dtype(slice.to_array(), &dtype))
            .collect();

        let len = arrays.iter().map(|a| a.len()).sum();

        // Categorical columns: merge dictionaries across all resolved
        // batches so codes are mutually meaningful.
        #[cfg(feature = "shared_dict")]
        {
            use crate::ffi::arrow_dtype::ArrowType;
            if matches!(dtype, ArrowType::Dictionary(_)) {
                let mut mgr: Option<crate::structs::dictionary::CategoryManagerT> = None;
                crate::structs::dictionary::CategoryManagerT::add_remap_cats(
                    &mut mgr,
                    arrays.iter_mut(),
                );
            }
        }

        SuperArrayV {
            slices: arrays.into_iter().map(ArrayV::from).collect(),
            len,
            field,
        }
    }

    /// Returns a sub-window of this chunked array view over `[offset .. offset+len)`.
    ///
    /// Produces a new `ChunkedArrayView` with updated slice metadata.
    /// The field metadata is preserved as-is. Underlying data is not cloned.
    pub fn slice(&self, mut offset: usize, mut len: usize) -> Self {
        assert!(offset + len <= self.len, "slice out of bounds");

        let requested_len = len;
        let mut slices = Vec::new();
        for array_view in &self.slices {
            let base_len = array_view.len();
            let base_offset = array_view.offset;
            if offset >= base_len {
                offset -= base_len;
                continue;
            }

            let take = (base_len - offset).min(len);
            slices.push(ArrayV::new(
                array_view.array.clone(),
                base_offset + offset,
                take,
            ));

            len -= take;
            if len == 0 {
                break;
            }
            offset = 0;
        }

        Self {
            slices,
            len: requested_len,
            field: self.field.clone(),
        }
    }

    /// Returns the 1-element `Array` value at the logical index.
    pub fn get_value(&self, mut idx: usize) -> Array {
        for slice in &self.slices {
            if idx < slice.len() {
                return slice.array.slice_clone(slice.offset + idx, 1);
            }
            idx -= slice.len();
        }
        panic!("index out of bounds");
    }

    /// Iterate over all ArraySliceâ€™s in this slice.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = ArrayV> + '_ {
        self.slices.iter().cloned()
    }

    /// Returns an iterator over all rows as 1-element `ArrayView`s.
    ///
    /// Allows walking across potentially chunked memory logically row-by-row.
    #[inline]
    pub fn iter_rows(&self) -> impl Iterator<Item = ArrayVT<'_>> + '_ {
        self.slices
            .iter()
            .flat_map(|slice| {
                let base_offset = slice.offset;
                (0..slice.len()).map(move |i| (&slice.array, base_offset + i, 1))
            })
            .take(self.len)
    }

    /// Maps a logical row index into the corresponding (slice_index, intra_row_offset) pair.
    #[inline]
    fn locate(&self, row: usize) -> (usize, usize) {
        assert!(row < self.len, "row out of bounds");
        let mut acc = 0;
        for (chunk_idx, slice) in self.slices.iter().enumerate() {
            if row < acc + slice.len() {
                return (chunk_idx, row - acc);
            }
            acc += slice.len();
        }
        unreachable!()
    }

    /// Returns a zero-copy 1-row `ArrayWindow` at the given logical row index.
    pub fn row_slice(&self, row: usize) -> ArrayV {
        let (ci, ri) = self.locate(row);
        let (array, base_offset, _) = self.slices[ci].as_tuple();
        ArrayV::new(array, base_offset + ri, 1)
    }

    /// Returns the total number of elements in the array
    pub fn len(&self) -> usize {
        self.len
    }
}

impl Shape for SuperArrayV {
    fn shape(&self) -> ShapeDim {
        ShapeDim::Rank1(self.len())
    }
}

impl Consolidate for SuperArrayV {
    type Output = Array;

    /// Consolidates all view chunks into a single contiguous `Array`.
    ///
    /// # Optimisations
    /// 1. Single slice covering full array: returns cheap Arc clone (no copy).
    /// 2. Multiple consecutive slices on same buffer covering full array: Arc clone.
    /// 3. Otherwise: directly extends from source data slices (single copy per element).
    fn consolidate(self) -> Array {
        if self.slices.is_empty() {
            return match self.field.as_ref() {
                Some(field) => Array::from_arrow_dtype(&field.dtype),
                None => Array::Null,
            };
        }

        // Single slice optimisation
        if self.slices.len() == 1 {
            let slice = &self.slices[0];
            if slice.offset == 0 && slice.len() == slice.array.len() {
                return slice.array.clone();
            }
        }

        // Multiple slices - check if consecutive on same underlying buffer
        let first = &self.slices[0];
        let first_array_len = first.array.len();
        let mut expected_offset = first.offset + first.len();
        let mut all_same_buffer = true;
        let mut is_consecutive = true;

        for slice in self.slices.iter().skip(1) {
            // Check that each slice is a window of the same array as the first slice
            if !slice.array.ptr_eq(&first.array) {
                all_same_buffer = false;
                break;
            }
            if slice.offset != expected_offset {
                is_consecutive = false;
                break;
            }
            expected_offset = slice.offset + slice.len();
        }

        if all_same_buffer && is_consecutive && self.slices.len() > 1 {
            let last_slice = &self.slices[self.slices.len() - 1];
            let combined_end = last_slice.offset + last_slice.len();

            if first.offset == 0 && combined_end == first_array_len {
                return first.array.clone();
            }
        }

        // Build `Vec<ArrayVT>` view tuples and delegate to its
        // `Consolidate` impl, which exhaustively dispatches on the first
        // chunk's `Array` variant and reads each window directly from
        // the source buffers via the typed array's impl - no
        // intermediate slice-clone.
        let views: Vec<crate::aliases::ArrayVT<'_>> = self
            .slices
            .iter()
            .map(|s| (&s.array, s.offset, s.len()))
            .collect();
        views.consolidate()
    }
}

impl Concatenate for SuperArrayV {
    /// Concatenates two super array views by appending the slices of `other`
    /// after those of `self`, without copying.
    ///
    /// # Behaviour
    /// - Slices of one type keep the field of `self`, or of `other` when
    ///   `self` has none, as `SuperArray` chunks do.
    /// - Slices of different types are held without a field under the
    ///   `allow_mixed_array_batches` feature. Without the feature they return
    ///   `IncompatibleTypeError`.
    fn concat(self, other: Self) -> Result<Self, MinarrowError> {
        if self.slices.is_empty() {
            return Ok(other);
        }
        if other.slices.is_empty() {
            return Ok(self);
        }

        let dtype = self.slices[0].array.arrow_type();
        let mismatch = self
            .slices
            .iter()
            .chain(other.slices.iter())
            .map(|slice| slice.array.arrow_type())
            .find(|slice_type| *slice_type != dtype);

        #[cfg(not(feature = "allow_mixed_array_batches"))]
        if let Some(slice_type) = mismatch {
            return Err(MinarrowError::IncompatibleTypeError {
                from: "SuperArrayV",
                to: "SuperArrayV",
                message: Some(format!("Type mismatch: {:?} vs {:?}", dtype, slice_type)),
            });
        }

        let field = match mismatch {
            Some(_) => None,
            None => self.field.or(other.field),
        };
        let len = self.len + other.len;
        let mut slices = self.slices;
        slices.extend(other.slices);

        Ok(SuperArrayV { slices, len, field })
    }
}

impl From<SuperArrayV> for SuperArray {
    /// Materialises the viewed slices as the chunks of an owned chunked
    /// array, preserving the chunk boundaries the view carries.
    fn from(value: SuperArrayV) -> Self {
        let chunks: Vec<Array> = value.chunks().map(|slice| slice.to_array()).collect();
        match value.field {
            Some(field) => SuperArray::from_arrays_with_field(chunks, field),
            None => SuperArray::from_arrays(chunks),
        }
    }
}

/// Consolidates all slices into a single contiguous `ArrayV`.
impl From<SuperArrayV> for ArrayV {
    fn from(view: SuperArrayV) -> Self {
        #[cfg(feature = "allow_mixed_array_batches")]
        let view = view.resolve_batches();
        ArrayV::from(view.consolidate())
    }
}

/// Consolidates and extracts the numeric family. Non-numeric arrays
/// produce `NumericArray::Null`.
impl From<SuperArrayV> for NumericArrayV {
    fn from(view: SuperArrayV) -> Self {
        let arr_v: ArrayV = view.into();
        match arr_v.array {
            Array::NumericArray(_) => NumericArrayV::from(arr_v),
            _ => NumericArrayV::from(ArrayV::from(
                Array::NumericArray(NumericArray::Null),
            )),
        }
    }
}

/// Consolidates and extracts the text family. Non-text arrays produce
/// a zero-row `String32`.
impl From<SuperArrayV> for TextArrayV {
    fn from(view: SuperArrayV) -> Self {
        let arr_v: ArrayV = view.into();
        match arr_v.array {
            Array::TextArray(_) => TextArrayV::from(arr_v),
            _ => TextArrayV::from(ArrayV::from(Array::TextArray(
                TextArray::String32(Arc::new(StringArray::<u32>::default())),
            ))),
        }
    }
}

/// Consolidates and extracts the temporal family. Non-temporal arrays
/// produce `TemporalArray::Null`.
#[cfg(feature = "datetime")]
impl From<SuperArrayV> for TemporalArrayV {
    fn from(view: SuperArrayV) -> Self {
        let arr_v: ArrayV = view.into();
        match arr_v.array {
            Array::TemporalArray(_) => TemporalArrayV::from(arr_v),
            _ => TemporalArrayV::from(ArrayV::from(Array::TemporalArray(
                TemporalArray::Null,
            ))),
        }
    }
}

/// Consolidates and extracts the boolean family. Non-boolean arrays
/// produce a zero-row `BooleanArray`.
impl From<SuperArrayV> for BooleanArrayV {
    fn from(view: SuperArrayV) -> Self {
        let arr_v: ArrayV = view.into();
        match arr_v.array {
            Array::BooleanArray(_) => BooleanArrayV::from(arr_v),
            _ => BooleanArrayV::from(ArrayV::from(Array::BooleanArray(Arc::new(
                BooleanArray::default(),
            )))),
        }
    }
}

impl Display for SuperArrayV {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match &self.field {
            Some(field) => writeln!(
                f,
                "SuperArrayView \"{}\" [{} rows, {} slices] (dtype: {})",
                field.name, self.len, self.n_slices(), field.dtype
            )?,
            None => writeln!(
                f,
                "SuperArrayView [{} rows, {} slices] (no field)",
                self.len, self.n_slices()
            )?,
        }
        for (i, slice) in self.slices.iter().enumerate() {
            writeln!(f, "  ├─ Slice {i}: {} rows", slice.len())?;
            let indent = "    │ ";
            for line in nested_text(f, slice).lines() {
                writeln!(f, "{indent}{line}")?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::arrow_dtype::ArrowType;
    use crate::{FieldArray, NumericArray};

    // Test helper - creates a FieldArray for i32
    fn fa(name: &str, vals: &[i32]) -> FieldArray {
        let arr = Array::from_int32(crate::IntegerArray::<i32>::from_slice(vals));
        let field = Field::new(name, ArrowType::Int32, false, None);
        FieldArray::new(field, arr)
    }

    /// Concatenation appends the slices of both views without copying, and
    /// keeps the field of the first view.
    #[test]
    fn test_concat_appends_slices_without_copying() {
        let left = SuperArrayV::from(SuperArray::from_field_array_chunks(vec![fa("x", &[1, 2])]));
        let right = SuperArrayV::from(SuperArray::from_field_array_chunks(vec![fa("x", &[3])]));
        let left_buffer = left.slices[0].array.data_ptr_and_byte_len();
        let joined = left.concat(right).unwrap();
        assert_eq!(joined.n_slices(), 2);
        assert_eq!(joined.len, 3);
        assert_eq!(joined.slices[0].array.data_ptr_and_byte_len(), left_buffer);
        assert_eq!(joined.field.as_ref().map(|f| f.name.as_str()), Some("x"));
    }

    /// Views of different types concatenate into a view without a field.
    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    fn test_concat_of_mixed_types_holds_them_without_a_field() {
        use crate::{arr_f64, arr_str32};

        let numbers = SuperArrayV::from(ArrayV::new(arr_f64![1.0, 2.0], 0, 2));
        let labels = SuperArrayV::from(ArrayV::new(arr_str32!["x", "y"], 0, 2));
        let joined = numbers.concat(labels).unwrap();
        assert_eq!(joined.n_slices(), 2);
        assert_eq!(joined.len, 4);
        assert!(joined.field.is_none());
        assert!(!joined.check_type_uniformity());
    }

    /// Mixed SuperArrays without a Field become views without a Field,
    /// through both the conversion and `SuperArray::slice`.
    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    fn test_mixed_super_array_becomes_a_view_without_a_field() {
        use crate::{arr_f64, arr_u64, SuperArray};

        let sa = SuperArray::from_arrays(vec![arr_u64![1u64, 2, 3], arr_f64![4.0, 5.0]]);
        assert!(sa.slice(1, 3).field.is_none());

        let view = SuperArrayV::from(sa);
        assert!(view.field.is_none());
        assert_eq!(view.len, 5);
        assert!(!view.check_type_uniformity());
    }

    /// Views without a Field and with no common type across their slices
    /// resolve to their first slice's type.
    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    fn test_view_without_a_field_resolves_to_its_first_slice_type() {
        use crate::{arr_f64, arr_str32};

        let view = SuperArrayV {
            slices: vec![
                ArrayV::new(arr_f64![1.0, 2.0], 0, 2),
                ArrayV::new(arr_str32!["x", "y"], 0, 2),
            ],
            len: 4,
            field: None,
        };
        let resolved = view.resolve_batches();
        assert!(resolved.field.is_none(), "the view remains without a Field");
        assert!(resolved.check_type_uniformity());
        let array = resolved.consolidate();
        assert_eq!(array.arrow_type(), ArrowType::Float64);
        assert_eq!(array.null_count(), 2);
    }

    /// `check_type_uniformity` reports whether every slice matches the
    /// view's field, and returns `true` for an empty view.
    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    fn test_view_check_type_uniformity() {
        use crate::{arr_f64, arr_u64};

        let field = Arc::new(Field::new("x", ArrowType::UInt64, false, None));
        let empty = SuperArrayV {
            slices: Vec::new(),
            len: 0,
            field: Some(field.clone()),
        };
        assert!(empty.check_type_uniformity());

        let uniform = SuperArrayV {
            slices: vec![ArrayV::new(arr_u64![1u64, 2], 0, 2)],
            len: 2,
            field: Some(field.clone()),
        };
        assert!(uniform.check_type_uniformity());

        let mixed = SuperArrayV {
            slices: vec![
                ArrayV::new(arr_u64![1u64, 2], 0, 2),
                ArrayV::new(arr_f64![3.0, 4.0], 0, 2),
            ],
            len: 4,
            field: Some(field),
        };
        assert!(!mixed.check_type_uniformity());
    }

    #[test]
    fn test_is_empty_and_n_pieces() {
        let f = Arc::new(Field::new("col", ArrowType::Int32, false, None));
        let empty = SuperArrayV {
            slices: Vec::new(),
            len: 0,
            field: Some(f.clone()),
        };
        assert!(empty.is_empty());
        assert_eq!(empty.n_slices(), 0);

        let arr = Array::from_int32(crate::IntegerArray::<i32>::from_slice(&[1, 2, 3]));
        let non_empty = SuperArrayV {
            slices: Vec::from(vec![ArrayV::new(arr, 0, 3)]),
            len: 3,
            field: Some(f.clone()),
        };
        assert!(!non_empty.is_empty());
        assert_eq!(non_empty.n_slices(), 1);
    }

    #[test]
    fn test_to_array_materialises_correctly() {
        let fa1 = fa("x", &[1, 2, 3]);
        let fa2 = fa("x", &[4, 5]);
        let ca = SuperArray::from_chunks(Vec::from(vec![fa1.clone(), fa2.clone()]));
        let slice = ca.slice(0, 5);

        let arr = slice.consolidate();
        if let Array::NumericArray(NumericArray::Int32(ints)) = arr {
            assert_eq!(ints.data.as_slice(), &[1, 2, 3, 4, 5]);
        } else {
            panic!("unexpected type");
        }
    }

    #[test]
    fn test_slice_subslice() {
        let fa1 = fa("x", &[1, 2, 3]);
        let fa2 = fa("x", &[4, 5, 6, 7]);
        let ca = SuperArray::from_chunks(Vec::from(vec![fa1.clone(), fa2.clone()]));
        let slice = ca.slice(1, 5); // [2,3,4,5,6]
        assert_eq!(slice.len, 5);
        let sub = slice.slice(1, 3); // [3,4,5]
        assert_eq!(sub.len, 3);
        let arr = sub.consolidate();
        if let Array::NumericArray(NumericArray::Int32(ints)) = arr {
            assert_eq!(ints.data.as_slice(), &[3, 4, 5]);
        } else {
            panic!("unexpected type");
        }
    }

    #[test]
    fn test_slice_len_matches_requested() {
        let fa1 = fa("a", &[10, 20, 30]);
        let fa2 = fa("a", &[40, 50]);
        let fa3 = fa("a", &[60, 70, 80, 90]);
        let ca = SuperArray::from_chunks(Vec::from(vec![
            fa1.clone(),
            fa2.clone(),
            fa3.clone(),
        ]));
        let full = ca.slice(0, 9);
        assert_eq!(full.len, 9);

        // Window within a single chunk.
        let s1 = full.slice(0, 2);
        assert_eq!(s1.len, 2);

        // Window spanning two chunks.
        let s2 = full.slice(2, 3); // [30, 40, 50]
        assert_eq!(s2.len, 3);

        // Window from the middle of one chunk to the middle of a later chunk.
        let s3 = full.slice(4, 4); // [50, 60, 70, 80]
        assert_eq!(s3.len, 4);

        // Nested slice: the inner len is independent of the outer len.
        let s4 = s3.slice(1, 2); // [60, 70]
        assert_eq!(s4.len, 2);
    }

    #[test]
    fn test_chunks_and_iter() {
        let fa1 = fa("y", &[10, 20]);
        let fa2 = fa("y", &[30]);
        let ca = SuperArray::from_chunks(Vec::from(vec![fa1.clone(), fa2.clone()]));
        let slice = ca.slice(0, 3);

        let collected: Vec<_> = slice.chunks().map(|c| c.as_tuple()).collect();
        assert_eq!(collected.len(), 2);
        assert_eq!(collected[0].2, 2);
        assert_eq!(collected[1].2, 1);

        let collected2: Vec<_> = slice.iter().map(|c| c.as_tuple()).collect();
        assert_eq!(collected2.len(), 2);
        assert_eq!(collected2[0].2, 2);
    }

    #[test]
    fn test_get_array_and_row_slice() {
        let fa1 = fa("z", &[7, 8]);
        let fa2 = fa("z", &[9]);
        let ca = SuperArray::from_chunks(Vec::from(vec![fa1.clone(), fa2.clone()]));
        let slice = ca.slice(0, 3);

        let arr = slice.get_value(1); // Should be 8
        if let Array::NumericArray(NumericArray::Int32(ints)) = arr {
            assert_eq!(ints.data.as_slice(), &[8]);
        } else {
            panic!("unexpected type");
        }

        let arr2 = slice.get_value(2); // Should be 9
        if let Array::NumericArray(NumericArray::Int32(ints)) = arr2 {
            assert_eq!(ints.data.as_slice(), &[9]);
        } else {
            panic!("unexpected type");
        }

        let row = slice.row_slice(2).as_tuple();
        assert_eq!(row.2, 1);
        let arr3 = row.0.slice_clone(row.1, row.2);
        if let Array::NumericArray(NumericArray::Int32(ints)) = arr3 {
            assert_eq!(ints.data.as_slice(), &[9]);
        } else {
            panic!("unexpected type");
        }
    }

    #[test]
    fn test_iter_rows_unified() {
        let fa1 = fa("w", &[1, 2]);
        let fa2 = fa("w", &[3]);
        let ca = SuperArray::from_chunks(Vec::from(vec![fa1.clone(), fa2.clone()]));
        let slice = ca.slice(0, 3);

        let rows: Vec<_> = slice.iter_rows().collect();
        assert_eq!(rows.len(), 3);

        let vals: Vec<i32> = rows
            .iter()
            .map(|s| {
                let s = s;
                if let Array::NumericArray(NumericArray::Int32(ints)) = s.0.slice_clone(s.1, s.2) {
                    ints.data[0]
                } else {
                    panic!("not i32")
                }
            })
            .collect();
        assert_eq!(vals, vec![1, 2, 3]);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn test_get_array_oob_panics() {
        let fa1 = fa("a", &[1]);
        let ca = SuperArray::from_chunks(Vec::from(vec![fa1.clone()]));
        let slice = ca.slice(0, 1);
        // Should panic
        slice.get_value(5);
    }

    #[test]
    fn test_field_propagation() {
        let fa1 = fa("field", &[1, 2, 3]);
        let ca = SuperArray::from_chunks(Vec::from(vec![fa1.clone()]));
        let slice = ca.slice(0, 3);
        assert_eq!(slice.field.as_ref().unwrap().name, "field");
        let subslice = slice.slice(1, 2);
        assert_eq!(subslice.field.as_ref().unwrap().name, "field");
    }

    // Boolean Array Consolidation Tests

    fn fa_bool(name: &str, vals: &[bool]) -> FieldArray {
        let arr = Array::BooleanArray(Arc::new(crate::BooleanArray::from_slice(vals)));
        let field = Field::new(name, ArrowType::Boolean, false, None);
        FieldArray::new(field, arr)
    }

    #[test]
    fn test_consolidate_boolean_single_chunk() {
        let fa1 = fa_bool("b", &[true, false, true, false]);
        let ca = SuperArray::from_chunks(vec![fa1]);
        let slice = ca.slice(0, 4);
        let arr = slice.consolidate();

        // Use arr.len() which correctly returns logical element count
        assert_eq!(arr.len(), 4);
        if let Array::BooleanArray(bools) = arr {
            // Note: bools.len() returns byte count due to Deref<Target=[u8]>
            // Use bools.data.len() for logical bit count
            assert_eq!(bools.data.len(), 4);
            assert_eq!(bools.data.get(0), true);
            assert_eq!(bools.data.get(1), false);
            assert_eq!(bools.data.get(2), true);
            assert_eq!(bools.data.get(3), false);
        } else {
            panic!("Expected BooleanArray");
        }
    }

    #[test]
    fn test_consolidate_boolean_multiple_chunks() {
        let fa1 = fa_bool("b", &[true, true]);
        let fa2 = fa_bool("b", &[false, false, true]);
        let ca = SuperArray::from_chunks(vec![fa1, fa2]);
        let slice = ca.slice(0, 5);
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 5);
        if let Array::BooleanArray(bools) = arr {
            assert_eq!(bools.data.len(), 5);
            assert_eq!(bools.data.get(0), true);
            assert_eq!(bools.data.get(1), true);
            assert_eq!(bools.data.get(2), false);
            assert_eq!(bools.data.get(3), false);
            assert_eq!(bools.data.get(4), true);
        } else {
            panic!("Expected BooleanArray");
        }
    }

    #[test]
    fn test_consolidate_boolean_with_offset() {
        let fa1 = fa_bool("b", &[true, false, true, false, true]);
        let ca = SuperArray::from_chunks(vec![fa1]);
        let slice = ca.slice(1, 3); // [false, true, false]
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 3);
        if let Array::BooleanArray(bools) = arr {
            assert_eq!(bools.data.len(), 3);
            assert_eq!(bools.data.get(0), false);
            assert_eq!(bools.data.get(1), true);
            assert_eq!(bools.data.get(2), false);
        } else {
            panic!("Expected BooleanArray");
        }
    }

    // String Array Consolidation Tests

    fn fa_string(name: &str, vals: &[&str]) -> FieldArray {
        let arr = Array::from_string32(crate::StringArray::<u32>::from_slice(vals));
        let field = Field::new(name, ArrowType::String, false, None);
        FieldArray::new(field, arr)
    }

    #[test]
    fn test_consolidate_string_single_chunk() {
        let fa1 = fa_string("s", &["hello", "world", "test"]);
        let ca = SuperArray::from_chunks(vec![fa1]);
        let slice = ca.slice(0, 3);
        let arr = slice.consolidate();

        // Use arr.len() which correctly returns string count
        assert_eq!(arr.len(), 3);
        if let Array::TextArray(crate::TextArray::String32(strings)) = arr {
            // Note: strings.len() returns data buffer length due to Deref<Target=[u8]>
            // Use offsets.len()-1 for actual string count
            assert_eq!(strings.offsets.len() - 1, 3);
            assert_eq!(strings.get_str(0), Some("hello"));
            assert_eq!(strings.get_str(1), Some("world"));
            assert_eq!(strings.get_str(2), Some("test"));
        } else {
            panic!("Expected String32 Array");
        }
    }

    #[test]
    fn test_consolidate_string_multiple_chunks() {
        let fa1 = fa_string("s", &["alpha", "beta"]);
        let fa2 = fa_string("s", &["gamma", "delta"]);
        let ca = SuperArray::from_chunks(vec![fa1, fa2]);
        let slice = ca.slice(0, 4);
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 4);
        if let Array::TextArray(crate::TextArray::String32(strings)) = arr {
            assert_eq!(strings.offsets.len() - 1, 4);
            assert_eq!(strings.get_str(0), Some("alpha"));
            assert_eq!(strings.get_str(1), Some("beta"));
            assert_eq!(strings.get_str(2), Some("gamma"));
            assert_eq!(strings.get_str(3), Some("delta"));
        } else {
            panic!("Expected String32 Array");
        }
    }

    #[test]
    fn test_consolidate_string_with_offset() {
        let fa1 = fa_string("s", &["one", "two", "three", "four"]);
        let ca = SuperArray::from_chunks(vec![fa1]);
        let slice = ca.slice(1, 2); // ["two", "three"]
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 2);
        if let Array::TextArray(crate::TextArray::String32(strings)) = arr {
            assert_eq!(strings.offsets.len() - 1, 2);
            assert_eq!(strings.get_str(0), Some("two"));
            assert_eq!(strings.get_str(1), Some("three"));
        } else {
            panic!("Expected String32 Array");
        }
    }

    #[test]
    fn test_consolidate_string_cross_chunk_slice() {
        let fa1 = fa_string("s", &["a", "bb"]);
        let fa2 = fa_string("s", &["ccc", "dddd"]);
        let ca = SuperArray::from_chunks(vec![fa1, fa2]);
        let slice = ca.slice(1, 2); // ["bb", "ccc"] spanning chunks
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 2);
        if let Array::TextArray(crate::TextArray::String32(strings)) = arr {
            assert_eq!(strings.offsets.len() - 1, 2);
            assert_eq!(strings.get_str(0), Some("bb"));
            assert_eq!(strings.get_str(1), Some("ccc"));
        } else {
            panic!("Expected String32 Array");
        }
    }

    // Numeric Array Consolidation Tests (Int32, Int64, Float32, Float64)

    fn fa_i64(name: &str, vals: &[i64]) -> FieldArray {
        let arr = Array::from_int64(crate::IntegerArray::<i64>::from_slice(vals));
        let field = Field::new(name, ArrowType::Int64, false, None);
        FieldArray::new(field, arr)
    }

    fn fa_f32(name: &str, vals: &[f32]) -> FieldArray {
        let arr = Array::from_float32(crate::FloatArray::<f32>::from_slice(vals));
        let field = Field::new(name, ArrowType::Float32, false, None);
        FieldArray::new(field, arr)
    }

    fn fa_f64(name: &str, vals: &[f64]) -> FieldArray {
        let arr = Array::from_float64(crate::FloatArray::<f64>::from_slice(vals));
        let field = Field::new(name, ArrowType::Float64, false, None);
        FieldArray::new(field, arr)
    }

    #[test]
    fn test_consolidate_int32_single_chunk() {
        let fa1 = fa("i", &[10, 20, 30, 40]);
        let ca = SuperArray::from_chunks(vec![fa1]);
        let slice = ca.slice(0, 4);
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 4);
        if let Array::NumericArray(NumericArray::Int32(ints)) = arr {
            assert_eq!(ints.data.as_slice(), &[10, 20, 30, 40]);
        } else {
            panic!("Expected Int32 Array");
        }
    }

    #[test]
    fn test_consolidate_int32_multiple_chunks() {
        let fa1 = fa("i", &[1, 2]);
        let fa2 = fa("i", &[3, 4, 5]);
        let ca = SuperArray::from_chunks(vec![fa1, fa2]);
        let slice = ca.slice(0, 5);
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 5);
        if let Array::NumericArray(NumericArray::Int32(ints)) = arr {
            assert_eq!(ints.data.as_slice(), &[1, 2, 3, 4, 5]);
        } else {
            panic!("Expected Int32 Array");
        }
    }

    #[test]
    fn test_consolidate_int32_with_offset() {
        let fa1 = fa("i", &[100, 200, 300, 400, 500]);
        let ca = SuperArray::from_chunks(vec![fa1]);
        let slice = ca.slice(1, 3); // [200, 300, 400]
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 3);
        if let Array::NumericArray(NumericArray::Int32(ints)) = arr {
            assert_eq!(ints.data.as_slice(), &[200, 300, 400]);
        } else {
            panic!("Expected Int32 Array");
        }
    }

    #[test]
    fn test_consolidate_int64_multiple_chunks() {
        let fa1 = fa_i64("i", &[1_000_000_000i64, 2_000_000_000]);
        let fa2 = fa_i64("i", &[3_000_000_000i64]);
        let ca = SuperArray::from_chunks(vec![fa1, fa2]);
        let slice = ca.slice(0, 3);
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 3);
        if let Array::NumericArray(NumericArray::Int64(ints)) = arr {
            assert_eq!(
                ints.data.as_slice(),
                &[1_000_000_000i64, 2_000_000_000, 3_000_000_000]
            );
        } else {
            panic!("Expected Int64 Array");
        }
    }

    #[test]
    fn test_consolidate_float32_multiple_chunks() {
        let fa1 = fa_f32("f", &[1.5f32, 2.5]);
        let fa2 = fa_f32("f", &[3.5f32, 4.5]);
        let ca = SuperArray::from_chunks(vec![fa1, fa2]);
        let slice = ca.slice(0, 4);
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 4);
        if let Array::NumericArray(NumericArray::Float32(floats)) = arr {
            assert_eq!(floats.data.as_slice(), &[1.5f32, 2.5, 3.5, 4.5]);
        } else {
            panic!("Expected Float32 Array");
        }
    }

    #[test]
    fn test_consolidate_float64_with_offset() {
        let fa1 = fa_f64("f", &[0.1, 0.2, 0.3, 0.4, 0.5]);
        let ca = SuperArray::from_chunks(vec![fa1]);
        let slice = ca.slice(2, 2); // [0.3, 0.4]
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 2);
        if let Array::NumericArray(NumericArray::Float64(floats)) = arr {
            assert_eq!(floats.data.as_slice(), &[0.3, 0.4]);
        } else {
            panic!("Expected Float64 Array");
        }
    }

    #[test]
    fn test_consolidate_float64_cross_chunk_slice() {
        let fa1 = fa_f64("f", &[1.1, 2.2]);
        let fa2 = fa_f64("f", &[3.3, 4.4]);
        let ca = SuperArray::from_chunks(vec![fa1, fa2]);
        let slice = ca.slice(1, 2); // [2.2, 3.3] spanning chunks
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 2);
        if let Array::NumericArray(NumericArray::Float64(floats)) = arr {
            assert_eq!(floats.data.as_slice(), &[2.2, 3.3]);
        } else {
            panic!("Expected Float64 Array");
        }
    }

    /// Windows over two chunks of equal length return the rows of each window.
    #[test]
    fn test_consolidate_equal_length_chunks() {
        use crate::arr_i32;

        let view = SuperArrayV {
            slices: vec![
                ArrayV::new(arr_i32![1, 2, 3, 4], 0, 2),
                ArrayV::new(arr_i32![5, 6, 7, 8], 2, 2),
            ],
            len: 4,
            field: None,
        };
        assert_eq!(view.consolidate(), arr_i32![1, 2, 7, 8]);
    }

    /// Nulls in each window are kept at their row positions.
    #[test]
    fn test_consolidate_equal_length_chunks_with_nulls() {
        use crate::arr_i32_opt;

        let view = SuperArrayV {
            slices: vec![
                ArrayV::new(arr_i32_opt![Some(1), None::<i32>, Some(3), Some(4)], 0, 2),
                ArrayV::new(arr_i32_opt![Some(5), Some(6), Some(7), None::<i32>], 2, 2),
            ],
            len: 4,
            field: None,
        };
        let expected = arr_i32_opt![Some(1), None::<i32>, Some(7), None::<i32>];
        assert_eq!(view.consolidate(), expected);
    }

    /// String windows over two chunks of equal length return the rows of each
    /// window.
    #[test]
    fn test_consolidate_equal_length_string_chunks() {
        use crate::arr_str32;

        let view = SuperArrayV {
            slices: vec![
                ArrayV::new(arr_str32!["a", "bb", "ccc", "dddd"], 0, 2),
                ArrayV::new(arr_str32!["e", "ff", "ggg", "hhhh"], 2, 2),
            ],
            len: 4,
            field: None,
        };
        assert_eq!(view.consolidate(), arr_str32!["a", "bb", "ggg", "hhhh"]);
    }

    /// Consecutive windows covering one whole array return that array without
    /// copying.
    #[test]
    fn test_consolidate_consecutive_windows_share_the_allocation() {
        use crate::arr_i32;

        let array = arr_i32![1, 2, 3, 4];
        let view = SuperArrayV {
            slices: vec![
                ArrayV::new(array.clone(), 0, 2),
                ArrayV::new(array.clone(), 2, 2),
            ],
            len: 4,
            field: None,
        };
        assert!(view.consolidate().ptr_eq(&array));
    }

    // Temporal Array Consolidation Tests

    #[cfg(feature = "datetime")]
    fn fa_datetime64(name: &str, vals: &[i64]) -> FieldArray {
        use crate::enums::time_units::TimeUnit;
        use crate::traits::masked_array::MaskedArray;
        use crate::Dt;
        let mut arr = crate::DatetimeArray::<i64>::with_capacity(
            vals.len(),
            false,
            Dt::Timestamp(TimeUnit::Milliseconds, None),
        );
        for &v in vals {
            arr.push(v);
        }
        let arr = Array::from_datetime_i64(arr);
        let field = Field::new(
            name,
            ArrowType::DateTime(Dt::Timestamp(TimeUnit::Milliseconds, None)),
            false,
            None,
        );
        FieldArray::new(field, arr)
    }

    #[cfg(feature = "datetime")]
    #[test]
    fn test_consolidate_datetime64_single_chunk() {
        let fa1 = fa_datetime64("ts", &[1000, 2000, 3000, 4000]);
        let ca = SuperArray::from_chunks(vec![fa1]);
        let slice = ca.slice(0, 4);
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 4);
        if let Array::TemporalArray(crate::TemporalArray::Datetime64(dt)) = arr {
            assert_eq!(dt.data.as_slice(), &[1000i64, 2000, 3000, 4000]);
        } else {
            panic!("Expected Datetime64 Array");
        }
    }

    #[cfg(feature = "datetime")]
    #[test]
    fn test_consolidate_datetime64_multiple_chunks() {
        let fa1 = fa_datetime64("ts", &[100, 200]);
        let fa2 = fa_datetime64("ts", &[300, 400, 500]);
        let ca = SuperArray::from_chunks(vec![fa1, fa2]);
        let slice = ca.slice(0, 5);
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 5);
        if let Array::TemporalArray(crate::TemporalArray::Datetime64(dt)) = arr {
            assert_eq!(dt.data.as_slice(), &[100i64, 200, 300, 400, 500]);
        } else {
            panic!("Expected Datetime64 Array");
        }
    }

    #[cfg(feature = "datetime")]
    #[test]
    fn test_consolidate_datetime64_with_offset() {
        let fa1 = fa_datetime64("ts", &[10, 20, 30, 40, 50]);
        let ca = SuperArray::from_chunks(vec![fa1]);
        let slice = ca.slice(1, 3); // [20, 30, 40]
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 3);
        if let Array::TemporalArray(crate::TemporalArray::Datetime64(dt)) = arr {
            assert_eq!(dt.data.as_slice(), &[20i64, 30, 40]);
        } else {
            panic!("Expected Datetime64 Array");
        }
    }

    #[cfg(feature = "datetime")]
    #[test]
    fn test_consolidate_datetime64_cross_chunk_slice() {
        let fa1 = fa_datetime64("ts", &[1, 2]);
        let fa2 = fa_datetime64("ts", &[3, 4]);
        let ca = SuperArray::from_chunks(vec![fa1, fa2]);
        let slice = ca.slice(1, 2); // [2, 3] spanning chunks
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 2);
        if let Array::TemporalArray(crate::TemporalArray::Datetime64(dt)) = arr {
            assert_eq!(dt.data.as_slice(), &[2i64, 3]);
        } else {
            panic!("Expected Datetime64 Array");
        }
    }

    // Categorical Array Consolidation Tests

    fn fa_categorical(name: &str, vals: &[&str]) -> FieldArray {
        use crate::ffi::arrow_dtype::CategoricalIndexType;
        let string_arr = crate::StringArray::<u32>::from_slice(vals);
        let cat_arr = string_arr.to_categorical_array();
        let arr = Array::from_categorical32(cat_arr);
        let field = Field::new(
            name,
            ArrowType::Dictionary(CategoricalIndexType::UInt32),
            false,
            None,
        );
        FieldArray::new(field, arr)
    }

    #[test]
    fn test_consolidate_categorical_single_chunk() {
        let fa1 = fa_categorical("cat", &["a", "b", "a", "c"]);
        let ca = SuperArray::from_chunks(vec![fa1]);
        let slice = ca.slice(0, 4);
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 4);
        if let Array::TextArray(crate::TextArray::Categorical32(cat)) = arr {
            assert_eq!(cat.len(), 4);
            // Values should decode correctly
            assert_eq!(cat.get_str(0), Some("a"));
            assert_eq!(cat.get_str(1), Some("b"));
            assert_eq!(cat.get_str(2), Some("a"));
            assert_eq!(cat.get_str(3), Some("c"));
        } else {
            panic!("Expected Categorical32 Array");
        }
    }

    #[test]
    fn test_consolidate_categorical_with_offset() {
        let fa1 = fa_categorical("cat", &["x", "y", "z", "w", "v"]);
        let ca = SuperArray::from_chunks(vec![fa1]);
        let slice = ca.slice(1, 3); // ["y", "z", "w"]
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 3);
        if let Array::TextArray(crate::TextArray::Categorical32(cat)) = arr {
            assert_eq!(cat.len(), 3);
            assert_eq!(cat.get_str(0), Some("y"));
            assert_eq!(cat.get_str(1), Some("z"));
            assert_eq!(cat.get_str(2), Some("w"));
        } else {
            panic!("Expected Categorical32 Array");
        }
    }

    #[test]
    fn test_consolidate_categorical_same_dict_multiple_chunks() {
        use crate::ffi::arrow_dtype::CategoricalIndexType;
        // Create two chunks from the same source so they share dictionary
        let string_arr = crate::StringArray::<u32>::from_slice(&["red", "green", "blue", "red"]);
        let cat_arr = Arc::new(string_arr.to_categorical_array());

        // Create two FieldArrays pointing to slices of the same categorical
        let field = Field::new(
            "color",
            ArrowType::Dictionary(CategoricalIndexType::UInt32),
            false,
            None,
        );

        // First chunk: first 2 elements
        let arr1 = Array::TextArray(crate::TextArray::Categorical32(cat_arr.clone()));
        let fa1 = FieldArray::new(field.clone(), arr1);

        // Second chunk: last 2 elements (same array, will be sliced)
        let arr2 = Array::TextArray(crate::TextArray::Categorical32(cat_arr.clone()));
        let fa2 = FieldArray::new(field.clone(), arr2);

        let ca = SuperArray::from_chunks(vec![fa1, fa2]);
        // Slice spanning both chunks
        let slice = ca.slice(1, 4); // ["green", "blue", "red", "red"]
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 4);
        if let Array::TextArray(crate::TextArray::Categorical32(cat)) = arr {
            assert_eq!(cat.get_str(0), Some("green"));
            assert_eq!(cat.get_str(1), Some("blue"));
            assert_eq!(cat.get_str(2), Some("red"));
            assert_eq!(cat.get_str(3), Some("red"));
        } else {
            panic!("Expected Categorical32 Array");
        }
    }

    // Decimal Array Consolidation Tests

    #[cfg(feature = "decimal")]
    fn fa_decimal32(name: &str, vals: &[i32], precision: u8, scale: i8) -> FieldArray {
        let arr = Array::from_decimal32(crate::DecimalArray::from_slice(vals, precision, scale));
        let field = Field::new(
            name,
            ArrowType::Decimal32(precision, scale),
            false,
            None,
        );
        FieldArray::new(field, arr)
    }

    #[cfg(feature = "decimal")]
    fn fa_decimal64(name: &str, vals: &[i64], precision: u8, scale: i8) -> FieldArray {
        let arr = Array::from_decimal64(crate::DecimalArray::from_slice(vals, precision, scale));
        let field = Field::new(
            name,
            ArrowType::Decimal64(precision, scale),
            false,
            None,
        );
        FieldArray::new(field, arr)
    }

    #[cfg(feature = "decimal")]
    fn fa_decimal128(name: &str, vals: &[i128], precision: u8, scale: i8) -> FieldArray {
        let arr = Array::from_decimal128(crate::DecimalArray::from_slice(vals, precision, scale));
        let field = Field::new(
            name,
            ArrowType::Decimal128(precision, scale),
            false,
            None,
        );
        FieldArray::new(field, arr)
    }

    #[cfg(feature = "decimal")]
    #[test]
    fn test_consolidate_decimal32_single_chunk() {
        let fa1 = fa_decimal32("d", &[10, 20, 30, 40], 10, 2);
        let ca = SuperArray::from_chunks(vec![fa1]);
        let slice = ca.slice(0, 4);
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 4);
        if let Array::NumericArray(NumericArray::Decimal32(dec)) = arr {
            assert_eq!(dec.data.as_slice(), &[10, 20, 30, 40]);
            assert_eq!(dec.precision, 10);
            assert_eq!(dec.scale, 2);
        } else {
            panic!("Expected Decimal32 Array");
        }
    }

    #[cfg(feature = "decimal")]
    #[test]
    fn test_consolidate_decimal32_multiple_chunks() {
        let fa1 = fa_decimal32("d", &[10, 20], 10, 2);
        let fa2 = fa_decimal32("d", &[30, 40, 50], 10, 2);
        let ca = SuperArray::from_chunks(vec![fa1, fa2]);
        let slice = ca.slice(0, 5);
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 5);
        if let Array::NumericArray(NumericArray::Decimal32(dec)) = arr {
            assert_eq!(dec.data.as_slice(), &[10, 20, 30, 40, 50]);
            assert_eq!(dec.precision, 10);
            assert_eq!(dec.scale, 2);
        } else {
            panic!("Expected Decimal32 Array");
        }
    }

    #[cfg(feature = "decimal")]
    #[test]
    fn test_consolidate_decimal32_with_offset() {
        let fa1 = fa_decimal32("d", &[100, 200, 300, 400, 500], 10, 2);
        let ca = SuperArray::from_chunks(vec![fa1]);
        let slice = ca.slice(1, 3); // [200, 300, 400]
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 3);
        if let Array::NumericArray(NumericArray::Decimal32(dec)) = arr {
            assert_eq!(dec.data.as_slice(), &[200, 300, 400]);
            assert_eq!(dec.precision, 10);
            assert_eq!(dec.scale, 2);
        } else {
            panic!("Expected Decimal32 Array");
        }
    }

    #[cfg(feature = "decimal")]
    #[test]
    fn test_consolidate_decimal32_cross_chunk_slice() {
        let fa1 = fa_decimal32("d", &[10, 20], 10, 2);
        let fa2 = fa_decimal32("d", &[30, 40], 10, 2);
        let ca = SuperArray::from_chunks(vec![fa1, fa2]);
        let slice = ca.slice(1, 2); // [20, 30] spanning chunks
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 2);
        if let Array::NumericArray(NumericArray::Decimal32(dec)) = arr {
            assert_eq!(dec.data.as_slice(), &[20, 30]);
            assert_eq!(dec.precision, 10);
            assert_eq!(dec.scale, 2);
        } else {
            panic!("Expected Decimal32 Array");
        }
    }

    #[cfg(feature = "decimal")]
    #[test]
    fn test_consolidate_decimal64_multiple_chunks() {
        let fa1 = fa_decimal64("d", &[1000i64, 2000], 18, 4);
        let fa2 = fa_decimal64("d", &[3000i64], 18, 4);
        let ca = SuperArray::from_chunks(vec![fa1, fa2]);
        let slice = ca.slice(0, 3);
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 3);
        if let Array::NumericArray(NumericArray::Decimal64(dec)) = arr {
            assert_eq!(dec.data.as_slice(), &[1000i64, 2000, 3000]);
            assert_eq!(dec.precision, 18);
            assert_eq!(dec.scale, 4);
        } else {
            panic!("Expected Decimal64 Array");
        }
    }

    #[cfg(feature = "decimal")]
    #[test]
    fn test_consolidate_decimal128_with_offset() {
        let fa1 = fa_decimal128("d", &[10i128, 20, 30, 40, 50], 38, 10);
        let ca = SuperArray::from_chunks(vec![fa1]);
        let slice = ca.slice(2, 2); // [30, 40]
        let arr = slice.consolidate();

        assert_eq!(arr.len(), 2);
        if let Array::NumericArray(NumericArray::Decimal128(dec)) = arr {
            assert_eq!(dec.data.as_slice(), &[30i128, 40]);
            assert_eq!(dec.precision, 38);
            assert_eq!(dec.scale, 10);
        } else {
            panic!("Expected Decimal128 Array");
        }
    }

    #[cfg(feature = "decimal")]
    #[test]
    fn test_consolidate_decimal_with_nulls() {
        use crate::MaskedArray;

        let mut dec_arr = crate::DecimalArray::<i32>::with_capacity(4, true, 10, 2);
        dec_arr.push(10);
        dec_arr.push_null();
        dec_arr.push(30);
        dec_arr.push(40);
        let arr1 = Array::from_decimal32(dec_arr);
        let field = Field::new("d", ArrowType::Decimal32(10, 2), true, None);
        let fa1 = FieldArray::new(field.clone(), arr1);

        let arr2 = Array::from_decimal32(
            crate::DecimalArray::<i32>::from_slice(&[50, 60], 10, 2),
        );
        let fa2 = FieldArray::new(field.clone(), arr2);

        let ca = SuperArray::from_chunks(vec![fa1, fa2]);
        let slice = ca.slice(0, 6);
        let result = slice.consolidate();

        assert_eq!(result.len(), 6);
        if let Array::NumericArray(NumericArray::Decimal32(dec)) = result {
            assert_eq!(dec.get(0), Some(10));
            assert_eq!(dec.get(1), None);
            assert_eq!(dec.get(2), Some(30));
            assert_eq!(dec.get(3), Some(40));
            assert_eq!(dec.get(4), Some(50));
            assert_eq!(dec.get(5), Some(60));
            assert_eq!(dec.null_count(), 1);
        } else {
            panic!("Expected Decimal32 Array");
        }
    }

    // ---------------------------------------------------------------
    // Empty-view consolidation fix
    // ---------------------------------------------------------------

    #[test]
    fn test_empty_view_consolidates_to_zero_row_array() {
        let f = Arc::new(Field::new("col", ArrowType::Int32, false, None));
        let empty = SuperArrayV {
            slices: Vec::new(),
            len: 0,
            field: Some(f),
        };
        let result = empty.consolidate();
        assert_eq!(result.len(), 0);
        assert_eq!(result.arrow_type(), ArrowType::Int32);
    }

    #[test]
    fn test_empty_view_consolidates_to_zero_row_float64() {
        let f = Arc::new(Field::new("x", ArrowType::Float64, false, None));
        let empty = SuperArrayV {
            slices: Vec::new(),
            len: 0,
            field: Some(f),
        };
        let result = empty.consolidate();
        assert_eq!(result.len(), 0);
        assert_eq!(result.arrow_type(), ArrowType::Float64);
    }

    // ---------------------------------------------------------------
    // check_unify_batch_dtype tests
    // ---------------------------------------------------------------

    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    fn test_check_unify_batch_dtype_pass_through_on_matching_type() {
        let arr = Array::from_int32(crate::IntegerArray::<i32>::from_slice(&[1, 2, 3]));
        let result = Array::check_unify_batch_dtype(arr, &ArrowType::Int32);
        assert_eq!(result.len(), 3);
        assert_eq!(result.arrow_type(), ArrowType::Int32);
    }

    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    fn test_check_unify_batch_dtype_numeric_i32_to_f64() {
        let arr = Array::from_int32(crate::IntegerArray::<i32>::from_slice(&[1, 2, 3]));
        let result = Array::check_unify_batch_dtype(arr, &ArrowType::Float64);
        assert_eq!(result.len(), 3);
        assert_eq!(result.arrow_type(), ArrowType::Float64);
        if let Array::NumericArray(NumericArray::Float64(f)) = &result {
            assert_eq!(f.data.as_slice(), &[1.0, 2.0, 3.0]);
        } else {
            panic!("expected Float64");
        }
    }

    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    fn test_check_unify_batch_dtype_numeric_f64_to_i64() {
        let arr = Array::from_float64(crate::FloatArray::<f64>::from_slice(&[10.0, 20.0]));
        let result = Array::check_unify_batch_dtype(arr, &ArrowType::Int64);
        assert_eq!(result.len(), 2);
        assert_eq!(result.arrow_type(), ArrowType::Int64);
    }

    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    fn test_check_unify_batch_dtype_incompatible_becomes_null() {
        use crate::MaskedArray;

        let arr = Array::from_string32(crate::StringArray::<u32>::from_slice(&["a", "b"]));
        let result = Array::check_unify_batch_dtype(arr, &ArrowType::Int32);
        assert_eq!(result.len(), 2);
        assert_eq!(result.arrow_type(), ArrowType::Int32);

        // Every element should be null.
        if let Array::NumericArray(NumericArray::Int32(ints)) = &result {
            assert_eq!(ints.null_count(), 2);
        } else {
            panic!("expected Int32");
        }
    }

    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    fn test_check_unify_batch_dtype_empty_batch() {
        let arr = Array::from_int32(crate::IntegerArray::<i32>::from_slice(&[]));
        let result = Array::check_unify_batch_dtype(arr, &ArrowType::Float64);
        assert_eq!(result.len(), 0);
        assert_eq!(result.arrow_type(), ArrowType::Float64);
    }

    #[cfg(all(feature = "allow_mixed_array_batches", feature = "large_string"))]
    #[test]
    fn test_check_unify_batch_dtype_string32_to_string64() {
        let arr = Array::from_string32(crate::StringArray::<u32>::from_slice(&["hello", "world"]));
        let result = Array::check_unify_batch_dtype(arr, &ArrowType::LargeString);
        assert_eq!(result.len(), 2);
        assert_eq!(result.arrow_type(), ArrowType::LargeString);
    }

    #[cfg(all(feature = "allow_mixed_array_batches", feature = "datetime"))]
    #[test]
    fn test_check_unify_batch_dtype_timestamp_matches_its_field() {
        use crate::{Dt, DatetimeArray, TimeUnit};
        let dtype = Dt::Timestamp(TimeUnit::Milliseconds, Some("UTC".to_string()));
        let arr = Array::from_datetime_i64(DatetimeArray::<i64>::from_slice(
            &[1_000, 2_000],
            dtype.clone(),
        ));
        let field = Field::new("ts", ArrowType::DateTime(dtype.clone()), false, None);

        assert_eq!(arr.arrow_type(), field.dtype);
        let result = Array::check_unify_batch_dtype(arr.clone(), &field.dtype);
        assert!(result.ptr_eq(&arr));
        assert_eq!(result.arrow_type(), ArrowType::DateTime(dtype));
    }

    // ---------------------------------------------------------------
    // resolve_batches tests
    // ---------------------------------------------------------------

    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    fn test_resolve_batches_uniform_pass_through() {
        let field = Arc::new(Field::new("x", ArrowType::Int32, false, None));
        let view = SuperArrayV {
            slices: vec![
                ArrayV::from(Array::from_int32(
                    crate::IntegerArray::<i32>::from_slice(&[1, 2]),
                )),
                ArrayV::from(Array::from_int32(
                    crate::IntegerArray::<i32>::from_slice(&[3]),
                )),
            ],
            len: 3,
            field: Some(field),
        };

        let resolved = view.resolve_batches();
        assert_eq!(resolved.len, 3);
        assert_eq!(resolved.slices.len(), 2);
    }

    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    fn test_resolve_batches_numeric_straggler() {
        use crate::traits::consolidate::Consolidate;

        let view = SuperArrayV {
            slices: vec![
                ArrayV::from(Array::from_float64(
                    crate::FloatArray::<f64>::from_slice(&[1.0, 2.0]),
                )),
                ArrayV::from(Array::from_int32(
                    crate::IntegerArray::<i32>::from_slice(&[3, 4]),
                )),
                ArrayV::from(Array::from_float64(
                    crate::FloatArray::<f64>::from_slice(&[5.0]),
                )),
            ],
            len: 5,
            field: None,
        };

        let resolved = view.resolve_batches();
        assert_eq!(resolved.len, 5);
        assert!(resolved.check_type_uniformity());

        // Consolidate and verify values.
        let arr = resolved.consolidate();
        assert_eq!(arr.len(), 5);
        if let Array::NumericArray(NumericArray::Float64(f)) = arr {
            assert_eq!(f.data.as_slice(), &[1.0, 2.0, 3.0, 4.0, 5.0]);
        } else {
            panic!("expected Float64");
        }
    }

    /// Narrower first slices widen to the common type of the later slices,
    /// keeping every value.
    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    fn test_resolve_batches_widens_to_the_common_type() {
        use crate::{arr_f64, arr_i64, arr_str32, MaskedArray};

        let view = SuperArrayV {
            slices: vec![
                ArrayV::from(arr_i64![1, 2, 3]),
                ArrayV::from(arr_str32!["x", "y"]),
                ArrayV::from(arr_f64![0.5, 1.5]),
            ],
            len: 7,
            field: None,
        };

        let resolved = view.resolve_batches();
        assert!(resolved.field.is_none(), "the view remains without a Field");
        let Array::NumericArray(NumericArray::Float64(f)) = resolved.consolidate() else {
            panic!("expected Float64");
        };
        let values: Vec<Option<f64>> = (0..f.len()).map(|i| f.get(i)).collect();
        assert_eq!(values, vec![Some(1.0), Some(2.0), Some(3.0), None, None, Some(0.5), Some(1.5)]);
    }

    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    fn test_resolve_batches_text_straggler_becomes_null() {
        use crate::MaskedArray;

        let view = SuperArrayV {
            slices: vec![
                ArrayV::from(Array::from_float64(
                    crate::FloatArray::<f64>::from_slice(&[1.0, 2.0]),
                )),
                ArrayV::from(Array::from_string32(
                    crate::StringArray::<u32>::from_slice(&["a"]),
                )),
            ],
            len: 3,
            field: None,
        };

        let resolved = view.resolve_batches();
        assert_eq!(resolved.len, 3);
        assert!(resolved.check_type_uniformity());

        // The text batch should be all-null.
        let null_slice = &resolved.slices[1];
        assert_eq!(null_slice.len(), 1);
        if let Array::NumericArray(NumericArray::Float64(f)) = &null_slice.array {
            assert_eq!(f.null_count(), 1);
        } else {
            panic!("expected Float64 null batch");
        }
    }

    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    fn test_resolve_batches_empty_view() {
        let field = Arc::new(Field::new("x", ArrowType::Int32, false, None));
        let empty = SuperArrayV {
            slices: Vec::new(),
            len: 0,
            field: Some(field),
        };
        let resolved = empty.resolve_batches();
        assert!(resolved.slices.is_empty());
        assert_eq!(resolved.len, 0);
    }

    // ---------------------------------------------------------------
    // From<SuperArrayV> for ArrayV
    // ---------------------------------------------------------------

    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    fn test_from_super_array_view_for_array_view() {
        let field = Arc::new(Field::new("x", ArrowType::Float64, false, None));
        let view = SuperArrayV {
            slices: vec![
                ArrayV::from(Array::from_float64(
                    crate::FloatArray::<f64>::from_slice(&[1.0, 2.0]),
                )),
                ArrayV::from(Array::from_int32(
                    crate::IntegerArray::<i32>::from_slice(&[3]),
                )),
            ],
            len: 3,
            field: Some(field),
        };

        let arr_v: ArrayV = view.into();
        assert_eq!(arr_v.len(), 3);
        assert_eq!(arr_v.array.arrow_type(), ArrowType::Float64);
    }

    #[test]
    fn test_from_super_array_view_for_numeric_array_view() {
        let field = Arc::new(Field::new("x", ArrowType::Float64, false, None));
        let view = SuperArrayV {
            slices: vec![ArrayV::from(Array::from_float64(
                crate::FloatArray::<f64>::from_slice(&[1.0, 2.0]),
            ))],
            len: 2,
            field: Some(field),
        };

        let num_v: crate::NumericArrayV = view.into();
        assert_eq!(num_v.len(), 2);
    }

    #[test]
    fn test_from_super_array_view_for_boolean_array_view() {
        let field = Arc::new(Field::new("x", ArrowType::Boolean, false, None));
        let view = SuperArrayV {
            slices: vec![ArrayV::from(Array::BooleanArray(Arc::new(
                crate::BooleanArray::from_slice(&[true, false]),
            )))],
            len: 2,
            field: Some(field),
        };

        let bool_v: crate::BooleanArrayV = view.into();
        assert_eq!(bool_v.len(), 2);
    }

    #[test]
    fn test_from_super_array_view_empty_to_array_view() {
        let field = Arc::new(Field::new("x", ArrowType::Int32, false, None));
        let empty = SuperArrayV {
            slices: Vec::new(),
            len: 0,
            field: Some(field),
        };
        let arr_v: ArrayV = empty.into();
        assert_eq!(arr_v.len(), 0);
        assert_eq!(arr_v.array.arrow_type(), ArrowType::Int32);
    }
}

/// SuperArray -> SuperArrayV conversion
/// Views one array window as a single slice, without a field or
/// copying.
impl From<ArrayV> for SuperArrayV {
    fn from(view: ArrayV) -> Self {
        let len = view.len();
        SuperArrayV {
            slices: vec![view],
            len,
            field: None,
        }
    }
}

impl From<SuperArray> for SuperArrayV {
    fn from(super_array: SuperArray) -> Self {
        let len = super_array.len();

        // The view keeps the SuperArray's field, or doesn't when the
        // SuperArray doesn't have one either.
        let field = super_array.field.clone();

        let slices: Vec<ArrayV> = super_array.chunks.into_iter().map(ArrayV::from).collect();

        SuperArrayV { slices, len, field }
    }
}
