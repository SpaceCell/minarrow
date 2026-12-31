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

//! # **ArrayView Module** - *Windowed View over an Array*
//!
//! `ArrayV` is a **logical, read-only, zero-copy view** into a contiguous window
//! `[offset .. offset + len)` of any [`Array`] variant.
//!
//! ## Purpose
//! - Provides indexable, bounds-checked access to a subrange of an array without copying buffers.
//! - Caches null counts per view for efficient repeated queries.
//! - Acts as a unifying abstraction for windowed operations across all array types.
//!
//! ## Behaviour
//! - All indices are **relative** to the view's start.
//! - Internally retains an `Arc` reference to the parent array's buffers.
//! - Windowing and slicing are O(1) operations (pointer + metadata updates only).
//! - Cached null counts are stored in an `AtomicUsize` for thread-safe lazy initialization.
//!
//! ## Threading
//! - Thread-safe for sharing across threads (uses `AtomicUsize` for null count caching).
//! - Safe to share via `Arc` for parallel processing.
//!
//! ## Interop
//! - Convert back to a full array via [`to_array`](ArrayV::to_array).
//! - Promote to `(Array, offset, len)` tuple with [`as_tuple`](ArrayV::as_tuple).
//! - Access raw data pointer and element size via [`data_ptr_and_byte_len`](ArrayV::data_ptr_and_byte_len).
//!
//! ## Invariants
//! - `offset + len <= array.len()`
//! - `len` reflects the **logical** number of elements in the view.

use std::fmt::{self, Debug, Display, Formatter};
use std::mem::offset_of;
#[cfg(feature = "decimal")]
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::enums::error::MinarrowError;
use crate::enums::shape_dim::ShapeDim;
use crate::traits::concatenate::Concatenate;
use crate::traits::print::{MAX_PREVIEW, nested_text, preview_len};
#[cfg(feature = "select")]
use crate::traits::selection::{DataSelector, RowSelection};
#[cfg(feature = "select")]
#[cfg(not(feature = "shared_dict"))]
use crate::structs::variants::categorical::compact_codes;
use crate::traits::shape::Shape;
use crate::enums::collections::numeric_array::NumericArray;
#[cfg(feature = "datetime")]
use crate::enums::collections::temporal_array::TemporalArray;
#[cfg(feature = "select")]
use crate::Bitmask;
use crate::{Array, BitmaskV, FieldArray, MaskedArray, TextArray};

/// Keeps a stride of gathered loads in flight so their memory latency
/// overlaps rather than serialising, since gather indices land anywhere
/// in the window. Both index gathers hint the read this many indices
/// ahead. A no-op off x86-64.
const PREFETCH_AHEAD: usize = 16;

#[inline(always)]
#[allow(unused_variables)]
fn prefetch_read<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch(ptr as *const i8, core::arch::x86_64::_MM_HINT_T0);
    }
}

/// Marks a null count that hasn't been worked out yet.
/// C reads this field as signed, where the value is -1, as in Arrow.
pub(crate) const UNCACHED_NC: usize = usize::MAX;

/// # ArrayView
///
/// Logical, windowed view over an `Array`.
///
/// ArrayView handles indexing offsets automatically so that the View behaves
/// like a regular array.
///
/// ## Purpose
/// This is used to return an indexable view over a subset of the array.
/// Additionally, it can be used to cache null counts for those regions,
/// which can be used to speed up calculations.
///
/// ## Behaviour
/// - Indices are always relative to the window.
/// - Holds a reference to the original `Array` and window bounds.
/// - Windowing uses an arc clone
/// - All access (get/index, etc.) is offset-correct and bounds-checked.
/// - Null count is computed once (on demand or at creation) and cached for subsequent use.
///
/// ## Notes
/// - Use [`slice`](Self::slice) to derive smaller views without data copy.
/// - Use [`to_array`](Self::to_array) to materialise as an owned array.
#[repr(C)]
pub struct ArrayV {
    /// The **outer array** that this view is derived from - we retain a reference to it.
    /// Importantly, this is the ***full array*** - not the *view*, and thus should not be
    /// accessed as though it were the view subset.
    pub array: Array, // contains Arc<inner>
    /// The index offset from 0 that for where this view starts from the outer array
    pub offset: usize,
    /// The length of the array view
    len: usize,
    /// How many nulls are in the ArrayView
    /// At construction, this is `UNCACHED_NC`, unless constructed via new_nc. When one uses '.null_count()',
    /// the first time it will calculate it (quickly) using Bitmask popcount, and then from that
    /// point onwards the null count is a cached value.
    null_count: AtomicUsize,
}

// C reads the view by field position, which these checks hold in place.
const _: () = {
    // The alignment of the array pads the end of the view.
    assert!(
        size_of::<ArrayV>()
            == (size_of::<Array>() + 3 * size_of::<usize>()).next_multiple_of(align_of::<Array>())
    );
    assert!(offset_of!(ArrayV, array) == 0);
    assert!(offset_of!(ArrayV, offset) == size_of::<Array>());
    assert!(offset_of!(ArrayV, len) == size_of::<Array>() + size_of::<usize>());
    assert!(offset_of!(ArrayV, null_count) == size_of::<Array>() + 2 * size_of::<usize>());
};

impl Clone for ArrayV {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            array: self.array.clone(),
            offset: self.offset,
            len: self.len,
            null_count: AtomicUsize::new(self.null_count.load(Ordering::Relaxed)),
        }
    }
}

impl ArrayV {
    /// Construct a windowed view of `array[offset..offset+len)`, with optional precomputed null count.
    #[inline]
    pub fn new(array: Array, offset: usize, len: usize) -> Self {
        // `Array::Null` has no length, and any window over it is valid
        let array_len = array.len();
        assert!(
            matches!(array, Array::Null) || (len <= array_len && offset <= array_len - len),
            "ArrayView: window out of bounds (offset = {offset}, len = {len}, array.len = {array_len})"
        );
        Self {
            array,
            offset,
            len,
            null_count: AtomicUsize::new(UNCACHED_NC),
        }
    }

    /// Construct a windowed view of `array[offset..offset+len)`, returning an error when
    /// the window is out of bounds.
    ///
    /// Any window over `Array::Null` is valid.
    ///
    /// # Errors
    /// Returns `MinarrowError::IndexError` if the window exceeds the array.
    pub fn try_new(array: Array, offset: usize, len: usize) -> Result<Self, MinarrowError> {
        let array_len = array.len();
        let in_bounds = offset.checked_add(len).is_some_and(|end| end <= array_len);
        if !in_bounds && !matches!(array, Array::Null) {
            return Err(MinarrowError::IndexError(format!(
                "view window (offset {offset}, len {len}) exceeds array length {array_len}"
            )));
        }
        Ok(Self {
            array,
            offset,
            len,
            null_count: AtomicUsize::new(UNCACHED_NC),
        })
    }

    /// Construct a windowed view, supplying a precomputed null count.
    #[inline]
    pub fn new_nc(array: Array, offset: usize, len: usize, null_count: usize) -> Self {
        // `Array::Null` has no length, and any window over it is valid
        let array_len = array.len();
        assert!(
            matches!(array, Array::Null) || (len <= array_len && offset <= array_len - len),
            "ArrayView: window out of bounds (offset = {offset}, len = {len}, array.len = {array_len})"
        );
        Self {
            array,
            offset,
            len,
            null_count: AtomicUsize::new(null_count), // Pre-initialize with the provided count
        }
    }

    /// Return the logical length of the view.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns true if the view is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// True when the view spans the entirety of its backing array
    /// (offset == 0 and length matches the underlying array length).
    /// When true, `to_array()` Arc-bumps the backing array directly with
    /// no buffer copy. When false the view is genuinely windowed and
    /// `to_array()` falls through to `slice_clone`, reallocating each
    /// buffer.
    #[inline]
    pub fn spans_backing(&self) -> bool {
        self.offset == 0 && self.len == self.array.len()
    }

    /// Returns the value at logical index `i` within the window, or `None` if out of bounds or null.
    #[inline]
    pub fn get<T: MaskedArray + 'static>(&self, i: usize) -> Option<T::CopyType<'_>> {
        if i >= self.len {
            return None;
        }
        self.array.inner::<T>().get(self.offset + i)
    }

    /// Performs a normalised equality check between two element positions,
    /// intended for cases where industry consistency trumps for e.g., standards
    /// such as IEEE. Examples include NaN equals NaN, -0.0 equals 0.0, and
    /// potentially other minor cases depending on the type variants. See
    /// documentation for each type variant for its stated semantics below.
    ///
    /// - Indices are logical positions within each view's window.
    /// - Null equals null.
    /// - Comparisons across different array variants return false.
    #[inline]
    pub fn value_eq(&self, i: usize, other: &ArrayV, j: usize) -> bool {
        self.array.value_eq(self.offset + i, &other.array, other.offset + j)
    }

    /// Hash the element at logical index `i` within the window into the
    /// provided hasher.
    ///
    /// Null elements hash a fixed dummy value. Floats hash every NaN bit
    /// pattern as one value and -0.0 as 0.0 so values that compare equal
    /// under `value_eq` also hash equal.
    #[cfg(feature = "hash")]
    #[inline]
    pub fn hash_element_at<H: std::hash::Hasher>(&self, i: usize, state: &mut H) {
        self.array.hash_element_at(self.offset + i, state)
    }

    /// Returns the value at logical index `i` within the window (unchecked).
    ///
    /// # Safety
    /// `i` must be less than the view's logical length. No bounds check is performed.
    /// Exercise caution as an incorrect `i` can read into a separate window on the same array.
    #[inline]
    pub unsafe fn get_unchecked<T: MaskedArray + 'static>(
        &self,
        i: usize,
    ) -> Option<T::CopyType<'_>> {
        unsafe { self.array.inner::<T>().get_unchecked(self.offset + i) }
    }

    /// Returns the f64 value at logical index `i` within the window, or `None` if out of bounds, null or non-numeric.
    #[inline]
    pub fn get_f64(&self, i: usize) -> Option<f64> {
        if i >= self.len {
            return None;
        }
        let idx = self.offset + i;
        match &self.array {
            Array::NumericArray(n) => match n {
                NumericArray::Float64(a) => a.get(idx),
                NumericArray::Float32(a) => a.get(idx).map(|v| v as f64),
                NumericArray::Int32(a) => a.get(idx).map(|v| v as f64),
                NumericArray::Int64(a) => a.get(idx).map(|v| v as f64),
                NumericArray::UInt32(a) => a.get(idx).map(|v| v as f64),
                NumericArray::UInt64(a) => a.get(idx).map(|v| v as f64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int8(a) => a.get(idx).map(|v| v as f64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int16(a) => a.get(idx).map(|v| v as f64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt8(a) => a.get(idx).map(|v| v as f64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt16(a) => a.get(idx).map(|v| v as f64),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal32(a) => a.get(idx).map(|v| v as f64),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal64(a) => a.get(idx).map(|v| v as f64),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal128(a) => a.get(idx).map(|v| v as f64),
                NumericArray::Null => None,
            },
            _ => None,
        }
    }

    /// Returns the f32 value at logical index `i` within the window, or `None` if out of bounds, null or non-numeric.
    #[inline]
    pub fn get_f32(&self, i: usize) -> Option<f32> {
        if i >= self.len {
            return None;
        }
        let idx = self.offset + i;
        match &self.array {
            Array::NumericArray(n) => match n {
                NumericArray::Float32(a) => a.get(idx),
                NumericArray::Float64(a) => a.get(idx).map(|v| v as f32),
                NumericArray::Int32(a) => a.get(idx).map(|v| v as f32),
                NumericArray::Int64(a) => a.get(idx).map(|v| v as f32),
                NumericArray::UInt32(a) => a.get(idx).map(|v| v as f32),
                NumericArray::UInt64(a) => a.get(idx).map(|v| v as f32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int8(a) => a.get(idx).map(|v| v as f32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int16(a) => a.get(idx).map(|v| v as f32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt8(a) => a.get(idx).map(|v| v as f32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt16(a) => a.get(idx).map(|v| v as f32),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal32(a) => a.get(idx).map(|v| v as f32),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal64(a) => a.get(idx).map(|v| v as f32),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal128(a) => a.get(idx).map(|v| v as f32),
                NumericArray::Null => None,
            },
            _ => None,
        }
    }

    /// Returns the i64 value at logical index `i` within the window, or `None` if out of bounds, null or non-numeric.
    #[inline]
    pub fn get_i64(&self, i: usize) -> Option<i64> {
        if i >= self.len {
            return None;
        }
        let idx = self.offset + i;
        match &self.array {
            Array::NumericArray(n) => match n {
                NumericArray::Int64(a) => a.get(idx),
                NumericArray::Int32(a) => a.get(idx).map(|v| v as i64),
                NumericArray::UInt32(a) => a.get(idx).map(|v| v as i64),
                NumericArray::UInt64(a) => a.get(idx).map(|v| v as i64),
                NumericArray::Float64(a) => a.get(idx).map(|v| v as i64),
                NumericArray::Float32(a) => a.get(idx).map(|v| v as i64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int8(a) => a.get(idx).map(|v| v as i64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int16(a) => a.get(idx).map(|v| v as i64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt8(a) => a.get(idx).map(|v| v as i64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt16(a) => a.get(idx).map(|v| v as i64),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal32(a) => a.get(idx).map(|v| v as i64),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal64(a) => a.get(idx).map(|v| v as i64),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal128(a) => a.get(idx).map(|v| v as i64),
                NumericArray::Null => None,
            },
            #[cfg(feature = "datetime")]
            Array::TemporalArray(t) => match t {
                TemporalArray::Datetime64(a) => a.get(idx),
                TemporalArray::Datetime32(a) => a.get(idx).map(|v| v as i64),
                TemporalArray::Null => None,
            },
            _ => None,
        }
    }

    /// Returns the i32 value at logical index `i` within the window, or `None` if out of bounds, null or non-numeric.
    #[inline]
    pub fn get_i32(&self, i: usize) -> Option<i32> {
        if i >= self.len {
            return None;
        }
        let idx = self.offset + i;
        match &self.array {
            Array::NumericArray(n) => match n {
                NumericArray::Int32(a) => a.get(idx),
                NumericArray::Int64(a) => a.get(idx).map(|v| v as i32),
                NumericArray::UInt32(a) => a.get(idx).map(|v| v as i32),
                NumericArray::UInt64(a) => a.get(idx).map(|v| v as i32),
                NumericArray::Float32(a) => a.get(idx).map(|v| v as i32),
                NumericArray::Float64(a) => a.get(idx).map(|v| v as i32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int8(a) => a.get(idx).map(|v| v as i32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int16(a) => a.get(idx).map(|v| v as i32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt8(a) => a.get(idx).map(|v| v as i32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt16(a) => a.get(idx).map(|v| v as i32),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal32(a) => a.get(idx).map(|v| v as i32),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal64(a) => a.get(idx).map(|v| v as i32),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal128(a) => a.get(idx).map(|v| v as i32),
                NumericArray::Null => None,
            },
            #[cfg(feature = "datetime")]
            Array::TemporalArray(t) => match t {
                TemporalArray::Datetime32(a) => a.get(idx),
                TemporalArray::Datetime64(a) => a.get(idx).map(|v| v as i32),
                TemporalArray::Null => None,
            },
            _ => None,
        }
    }

    /// Returns the u64 value at logical index `i` within the window, or `None` if out of bounds, null or non-numeric.
    #[inline]
    pub fn get_u64(&self, i: usize) -> Option<u64> {
        if i >= self.len {
            return None;
        }
        let idx = self.offset + i;
        match &self.array {
            Array::NumericArray(n) => match n {
                NumericArray::UInt64(a) => a.get(idx),
                NumericArray::UInt32(a) => a.get(idx).map(|v| v as u64),
                NumericArray::Int32(a) => a.get(idx).map(|v| v as u64),
                NumericArray::Int64(a) => a.get(idx).map(|v| v as u64),
                NumericArray::Float32(a) => a.get(idx).map(|v| v as u64),
                NumericArray::Float64(a) => a.get(idx).map(|v| v as u64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int8(a) => a.get(idx).map(|v| v as u64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int16(a) => a.get(idx).map(|v| v as u64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt8(a) => a.get(idx).map(|v| v as u64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt16(a) => a.get(idx).map(|v| v as u64),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal32(a) => a.get(idx).map(|v| v as u64),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal64(a) => a.get(idx).map(|v| v as u64),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal128(a) => a.get(idx).map(|v| v as u64),
                NumericArray::Null => None,
            },
            _ => None,
        }
    }

    /// Returns the u32 value at logical index `i` within the window, or `None` if out of bounds, null or non-numeric.
    #[inline]
    pub fn get_u32(&self, i: usize) -> Option<u32> {
        if i >= self.len {
            return None;
        }
        let idx = self.offset + i;
        match &self.array {
            Array::NumericArray(n) => match n {
                NumericArray::UInt32(a) => a.get(idx),
                NumericArray::UInt64(a) => a.get(idx).map(|v| v as u32),
                NumericArray::Int32(a) => a.get(idx).map(|v| v as u32),
                NumericArray::Int64(a) => a.get(idx).map(|v| v as u32),
                NumericArray::Float32(a) => a.get(idx).map(|v| v as u32),
                NumericArray::Float64(a) => a.get(idx).map(|v| v as u32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int8(a) => a.get(idx).map(|v| v as u32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int16(a) => a.get(idx).map(|v| v as u32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt8(a) => a.get(idx).map(|v| v as u32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt16(a) => a.get(idx).map(|v| v as u32),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal32(a) => a.get(idx).map(|v| v as u32),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal64(a) => a.get(idx).map(|v| v as u32),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal128(a) => a.get(idx).map(|v| v as u32),
                NumericArray::Null => None,
            },
            _ => None,
        }
    }

    /// Returns the bool value at logical index `i` within the window, or `None` if out of bounds, null or non-boolean.
    #[inline]
    pub fn get_bool(&self, i: usize) -> Option<bool> {
        if i >= self.len {
            return None;
        }
        match &self.array {
            Array::BooleanArray(a) => a.get(self.offset + i),
            _ => None,
        }
    }

    /// Returns the f64 value at logical index `i`, skipping the view bounds check.
    ///
    /// # Safety
    /// The caller must guarantee `i < self.len()`.
    /// Exercise caution as an incorrect `i` can read into a separate window on the same array.
    #[inline]
    pub unsafe fn get_f64_unchecked(&self, i: usize) -> Option<f64> {
        let idx = self.offset + i;
        match &self.array {
            Array::NumericArray(n) => match n {
                NumericArray::Float64(a) => unsafe { a.get_unchecked(idx) },
                NumericArray::Float32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f64),
                NumericArray::Int32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f64),
                NumericArray::Int64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f64),
                NumericArray::UInt32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f64),
                NumericArray::UInt64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int8(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int16(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt8(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt16(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f64),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f64),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f64),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal128(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f64),
                NumericArray::Null => None,
            },
            _ => None,
        }
    }

    /// Returns the f32 value at logical index `i`, skipping the view bounds check.
    ///
    /// # Safety
    /// The caller must guarantee `i < self.len()`.
    /// Exercise caution as an incorrect `i` can read into a separate window on the same array.
    #[inline]
    pub unsafe fn get_f32_unchecked(&self, i: usize) -> Option<f32> {
        let idx = self.offset + i;
        match &self.array {
            Array::NumericArray(n) => match n {
                NumericArray::Float32(a) => unsafe { a.get_unchecked(idx) },
                NumericArray::Float64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f32),
                NumericArray::Int32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f32),
                NumericArray::Int64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f32),
                NumericArray::UInt32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f32),
                NumericArray::UInt64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int8(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int16(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt8(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt16(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f32),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f32),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f32),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal128(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as f32),
                NumericArray::Null => None,
            },
            _ => None,
        }
    }

    /// Returns the i64 value at logical index `i`, skipping the view bounds check.
    ///
    /// # Safety
    /// The caller must guarantee `i < self.len()`.
    /// Exercise caution as an incorrect `i` can read into a separate window on the same array.
    #[inline]
    pub unsafe fn get_i64_unchecked(&self, i: usize) -> Option<i64> {
        let idx = self.offset + i;
        match &self.array {
            Array::NumericArray(n) => match n {
                NumericArray::Int64(a) => unsafe { a.get_unchecked(idx) },
                NumericArray::Int32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i64),
                NumericArray::UInt32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i64),
                NumericArray::UInt64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i64),
                NumericArray::Float64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i64),
                NumericArray::Float32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int8(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int16(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt8(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt16(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i64),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i64),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i64),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal128(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i64),
                NumericArray::Null => None,
            },
            #[cfg(feature = "datetime")]
            Array::TemporalArray(t) => match t {
                TemporalArray::Datetime64(a) => unsafe { a.get_unchecked(idx) },
                TemporalArray::Datetime32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i64),
                TemporalArray::Null => None,
            },
            _ => None,
        }
    }

    /// Returns the i32 value at logical index `i`, skipping the view bounds check.
    ///
    /// # Safety
    /// The caller must guarantee `i < self.len()`.
    /// Exercise caution as an incorrect `i` can read into a separate window on the same array.
    #[inline]
    pub unsafe fn get_i32_unchecked(&self, i: usize) -> Option<i32> {
        let idx = self.offset + i;
        match &self.array {
            Array::NumericArray(n) => match n {
                NumericArray::Int32(a) => unsafe { a.get_unchecked(idx) },
                NumericArray::Int64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i32),
                NumericArray::UInt32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i32),
                NumericArray::UInt64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i32),
                NumericArray::Float32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i32),
                NumericArray::Float64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int8(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int16(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt8(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt16(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i32),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i32),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i32),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal128(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i32),
                NumericArray::Null => None,
            },
            #[cfg(feature = "datetime")]
            Array::TemporalArray(t) => match t {
                TemporalArray::Datetime32(a) => unsafe { a.get_unchecked(idx) },
                TemporalArray::Datetime64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as i32),
                TemporalArray::Null => None,
            },
            _ => None,
        }
    }

    /// Returns the u64 value at logical index `i`, skipping the view bounds check.
    ///
    /// # Safety
    /// The caller must guarantee `i < self.len()`.
    /// Exercise caution as an incorrect `i` can read into a separate window on the same array.
    #[inline]
    pub unsafe fn get_u64_unchecked(&self, i: usize) -> Option<u64> {
        let idx = self.offset + i;
        match &self.array {
            Array::NumericArray(n) => match n {
                NumericArray::UInt64(a) => unsafe { a.get_unchecked(idx) },
                NumericArray::UInt32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u64),
                NumericArray::Int32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u64),
                NumericArray::Int64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u64),
                NumericArray::Float32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u64),
                NumericArray::Float64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int8(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int16(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt8(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u64),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt16(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u64),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u64),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u64),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal128(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u64),
                NumericArray::Null => None,
            },
            _ => None,
        }
    }

    /// Returns the u32 value at logical index `i`, skipping the view bounds check.
    ///
    /// # Safety
    /// The caller must guarantee `i < self.len()`.
    /// Exercise caution as an incorrect `i` can read into a separate window on the same array.
    #[inline]
    pub unsafe fn get_u32_unchecked(&self, i: usize) -> Option<u32> {
        let idx = self.offset + i;
        match &self.array {
            Array::NumericArray(n) => match n {
                NumericArray::UInt32(a) => unsafe { a.get_unchecked(idx) },
                NumericArray::UInt64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u32),
                NumericArray::Int32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u32),
                NumericArray::Int64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u32),
                NumericArray::Float32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u32),
                NumericArray::Float64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int8(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int16(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt8(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u32),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt16(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u32),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal32(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u32),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal64(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u32),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal128(a) => unsafe { a.get_unchecked(idx) }.map(|v| v as u32),
                NumericArray::Null => None,
            },
            _ => None,
        }
    }

    /// Returns the bool value at logical index `i`, skipping the view bounds check.
    ///
    /// # Safety
    /// The caller must guarantee `i < self.len()`.
    /// Exercise caution as an incorrect `i` can read into a separate window on the same array.
    #[inline]
    pub unsafe fn get_bool_unchecked(&self, i: usize) -> Option<bool> {
        match &self.array {
            Array::BooleanArray(a) => unsafe { a.get_unchecked(self.offset + i) },
            _ => None,
        }
    }

    /// Returns the string value at logical index `i` within the window, or `None` if out of bounds or null.
    #[inline]
    pub fn get_str(&self, i: usize) -> Option<&str> {
        if i >= self.len {
            return None;
        }

        match &self.array {
            Array::TextArray(TextArray::String32(arr)) => arr.get_str(self.offset + i),
            #[cfg(feature = "large_string")]
            Array::TextArray(TextArray::String64(arr)) => arr.get_str(self.offset + i),
            #[cfg(feature = "default_categorical_8")]
            Array::TextArray(TextArray::Categorical8(arr)) => arr.get_str(self.offset + i),
            #[cfg(feature = "extended_categorical")]
            Array::TextArray(TextArray::Categorical16(arr)) => arr.get_str(self.offset + i),
            Array::TextArray(TextArray::Categorical32(arr)) => arr.get_str(self.offset + i),
            #[cfg(feature = "extended_categorical")]
            Array::TextArray(TextArray::Categorical64(arr)) => arr.get_str(self.offset + i),
            _ => None,
        }
    }

    /// Returns the string value at logical index `i` within the window.
    ///
    /// # Safety
    /// The caller must guarantee `i < self.len()`.
    /// Exercise caution as an incorrect `i` can read into a separate window on the same array.
    #[inline]
    pub unsafe fn get_str_unchecked(&self, i: usize) -> Option<&str> {
        match &self.array {
            Array::TextArray(TextArray::String32(arr)) => {
                if arr.is_null(self.offset + i) {
                    None
                } else {
                    Some(unsafe { arr.get_str_unchecked(self.offset + i) })
                }
            }
            #[cfg(feature = "large_string")]
            Array::TextArray(TextArray::String64(arr)) => {
                if arr.is_null(self.offset + i) {
                    None
                } else {
                    Some(unsafe { arr.get_str_unchecked(self.offset + i) })
                }
            }
            #[cfg(feature = "default_categorical_8")]
            Array::TextArray(TextArray::Categorical8(arr)) => {
                if arr.is_null(self.offset + i) {
                    None
                } else {
                    Some(unsafe { arr.get_str_unchecked(self.offset + i) })
                }
            }
            #[cfg(feature = "extended_categorical")]
            Array::TextArray(TextArray::Categorical16(arr)) => {
                if arr.is_null(self.offset + i) {
                    None
                } else {
                    Some(unsafe { arr.get_str_unchecked(self.offset + i) })
                }
            }
            Array::TextArray(TextArray::Categorical32(arr)) => {
                if arr.is_null(self.offset + i) {
                    None
                } else {
                    Some(unsafe { arr.get_str_unchecked(self.offset + i) })
                }
            }
            #[cfg(feature = "extended_categorical")]
            Array::TextArray(TextArray::Categorical64(arr)) => {
                if arr.is_null(self.offset + i) {
                    None
                } else {
                    Some(unsafe { arr.get_str_unchecked(self.offset + i) })
                }
            }
            _ => None,
        }
    }

    /// Returns the value at logical index `i` within the window as display text,
    /// or `"null"` if null.
    ///
    /// Delegates to `Array::value_to_string` with the view's offset applied.
    #[inline]
    pub(crate) fn value_to_string(&self, i: usize) -> String {
        self.array.value_to_string(self.offset + i)
    }

    /// Returns the value at logical index `i` as a `Scalar`, respecting nulls.
    ///
    /// Delegates to `Array::get_scalar` with the view's offset applied.
    #[cfg(feature = "scalar_type")]
    #[inline]
    pub fn get_scalar(&self, i: usize) -> Option<crate::Scalar> {
        if i >= self.len {
            return None;
        }
        self.array.get_scalar(self.offset + i)
    }

    /// Returns a new window view into a sub-range of this view.
    #[inline]
    pub fn slice(&self, offset: usize, len: usize) -> Self {
        assert!(
            offset.checked_add(len).is_some_and(|end| end <= self.len),
            "ArrayView::slice: out of bounds"
        );
        Self {
            array: self.array.clone(), // arc clone
            offset: self.offset + offset,
            len,
            null_count: AtomicUsize::new(UNCACHED_NC),
        }
    }

    /// Materialises the view window as an `Array`.
    ///
    /// - A view that covers the whole backing array returns a clone with no
    ///   data copy.
    /// - A view over shared buffers returns a zero-copy window over the same
    ///   allocation, which joins with consecutive windows through
    ///   [`Array::adjacent_window`]. A null mask that starts within a byte is
    ///   copied.
    /// - Any other view is copied through `slice_clone`.
    #[inline]
    pub fn to_array(&self) -> Array {
        if self.offset == 0 && self.len == self.array.len() {
            return self.array.clone();
        }
        self.array
            .shared_window(self.offset, self.len)
            .unwrap_or_else(|| self.array.slice_clone(self.offset, self.len))
    }

    /// Extract array data as `Vec64<T>`, casting numeric values if necessary.
    ///
    /// - If array type matches T exactly, copies the slice directly
    /// - If array is a different numeric type, casts each element via `NumCast`
    /// - Returns error if array type is not numeric or nulls are present
    ///
    /// # Example
    /// ```ignore
    /// let av = ArrayV::from(Array::from_float64(...));
    /// let floats: Vec64<f64> = av.to_typed_vec::<f64>()?;
    /// ```
    pub fn to_typed_vec<T: crate::Numeric>(
        &self,
    ) -> Result<crate::Vec64<T>, crate::enums::error::KernelError> {
        use crate::enums::error::KernelError;
        use crate::{NumericArray, Vec64};
        use num_traits::NumCast;

        let offset = self.offset;
        let len = self.len;

        macro_rules! cast_slice {
            ($arr:expr) => {{
                let slice = &$arr.data.as_slice()[offset..offset + len];
                slice
                    .iter()
                    .map(|&v| {
                        NumCast::from(v).ok_or_else(|| {
                            KernelError::UnsupportedType("numeric cast failed".into())
                        })
                    })
                    .collect::<Result<Vec64<T>, _>>()
            }};
        }

        match &self.array {
            Array::NumericArray(num) => match num {
                NumericArray::Int32(a) => cast_slice!(a),
                NumericArray::Int64(a) => cast_slice!(a),
                NumericArray::UInt32(a) => cast_slice!(a),
                NumericArray::UInt64(a) => cast_slice!(a),
                NumericArray::Float32(a) => cast_slice!(a),
                NumericArray::Float64(a) => cast_slice!(a),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int8(a) => cast_slice!(a),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int16(a) => cast_slice!(a),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt8(a) => cast_slice!(a),
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt16(a) => cast_slice!(a),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal32(a) => cast_slice!(a),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal64(a) => cast_slice!(a),
                #[cfg(feature = "decimal")]
                NumericArray::Decimal128(a) => cast_slice!(a),
                NumericArray::Null => {
                    Err(KernelError::UnsupportedType("null numeric array".into()))
                }
            },
            Array::BooleanArray(a) => {
                // Convert bools to numeric: true=1, false=0
                (0..len)
                    .map(|i| {
                        let v = a.get(offset + i).unwrap_or(false);
                        NumCast::from(if v { 1u8 } else { 0u8 }).ok_or_else(|| {
                            KernelError::UnsupportedType("bool to numeric cast failed".into())
                        })
                    })
                    .collect::<Result<Vec64<T>, _>>()
            }
            _ => Err(KernelError::UnsupportedType(
                "to_typed_vec requires a numeric array".into(),
            )),
        }
    }

    /// Gather specific indices from this view into a new materialised Array.
    /// Indices are relative to this view's window and must lie within it.
    ///
    /// The array variant is matched once for the whole gather, so each
    /// element costs one indexed copy from the typed buffer rather than a
    /// per-element downcast and null test. The output carries a null mask
    /// only when the source does, with each gathered position's bit read
    /// from the source mask. The value under a null position is
    /// unspecified, matching the mask-driven gathers.
    ///
    /// Categorical outputs keep the source's dictionary and codes under
    /// `shared_dict`. Otherwise, their dictionary is reduced to the gathered
    /// values, in the same way as
    /// [`CategoricalArray::compact_dict`](crate::CategoricalArray::compact_dict).
    #[cfg(feature = "select")]
    pub fn gather_indices(&self, indices: &[usize]) -> Array {
        use crate::{
            BooleanArray, CategoricalArray, FloatArray, IntegerArray, NumericArray, StringArray,
            TextArray, Vec64,
        };
        #[cfg(feature = "datetime")]
        use crate::{DatetimeArray, TemporalArray};

        // Gathers a primitive-typed window into (Vec64<T>, Option<Bitmask>)
        // with one indexed copy per element, the read a stride ahead
        // prefetched, and null bits read from the source mask at each
        // gathered position.
        macro_rules! gather_idx_prim {
            ($self_:expr, $arr:expr, $indices:expr, $T:ty) => {{
                let offset = $self_.offset;
                let view_len = $self_.len();
                let data = &$arr.data.as_slice()[offset..offset + view_len];
                let src_mask = $arr.null_mask.as_ref();
                let mut out = Vec64::<$T>::with_capacity($indices.len());
                for (i, &idx) in $indices.iter().enumerate() {
                    if let Some(&ahead) = $indices.get(i + PREFETCH_AHEAD) {
                        // wrapping_add keeps a contract-violating index
                        // defined here, and the hint itself cannot fault.
                        prefetch_read(data.as_ptr().wrapping_add(ahead));
                    }
                    debug_assert!(idx < data.len(), "gather index outside the window");
                    // Safety: the window contract puts every index inside
                    // `data`, asserted above in debug builds.
                    out.push(unsafe { *data.get_unchecked(idx) });
                }
                let out_mask = src_mask.map(|sm| {
                    let mut m = Bitmask::new_set_all($indices.len(), true);
                    for (i, &idx) in $indices.iter().enumerate() {
                        // Safety: the value loop's contract puts every index
                        // inside the window, the mask spans the backing
                        // array, and `i` counts within the output mask's
                        // own length.
                        unsafe {
                            if !sm.get_unchecked(offset + idx) {
                                m.set_unchecked(i, false);
                            }
                        }
                    }
                    m
                });
                (out, out_mask)
            }};
        }

        // Gathers a categorical window's codes through `gather_idx_prim`. The
        // output keeps the source's dictionary under `shared_dict`, and
        // otherwise reduces its dictionary to the gathered values through
        // `compact_codes`.
        macro_rules! gather_idx_cat {
            ($self_:expr, $arr:expr, $indices:expr, $T:ty, $from:path) => {{
                let (data, null_mask) = gather_idx_prim!($self_, $arr, $indices, $T);
                #[cfg(feature = "shared_dict")]
                let array = CategoricalArray::new_existing_dict(data, $arr.dictionary.clone(), null_mask);
                #[cfg(not(feature = "shared_dict"))]
                let array = {
                    let mut data = data;
                    let values = compact_codes(&mut data, null_mask.as_ref(), $arr.unique_values());
                    CategoricalArray::from_parts(data, values, null_mask)
                };
                $from(array)
            }};
        }

        // Gathers a string-family window through `get_str`, recording null
        // positions to restore after construction.
        macro_rules! gather_idx_str {
            ($self_:expr, $indices:expr, $ArrTy:ty, $from:path) => {{
                let mut values: Vec<&str> = Vec::with_capacity($indices.len());
                let mut null_at: Vec<usize> = Vec::new();
                for &idx in $indices {
                    match $self_.get_str(idx) {
                        Some(v) => values.push(v),
                        None => {
                            null_at.push(values.len());
                            values.push("");
                        }
                    }
                }
                let mut new_arr = <$ArrTy>::from_vec(values, None);
                for &i in &null_at {
                    new_arr.set_null(i);
                }
                $from(new_arr)
            }};
        }

        match &self.array {
            Array::Null => Array::Null,
            Array::NumericArray(num_arr) => match num_arr {
                NumericArray::Int32(arr) => {
                    let (d, m) = gather_idx_prim!(self, arr, indices, i32);
                    Array::from_int32(IntegerArray::new(d, m))
                }
                NumericArray::Int64(arr) => {
                    let (d, m) = gather_idx_prim!(self, arr, indices, i64);
                    Array::from_int64(IntegerArray::new(d, m))
                }
                NumericArray::Float32(arr) => {
                    let (d, m) = gather_idx_prim!(self, arr, indices, f32);
                    Array::from_float32(FloatArray::new(d, m))
                }
                NumericArray::Float64(arr) => {
                    let (d, m) = gather_idx_prim!(self, arr, indices, f64);
                    Array::from_float64(FloatArray::new(d, m))
                }
                NumericArray::UInt32(arr) => {
                    let (d, m) = gather_idx_prim!(self, arr, indices, u32);
                    Array::from_uint32(IntegerArray::new(d, m))
                }
                NumericArray::UInt64(arr) => {
                    let (d, m) = gather_idx_prim!(self, arr, indices, u64);
                    Array::from_uint64(IntegerArray::new(d, m))
                }
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int8(arr) => {
                    let (d, m) = gather_idx_prim!(self, arr, indices, i8);
                    Array::from_int8(IntegerArray::new(d, m))
                }
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int16(arr) => {
                    let (d, m) = gather_idx_prim!(self, arr, indices, i16);
                    Array::from_int16(IntegerArray::new(d, m))
                }
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt8(arr) => {
                    let (d, m) = gather_idx_prim!(self, arr, indices, u8);
                    Array::from_uint8(IntegerArray::new(d, m))
                }
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt16(arr) => {
                    let (d, m) = gather_idx_prim!(self, arr, indices, u16);
                    Array::from_uint16(IntegerArray::new(d, m))
                }
                #[cfg(feature = "decimal")]
                NumericArray::Decimal32(arr) => {
                    let (d, m) = gather_idx_prim!(self, arr, indices, i32);
                    Array::NumericArray(NumericArray::Decimal32(Arc::new(
                        crate::DecimalArray::new(d, m, arr.precision, arr.scale),
                    )))
                }
                #[cfg(feature = "decimal")]
                NumericArray::Decimal64(arr) => {
                    let (d, m) = gather_idx_prim!(self, arr, indices, i64);
                    Array::NumericArray(NumericArray::Decimal64(Arc::new(
                        crate::DecimalArray::new(d, m, arr.precision, arr.scale),
                    )))
                }
                #[cfg(feature = "decimal")]
                NumericArray::Decimal128(arr) => {
                    let (d, m) = gather_idx_prim!(self, arr, indices, i128);
                    Array::NumericArray(NumericArray::Decimal128(Arc::new(
                        crate::DecimalArray::new(d, m, arr.precision, arr.scale),
                    )))
                }
                NumericArray::Null => Array::Null,
            },
            Array::TextArray(text_arr) => match text_arr {
                TextArray::String32(_) => {
                    gather_idx_str!(self, indices, StringArray<u32>, Array::from_string32)
                }
                #[cfg(feature = "large_string")]
                TextArray::String64(_) => {
                    gather_idx_str!(self, indices, StringArray<u64>, Array::from_string64)
                }
                TextArray::Categorical32(arr) => {
                    gather_idx_cat!(self, arr, indices, u32, Array::from_categorical32)
                }
                #[cfg(feature = "default_categorical_8")]
                TextArray::Categorical8(arr) => {
                    gather_idx_cat!(self, arr, indices, u8, Array::from_categorical8)
                }
                #[cfg(feature = "extended_categorical")]
                TextArray::Categorical16(arr) => {
                    gather_idx_cat!(self, arr, indices, u16, Array::from_categorical16)
                }
                #[cfg(feature = "extended_categorical")]
                TextArray::Categorical64(arr) => {
                    gather_idx_cat!(self, arr, indices, u64, Array::from_categorical64)
                }
                TextArray::Null => Array::Null,
            },
            Array::BooleanArray(arr) => {
                let offset = self.offset;
                let src_mask = arr.null_mask.as_ref();
                // Both start at length zero - appends set the final length.
                let mut bits = Bitmask::new_set_all(0, false);
                let mut out_mask = src_mask.map(|_| Bitmask::new_set_all(0, false));
                for &idx in indices {
                    bits.extend_from_bitmask_range(&arr.data, offset + idx, 1);
                    if let (Some(om), Some(sm)) = (out_mask.as_mut(), src_mask) {
                        om.extend_from_bitmask_range(sm, offset + idx, 1);
                    }
                }
                Array::from_bool(BooleanArray::new(bits, out_mask))
            }
            #[cfg(feature = "datetime")]
            Array::TemporalArray(temp_arr) => match temp_arr {
                TemporalArray::Datetime32(arr) => {
                    let (d, m) = gather_idx_prim!(self, arr, indices, i32);
                    Array::from_datetime_i32(DatetimeArray::new(d, m, arr.dtype.clone()))
                }
                TemporalArray::Datetime64(arr) => {
                    let (d, m) = gather_idx_prim!(self, arr, indices, i64);
                    Array::from_datetime_i64(DatetimeArray::new(d, m, arr.dtype.clone()))
                }
                TemporalArray::Null => Array::Null,
            },
        }
    }

    /// Gather specific indices from this view with a pad sentinel:
    /// every index equal to `pad` produces a null at its output
    /// position, and every other index copies as
    /// [`gather_indices`](Self::gather_indices) does.
    ///
    /// This is the one-pass form of a padded gather. Callers such as the
    /// preserved-side joins otherwise gather through a placeholder index
    /// and clear the padded bits afterwards, which costs a second index
    /// buffer and a mask combine that this function does not.
    ///
    /// Categorical outputs keep the source's dictionary and codes under
    /// `shared_dict`. Otherwise, their dictionary is reduced to the gathered
    /// values, in the same way as
    /// [`CategoricalArray::compact_dict`](crate::CategoricalArray::compact_dict).
    #[cfg(feature = "select")]
    pub fn gather_indices_padded(&self, indices: &[usize], pad: usize) -> Array {
        use crate::{
            BooleanArray, CategoricalArray, FloatArray, IntegerArray, NumericArray, StringArray,
            TextArray, Vec64,
        };
        #[cfg(feature = "datetime")]
        use crate::{DatetimeArray, TemporalArray};

        // Gathers a primitive-typed window into (Vec64<T>, Bitmask), with
        // the pad sentinel clearing its output bit and contributing an
        // unspecified value, and the source mask's bit carrying through
        // at every real index.
        macro_rules! gather_pad_prim {
            ($self_:expr, $arr:expr, $indices:expr, $pad:expr, $T:ty) => {{
                let offset = $self_.offset;
                let view_len = $self_.len();
                let data = &$arr.data.as_slice()[offset..offset + view_len];
                let src_mask = $arr.null_mask.as_ref();
                let mut out = Vec64::<$T>::with_capacity($indices.len());
                let mut mask = Bitmask::new_set_all($indices.len(), true);
                for (i, &idx) in $indices.iter().enumerate() {
                    if let Some(&ahead) = $indices.get(i + PREFETCH_AHEAD) {
                        if ahead != $pad {
                            prefetch_read(data.as_ptr().wrapping_add(ahead));
                        }
                    }
                    if idx == $pad {
                        out.push(<$T>::default());
                        unsafe { mask.set_unchecked(i, false) };
                    } else {
                        debug_assert!(idx < data.len(), "gather index outside the window");
                        // Safety: the window contract puts every real index
                        // inside `data`, asserted above in debug builds, the
                        // mask spans the backing array, and `i` counts
                        // within the output mask's own length.
                        unsafe {
                            out.push(*data.get_unchecked(idx));
                            if let Some(sm) = src_mask {
                                if !sm.get_unchecked(offset + idx) {
                                    mask.set_unchecked(i, false);
                                }
                            }
                        }
                    }
                }
                (out, Some(mask))
            }};
        }

        // Gathers a categorical window's codes through `gather_pad_prim`. The
        // output keeps the source's dictionary under `shared_dict`, and
        // otherwise reduces its dictionary to the gathered values through
        // `compact_codes`.
        macro_rules! gather_pad_cat {
            ($self_:expr, $arr:expr, $indices:expr, $pad:expr, $T:ty, $from:path) => {{
                let (data, null_mask) = gather_pad_prim!($self_, $arr, $indices, $pad, $T);
                #[cfg(feature = "shared_dict")]
                let array = CategoricalArray::new_existing_dict(data, $arr.dictionary.clone(), null_mask);
                #[cfg(not(feature = "shared_dict"))]
                let array = {
                    let mut data = data;
                    let values = compact_codes(&mut data, null_mask.as_ref(), $arr.unique_values());
                    CategoricalArray::from_parts(data, values, null_mask)
                };
                $from(array)
            }};
        }

        // Gathers a string-family window through `get_str`, with the pad
        // sentinel recorded as a null position.
        macro_rules! gather_pad_str {
            ($self_:expr, $indices:expr, $pad:expr, $ArrTy:ty, $from:path) => {{
                let mut values: Vec<&str> = Vec::with_capacity($indices.len());
                let mut null_at: Vec<usize> = Vec::new();
                for &idx in $indices {
                    let val = if idx == $pad { None } else { $self_.get_str(idx) };
                    match val {
                        Some(v) => values.push(v),
                        None => {
                            null_at.push(values.len());
                            values.push("");
                        }
                    }
                }
                let mut new_arr = <$ArrTy>::from_vec(values, None);
                for &i in &null_at {
                    new_arr.set_null(i);
                }
                $from(new_arr)
            }};
        }

        match &self.array {
            Array::Null => Array::Null,
            Array::NumericArray(num_arr) => match num_arr {
                NumericArray::Int32(arr) => {
                    let (d, m) = gather_pad_prim!(self, arr, indices, pad, i32);
                    Array::from_int32(IntegerArray::new(d, m))
                }
                NumericArray::Int64(arr) => {
                    let (d, m) = gather_pad_prim!(self, arr, indices, pad, i64);
                    Array::from_int64(IntegerArray::new(d, m))
                }
                NumericArray::Float32(arr) => {
                    let (d, m) = gather_pad_prim!(self, arr, indices, pad, f32);
                    Array::from_float32(FloatArray::new(d, m))
                }
                NumericArray::Float64(arr) => {
                    let (d, m) = gather_pad_prim!(self, arr, indices, pad, f64);
                    Array::from_float64(FloatArray::new(d, m))
                }
                NumericArray::UInt32(arr) => {
                    let (d, m) = gather_pad_prim!(self, arr, indices, pad, u32);
                    Array::from_uint32(IntegerArray::new(d, m))
                }
                NumericArray::UInt64(arr) => {
                    let (d, m) = gather_pad_prim!(self, arr, indices, pad, u64);
                    Array::from_uint64(IntegerArray::new(d, m))
                }
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int8(arr) => {
                    let (d, m) = gather_pad_prim!(self, arr, indices, pad, i8);
                    Array::from_int8(IntegerArray::new(d, m))
                }
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int16(arr) => {
                    let (d, m) = gather_pad_prim!(self, arr, indices, pad, i16);
                    Array::from_int16(IntegerArray::new(d, m))
                }
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt8(arr) => {
                    let (d, m) = gather_pad_prim!(self, arr, indices, pad, u8);
                    Array::from_uint8(IntegerArray::new(d, m))
                }
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt16(arr) => {
                    let (d, m) = gather_pad_prim!(self, arr, indices, pad, u16);
                    Array::from_uint16(IntegerArray::new(d, m))
                }
                #[cfg(feature = "decimal")]
                NumericArray::Decimal32(arr) => {
                    let (d, m) = gather_pad_prim!(self, arr, indices, pad, i32);
                    Array::NumericArray(NumericArray::Decimal32(Arc::new(
                        crate::DecimalArray::new(d, m, arr.precision, arr.scale),
                    )))
                }
                #[cfg(feature = "decimal")]
                NumericArray::Decimal64(arr) => {
                    let (d, m) = gather_pad_prim!(self, arr, indices, pad, i64);
                    Array::NumericArray(NumericArray::Decimal64(Arc::new(
                        crate::DecimalArray::new(d, m, arr.precision, arr.scale),
                    )))
                }
                #[cfg(feature = "decimal")]
                NumericArray::Decimal128(arr) => {
                    let (d, m) = gather_pad_prim!(self, arr, indices, pad, i128);
                    Array::NumericArray(NumericArray::Decimal128(Arc::new(
                        crate::DecimalArray::new(d, m, arr.precision, arr.scale),
                    )))
                }
                NumericArray::Null => Array::Null,
            },
            Array::TextArray(text_arr) => match text_arr {
                TextArray::String32(_) => {
                    gather_pad_str!(self, indices, pad, StringArray<u32>, Array::from_string32)
                }
                #[cfg(feature = "large_string")]
                TextArray::String64(_) => {
                    gather_pad_str!(self, indices, pad, StringArray<u64>, Array::from_string64)
                }
                TextArray::Categorical32(arr) => {
                    gather_pad_cat!(self, arr, indices, pad, u32, Array::from_categorical32)
                }
                #[cfg(feature = "default_categorical_8")]
                TextArray::Categorical8(arr) => {
                    gather_pad_cat!(self, arr, indices, pad, u8, Array::from_categorical8)
                }
                #[cfg(feature = "extended_categorical")]
                TextArray::Categorical16(arr) => {
                    gather_pad_cat!(self, arr, indices, pad, u16, Array::from_categorical16)
                }
                #[cfg(feature = "extended_categorical")]
                TextArray::Categorical64(arr) => {
                    gather_pad_cat!(self, arr, indices, pad, u64, Array::from_categorical64)
                }
                TextArray::Null => Array::Null,
            },
            Array::BooleanArray(arr) => {
                let offset = self.offset;
                let src_mask = arr.null_mask.as_ref();
                // Both start at length zero - appends set the final length.
                let mut bits = Bitmask::new_set_all(0, false);
                let mut mask = Bitmask::new_set_all(0, false);
                for &idx in indices {
                    if idx == pad {
                        bits.push_bits(false, 1);
                        mask.push_bits(false, 1);
                    } else {
                        bits.extend_from_bitmask_range(&arr.data, offset + idx, 1);
                        match src_mask {
                            Some(sm) => mask.extend_from_bitmask_range(sm, offset + idx, 1),
                            None => mask.push_bits(true, 1),
                        }
                    }
                }
                Array::from_bool(BooleanArray::new(bits, Some(mask)))
            }
            #[cfg(feature = "datetime")]
            Array::TemporalArray(temp_arr) => match temp_arr {
                TemporalArray::Datetime32(arr) => {
                    let (d, m) = gather_pad_prim!(self, arr, indices, pad, i32);
                    Array::from_datetime_i32(DatetimeArray::new(d, m, arr.dtype.clone()))
                }
                TemporalArray::Datetime64(arr) => {
                    let (d, m) = gather_pad_prim!(self, arr, indices, pad, i64);
                    Array::from_datetime_i64(DatetimeArray::new(d, m, arr.dtype.clone()))
                }
                TemporalArray::Null => Array::Null,
            },
        }
    }

    /// Gather the elements at set mask bits from this view into a new materialised Array.
    ///
    /// The mask is relative to this view's window and must match its length. A set
    /// bit keeps the element at that position, so the selection stays bit-packed
    /// end to end with no index-list materialisation. The walk is word-based -
    /// zero words skip 64 elements at a time and fully-set words copy their whole
    /// run with one slice copy. Null mask bits carry through to gathered positions.
    ///
    /// Categorical outputs keep the source's dictionary and codes under
    /// `shared_dict`. Otherwise, their dictionary is reduced to the gathered
    /// values, in the same way as
    /// [`CategoricalArray::compact_dict`](crate::CategoricalArray::compact_dict).
    #[cfg(feature = "select")]
    pub fn gather_mask(&self, mask: &Bitmask) -> Array {
        use crate::{
            BooleanArray, CategoricalArray, FloatArray, IntegerArray, NumericArray, StringArray,
            Vec64,
        };
        #[cfg(feature = "datetime")]
        use crate::{DatetimeArray, TemporalArray};

        let len = self.len();
        assert_eq!(
            mask.len(),
            len,
            "ArrayV::gather_mask: mask length {} does not match view length {}",
            mask.len(),
            len
        );
        let kept = mask.count_ones();

        // Walks the selection mask one u64 word at a time. Zero words skip their
        // 64 positions, fully-set words run the `$run` block once for the whole
        // span, and partial words run the `$bit` block per set bit.
        macro_rules! walk_mask {
            ($mask:expr, $len:expr, |$base:ident, $n:ident| $run:block, |$idx:ident| $bit:block) => {{
                let bytes: &[u8] = $mask.bits.as_slice();
                let n_words = bytes.len().div_ceil(8);
                for w in 0..n_words {
                    let start = w * 8;
                    let end = (start + 8).min(bytes.len());
                    let mut buf = [0u8; 8];
                    buf[..end - start].copy_from_slice(&bytes[start..end]);
                    let word = u64::from_le_bytes(buf);
                    if word == 0 {
                        continue;
                    }
                    let $base = w * 64;
                    let $n = ($len - $base).min(64);
                    if word == u64::MAX && $n == 64 {
                        $run
                    } else {
                        let mut bits = word;
                        while bits != 0 {
                            let $idx = $base + bits.trailing_zeros() as usize;
                            if $idx >= $len {
                                break;
                            }
                            $bit
                            bits &= bits - 1;
                        }
                    }
                }
            }};
        }

        // Gathers a primitive-typed window into (Vec64<T>, Option<Bitmask>) with
        // run copies for fully-set words and null bits appended per kept span.
        macro_rules! gather_mask_prim {
            ($self_:expr, $arr:expr, $mask:expr, $kept:expr, $T:ty) => {{
                let offset = $self_.offset;
                let view_len = $self_.len();
                let data = &$arr.data.as_slice()[offset..offset + view_len];
                let src_mask = $arr.null_mask.as_ref();
                let mut out = Vec64::<$T>::with_capacity($kept);
                // Starts at length zero - appends from the walk set the final
                // length. `with_capacity` would set `len` to the bit count.
                let mut out_mask = src_mask.map(|_| Bitmask::new_set_all(0, false));
                walk_mask!(
                    $mask,
                    view_len,
                    |base, n| {
                        out.extend_from_slice(&data[base..base + n]);
                        if let (Some(om), Some(sm)) = (out_mask.as_mut(), src_mask) {
                            om.extend_from_bitmask_range(sm, offset + base, n);
                        }
                    },
                    |idx| {
                        debug_assert!(idx < data.len());
                        // Safety: the walk bounds `idx` by the window length.
                        out.push(unsafe { *data.get_unchecked(idx) });
                        if let (Some(om), Some(sm)) = (out_mask.as_mut(), src_mask) {
                            om.extend_from_bitmask_range(sm, offset + idx, 1);
                        }
                    }
                );
                (out, out_mask)
            }};
        }

        // Gathers a categorical window's codes through `gather_mask_prim`. The
        // output keeps the source's dictionary under `shared_dict`, and
        // otherwise reduces its dictionary to the gathered values through
        // `compact_codes`.
        macro_rules! gather_mask_cat {
            ($self_:expr, $arr:expr, $mask:expr, $kept:expr, $T:ty, $from:path) => {{
                let (data, null_mask) = gather_mask_prim!($self_, $arr, $mask, $kept, $T);
                #[cfg(feature = "shared_dict")]
                let array = CategoricalArray::new_existing_dict(data, $arr.dictionary.clone(), null_mask);
                #[cfg(not(feature = "shared_dict"))]
                let array = {
                    let mut data = data;
                    let values = compact_codes(&mut data, null_mask.as_ref(), $arr.unique_values());
                    CategoricalArray::from_parts(data, values, null_mask)
                };
                $from(array)
            }};
        }

        // Gathers a string-family window through `get_str`, recording null
        // positions to restore after construction. Zero words still skip.
        macro_rules! gather_mask_str {
            ($self_:expr, $mask:expr, $len:expr, $kept:expr, $ArrTy:ty, $from:path) => {{
                let mut values: Vec<&str> = Vec::with_capacity($kept);
                let mut null_at: Vec<usize> = Vec::new();
                walk_mask!(
                    $mask,
                    $len,
                    |base, n| {
                        for j in base..base + n {
                            match $self_.get_str(j) {
                                Some(v) => values.push(v),
                                None => {
                                    null_at.push(values.len());
                                    values.push("");
                                }
                            }
                        }
                    },
                    |idx| {
                        match $self_.get_str(idx) {
                            Some(v) => values.push(v),
                            None => {
                                null_at.push(values.len());
                                values.push("");
                            }
                        }
                    }
                );
                let mut new_arr = <$ArrTy>::from_vec(values, None);
                for &i in &null_at {
                    new_arr.set_null(i);
                }
                $from(new_arr)
            }};
        }

        match &self.array {
            Array::Null => Array::Null,
            Array::NumericArray(num_arr) => match num_arr {
                NumericArray::Int32(arr) => {
                    let (d, m) = gather_mask_prim!(self, arr, mask, kept, i32);
                    Array::from_int32(IntegerArray::new(d, m))
                }
                NumericArray::Int64(arr) => {
                    let (d, m) = gather_mask_prim!(self, arr, mask, kept, i64);
                    Array::from_int64(IntegerArray::new(d, m))
                }
                NumericArray::Float32(arr) => {
                    let (d, m) = gather_mask_prim!(self, arr, mask, kept, f32);
                    Array::from_float32(FloatArray::new(d, m))
                }
                NumericArray::Float64(arr) => {
                    let (d, m) = gather_mask_prim!(self, arr, mask, kept, f64);
                    Array::from_float64(FloatArray::new(d, m))
                }
                NumericArray::UInt32(arr) => {
                    let (d, m) = gather_mask_prim!(self, arr, mask, kept, u32);
                    Array::from_uint32(IntegerArray::new(d, m))
                }
                NumericArray::UInt64(arr) => {
                    let (d, m) = gather_mask_prim!(self, arr, mask, kept, u64);
                    Array::from_uint64(IntegerArray::new(d, m))
                }
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int8(arr) => {
                    let (d, m) = gather_mask_prim!(self, arr, mask, kept, i8);
                    Array::from_int8(IntegerArray::new(d, m))
                }
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::Int16(arr) => {
                    let (d, m) = gather_mask_prim!(self, arr, mask, kept, i16);
                    Array::from_int16(IntegerArray::new(d, m))
                }
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt8(arr) => {
                    let (d, m) = gather_mask_prim!(self, arr, mask, kept, u8);
                    Array::from_uint8(IntegerArray::new(d, m))
                }
                #[cfg(feature = "extended_numeric_types")]
                NumericArray::UInt16(arr) => {
                    let (d, m) = gather_mask_prim!(self, arr, mask, kept, u16);
                    Array::from_uint16(IntegerArray::new(d, m))
                }
                #[cfg(feature = "decimal")]
                NumericArray::Decimal32(arr) => {
                    let (d, m) = gather_mask_prim!(self, arr, mask, kept, i32);
                    Array::NumericArray(NumericArray::Decimal32(Arc::new(
                        crate::DecimalArray::new(d, m, arr.precision, arr.scale),
                    )))
                }
                #[cfg(feature = "decimal")]
                NumericArray::Decimal64(arr) => {
                    let (d, m) = gather_mask_prim!(self, arr, mask, kept, i64);
                    Array::NumericArray(NumericArray::Decimal64(Arc::new(
                        crate::DecimalArray::new(d, m, arr.precision, arr.scale),
                    )))
                }
                #[cfg(feature = "decimal")]
                NumericArray::Decimal128(arr) => {
                    let (d, m) = gather_mask_prim!(self, arr, mask, kept, i128);
                    Array::NumericArray(NumericArray::Decimal128(Arc::new(
                        crate::DecimalArray::new(d, m, arr.precision, arr.scale),
                    )))
                }
                NumericArray::Null => Array::Null,
            },
            Array::TextArray(text_arr) => match text_arr {
                TextArray::String32(_) => {
                    gather_mask_str!(self, mask, len, kept, StringArray<u32>, Array::from_string32)
                }
                #[cfg(feature = "large_string")]
                TextArray::String64(_) => {
                    gather_mask_str!(self, mask, len, kept, StringArray<u64>, Array::from_string64)
                }
                TextArray::Categorical32(arr) => {
                    gather_mask_cat!(self, arr, mask, kept, u32, Array::from_categorical32)
                }
                #[cfg(feature = "default_categorical_8")]
                TextArray::Categorical8(arr) => {
                    gather_mask_cat!(self, arr, mask, kept, u8, Array::from_categorical8)
                }
                #[cfg(feature = "extended_categorical")]
                TextArray::Categorical16(arr) => {
                    gather_mask_cat!(self, arr, mask, kept, u16, Array::from_categorical16)
                }
                #[cfg(feature = "extended_categorical")]
                TextArray::Categorical64(arr) => {
                    gather_mask_cat!(self, arr, mask, kept, u64, Array::from_categorical64)
                }
                TextArray::Null => Array::Null,
            },
            Array::BooleanArray(arr) => {
                let offset = self.offset;
                let src_mask = arr.null_mask.as_ref();
                // Both start at length zero - appends from the walk set the
                // final length. `with_capacity` would set `len` to the bit count.
                let mut bits = Bitmask::new_set_all(0, false);
                let mut out_mask = src_mask.map(|_| Bitmask::new_set_all(0, false));
                walk_mask!(
                    mask,
                    len,
                    |base, n| {
                        bits.extend_from_bitmask_range(&arr.data, offset + base, n);
                        if let (Some(om), Some(sm)) = (out_mask.as_mut(), src_mask) {
                            om.extend_from_bitmask_range(sm, offset + base, n);
                        }
                    },
                    |idx| {
                        bits.extend_from_bitmask_range(&arr.data, offset + idx, 1);
                        if let (Some(om), Some(sm)) = (out_mask.as_mut(), src_mask) {
                            om.extend_from_bitmask_range(sm, offset + idx, 1);
                        }
                    }
                );
                Array::from_bool(BooleanArray::new(bits, out_mask))
            }
            #[cfg(feature = "datetime")]
            Array::TemporalArray(temp_arr) => match temp_arr {
                TemporalArray::Datetime32(arr) => {
                    let (d, m) = gather_mask_prim!(self, arr, mask, kept, i32);
                    Array::from_datetime_i32(DatetimeArray::new(d, m, arr.dtype.clone()))
                }
                TemporalArray::Datetime64(arr) => {
                    let (d, m) = gather_mask_prim!(self, arr, mask, kept, i64);
                    Array::from_datetime_i64(DatetimeArray::new(d, m, arr.dtype.clone()))
                }
                TemporalArray::Null => Array::Null,
            },
        }
    }

    /// Returns a pointer and metadata for raw access
    ///
    /// This is not logical length - it is total raw bytes in the buffer,
    /// so for non-fixed width types such as bit-packed booleans
    /// or strings, please factor this in accordingly.
    #[inline]
    pub fn data_ptr_and_byte_len(&self) -> (*const u8, usize, usize) {
        let (ptr, _total_len, elem_size) = self.array.data_ptr_and_byte_len();
        let windowed_ptr = unsafe { ptr.add(self.offset * elem_size) };
        (windowed_ptr, self.len, elem_size)
    }

    /// Returns the exclusive end index of the window (relative to parent array).
    #[inline]
    pub fn end(&self) -> usize {
        self.offset + self.len
    }

    /// Returns one view spanning `self` followed by `other` when both view
    /// the same array and `other` starts where `self` ends.
    ///
    /// Consolidating consecutive windows avoids incurring a memory copy, as
    /// the joined view widens the range over the same array.
    pub fn adjacent_window(&self, other: &Self) -> Option<Self> {
        (self.array.ptr_eq(&other.array) && self.end() == other.offset)
            .then(|| ArrayV::new(self.array.clone(), self.offset, self.len + other.len))
    }

    /// Returns the underlying window as a tuple: (Array, offset, len).
    ///
    /// Note: This clones the Arc-wrapped Array.
    #[inline]
    pub fn as_tuple(&self) -> (Array, usize, usize) {
        (self.array.clone(), self.offset, self.len) // arc clone
    }

    /// Returns a reference tuple: (&Array, offset, len).
    ///
    /// This avoids cloning the Arc and returns a reference with a lifetime
    /// tied to this ArrayV.
    #[inline]
    pub fn as_tuple_ref(&self) -> (&Array, usize, usize) {
        (&self.array, self.offset, self.len)
    }

    /// Returns the null count in the window, caching the result after first calculation.
    #[inline]
    pub fn null_count(&self) -> usize {
        let cached = self.null_count.load(Ordering::Relaxed);
        if cached != UNCACHED_NC {
            return cached;
        }
        let count = match self.array.null_mask() {
            Some(mask) => mask.view(self.offset, self.len).count_zeros(),
            None => 0,
        };
        // Return the cached value when another thread has set one in the meantime.
        match self.null_count.compare_exchange(
            UNCACHED_NC,
            count,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => count,
            Err(cached) => cached,
        }
    }

    /// Returns true when the windowed view holds at least one null.
    ///
    /// Reads through `null_count`, so the cached value is trusted when set
    /// and the full popcount is only paid on the first call that observes
    /// this view.
    #[inline]
    pub fn has_nulls(&self) -> bool {
        self.null_count() > 0
    }

    /// Returns a windowed view over the underlying null mask, if any.
    #[inline]
    pub fn null_mask_view(&self) -> Option<BitmaskV<'_>> {
        self.array
            .null_mask()
            .map(|mask| mask.view(self.offset, self.len))
    }

    /// Set the cached null count (advanced use only).
    ///
    /// Returns Ok(()) if the value was set, or Err(count) if it was already initialized.
    /// This is thread-safe and can only succeed once per ArrayV instance.
    #[inline]
    pub fn set_null_count(&self, count: usize) -> Result<(), usize> {
        self.null_count
            .compare_exchange(UNCACHED_NC, count, Ordering::Relaxed, Ordering::Relaxed)
            .map(|_| ())
            .map_err(|_| count)
    }
}

/// Array -> ArrayView
///
/// Uses Offset 0 and length self.len()
impl From<Array> for ArrayV {
    fn from(array: Array) -> Self {
        let len = array.len();
        let null_count = array.null_count();
        ArrayV {
            array,
            offset: 0,
            len,
            null_count: null_count.into(),
        }
    }
}

/// ArrayView -> Array
///
/// Delegates to `to_array`, which Arc-bumps the underlying allocation when the
/// view spans its full backing array (offset = 0, len = array.len()) and only
/// reallocates via `slice_clone` for genuinely windowed views.
impl From<ArrayV> for Array {
    fn from(view: ArrayV) -> Self {
        view.to_array()
    }
}

/// FieldArray -> ArrayView
///
/// Takes self.array then offset 0, length self.len())
impl From<FieldArray> for ArrayV {
    fn from(field_array: FieldArray) -> Self {
        let len = field_array.len();
        let null_count = field_array.null_count();
        ArrayV {
            array: field_array.array,
            offset: 0,
            len,
            null_count: null_count.into(),
        }
    }
}

/// &FieldArray -> ArrayView
///
/// Arc bumps inner array with offset 0, length self.len().
impl From<&FieldArray> for ArrayV {
    fn from(field_array: &FieldArray) -> Self {
        let len = field_array.len();
        let null_count = field_array.null_count();
        ArrayV {
            array: field_array.array.clone(),
            offset: 0,
            len,
            null_count: null_count.into(),
        }
    }
}

/// NumericArrayView -> ArrayView
///
/// Converts by wrapping the inner NumericArray as Array::NumericArray.
#[cfg(feature = "views")]
impl From<crate::NumericArrayV> for ArrayV {
    fn from(view: crate::NumericArrayV) -> Self {
        let len = view.len();
        ArrayV::new(Array::NumericArray(view.array), view.offset, len)
    }
}

/// TextArrayView -> ArrayView
///
/// Converts by wrapping the inner TextArray as Array::TextArray.
#[cfg(feature = "views")]
impl From<crate::TextArrayV> for ArrayV {
    fn from(view: crate::TextArrayV) -> Self {
        let len = view.len();
        ArrayV::new(Array::TextArray(view.array), view.offset, len)
    }
}

/// TemporalArrayView -> ArrayView
///
/// Converts by wrapping the inner TemporalArray as Array::TemporalArray.
#[cfg(all(feature = "views", feature = "datetime"))]
impl From<crate::TemporalArrayV> for ArrayV {
    fn from(view: crate::TemporalArrayV) -> Self {
        let len = view.len();
        ArrayV::new(Array::TemporalArray(view.array), view.offset, len)
    }
}

/// BooleanArrayView -> ArrayView
///
/// Converts by wrapping the inner Arc<BooleanArray> as Array::BooleanArray.
#[cfg(feature = "views")]
impl From<crate::BooleanArrayV> for ArrayV {
    fn from(view: crate::BooleanArrayV) -> Self {
        let len = view.len();
        ArrayV::new(Array::BooleanArray(view.array), view.offset, len)
    }
}

/// Scalar -> ArrayView
///
/// Converts a Scalar to a length-1 ArrayV, enabling scalar broadcasting
/// in functions that accept `impl Into<ArrayV>`.
#[cfg(feature = "scalar_type")]
impl From<crate::Scalar> for ArrayV {
    fn from(scalar: crate::Scalar) -> Self {
        let array = scalar.array_from_value(1);
        ArrayV::new(array, 0, 1)
    }
}

// Primitive numerics -> ArrayView for a one-element window.
macro_rules! impl_numeric_to_array_view {
    ($($ty:ty),* $(,)?) => {
        $(
            impl From<$ty> for ArrayV {
                #[inline]
                fn from(v: $ty) -> Self {
                    ArrayV::new(Array::from(v), 0, 1)
                }
            }
        )*
    };
}

impl_numeric_to_array_view!(i32, i64, u32, u64, f32, f64);

// We do not implement `Index` as `ArrayView` cannot safely return
// a reference to an element.

/// Compares the data window only, which is the backing array, offset and
/// length. The cached null count is not part of equality, and identical
/// windows compare equal whether or not either has computed its null count.
impl PartialEq for ArrayV {
    fn eq(&self, other: &Self) -> bool {
        self.offset == other.offset && self.len == other.len && self.array == other.array
    }
}

impl Debug for ArrayV {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let cached_null_count = match self.null_count.load(Ordering::Relaxed) {
            UNCACHED_NC => None,
            count => Some(count),
        };
        f.debug_struct("ArrayView")
            .field("offset", &self.offset)
            .field("len", &self.len)
            .field("array", &self.array)
            .field("cached_null_count", &cached_null_count)
            .finish()
    }
}

impl Display for ArrayV {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let nulls = self.null_count();
        let head_len = preview_len(f, self.len, MAX_PREVIEW);

        writeln!(
            f,
            "ArrayView [{} values] (offset: {}, nulls: {})",
            self.len, self.offset, nulls
        )?;

        // Delegate to the inner array's Display by formatting a slice of it
        let sliced_array = self.array.slice_clone(self.offset, head_len);

        for line in nested_text(f, &sliced_array).lines() {
            writeln!(f, "  {line}")?;
        }

        if head_len < self.len {
            writeln!(f, "  ... ({} more rows)", self.len - head_len)?;
        }

        Ok(())
    }
}

impl Shape for ArrayV {
    fn shape(&self) -> ShapeDim {
        ShapeDim::Rank1(self.len())
    }
}

impl Concatenate for ArrayV {
    /// Concatenates two array views by materialising both to owned arrays,
    /// concatenating them, and wrapping the result back in a view.
    ///
    /// # Notes
    /// - Consecutive views of one array join through
    ///   [`adjacent_window`](ArrayV::adjacent_window) without copying.
    /// - Otherwise this operation copies data from both views to create owned arrays.
    /// - The resulting view has offset=0 and length equal to the combined length.
    fn concat(self, other: Self) -> Result<Self, MinarrowError> {
        if let Some(joined) = self.adjacent_window(&other) {
            return Ok(joined);
        }

        // Materialise both views to owned arrays
        let self_array = self.to_array();
        let other_array = other.to_array();

        // Concatenate the owned arrays
        let concatenated = self_array.concat(other_array)?;

        // Wrap the result in a new view
        Ok(ArrayV::from(concatenated))
    }
}

// ===== Selection Trait Implementation =====

#[cfg(feature = "select")]
impl RowSelection for ArrayV {
    type View = ArrayV;

    fn r<S: DataSelector>(&self, selection: S) -> ArrayV {
        if selection.is_contiguous() {
            let (start, len) = selection.resolve_range(self.len());
            if len == 0 {
                return ArrayV::new(self.array.clone(), self.offset, 0);
            }
            let new_offset = self.offset + start;
            ArrayV::new(self.array.clone(), new_offset, len)
        } else if let Some(positions) = selection.resolve_positions(self.len()) {
            ArrayV::new(self.gather_indices(&positions), 0, positions.len())
        } else {
            let mask = selection.resolve_mask(self.len());
            let gathered_array = self.gather_mask(&mask);
            ArrayV::new(gathered_array, 0, mask.count_ones())
        }
    }

    fn get_row_count(&self) -> usize {
        self.len
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{Array, Bitmask, Buffer, IntegerArray, NumericArray, SharedBuffer, Vec64, vec64};

    #[test]
    fn windows_over_null_arrays_are_valid() {
        let view = ArrayV::new(Array::Null, 2, 5);
        assert_eq!(view.len(), 5);
        let counted = ArrayV::new_nc(Array::Null, 0, 3, 3);
        assert_eq!(counted.len(), 3);
    }

    #[test]
    fn table_views_cover_null_columns() {
        use crate::{ArrowType, Field, FieldArray, Table, TableV, fa_i64};
        let table = Arc::new(Table::new(
            "with_null",
            Some(vec![
                fa_i64!("values", 1, 2, 3, 4),
                FieldArray::new(Field::new("empty", ArrowType::Null, true, None), Array::Null),
            ]),
        ));
        let view = TableV::from_arc_table(table, 1, 3);
        assert_eq!(view.len, 3);
    }

    #[test]
    fn test_array_view_basic_indexing_and_slice() {
        let mut arr = IntegerArray::<i32>::default();
        arr.push(11);
        arr.push(22);
        arr.push(33);
        arr.push(44);

        let array = Array::NumericArray(NumericArray::Int32(Arc::new(arr)));
        let view = ArrayV::new(array, 1, 2);

        // Basic indexing within window
        assert_eq!(view.len(), 2);
        assert_eq!(view.offset, 1);
        assert_eq!(view.get::<IntegerArray<i32>>(0), Some(22));
        assert_eq!(view.get::<IntegerArray<i32>>(1), Some(33));
        assert_eq!(view.get::<IntegerArray<i32>>(2), None);

        // Slicing the view produces the correct sub-window
        let sub = view.slice(1, 1);
        assert_eq!(sub.len(), 1);
        assert_eq!(sub.get::<IntegerArray<i32>>(0), Some(33));
        assert_eq!(sub.get::<IntegerArray<i32>>(1), None);
    }

    #[test]
    fn test_array_view_null_count_and_cache() {
        let mut arr = IntegerArray::<i32>::default();
        arr.push(1);
        arr.push(2);
        arr.push(3);
        arr.push(4);

        // Null mask: only index 2 is null
        let mut mask = Bitmask::new_set_all(4, true);
        mask.set(2, false);
        arr.null_mask = Some(mask);

        let array = Array::NumericArray(NumericArray::Int32(Arc::new(arr)));

        let view = ArrayV::new(array, 0, 4);
        assert_eq!(view.null_count(), 1, "Null count should detect one null");
        // Should use cached value next time
        assert_eq!(view.null_count(), 1);

        // Subwindow which excludes the null
        let view2 = view.slice(0, 2);
        assert_eq!(view2.null_count(), 0);
        // Subwindow which includes only the null
        let view3 = view.slice(2, 2);
        assert_eq!(view3.null_count(), 1);
    }

    #[test]
    fn test_array_view_with_supplied_null_count() {
        let mut arr = IntegerArray::<i32>::default();
        arr.push(5);
        arr.push(6);

        let array = Array::NumericArray(NumericArray::Int32(Arc::new(arr)));
        let view = ArrayV::new_nc(array, 0, 2, 99);
        // Should always report the supplied cached value
        assert_eq!(view.null_count(), 99);
        // Trying to set again should fail since it's already initialized
        assert!(view.set_null_count(101).is_err());
        // Still returns original value
        assert_eq!(view.null_count(), 99);
    }

    #[test]
    fn test_array_view_to_array_and_as_tuple() {
        let mut arr = IntegerArray::<i32>::default();
        for v in 10..20 {
            arr.push(v);
        }
        let array = Array::NumericArray(NumericArray::Int32(Arc::new(arr)));
        let view = ArrayV::new(array.clone(), 4, 3);
        let arr2 = view.to_array();
        // Copy should be [14, 15, 16]
        if let Array::NumericArray(NumericArray::Int32(a2)) = arr2 {
            assert_eq!(a2.data, vec64![14, 15, 16]);
        } else {
            panic!("Unexpected variant");
        }

        // as_tuple returns correct metadata
        let tup = view.as_tuple();
        assert_eq!(&tup.0, &array);
        assert_eq!(tup.1, 4);
        assert_eq!(tup.2, 3);
    }

    #[test]
    fn test_array_view_null_mask_view() {
        let mut arr = IntegerArray::<i32>::default();
        arr.push(2);
        arr.push(4);
        arr.push(6);

        let mut mask = Bitmask::new_set_all(3, true);
        mask.set(0, false);
        arr.null_mask = Some(mask);

        let array = Array::NumericArray(NumericArray::Int32(Arc::new(arr)));
        let view = ArrayV::new(array.clone(), 1, 2);
        let mask_view = view.null_mask_view().expect("Should have mask");
        assert_eq!(mask_view.len(), 2);
        // Should map to bits 1 and 2 of original mask
        assert!(mask_view.get(0));
        assert!(mask_view.get(1));
    }

    #[cfg(feature = "select")]
    #[test]
    fn test_gather_mask_multiword_i32() {
        // 200 elements exercise a fully-set word, a zero word, a partial word
        // and a tail word in one walk.
        let arr = IntegerArray::<i32>::from_slice(
            &(0..200).collect::<Vec<i32>>(),
        );
        let array = Array::from_int32(arr);
        let view = ArrayV::new(array, 0, 200);

        let mut mask = Bitmask::new_set_all(200, false);
        for i in 0..64 {
            mask.set(i, true); // word 0 fully set - run copy
        }
        // word 1 (64..128) stays zero - skipped
        for i in (128..192).step_by(2) {
            mask.set(i, true); // word 2 partial - bit walk
        }
        for i in 192..196 {
            mask.set(i, true); // tail word
        }

        let result = view.gather_mask(&mask);
        let Array::NumericArray(NumericArray::Int32(out)) = &result else {
            panic!("Expected Int32");
        };
        let mut expected: Vec<i32> = (0..64).collect();
        expected.extend((128..192).step_by(2));
        expected.extend(192..196);
        assert_eq!(out.data.as_slice(), expected.as_slice());
        assert!(out.null_mask.is_none());
    }

    #[cfg(feature = "select")]
    #[test]
    fn test_gather_mask_carries_nulls() {
        let mut arr = IntegerArray::<i32>::from_slice(&[10, 20, 30, 40, 50]);
        let mut nulls = Bitmask::new_set_all(5, true);
        nulls.set(2, false);
        arr.null_mask = Some(nulls);
        let view = ArrayV::new(Array::from_int32(arr), 0, 5);

        let mut mask = Bitmask::new_set_all(5, false);
        mask.set(1, true);
        mask.set(2, true);
        mask.set(4, true);

        let result = view.gather_mask(&mask);
        let Array::NumericArray(NumericArray::Int32(out)) = &result else {
            panic!("Expected Int32");
        };
        assert_eq!(out.data.as_slice(), &[20, 30, 50]);
        let out_nulls = out.null_mask.as_ref().expect("null mask carries");
        assert!(out_nulls.get(0));
        assert!(!out_nulls.get(1));
        assert!(out_nulls.get(2));
    }

    #[cfg(feature = "select")]
    #[test]
    fn test_gather_mask_windowed_offset() {
        // A view over [10, 90) checks the offset arithmetic on both the run
        // and bit paths.
        let arr = IntegerArray::<i32>::from_slice(
            &(0..100).collect::<Vec<i32>>(),
        );
        let view = ArrayV::new(Array::from_int32(arr), 10, 80);

        let mut mask = Bitmask::new_set_all(80, false);
        for i in 0..64 {
            mask.set(i, true); // run over window positions 0..64 = values 10..74
        }
        mask.set(70, true); // value 80

        let result = view.gather_mask(&mask);
        let Array::NumericArray(NumericArray::Int32(out)) = &result else {
            panic!("Expected Int32");
        };
        let mut expected: Vec<i32> = (10..74).collect();
        expected.push(80);
        assert_eq!(out.data.as_slice(), expected.as_slice());
    }

    #[cfg(feature = "select")]
    #[test]
    fn test_gather_mask_string_and_empty() {
        use crate::StringArray;

        let mut arr = StringArray::<u32>::from_slice(&["a", "b", "c", "d"]);
        arr.set_null(1);
        let view = ArrayV::new(Array::from_string32(arr), 0, 4);

        let mut mask = Bitmask::new_set_all(4, false);
        mask.set(0, true);
        mask.set(1, true);
        mask.set(3, true);

        let result = view.gather_mask(&mask);
        let Array::TextArray(TextArray::String32(out)) = &result else {
            panic!("Expected String32");
        };
        assert_eq!(out.get_str(0), Some("a"));
        assert_eq!(out.get_str(1), None);
        assert_eq!(out.get_str(2), Some("d"));

        // An all-false mask yields a typed empty array.
        let empty = view.gather_mask(&Bitmask::new_set_all(4, false));
        assert_eq!(empty.len(), 0);
    }

    // Without `shared_dict`, categorical gather only holds the extracted values
    // in their dictionary, in order of first appearance.
    #[cfg(not(feature = "shared_dict"))]
    #[test]
    fn test_categorical_gathers_hold_only_the_gathered_values() {
        use crate::CategoricalArray;

        let mut arr = CategoricalArray::<u32>::from_values(["a", "b", "c", "a", "b"]);
        arr.set_null(2);
        // The view covers rows 1..5, which read ["b", null, "a", "b"].
        let view = ArrayV::new(Array::from_categorical32(arr), 1, 4);

        let check = |result: Array, values: &[Option<&str>], dictionary: &[&str]| {
            let Array::TextArray(TextArray::Categorical32(out)) = &result else {
                panic!("Expected Categorical32");
            };
            assert_eq!(out.unique_values(), dictionary);
            assert_eq!(out.len(), values.len());
            for (i, value) in values.iter().enumerate() {
                assert_eq!(out.get_str(i), *value);
            }
        };

        check(
            view.gather_indices(&[3, 0, 2]),
            &[Some("b"), Some("b"), Some("a")],
            &["b", "a"],
        );
        check(view.gather_indices(&[1, 2]), &[None, Some("a")], &["a"]);
        check(
            view.gather_indices_padded(&[2, usize::MAX, 0], usize::MAX),
            &[Some("a"), None, Some("b")],
            &["a", "b"],
        );
        let mut mask = Bitmask::new_set_all(4, false);
        mask.set(1, true);
        mask.set(3, true);
        check(view.gather_mask(&mask), &[None, Some("b")], &["b"]);
    }

    // Under `shared_dict`, categorical gathers keep the source's dictionary
    // and sharing group.
    #[cfg(feature = "shared_dict")]
    #[test]
    fn test_categorical_gathers_keep_the_shared_dictionary() {
        use crate::CategoricalArray;

        let mut arr = CategoricalArray::<u32>::from_values(["a", "b", "c", "a", "b"]);
        arr.set_null(2);
        let dictionary = arr.dictionary.clone();
        // The view covers rows 1..5, which read ["b", null, "a", "b"].
        let view = ArrayV::new(Array::from_categorical32(arr), 1, 4);

        let check = |result: Array, values: &[Option<&str>]| {
            let Array::TextArray(TextArray::Categorical32(out)) = &result else {
                panic!("Expected Categorical32");
            };
            assert!(out.dictionary.shares_with(&dictionary));
            assert_eq!(out.len(), values.len());
            for (i, value) in values.iter().enumerate() {
                assert_eq!(out.get_str(i), *value);
            }
        };

        check(view.gather_indices(&[3, 0, 2]), &[Some("b"), Some("b"), Some("a")]);
        check(view.gather_indices(&[1, 2]), &[None, Some("a")]);
        check(
            view.gather_indices_padded(&[2, usize::MAX, 0], usize::MAX),
            &[Some("a"), None, Some("b")],
        );
        let mut mask = Bitmask::new_set_all(4, false);
        mask.set(1, true);
        mask.set(3, true);
        check(view.gather_mask(&mask), &[None, Some("b")]);
    }

    // Decimal ArrayV Tests

    #[cfg(feature = "decimal")]
    mod decimal_view_tests {
        use super::*;
        use crate::{DecimalArray, MaskedArray, NumericArray};

        #[test]
        fn decimal32_view_windowing_and_slice() {
            let arr = DecimalArray::<i32>::from_slice(&[10, 20, 30, 40, 50], 10, 2);
            let array = Array::from_decimal32(arr);
            let view = ArrayV::new(array, 1, 3);

            assert_eq!(view.len(), 3);
            assert_eq!(view.offset, 1);
            assert_eq!(view.get::<DecimalArray<i32>>(0), Some(20));
            assert_eq!(view.get::<DecimalArray<i32>>(1), Some(30));
            assert_eq!(view.get::<DecimalArray<i32>>(2), Some(40));
            assert_eq!(view.get::<DecimalArray<i32>>(3), None);

            let sub = view.slice(1, 1);
            assert_eq!(sub.len(), 1);
            assert_eq!(sub.get::<DecimalArray<i32>>(0), Some(30));
        }

        #[test]
        fn decimal64_view_null_count() {
            let mut arr = DecimalArray::<i64>::with_capacity(4, true, 18, 4);
            arr.push(100);
            arr.push_null();
            arr.push(300);
            arr.push(400);

            let array = Array::from_decimal64(arr);
            let view = ArrayV::new(array, 0, 4);
            assert_eq!(view.null_count(), 1);

            let sub = view.slice(0, 1);
            assert_eq!(sub.null_count(), 0);

            let sub_with_null = view.slice(1, 1);
            assert_eq!(sub_with_null.null_count(), 1);
        }

        #[test]
        fn decimal128_view_to_array_preserves_metadata() {
            let arr = DecimalArray::<i128>::from_slice(&[100, 200, 300], 38, 10);
            let array = Array::from_decimal128(arr);
            let view = ArrayV::new(array, 1, 2);
            let materialised = view.to_array();

            if let Array::NumericArray(NumericArray::Decimal128(dec)) = materialised {
                assert_eq!(dec.len(), 2);
                assert_eq!(dec.precision, 38);
                assert_eq!(dec.scale, 10);
                assert_eq!(dec.get(0), Some(200i128));
                assert_eq!(dec.get(1), Some(300i128));
            } else {
                panic!("Expected Decimal128 Array");
            }
        }

        #[test]
        fn decimal_view_from_array_spans_backing() {
            let arr = DecimalArray::<i32>::from_slice(&[10, 20], 10, 2);
            let array = Array::from_decimal32(arr);
            let view = ArrayV::from(array);
            assert!(view.spans_backing());
            assert_eq!(view.len(), 2);
        }

        #[cfg(feature = "select")]
        #[test]
        fn decimal_gather_indices() {
            let arr = DecimalArray::<i32>::from_slice(&[10, 20, 30, 40, 50], 10, 2);
            let array = Array::from_decimal32(arr);
            let view = ArrayV::new(array, 0, 5);

            let gathered = view.gather_indices(&[4, 2, 0]);
            if let Array::NumericArray(NumericArray::Decimal32(dec)) = gathered {
                assert_eq!(dec.data.as_slice(), &[50, 30, 10]);
                assert_eq!(dec.precision, 10);
                assert_eq!(dec.scale, 2);
            } else {
                panic!("Expected Decimal32 Array");
            }
        }

        #[cfg(feature = "select")]
        #[test]
        fn decimal_gather_mask_with_nulls() {
            let mut arr = DecimalArray::<i64>::with_capacity(4, true, 18, 4);
            arr.push(10);
            arr.push_null();
            arr.push(30);
            arr.push(40);

            let array = Array::from_decimal64(arr);
            let view = ArrayV::new(array, 0, 4);

            let mut mask = Bitmask::new_set_all(4, false);
            mask.set(0, true);
            mask.set(1, true);
            mask.set(3, true);

            let result = view.gather_mask(&mask);
            if let Array::NumericArray(NumericArray::Decimal64(dec)) = result {
                assert_eq!(dec.len(), 3);
                assert_eq!(dec.get(0), Some(10));
                assert_eq!(dec.get(1), None);
                assert_eq!(dec.get(2), Some(40));
                assert_eq!(dec.precision, 18);
                assert_eq!(dec.scale, 4);
            } else {
                panic!("Expected Decimal64 Array");
            }
        }
    }

    #[test]
    fn identical_windows_compare_equal_whatever_their_cached_null_count() {
        let mut arr = IntegerArray::<i32>::default();
        for value in [1, 2, 3, 4, 5] {
            arr.push(value);
        }
        let array = Array::NumericArray(NumericArray::Int32(Arc::new(arr)));
        let counted = ArrayV::new(array.clone(), 1, 3);
        let uncounted = ArrayV::new(array.clone(), 1, 3);

        // Only one window has computed its null count.
        assert_eq!(counted.null_count(), 0);
        assert_eq!(counted, uncounted);

        // Different windows over the same array are not equal.
        assert_ne!(counted, ArrayV::new(array, 2, 3));
    }

    // Builds a buffer with shared storage over its own allocation.
    fn shared_buffer<T: Copy>(values: &[T]) -> Buffer<T> {
        let owner = unsafe { SharedBuffer::from_vec64_typed(Vec64::from_slice(values)) };
        Buffer::from_shared_column(owner, 0, values.len())
    }

    // Builds a bitmask with shared bytes.
    fn shared_bitmask(bits: &[bool]) -> Bitmask {
        let owned = Bitmask::from_bools(bits);
        Bitmask::new(shared_buffer(owned.bits.as_slice()), bits.len())
    }

    fn mask_bits(mask: Option<&Bitmask>, len: usize) -> Option<Vec<bool>> {
        mask.map(|m| (0..len).map(|i| m.get(i)).collect())
    }

    fn int64_parts(array: &Array) -> (&Buffer<i64>, Option<&Bitmask>) {
        let Array::NumericArray(NumericArray::Int64(a)) = array else {
            panic!("expected Int64");
        };
        (&a.data, a.null_mask.as_ref())
    }

    fn nullable_int64(shared: bool) -> Array {
        let values: Vec<i64> = (0..600).collect();
        let bits: Vec<bool> = (0..600).map(|i| i % 3 != 0).collect();
        let (data, null_mask) = if shared {
            (shared_buffer(&values), shared_bitmask(&bits))
        } else {
            (Buffer::from(Vec64::from_slice(&values)), Bitmask::from_bools(&bits))
        };
        Array::from_int64(IntegerArray::new(data, Some(null_mask)))
    }

    #[test]
    fn to_array_rewindows_shared_buffers_without_copying() {
        let array = nullable_int64(true);
        let base = int64_parts(&array).0.as_slice().as_ptr();
        let windowed = ArrayV::new(array.clone(), 512, 20).to_array();
        let copied = array.slice_clone(512, 20);

        let (data, mask) = int64_parts(&windowed);
        assert!(data.is_shared());
        assert_eq!(data.as_slice().as_ptr(), base.wrapping_add(512));
        assert!(mask.unwrap().bits.is_shared());
        assert_eq!(data.as_slice(), int64_parts(&copied).0.as_slice());
        assert_eq!(mask_bits(mask, 20), mask_bits(int64_parts(&copied).1, 20));
        assert_eq!(windowed.null_count(), copied.null_count());
    }

    #[test]
    fn to_array_copies_null_masks_starting_within_a_byte() {
        let array = nullable_int64(true);
        let base = int64_parts(&array).0.as_slice().as_ptr();
        let windowed = ArrayV::new(array.clone(), 3, 21).to_array();
        let copied = array.slice_clone(3, 21);

        let (data, mask) = int64_parts(&windowed);
        assert_eq!(data.as_slice().as_ptr(), base.wrapping_add(3));
        assert!(!mask.unwrap().bits.is_shared());
        assert_eq!(data.as_slice(), int64_parts(&copied).0.as_slice());
        assert_eq!(mask_bits(mask, 21), mask_bits(int64_parts(&copied).1, 21));
    }

    #[test]
    fn to_array_copies_owned_buffers() {
        let array = nullable_int64(false);
        let base = int64_parts(&array).0.as_slice().as_ptr();
        let windowed = ArrayV::new(array.clone(), 8, 20).to_array();

        let (data, mask) = int64_parts(&windowed);
        assert!(data.is_owned());
        assert_ne!(data.as_slice().as_ptr(), base.wrapping_add(8));
        assert_eq!(data.as_slice(), &(8..28).collect::<Vec<i64>>()[..]);
        assert_eq!(
            mask_bits(mask, 20),
            Some((8..28).map(|i| i % 3 != 0).collect())
        );
    }

    #[test]
    fn consecutive_shared_windows_join_after_to_array() {
        let array = nullable_int64(true);
        let base = int64_parts(&array).0.as_slice().as_ptr();
        let first = ArrayV::new(array.clone(), 0, 16).to_array();
        let second = ArrayV::new(array.clone(), 16, 13).to_array();

        let joined = first.adjacent_window(&second).expect("windows join");
        let (data, mask) = int64_parts(&joined);
        assert_eq!(data.as_slice().as_ptr(), base);
        assert_eq!(data.as_slice(), &(0..29).collect::<Vec<i64>>()[..]);
        assert_eq!(
            mask_bits(mask, 29),
            Some((0..29).map(|i| i % 3 != 0).collect())
        );
    }

    #[test]
    fn windows_split_within_a_mask_byte_join_with_shared_values_and_copied_mask() {
        let array = nullable_int64(true);
        let base = int64_parts(&array).0.as_slice().as_ptr();
        let first = ArrayV::new(array.clone(), 0, 13).to_array();
        let second = ArrayV::new(array.clone(), 13, 16).to_array();
        assert!(!int64_parts(&second).1.unwrap().bits.is_shared());

        let joined = first.adjacent_window(&second).expect("values join");
        let (data, mask) = int64_parts(&joined);
        assert!(data.is_shared());
        assert_eq!(data.as_slice().as_ptr(), base);
        assert_eq!(data.as_slice(), &(0..29).collect::<Vec<i64>>()[..]);
        assert!(!mask.unwrap().bits.is_shared());
        assert_eq!(
            mask_bits(mask, 29),
            Some((0..29).map(|i| i % 3 != 0).collect())
        );
        assert_eq!(joined.null_count(), (0..29).filter(|i| i % 3 == 0).count());
    }

    #[test]
    fn windows_at_64_byte_boundaries_join_with_a_shared_mask() {
        let array = nullable_int64(true);
        let first = ArrayV::new(array.clone(), 0, 512).to_array();
        let second = ArrayV::new(array.clone(), 512, 13).to_array();

        let joined = first.adjacent_window(&second).expect("windows join");
        let (data, mask) = int64_parts(&joined);
        assert!(data.is_shared());
        assert!(mask.unwrap().bits.is_shared());
        assert_eq!(
            mask_bits(mask, 525),
            Some((0..525).map(|i| i % 3 != 0).collect())
        );
    }

    #[test]
    fn a_window_without_a_mask_joins_as_all_set() {
        let values: Vec<i64> = (0..30).collect();
        let owner = shared_buffer(&values);
        let bits: Vec<bool> = (0..19).map(|i| i % 2 == 0).collect();
        let masked = |offset: usize, len: usize| {
            Array::from_int64(IntegerArray::new(
                owner.shared_window(offset, len).unwrap(),
                Some(Bitmask::from_bools(&bits[..len])),
            ))
        };
        let unmasked = |offset: usize, len: usize| {
            Array::from_int64(IntegerArray::new(owner.shared_window(offset, len).unwrap(), None))
        };

        // A masked window followed by one without a mask.
        let joined = masked(0, 11).adjacent_window(&unmasked(11, 19)).expect("values join");
        let (data, mask) = int64_parts(&joined);
        assert_eq!(data.as_slice().as_ptr(), owner.as_slice().as_ptr());
        assert_eq!(data.as_slice(), &values[..]);
        let mut expected = bits[..11].to_vec();
        expected.extend(std::iter::repeat_n(true, 19));
        assert_eq!(mask_bits(mask, 30), Some(expected));

        // A window without a mask followed by a masked one.
        let joined = unmasked(0, 11).adjacent_window(&masked(11, 19)).expect("values join");
        let (data, mask) = int64_parts(&joined);
        assert_eq!(data.as_slice(), &values[..]);
        let mut expected = vec![true; 11];
        expected.extend_from_slice(&bits);
        assert_eq!(mask_bits(mask, 30), Some(expected));
    }

    #[test]
    fn boolean_windows_join_their_values_and_copy_owned_masks() {
        use crate::BooleanArray;

        let bools: Vec<bool> = (0..600).map(|i| i % 5 < 2).collect();
        let nulls: Vec<bool> = (0..600).map(|i| i % 3 != 0).collect();
        // Shared value bits with an owned null mask.
        let array = Array::from_bool(BooleanArray::new(
            shared_bitmask(&bools),
            Some(Bitmask::from_bools(&nulls)),
        ));
        let first = ArrayV::new(array.clone(), 0, 512).to_array();
        let second = ArrayV::new(array.clone(), 512, 12).to_array();

        let joined = first.adjacent_window(&second).expect("values join");
        let Array::BooleanArray(a) = &joined else {
            panic!("expected Boolean");
        };
        assert!(a.data.bits.is_shared());
        assert_eq!(mask_bits(Some(&a.data), 524).unwrap(), bools[..524]);
        assert!(!a.null_mask.as_ref().unwrap().bits.is_shared());
        assert_eq!(mask_bits(a.null_mask.as_ref(), 524).unwrap(), nulls[..524]);
    }

    #[test]
    fn categorical_windows_join_their_indices_with_a_copied_mask() {
        use crate::{CategoricalArray, TextArray};

        let dictionary = ["x".to_string(), "y".to_string(), "z".to_string()];
        let codes: Vec<u32> = (0..24).map(|i| i % 3).collect();
        let nulls: Vec<bool> = (0..24).map(|i| i % 4 != 0).collect();
        let categorical = CategoricalArray::<u32>::from_slices(&codes, &dictionary);
        let array = Array::from_categorical32(CategoricalArray {
            data: shared_buffer(&codes),
            null_mask: Some(shared_bitmask(&nulls)),
            ..categorical
        });
        let first = ArrayV::new(array.clone(), 0, 5).to_array();
        let second = ArrayV::new(array.clone(), 5, 15).to_array();

        let joined = first.adjacent_window(&second).expect("indices join");
        let Array::TextArray(TextArray::Categorical32(a)) = &joined else {
            panic!("expected Categorical32");
        };
        assert!(a.data.is_shared());
        assert_eq!(a.data.as_slice(), &codes[..20]);
        assert_eq!(mask_bits(a.null_mask.as_ref(), 20).unwrap(), nulls[..20]);
    }

    #[cfg(feature = "decimal")]
    #[test]
    fn decimal_windows_join_their_values_with_a_copied_mask() {
        use crate::DecimalArray;

        let values: Vec<i64> = (0..20).map(|i| i * 125).collect();
        let nulls: Vec<bool> = (0..20).map(|i| i % 3 != 1).collect();
        let array = Array::NumericArray(NumericArray::Decimal64(Arc::new(DecimalArray::new(
            shared_buffer(&values),
            Some(shared_bitmask(&nulls)),
            12,
            3,
        ))));
        let first = ArrayV::new(array.clone(), 0, 3).to_array();
        let second = ArrayV::new(array.clone(), 3, 14).to_array();

        let joined = first.adjacent_window(&second).expect("values join");
        let Array::NumericArray(NumericArray::Decimal64(a)) = &joined else {
            panic!("expected Decimal64");
        };
        assert!(a.data.is_shared());
        assert_eq!(a.data.as_slice(), &values[..17]);
        assert_eq!(mask_bits(a.null_mask.as_ref(), 17).unwrap(), nulls[..17]);
        assert_eq!((a.precision, a.scale), (12, 3));
    }

    #[test]
    fn to_array_rewindows_shared_float_buffers() {
        use crate::FloatArray;

        let floats: Vec<f64> = (0..32).map(|i| i as f64 * 0.5).collect();
        let array = Array::from_float64(FloatArray::new(shared_buffer(&floats), None));
        let windowed = ArrayV::new(array, 5, 10).to_array();
        let Array::NumericArray(NumericArray::Float64(a)) = &windowed else {
            panic!("expected Float64");
        };
        assert!(a.data.is_shared());
        assert_eq!(a.data.as_slice(), &floats[5..15]);
    }

    #[cfg(feature = "datetime")]
    #[test]
    fn to_array_rewindows_shared_datetime_buffers() {
        use crate::ffi::arrow_dtype::Dt;
        use crate::{DatetimeArray, TemporalArray, TimeUnit};

        let stamps: Vec<i64> = (0..32).map(|i| 1_000 + i).collect();
        let dtype = Dt::Timestamp(TimeUnit::Microseconds, None);
        let array = Array::from_datetime_i64(DatetimeArray::new(
            shared_buffer(&stamps),
            None,
            dtype.clone(),
        ));
        let windowed = ArrayV::new(array, 7, 9).to_array();
        let Array::TemporalArray(TemporalArray::Datetime64(a)) = &windowed else {
            panic!("expected Datetime64");
        };
        assert!(a.data.is_shared());
        assert_eq!(a.data.as_slice(), &stamps[7..16]);
        assert_eq!(a.dtype, dtype);
    }

    #[test]
    fn to_array_shares_boolean_values_from_64_byte_boundaries() {
        use crate::BooleanArray;

        let bools: Vec<bool> = (0..600).map(|i| i % 5 < 2).collect();
        let array = Array::from_bool(BooleanArray::new(shared_bitmask(&bools), None));
        for (offset, shares) in [(512, true), (8, false), (3, false)] {
            let windowed = ArrayV::new(array.clone(), offset, 20).to_array();
            let Array::BooleanArray(a) = &windowed else {
                panic!("expected Boolean");
            };
            assert_eq!(a.data.bits.is_shared(), shares);
            assert_eq!(windowed.len(), 20);
            assert_eq!(
                mask_bits(Some(&a.data), 20).unwrap(),
                bools[offset..offset + 20]
            );
        }
    }

    #[test]
    fn to_array_shares_string_bytes_and_rebases_offsets() {
        use crate::{StringArray, TextArray};

        let words = ["alpha", "", "gamma", "delta", "epsilon", "zeta", "eta"];
        let owned = StringArray::<u32>::from_slice(&words);
        let shared = StringArray::<u32>::new(
            shared_buffer(owned.data.as_slice()),
            None,
            Buffer::from(Vec64::from_slice(owned.offsets.as_slice())),
        );
        let base = shared.data.as_slice().as_ptr();
        let array = Array::from_string32(shared);
        let windowed = ArrayV::new(array, 2, 4).to_array();
        let Array::TextArray(TextArray::String32(a)) = &windowed else {
            panic!("expected String32");
        };
        assert!(a.data.is_shared());
        assert_eq!(a.data.as_slice().as_ptr(), base.wrapping_add(5));
        assert_eq!(a.offsets.as_slice()[0], 0);
        let got: Vec<&str> = (0..4).map(|i| a.get_str(i).unwrap()).collect();
        assert_eq!(got, words[2..6]);
    }

    #[test]
    fn to_array_rewindows_shared_categorical_indices() {
        use crate::{CategoricalArray, TextArray};

        let dictionary = ["x".to_string(), "y".to_string(), "z".to_string()];
        let codes: Vec<u32> = (0..24).map(|i| i % 3).collect();
        let categorical = CategoricalArray::<u32>::from_slices(&codes, &dictionary);
        let shared = CategoricalArray {
            data: shared_buffer(&codes),
            ..categorical
        };
        let array = Array::from_categorical32(shared);
        let windowed = ArrayV::new(array, 4, 10).to_array();
        let Array::TextArray(TextArray::Categorical32(a)) = &windowed else {
            panic!("expected Categorical32");
        };
        assert!(a.data.is_shared());
        let got: Vec<&str> = (0..10).map(|i| a.get_str(i).unwrap()).collect();
        let expected: Vec<&str> = (4..14).map(|i| dictionary[i % 3].as_str()).collect();
        assert_eq!(got, expected);
    }

    #[cfg(feature = "decimal")]
    #[test]
    fn to_array_rewindows_shared_decimal_buffers() {
        use crate::DecimalArray;

        let values: Vec<i64> = (0..20).map(|i| i * 125).collect();
        let array = Array::NumericArray(NumericArray::Decimal64(Arc::new(DecimalArray::new(
            shared_buffer(&values),
            None,
            12,
            3,
        ))));
        let windowed = ArrayV::new(array, 6, 8).to_array();
        let Array::NumericArray(NumericArray::Decimal64(a)) = &windowed else {
            panic!("expected Decimal64");
        };
        assert!(a.data.is_shared());
        assert_eq!(a.data.as_slice(), &values[6..14]);
        assert_eq!((a.precision, a.scale), (12, 3));
    }

    #[test]
    fn try_new_matches_new() {
        use crate::arr_i32_opt;

        let array = arr_i32_opt![Some(1), None::<i32>, Some(3)];
        let view = ArrayV::try_new(array.clone(), 1, 2).unwrap();
        assert_eq!(view, ArrayV::new(array.clone(), 1, 2));
        assert_eq!(view.len(), 2);
        // An empty window at the end of the array is valid
        assert_eq!(ArrayV::try_new(array.clone(), 3, 0).unwrap(), ArrayV::new(array.clone(), 3, 0));
    }

    #[test]
    fn try_new_rejects_windows_out_of_bounds() {
        use crate::arr_i32_opt;

        let array = arr_i32_opt![Some(1), None::<i32>, Some(3)];
        for (offset, len) in [(2, 2), (4, 0), (0, 4), (usize::MAX, 1), (1, usize::MAX)] {
            assert_eq!(
                ArrayV::try_new(array.clone(), offset, len).unwrap_err(),
                MinarrowError::IndexError(format!(
                    "view window (offset {offset}, len {len}) exceeds array length 3"
                ))
            );
        }
    }

    #[test]
    fn try_new_accepts_any_window_over_null_arrays() {
        assert_eq!(ArrayV::try_new(Array::Null, 2, 5).unwrap(), ArrayV::new(Array::Null, 2, 5));
    }

    #[test]
    fn null_count_is_cached_once() {
        use crate::arr_i32_opt;

        let array = arr_i32_opt![Some(1), None::<i32>, Some(3), Some(4)];

        // The first count is cached and can't be replaced
        let view = ArrayV::new(array.clone(), 1, 3);
        assert_eq!(view.null_count.load(Ordering::Relaxed), UNCACHED_NC);
        assert_eq!(view.null_count(), 1);
        assert_eq!(view.null_count.load(Ordering::Relaxed), 1);
        assert_eq!(view.set_null_count(2), Err(2));
        assert_eq!(view.null_count(), 1);

        // A count that is set first is returned without counting
        let view = ArrayV::new(array, 1, 3);
        assert_eq!(view.set_null_count(99), Ok(()));
        assert_eq!(view.null_count(), 99);
        assert_eq!(view.set_null_count(1), Err(1));
    }

    #[test]
    fn clones_keep_the_cached_null_count() {
        use crate::arr_i32_opt;

        let view = ArrayV::new(arr_i32_opt![Some(1), None::<i32>, Some(3), Some(4)], 1, 3);
        assert_eq!(view.clone().null_count.load(Ordering::Relaxed), UNCACHED_NC);
        assert!(format!("{view:?}").contains("cached_null_count: None"));

        view.set_null_count(99).unwrap();
        assert_eq!(view.clone().null_count(), 99);
        assert!(format!("{view:?}").contains("cached_null_count: Some(99)"));

        // Slices cover different rows and start uncounted
        assert_eq!(view.slice(0, 3).null_count(), 1);
    }

    #[test]
    fn threads_agree_on_the_cached_null_count() {
        use std::sync::Barrier;
        use std::thread;

        use crate::arr_i32_opt;

        let array = arr_i32_opt![Some(1), None::<i32>, Some(3), Some(4)];
        for _ in 0..200 {
            let view = ArrayV::new(array.clone(), 1, 3);
            let barrier = Barrier::new(4);
            let (counts, set) = thread::scope(|s| {
                let readers: Vec<_> = (0..3)
                    .map(|_| {
                        s.spawn(|| {
                            barrier.wait();
                            view.null_count()
                        })
                    })
                    .collect();
                let setter = s.spawn(|| {
                    barrier.wait();
                    view.set_null_count(99)
                });
                let counts: Vec<usize> = readers.into_iter().map(|r| r.join().unwrap()).collect();
                (counts, setter.join().unwrap())
            });

            // Every reader returns the value that was cached first
            let expected = if set.is_ok() { 99 } else { 1 };
            assert_eq!(counts, [expected; 3]);
            assert_eq!(view.null_count(), expected);
        }
    }
}
