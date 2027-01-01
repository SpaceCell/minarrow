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

//! # DecimalArray - Fixed-Point Decimal Array
//!
//! Arrow-compatible, 64-byte-aligned decimal array for exact numeric values
//! with configurable precision and scale (for e.g., monetary, accounting,
//! and high-precision numeric columns) where floating-point approximation
//! is not acceptable.
//!
//! ## Representation
//! The array stores unscaled integer values in a 64-byte-aligned `Buffer<T>`,
//! where `T` is one of `i32`, `i64`, or `i128` (Decimal32, Decimal64, or
//! Decimal128 respectively). An optional Arrow-style null mask tracks valid
//! vs. null entries.
//!
//! ## Precision and Scale
//! - `precision` - total number of significant digits.
//! - `scale` - how many of those digits follow the decimal point. Positive
//!   scale shifts the decimal point left, negative scale appends trailing zeros.
//! - For example, a raw value of 12345 with scale=2 represents 123.45.
//!
//! ## Construction and Metadata
//! All constructors require `precision` and `scale` parameters to ensure
//! metadata consistency. Once created, the array propagates these values
//! through slicing, splitting, and concatenation operations. The
//! `append_array` method validates precision and scale match before combining
//! arrays, since mismatched decimal semantics would produce incorrect results.
//!
//! ## Null handling
//! Nullness uses Arrow's 1-bit convention (1 = valid, 0 = null) via `Bitmask`,
//! consistent with all other Minarrow array types.
//!
//! ## Display
//! The `Display` impl formats values scale-aware: inserting a decimal point
//! at the position determined by scale, using padding where needed, and
//! honouring null entries as the string "null".
//!
//! ## Example
//! ```ignore
//! use minarrow::DecimalArray;
//!
//! let arr = DecimalArray::<i64>::from_slice(&[12345, 67890], 10, 2);
//! assert_eq!(format!("{}", arr), "DecimalArray [2 values] (precision: 10, scale: 2, nulls: 0)\n[123.45, 678.90]");
//! ```

use std::fmt::{Debug, Display, Formatter};
use std::mem::offset_of;
use std::sync::Arc;

use crate::enums::error::MinarrowError;
use crate::enums::shape_dim::ShapeDim;
use crate::traits::concatenate::Concatenate;
use crate::traits::print::{MAX_PREVIEW, preview_len};
use crate::traits::shape::Shape;
use crate::traits::type_unions::Integer;
use crate::utils::try_validate_null_mask_len;
use crate::ffi::arrow_dtype::ArrowType;
use crate::{Bitmask, Buffer, Length, MaskedArray, Offset, impl_arc_masked_array, impl_array_ref_deref};
use vec64::Vec64;

/// # DecimalArray
///
/// Arrow-compatible, 64-byte-aligned fixed-point decimal array with optional null mask.
///
/// Represents exact numeric values with configurable precision and scale, backed
/// by an integer buffer (for e.g., monetary, accounting, and high-precision
/// numeric data) where floating-point approximation is not acceptable.
///
/// ## Fields
/// - `data`: backing buffer of unscaled integer values (`Buffer<T>`).
/// - `null_mask`: optional bit-packed bitmap (`1 = valid`, `0 = null`).
/// - `precision`: total number of significant digits (u8).
/// - `scale`: digits after the decimal point (i8). Positive scale shifts
///   the point left, negative scale appends trailing zeros.
///
/// ## Type parameters
/// `T` is one of `i32` (Decimal32), `i64` (Decimal64), or `i128` (Decimal128),
/// determining the maximum value range that can be represented.
///
/// ## Example
/// ```ignore
/// use minarrow::{DecimalArray, MaskedArray};
///
/// let arr = DecimalArray::<i64>::from_slice(&[12345, -67890], 10, 2);
/// assert_eq!(arr.len(), 2);
/// assert_eq!(arr.precision, 10);
/// assert_eq!(arr.scale, 2);
/// ```
#[repr(C, align(64))]
#[derive(PartialEq, Clone)]
pub struct DecimalArray<T> {
    /// Backing buffer of unscaled integer values (Arrow-compatible).
    pub data: Buffer<T>,
    /// Total number of significant digits.
    pub precision: u8,
    /// Digits after the decimal point. Positive shifts the point left,
    /// negative appends trailing zeros.
    pub scale: i8,
    /// Optional null mask (bit-packed, 1=valid, 0=null). Empty is equivalent to `None`.
    pub(crate) null_mask: Bitmask,
}

// Fail the build if the array exceeds two 64-byte cache lines.
const _: () = assert!(size_of::<DecimalArray<i128>>() == 128);
const _: () = assert!(align_of::<DecimalArray<i128>>() == 64);

// Compile-time checks for the C-ABI compatible layout.
const _: () = assert!(offset_of!(DecimalArray<i128>, data) == 0);
const _: () = assert!(offset_of!(DecimalArray<i128>, precision) == size_of::<Buffer<i128>>());
const _: () = assert!(offset_of!(DecimalArray<i128>, scale) == size_of::<Buffer<i128>>() + 1);
const _: () = assert!(offset_of!(DecimalArray<i128>, null_mask) == 64);

impl<T: Default> Default for DecimalArray<T> {
    fn default() -> Self {
        Self {
            data: Buffer::default(),
            null_mask: Bitmask::default(),
            precision: 0,
            scale: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Constructors
// ---------------------------------------------------------------------------

impl<T: Integer> DecimalArray<T> {
    /// Constructs a new array from existing data and null mask with the given
    /// precision and scale.
    #[inline]
    pub fn new(
        data: impl Into<Buffer<T>>,
        null_mask: Option<Bitmask>,
        precision: u8,
        scale: i8,
    ) -> Self {
        let data: Buffer<T> = data.into();
        crate::utils::validate_null_mask_len(data.len(), &null_mask);
        Self {
            data,
            null_mask: null_mask.unwrap_or_default(),
            precision,
            scale,
        }
    }

    /// Constructs an array from existing data and null mask with the given
    /// precision and scale, returning an error when the null mask does not fit the data.
    ///
    /// # Errors
    /// Returns `MinarrowError::ShapeError` if the null mask length differs from the data length.
    pub fn try_new(
        data: impl Into<Buffer<T>>,
        null_mask: Option<Bitmask>,
        precision: u8,
        scale: i8,
    ) -> Result<Self, MinarrowError> {
        let data: Buffer<T> = data.into();
        try_validate_null_mask_len(data.len(), &null_mask)?;
        Ok(Self {
            data,
            null_mask: null_mask.unwrap_or_default(),
            precision,
            scale,
        })
    }

    /// Constructs an array with reserved capacity and optional null mask.
    ///
    /// ## Arguments
    /// - `cap` - capacity (number of elements) to reserve for the backing buffer.
    /// - `nullable` - if true, allocates a null-mask bit vector.
    /// - `precision` - total significant digits.
    /// - `scale` - digits after the decimal point.
    #[inline]
    pub fn with_capacity(cap: usize, nullable: bool, precision: u8, scale: i8) -> Self {
        Self {
            data: Vec64::with_capacity(cap).into(),
            null_mask: if nullable {
                Bitmask::new_set_all(cap, true)
            } else {
                Bitmask::default()
            },
            precision,
            scale,
        }
    }

    /// Constructs a contiguous DecimalArray from a slice with the given
    /// precision and scale. The null mask must be applied after construction
    /// if needed.
    #[inline]
    pub fn from_slice(slice: &[T], precision: u8, scale: i8) -> Self {
        Self {
            data: Vec64::from_slice(slice).into(),
            null_mask: Bitmask::default(),
            precision,
            scale,
        }
    }

    /// Constructs from an already 64-byte-aligned buffer, taking ownership
    /// without copying.
    #[inline]
    pub fn from_vec64(
        data: Vec64<T>,
        null_mask: Option<Bitmask>,
        precision: u8,
        scale: i8,
    ) -> Self {
        Self {
            data: data.into(),
            null_mask: null_mask.unwrap_or_default(),
            precision,
            scale,
        }
    }

    /// Constructs from a standard `Vec<T>`, aligning to 64-byte boundaries
    /// where needed.
    #[inline]
    pub fn from_vec(data: Vec<T>, precision: u8, scale: i8) -> Self {
        Self::from_vec64(data.into(), None, precision, scale)
    }

    /// Returns the `ArrowType` for this decimal array, determined by the
    /// backing integer width (i32, i64, or i128).
    pub fn arrow_type(&self) -> ArrowType {
        use std::any::TypeId;
        let tid = TypeId::of::<T>();
        if tid == TypeId::of::<i32>() {
            ArrowType::Decimal32(self.precision, self.scale)
        } else if tid == TypeId::of::<i64>() {
            ArrowType::Decimal64(self.precision, self.scale)
        } else if tid == TypeId::of::<i128>() {
            ArrowType::Decimal128(self.precision, self.scale)
        } else {
            panic!("DecimalArray::arrow_type: unsupported backing type")
        }
    }

    /// Returns rows `[offset, offset + len)` as a zero-copy window when the
    /// data buffer is shared.
    ///
    /// The null mask shares bytes when its window starts on a 64-byte
    /// boundary, see [`Bitmask::shared_window`], and is copied otherwise.
    /// Returns `None` when the data buffer is owned.
    pub(crate) fn shared_window(&self, offset: usize, len: usize) -> Option<Self> {
        let data = self.data.shared_window(offset, len)?;
        let null_mask = self.null_mask().map(|m| {
            m.shared_window(offset, len)
                .unwrap_or_else(|| m.slice_clone(offset, len))
        });
        Some(Self {
            data,
            null_mask: null_mask.unwrap_or_default(),
            precision: self.precision,
            scale: self.scale,
        })
    }

    /// Converts owned buffers for the decimal values and null mask to shared
    /// storage.
    ///
    /// If any of these buffers are owned and the `Arc` has multiple strong
    /// references, the array is cloned before conversion.
    pub(crate) fn into_shared(self: Arc<Self>) -> Arc<Self> {
        let mask_owned = self.null_mask().is_some_and(|m| m.bits.is_owned());
        if !self.data.is_owned() && !mask_owned {
            return self;
        }
        let arr = Arc::try_unwrap(self).unwrap_or_else(|arc| (*arc).clone());
        Arc::new(Self {
            data: arr.data.into_shared(),
            null_mask: if mask_owned { arr.null_mask.into_shared() } else { arr.null_mask },
            ..arr
        })
    }
}

// ---------------------------------------------------------------------------
// MaskedArray implementation
// ---------------------------------------------------------------------------
//
// DecimalArray implements MaskedArray manually because precision and scale
// metadata must propagate through slice_clone, split, and be validated in
// append_array. The impl_masked_array! macro supports only one extra field
// via its $extra_field parameter, which is insufficient for two metadata fields.

impl<T: Integer> MaskedArray for DecimalArray<T> {
    type T = T;
    type Container = Buffer<T>;
    type LogicalType = T;
    type CopyType<'a> = T where Self: 'a;

    fn data(&self) -> &Buffer<T> {
        &self.data
    }

    fn delete_range(&mut self, start: usize, end: usize) {
        self.data.delete_range(start, end);
        if let Some(mask) = self.null_mask_mut() {
            mask.delete_range(start, end);
        }
    }

    #[inline]
    fn push(&mut self, value: T) {
        self.data_mut().push(value);
        let idx = self.len() - 1;
        if let Some(nm) = self.null_mask_mut() {
            nm.set(idx, true);
        }
    }

    #[inline(always)]
    unsafe fn push_unchecked(&mut self, value: T) {
        let idx = self.len();
        // SAFETY: the caller ensures that the data and null mask have capacity for `idx`.
        unsafe {
            self.data_mut().push_unchecked(value);
            if let Some(mask) = self.null_mask_mut() {
                mask.set_unchecked(idx, true);
            }
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.data.len()
    }

    fn null_mask(&self) -> Option<&Bitmask> {
        (self.null_mask.len() != 0).then_some(&self.null_mask)
    }

    /// Returns a copy of `[offset, offset+len)` with precision and scale
    /// propagated from the source array.
    fn slice_clone(&self, offset: usize, len: usize) -> Self {
        assert!(offset + len <= self.data.len(), "slice out of bounds");

        let data = Vec64::from_slice(&self.data[offset..offset + len]);
        let null_mask = self.null_mask().map(|m| m.slice_clone(offset, len));

        Self {
            data: data.into(),
            null_mask: null_mask.unwrap_or_default(),
            precision: self.precision,
            scale: self.scale,
        }
    }

    #[inline(always)]
    fn tuple_ref<'a>(&'a self, offset: Offset, len: Length) -> (&'a Self, Offset, Length) {
        (self, offset, len)
    }

    fn null_mask_mut(&mut self) -> Option<&mut Bitmask> {
        (self.null_mask.len() != 0).then_some(&mut self.null_mask)
    }

    fn set_null_mask(&mut self, mask: Option<Bitmask>) {
        self.null_mask = mask.unwrap_or_default();
    }

    fn data_mut(&mut self) -> &mut Buffer<T> {
        &mut self.data
    }

    #[inline]
    fn iter(&self) -> impl Iterator<Item = T> + '_
    where
        T: Copy,
    {
        (0..self.len()).map(move |i| self.data()[i])
    }

    #[inline]
    fn iter_opt(&self) -> impl Iterator<Item = Option<T>> + '_
    where
        T: Copy,
    {
        (0..self.len()).map(move |i| {
            if self.is_null(i) {
                None
            } else {
                Some(self.data()[i])
            }
        })
    }

    #[inline]
    fn iter_range(&self, offset: usize, len: usize) -> impl Iterator<Item = T> + '_
    where
        T: Copy,
    {
        (offset..offset + len).map(move |i| self.data()[i])
    }

    #[inline]
    fn iter_opt_range(&self, offset: usize, len: usize) -> impl Iterator<Item = Option<T>> + '_
    where
        T: Copy,
    {
        (offset..offset + len).map(move |i| {
            if self.is_null(i) {
                None
            } else {
                Some(self.data()[i])
            }
        })
    }

    #[inline]
    fn get(&self, idx: usize) -> Option<T> {
        if idx >= self.len() {
            return None;
        }
        if self.is_null(idx) {
            None
        } else {
            self.data().get(idx).copied()
        }
    }

    #[inline(always)]
    unsafe fn get_unchecked(&self, idx: usize) -> Option<T> {
        if let Some(mask) = self.null_mask() {
            if !mask.get(idx) {
                return None;
            }
        }
        Some(unsafe { *self.data().get_unchecked(idx) })
    }

    #[inline]
    fn set(&mut self, idx: usize, value: T) {
        assert!(idx < self.len(), "index out of bounds");
        let data = self.data_mut().as_mut_slice();
        data[idx] = value;
        if let Some(mask) = self.null_mask_mut() {
            mask.set(idx, true);
        }
    }

    #[inline(always)]
    unsafe fn set_unchecked(&mut self, idx: usize, value: T) {
        let data = self.data_mut().as_mut_slice();
        data[idx] = value;
        if let Some(mask) = self.null_mask_mut() {
            unsafe { mask.set_unchecked(idx, true) };
        }
    }

    fn resize(&mut self, n: usize, value: T) {
        let len = self.len();
        self.data.resize(n, value);
        if let Some(mask) = self.null_mask_mut() {
            if mask.len() > len {
                // Keep the rows that `with_capacity` reserved in the null mask.
                mask.set_range(n.min(len), n.max(len), true);
            } else {
                mask.resize(n, true);
            }
        }
    }

    /// Appends all values and null mask from `other` to `self`.
    ///
    /// Panics if precision or scale differ between the two arrays, because
    /// concatenating values with different decimal semantics produces
    /// incorrect results.
    fn adjacent_window(&self, other: &Self) -> Option<Self> {
        if self.precision != other.precision || self.scale != other.scale {
            return None;
        }
        let data = self.data.adjacent_window(&other.data)?;
        let null_mask = match (self.null_mask(), other.null_mask()) {
            (None, None) => None,
            // Join the null masks without copying when they are consecutive windows
            // over one allocation. Otherwise, copy both into a new mask, treating a
            // missing mask as all set. The values remain shared in both cases.
            (a, b) => Some(
                a.zip(b)
                    .and_then(|(a, b)| a.adjacent_window(b))
                    .unwrap_or_else(|| {
                        let mut mask = Bitmask::default();
                        match a {
                            Some(a) => mask.extend_from_bitmask(a),
                            None => mask.resize(self.len(), true),
                        }
                        match b {
                            Some(b) => mask.extend_from_bitmask(b),
                            None => mask.resize(mask.len() + other.len(), true),
                        }
                        mask
                    }),
            ),
        };
        Some(DecimalArray {
            data,
            null_mask: null_mask.unwrap_or_default(),
            precision: self.precision,
            scale: self.scale,
        })
    }

    fn append_array(&mut self, other: &Self) {
        assert!(
            self.precision == other.precision && self.scale == other.scale,
            "DecimalArray::append_array: precision/scale mismatch (self: p={} s={}, other: p={} s={})",
            self.precision, self.scale, other.precision, other.scale
        );

        let orig_len = self.len();
        let other_len = other.len();

        if other_len == 0 {
            return;
        }

        // Consecutive windows over one allocation join without copying.
        if let Some(joined) = self.adjacent_window(other) {
            *self = joined;
            return;
        }

        self.data_mut().extend_from_slice(other.data());

        match (self.null_mask_mut(), other.null_mask()) {
            (Some(self_mask), Some(other_mask)) => {
                self_mask.extend_from_bitmask(other_mask);
            }
            (Some(self_mask), None) => {
                for i in orig_len..(orig_len + other_len) {
                    self_mask.set(i, true);
                }
            }
            (None, Some(other_mask)) => {
                let mut mask = Bitmask::new_set_all(orig_len + other_len, true);
                for i in 0..other_len {
                    mask.set(orig_len + i, other_mask.get(i));
                }
                self.set_null_mask(Some(mask));
            }
            (None, None) => {}
        }
    }

    fn append_range(
        &mut self,
        other: &Self,
        offset: usize,
        len: usize,
    ) -> Result<(), crate::enums::error::MinarrowError> {
        if len == 0 {
            return Ok(());
        }
        if offset + len > other.len() {
            return Err(crate::enums::error::MinarrowError::IndexError(format!(
                "append_range: offset {} + len {} exceeds source length {}",
                offset,
                len,
                other.len()
            )));
        }
        assert!(
            self.precision == other.precision && self.scale == other.scale,
            "DecimalArray::append_range: precision/scale mismatch (self: p={} s={}, other: p={} s={})",
            self.precision, self.scale, other.precision, other.scale
        );

        let orig_len = self.len();
        self.data_mut()
            .extend_from_slice(&other.data()[offset..offset + len]);

        match (self.null_mask_mut(), other.null_mask()) {
            (Some(self_mask), Some(other_mask)) => {
                self_mask.extend_from_bitmask_range(other_mask, offset, len);
            }
            (Some(self_mask), None) => {
                self_mask.resize(orig_len + len, true);
            }
            (None, Some(other_mask)) => {
                let mut mask = Bitmask::new_set_all(orig_len, true);
                mask.extend_from_bitmask_range(other_mask, offset, len);
                self.set_null_mask(Some(mask));
            }
            (None, None) => {}
        }
        Ok(())
    }

    fn insert_rows(
        &mut self,
        index: usize,
        other: &Self,
    ) -> Result<(), crate::enums::error::MinarrowError> {
        let orig_len = self.len();
        let other_len = other.len();

        if index > orig_len {
            return Err(crate::enums::error::MinarrowError::IndexError(format!(
                "Index {} out of bounds for array of length {}",
                index, orig_len
            )));
        }
        if other_len == 0 {
            return Ok(());
        }

        assert!(
            self.precision == other.precision && self.scale == other.scale,
            "DecimalArray::insert_rows: precision/scale mismatch (self: p={} s={}, other: p={} s={})",
            self.precision, self.scale, other.precision, other.scale
        );

        self.data.resize(orig_len + other_len, Default::default());
        for i in (index..orig_len).rev() {
            unsafe {
                let val = *self.data.as_ref().get_unchecked(i);
                *self.data.as_mut().get_unchecked_mut(i + other_len) = val;
            }
        }
        for i in 0..other_len {
            unsafe {
                let val = *other.data.as_ref().get_unchecked(i);
                *self.data.as_mut().get_unchecked_mut(index + i) = val;
            }
        }

        match (self.null_mask_mut(), other.null_mask()) {
            (Some(self_mask), Some(other_mask)) => {
                self_mask.resize(orig_len + other_len, true);
                for i in (index..orig_len).rev() {
                    unsafe {
                        let bit = self_mask.get_unchecked(i);
                        self_mask.set_unchecked(i + other_len, bit);
                    }
                }
                for i in 0..other_len {
                    unsafe {
                        let bit = other_mask.get_unchecked(i);
                        self_mask.set_unchecked(index + i, bit);
                    }
                }
            }
            (Some(self_mask), None) => {
                self_mask.resize(orig_len + other_len, true);
                for i in (index..orig_len).rev() {
                    unsafe {
                        let bit = self_mask.get_unchecked(i);
                        self_mask.set_unchecked(i + other_len, bit);
                    }
                }
                for i in index..(index + other_len) {
                    unsafe {
                        self_mask.set_unchecked(i, true);
                    }
                }
            }
            (None, Some(other_mask)) => {
                let mut mask = Bitmask::new_set_all(orig_len + other_len, true);
                for i in 0..other_len {
                    unsafe {
                        let bit = other_mask.get_unchecked(i);
                        mask.set_unchecked(index + i, bit);
                    }
                }
                self.set_null_mask(Some(mask));
            }
            (None, None) => {}
        }
        Ok(())
    }

    /// Splits this array at the specified index, consuming self and returning
    /// two arrays. Both halves inherit the source's precision and scale.
    fn split(
        mut self,
        index: usize,
    ) -> Result<(Self, Self), crate::enums::error::MinarrowError> {
        let len = self.len();
        if index == 0 || index >= len {
            return Err(crate::enums::error::MinarrowError::IndexError(format!(
                "Split index {} must be > 0 and < array length {}",
                index, len
            )));
        }

        let precision = self.precision;
        let scale = self.scale;

        let after_data = self.data.split_off(index);
        let after_mask = if let Some(mask) = self.null_mask_mut() {
            Some(mask.split_off(index))
        } else {
            None
        };

        let before = Self {
            data: self.data,
            null_mask: self.null_mask,
            precision,
            scale,
        };
        let after = Self {
            data: after_data,
            null_mask: after_mask.unwrap_or_default(),
            precision,
            scale,
        };

        Ok((before, after))
    }

    fn extend_from_iter_with_capacity<I>(&mut self, iter: I, additional_capacity: usize)
    where
        I: Iterator<Item = T>,
    {
        self.data.reserve(additional_capacity);
        let values: Vec<T> = iter.collect();
        let start_len = self.len();
        self.data.resize(start_len + values.len(), Default::default());
        // Extend the null mask to cover the new rows, as `set_unchecked` does not extend it.
        if let Some(mask) = self.null_mask_mut()
            && mask.len() < start_len + values.len()
        {
            mask.resize(start_len + values.len(), true);
        }
        for (i, value) in values.iter().enumerate() {
            unsafe { self.set_unchecked(start_len + i, *value) };
        }
    }

    fn extend_from_slice(&mut self, slice: &[T]) {
        let start_len = self.len();
        self.data.reserve(slice.len());
        self.data.resize(start_len + slice.len(), Default::default());
        // Extend the null mask to cover the new rows, as `set_unchecked` does not extend it.
        if let Some(mask) = self.null_mask_mut()
            && mask.len() < start_len + slice.len()
        {
            mask.resize(start_len + slice.len(), true);
        }
        for (i, value) in slice.iter().enumerate() {
            unsafe { self.set_unchecked(start_len + i, *value) };
        }
    }

    /// Creates a new array filled with the specified value repeated `count` times.
    ///
    /// The resulting array has precision=0 and scale=0 because the MaskedArray
    /// trait signature does not carry decimal metadata. Use the constructors
    /// for arrays with specific precision and scale.
    fn fill(value: T, count: usize) -> Self {
        let mut array = Self::default();
        array.data.reserve(count);
        array.data.resize(count, Default::default());
        for i in 0..count {
            unsafe { array.set_unchecked(i, value) };
        }
        array
    }
}

// ---------------------------------------------------------------------------
// AsRef / AsMut / Deref / DerefMut
// ---------------------------------------------------------------------------

impl_array_ref_deref!(DecimalArray<T>);
impl_arc_masked_array!(
    Inner = DecimalArray<T>,
    T = T,
    Container = Buffer<T>,
    LogicalType = T,
    CopyType = T,
    BufferT = T,
    Variant = NumericArray,
    Bound = Integer,
);

// ---------------------------------------------------------------------------
// Display - scale-aware formatting
// ---------------------------------------------------------------------------

/// Formats an unscaled integer value as a decimal string, applying the given scale.
///
/// Applies the decimal point at the position determined by scale. When scale is
/// zero, returns the integer without a decimal point. When scale is positive,
/// inserts the decimal point `scale` digits from the right, padding with leading
/// zeros if the value has fewer digits than scale. When scale is negative,
/// appends `|scale|` trailing zeros.
pub(crate) fn format_decimal_value<T: Integer + Display>(raw: T, scale: i8) -> String {
    let raw_str = format!("{}", raw);

    if scale == 0 {
        return raw_str;
    }

    if scale < 0 {
        let zeros = (-scale) as usize;
        return format!("{}{}", raw_str, "0".repeat(zeros));
    }

    let scale_usize = scale as usize;
    let (is_negative, digits) = if raw_str.starts_with('-') {
        (true, &raw_str[1..])
    } else {
        (false, raw_str.as_str())
    };

    // Pad with leading zeros when the digit count is <= scale
    let padded = if digits.len() <= scale_usize {
        format!("{:0>width$}", digits, width = scale_usize + 1)
    } else {
        digits.to_string()
    };

    let split_pos = padded.len() - scale_usize;
    let (int_part, frac_part) = padded.split_at(split_pos);

    if is_negative {
        format!("-{}.{}", int_part, frac_part)
    } else {
        format!("{}.{}", int_part, frac_part)
    }
}

impl<T: Debug> Debug for DecimalArray<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecimalArray")
            .field("data", &self.data)
            .field("precision", &self.precision)
            .field("scale", &self.scale)
            .field("null_mask", &(self.null_mask.len() != 0).then_some(&self.null_mask))
            .finish()
    }
}

impl<T> Display for DecimalArray<T>
where
    T: Integer + Display,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let len = self.len();
        let nulls = self.null_count();

        writeln!(
            f,
            "DecimalArray [{} values] (precision: {}, scale: {}, nulls: {})",
            len, self.precision, self.scale, nulls
        )?;

        write!(f, "[")?;

        let shown = preview_len(f, len, MAX_PREVIEW);
        for i in 0..shown {
            if i > 0 {
                write!(f, ", ")?;
            }

            match self.get(i) {
                Some(val) => write!(f, "{}", format_decimal_value(val, self.scale))?,
                None => write!(f, "null")?,
            }
        }

        if shown < len {
            write!(f, ", ... ({} total)", len)?;
        }

        write!(f, "]")
    }
}

// ---------------------------------------------------------------------------
// Shape
// ---------------------------------------------------------------------------

impl<T: Integer> Shape for DecimalArray<T> {
    fn shape(&self) -> ShapeDim {
        ShapeDim::Rank1(self.len())
    }
}

// ---------------------------------------------------------------------------
// Concatenate - validates matching scale and precision
// ---------------------------------------------------------------------------

impl<T: Integer> Concatenate for DecimalArray<T> {
    /// Concatenates two decimal arrays of the same precision and scale.
    ///
    /// Precision is a column constraint, so a difference in either component
    /// returns `IncompatibleTypeError` rather than widening to the larger
    /// precision.
    fn concat(mut self, other: Self) -> core::result::Result<Self, MinarrowError> {
        if self.scale != other.scale {
            return Err(MinarrowError::IncompatibleTypeError {
                from: "DecimalArray",
                to: "DecimalArray",
                message: Some(format!(
                    "scale mismatch: {} vs {}",
                    self.scale, other.scale
                )),
            });
        }
        if self.precision != other.precision {
            return Err(MinarrowError::IncompatibleTypeError {
                from: "DecimalArray",
                to: "DecimalArray",
                message: Some(format!(
                    "precision mismatch: {} vs {}",
                    self.precision, other.precision
                )),
            });
        }
        self.append_array(&other);
        Ok(self)
    }
}

// ---------------------------------------------------------------------------
// Consolidate - merges view windows into a contiguous DecimalArray
// ---------------------------------------------------------------------------

#[cfg(feature = "chunked")]
impl<'a, T: Integer> crate::traits::consolidate::Consolidate
    for Vec<crate::aliases::DecimalAVT<'a, T>>
{
    type Output = DecimalArray<T>;

    /// Consolidate a vector of `(DecimalArray<T>, offset, len)` view tuples
    /// into one contiguous `DecimalArray<T>`. Reads each window from the
    /// source buffer with no intermediate copy. Precision and scale are
    /// taken from the first chunk and validated against all subsequent chunks.
    fn consolidate(self) -> DecimalArray<T> {
        use crate::traits::masked_array::MaskedArray;

        assert!(
            !self.is_empty(),
            "consolidate() called on empty Vec<DecimalAVT>"
        );

        let (first, _, _) = &self[0];
        let precision = first.precision;
        let scale = first.scale;

        let total_len: usize = self.iter().map(|(_, _, len)| *len).sum();
        let has_nulls = self.iter().any(|(arr, _, _)| arr.null_mask().is_some());

        let mut result = DecimalArray::<T>::with_capacity(total_len, false, precision, scale);
        let mut result_mask: Option<Bitmask> = if has_nulls {
            Some(Bitmask::new_set_all(0, false))
        } else {
            None
        };

        for (arr, offset, len) in &self {
            debug_assert_eq!(
                arr.precision, precision,
                "DecimalArray consolidate: precision mismatch across chunks"
            );
            debug_assert_eq!(
                arr.scale, scale,
                "DecimalArray consolidate: scale mismatch across chunks"
            );
            let data: &[T] = &arr.data[*offset..*offset + *len];
            result.data.extend_from_slice(data);

            if let Some(ref mut mask) = result_mask {
                match arr.null_mask() {
                    Some(src) => mask.extend_from_bitmask_range(src, *offset, *len),
                    None => mask.push_bits(true, *len),
                }
            }
        }

        if let Some(mask) = result_mask {
            result.set_null_mask(Some(mask));
        }
        result
    }
}

// ---------------------------------------------------------------------------
// Widening conversions (lossless)
// ---------------------------------------------------------------------------

impl From<DecimalArray<i32>> for DecimalArray<i64> {
    fn from(src: DecimalArray<i32>) -> Self {
        let data: Vec64<i64> = src.data.iter().map(|&v| v as i64).collect();
        DecimalArray {
            data: data.into(),
            null_mask: src.null_mask,
            precision: src.precision,
            scale: src.scale,
        }
    }
}

impl From<DecimalArray<i64>> for DecimalArray<i128> {
    fn from(src: DecimalArray<i64>) -> Self {
        let data: Vec64<i128> = src.data.iter().map(|&v| v as i128).collect();
        DecimalArray {
            data: data.into(),
            null_mask: src.null_mask,
            precision: src.precision,
            scale: src.scale,
        }
    }
}

// ---------------------------------------------------------------------------
// Type conversions
// ---------------------------------------------------------------------------

impl<T: Integer> DecimalArray<T> {
    /// Converts to `FloatArray<f64>` by dividing each raw value by `10^scale`.
    ///
    /// Null entries propagate as nulls in the output. The conversion is
    /// inherently lossy for large i128 values whose magnitude exceeds the
    /// 53-bit mantissa of f64.
    pub fn to_float64_array(&self) -> crate::FloatArray<f64> {
        let divisor = 10_f64.powi(self.scale as i32);
        let data: Vec64<f64> = self
            .data
            .iter()
            .map(|v| v.to_f64().unwrap() / divisor)
            .collect();
        crate::FloatArray {
            data: data.into(),
            null_mask: self.null_mask.clone(),
        }
    }

    /// Converts to `FloatArray<f32>` by dividing each raw value by `10^scale`.
    ///
    /// Null entries propagate as nulls in the output. Precision loss is
    /// greater than `to_float64_array` due to the 23-bit mantissa of f32.
    pub fn to_float32_array(&self) -> crate::FloatArray<f32> {
        let divisor = 10_f32.powi(self.scale as i32);
        let data: Vec64<f32> = self
            .data
            .iter()
            .map(|v| v.to_f64().unwrap() as f32 / divisor)
            .collect();
        crate::FloatArray {
            data: data.into(),
            null_mask: self.null_mask.clone(),
        }
    }

    /// Converts to `IntegerArray<i64>` by dividing each raw value by
    /// `10^scale` (truncating toward zero).
    ///
    /// Returns `MinarrowError::Overflow` if any scaled value falls outside
    /// the i64 range. Null entries propagate as nulls in the output.
    pub fn to_int64_array(&self) -> Result<crate::IntegerArray<i64>, crate::enums::error::MinarrowError> {
        let divisor = 10_i128.pow(self.scale.max(0) as u32);
        let mut data = Vec64::with_capacity(self.len());
        for &raw in self.data.iter() {
            let scaled = raw.to_i128().unwrap() / divisor;
            let val = i64::try_from(scaled).map_err(|_| crate::enums::error::MinarrowError::Overflow {
                value: scaled.to_string(),
                target: "i64",
            })?;
            data.push(val);
        }
        Ok(crate::IntegerArray {
            data: data.into(),
            null_mask: self.null_mask.clone(),
        })
    }

    /// Converts to `IntegerArray<i32>` by dividing each raw value by
    /// `10^scale` (truncating toward zero).
    ///
    /// Returns `MinarrowError::Overflow` if any scaled value falls outside
    /// the i32 range. Null entries propagate as nulls in the output.
    pub fn to_int32_array(&self) -> Result<crate::IntegerArray<i32>, crate::enums::error::MinarrowError> {
        let divisor = 10_i128.pow(self.scale.max(0) as u32);
        let mut data = Vec64::with_capacity(self.len());
        for &raw in self.data.iter() {
            let scaled = raw.to_i128().unwrap() / divisor;
            let val = i32::try_from(scaled).map_err(|_| crate::enums::error::MinarrowError::Overflow {
                value: scaled.to_string(),
                target: "i32",
            })?;
            data.push(val);
        }
        Ok(crate::IntegerArray {
            data: data.into(),
            null_mask: self.null_mask.clone(),
        })
    }

    /// Converts to `IntegerArray<u64>` by dividing each raw value by
    /// `10^scale` (truncating toward zero).
    ///
    /// Returns `MinarrowError::Overflow` if any scaled value is negative or
    /// exceeds the u64 range. Null entries propagate as nulls in the output.
    pub fn to_uint64_array(&self) -> Result<crate::IntegerArray<u64>, crate::enums::error::MinarrowError> {
        let divisor = 10_i128.pow(self.scale.max(0) as u32);
        let mut data = Vec64::with_capacity(self.len());
        for &raw in self.data.iter() {
            let scaled = raw.to_i128().unwrap() / divisor;
            let val = u64::try_from(scaled).map_err(|_| crate::enums::error::MinarrowError::Overflow {
                value: scaled.to_string(),
                target: "u64",
            })?;
            data.push(val);
        }
        Ok(crate::IntegerArray {
            data: data.into(),
            null_mask: self.null_mask.clone(),
        })
    }

    /// Converts to `IntegerArray<u32>` by dividing each raw value by
    /// `10^scale` (truncating toward zero).
    ///
    /// Returns `MinarrowError::Overflow` if any scaled value is negative or
    /// exceeds the u32 range. Null entries propagate as nulls in the output.
    pub fn to_uint32_array(&self) -> Result<crate::IntegerArray<u32>, crate::enums::error::MinarrowError> {
        let divisor = 10_i128.pow(self.scale.max(0) as u32);
        let mut data = Vec64::with_capacity(self.len());
        for &raw in self.data.iter() {
            let scaled = raw.to_i128().unwrap() / divisor;
            let val = u32::try_from(scaled).map_err(|_| crate::enums::error::MinarrowError::Overflow {
                value: scaled.to_string(),
                target: "u32",
            })?;
            data.push(val);
        }
        Ok(crate::IntegerArray {
            data: data.into(),
            null_mask: self.null_mask.clone(),
        })
    }

    /// Constructs a `DecimalArray<T>` from an `IntegerArray` by multiplying
    /// each value by `10^scale`.
    ///
    /// Returns `MinarrowError::Overflow` if any scaled value exceeds the
    /// range of `T`. Null entries in the source propagate as nulls in the
    /// output.
    ///
    /// ## Example
    /// ```ignore
    /// use minarrow::{DecimalArray, IntegerArray};
    ///
    /// let ints = IntegerArray::<i64>::from_slice(&[100, 200, 300]);
    /// let dec = DecimalArray::<i64>::from_integer_array(&ints, 10, 2).unwrap();
    /// // raw values are 10000, 20000, 30000 (each multiplied by 10^2)
    /// ```
    pub fn from_integer_array<I>(
        src: &crate::IntegerArray<I>,
        precision: u8,
        scale: i8,
    ) -> Result<Self, crate::enums::error::MinarrowError>
    where
        I: Integer,
    {
        use num_traits::NumCast;
        let multiplier = 10_i128.pow(scale.max(0) as u32);
        let mut data = Vec64::with_capacity(src.len());
        for &raw in src.data.iter() {
            let wide = raw.to_i128().unwrap();
            let scaled = wide.checked_mul(multiplier).ok_or_else(|| {
                crate::enums::error::MinarrowError::Overflow {
                    value: wide.to_string(),
                    target: "DecimalArray",
                }
            })?;
            let val: T = NumCast::from(scaled).ok_or_else(|| {
                crate::enums::error::MinarrowError::Overflow {
                    value: scaled.to_string(),
                    target: "DecimalArray",
                }
            })?;
            data.push(val);
        }
        Ok(DecimalArray {
            data: data.into(),
            null_mask: src.null_mask.clone(),
            precision,
            scale,
        })
    }

    /// Changes the scale of this array, adjusting raw values to preserve
    /// the represented decimal quantity.
    ///
    /// When `new_scale > self.scale`, raw values are multiplied by
    /// `10^(new_scale - old_scale)` to add fractional precision. When
    /// `new_scale < self.scale`, raw values are divided by
    /// `10^(old_scale - new_scale)`, truncating toward zero.
    ///
    /// Returns `MinarrowError::Overflow` if any multiplication overflows
    /// the backing integer type. The null mask is preserved unchanged.
    pub fn rescale(&self, new_scale: i8) -> Result<Self, crate::enums::error::MinarrowError> {
        use num_traits::NumCast;
        let diff = (new_scale as i32) - (self.scale as i32);
        let mut data = Vec64::with_capacity(self.len());

        if diff == 0 {
            // No change needed, clone the data
            return Ok(Self {
                data: self.data.clone(),
                null_mask: self.null_mask.clone(),
                precision: self.precision,
                scale: new_scale,
            });
        } else if diff > 0 {
            // Scale up: multiply raw values
            let factor = 10_i128.pow(diff as u32);
            for &raw in self.data.iter() {
                let wide = raw.to_i128().unwrap();
                let scaled = wide.checked_mul(factor).ok_or_else(|| {
                    crate::enums::error::MinarrowError::Overflow {
                        value: wide.to_string(),
                        target: "DecimalArray",
                    }
                })?;
                let val: T = NumCast::from(scaled).ok_or_else(|| {
                    crate::enums::error::MinarrowError::Overflow {
                        value: scaled.to_string(),
                        target: "DecimalArray",
                    }
                })?;
                data.push(val);
            }
        } else {
            // Scale down: divide raw values (truncating toward zero)
            let factor = 10_i128.pow((-diff) as u32);
            for &raw in self.data.iter() {
                let wide = raw.to_i128().unwrap();
                let scaled = wide / factor;
                let val: T = NumCast::from(scaled).ok_or_else(|| {
                    crate::enums::error::MinarrowError::Overflow {
                        value: scaled.to_string(),
                        target: "DecimalArray",
                    }
                })?;
                data.push(val);
            }
        }

        Ok(Self {
            data: data.into(),
            null_mask: self.null_mask.clone(),
            precision: self.precision,
            scale: new_scale,
        })
    }
}

// ---------------------------------------------------------------------------
// Width conversions - explicit methods
// ---------------------------------------------------------------------------

impl DecimalArray<i32> {
    /// Widens to `DecimalArray<i64>` (lossless).
    ///
    /// Every i32 value fits in i64 without overflow. Precision, scale, and
    /// the null mask propagate unchanged.
    pub fn to_dec64(&self) -> DecimalArray<i64> {
        let data: Vec64<i64> = self.data.iter().map(|&v| v as i64).collect();
        DecimalArray {
            data: data.into(),
            null_mask: self.null_mask.clone(),
            precision: self.precision,
            scale: self.scale,
        }
    }

    /// Widens to `DecimalArray<i128>` (lossless).
    ///
    /// Every i32 value fits in i128 without overflow. Precision, scale, and
    /// the null mask propagate unchanged.
    pub fn to_dec128(&self) -> DecimalArray<i128> {
        let data: Vec64<i128> = self.data.iter().map(|&v| v as i128).collect();
        DecimalArray {
            data: data.into(),
            null_mask: self.null_mask.clone(),
            precision: self.precision,
            scale: self.scale,
        }
    }
}

impl DecimalArray<i64> {
    /// Widens to `DecimalArray<i128>` (lossless).
    ///
    /// Every i64 value fits in i128 without overflow. Precision, scale, and
    /// the null mask propagate unchanged.
    pub fn to_dec128(&self) -> DecimalArray<i128> {
        let data: Vec64<i128> = self.data.iter().map(|&v| v as i128).collect();
        DecimalArray {
            data: data.into(),
            null_mask: self.null_mask.clone(),
            precision: self.precision,
            scale: self.scale,
        }
    }

    /// Narrows to `DecimalArray<i32>`, returning an error if any value
    /// exceeds the i32 range.
    ///
    /// Precision, scale, and the null mask propagate unchanged on success.
    pub fn to_dec32(&self) -> Result<DecimalArray<i32>, crate::enums::error::MinarrowError> {
        let mut data = Vec64::with_capacity(self.len());
        for &v in self.data.iter() {
            let narrow = i32::try_from(v).map_err(|_| {
                crate::enums::error::MinarrowError::Overflow {
                    value: v.to_string(),
                    target: "DecimalArray<i32>",
                }
            })?;
            data.push(narrow);
        }
        Ok(DecimalArray {
            data: data.into(),
            null_mask: self.null_mask.clone(),
            precision: self.precision,
            scale: self.scale,
        })
    }
}

impl DecimalArray<i128> {
    /// Narrows to `DecimalArray<i64>`, returning an error if any value
    /// exceeds the i64 range.
    ///
    /// Precision, scale, and the null mask propagate unchanged on success.
    pub fn to_dec64(&self) -> Result<DecimalArray<i64>, crate::enums::error::MinarrowError> {
        let mut data = Vec64::with_capacity(self.len());
        for &v in self.data.iter() {
            let narrow = i64::try_from(v).map_err(|_| {
                crate::enums::error::MinarrowError::Overflow {
                    value: v.to_string(),
                    target: "DecimalArray<i64>",
                }
            })?;
            data.push(narrow);
        }
        Ok(DecimalArray {
            data: data.into(),
            null_mask: self.null_mask.clone(),
            precision: self.precision,
            scale: self.scale,
        })
    }

    /// Narrows to `DecimalArray<i32>`, returning an error if any value
    /// exceeds the i32 range.
    ///
    /// Precision, scale, and the null mask propagate unchanged on success.
    pub fn to_dec32(&self) -> Result<DecimalArray<i32>, crate::enums::error::MinarrowError> {
        let mut data = Vec64::with_capacity(self.len());
        for &v in self.data.iter() {
            let narrow = i32::try_from(v).map_err(|_| {
                crate::enums::error::MinarrowError::Overflow {
                    value: v.to_string(),
                    target: "DecimalArray<i32>",
                }
            })?;
            data.push(narrow);
        }
        Ok(DecimalArray {
            data: data.into(),
            null_mask: self.null_mask.clone(),
            precision: self.precision,
            scale: self.scale,
        })
    }
}

// ---------------------------------------------------------------------------
// Parallel iterators (feature-gated)
// ---------------------------------------------------------------------------

#[cfg(feature = "parallel_proc")]
impl<T> DecimalArray<T>
where
    T: Integer + Send + Sync + Copy + 'static,
{
    /// Parallel iterator over the backing buffer.
    ///
    /// Yields `&T` for every entry, regardless of null status. Consult the
    /// null-mask separately for null awareness.
    #[inline]
    pub fn par_iter(&self) -> rayon::slice::Iter<'_, T> {
        self.data.par_iter()
    }

    /// Parallel iterator with null awareness.
    ///
    /// Yields `None` for null entries and `Some(&T)` for valid values.
    #[inline]
    pub fn par_iter_opt(
        &self,
    ) -> impl rayon::prelude::ParallelIterator<Item = Option<&T>> + '_ {
        use rayon::prelude::*;
        let nmask = self.null_mask();
        self.data.par_iter().enumerate().map(move |(idx, val)| {
            if nmask.map(|m| !m.get(idx)).unwrap_or(false) {
                None
            } else {
                Some(val)
            }
        })
    }

    /// Parallel mutable iterator over the backing buffer.
    ///
    /// Zero-copy iteration giving mutable access to underlying values.
    #[inline]
    pub fn par_iter_mut(&mut self) -> rayon::slice::IterMut<'_, T> {
        self.data.par_iter_mut()
    }

    /// Parallel iterator over a range of rows with null awareness.
    ///
    /// Iterates in parallel over the window `[start, end)`, yielding `None`
    /// for null entries and `Some(&T)` for valid values.
    #[inline]
    pub fn par_iter_range(
        &self,
        start: usize,
        end: usize,
    ) -> impl rayon::prelude::ParallelIterator<Item = Option<&T>> + '_
    where
        for<'r> &'r T: Send,
    {
        use rayon::prelude::*;
        let nmask = self.null_mask();
        let data = &self.data;
        debug_assert!(start <= end && end <= data.len());
        (start..end).into_par_iter().map(move |i| {
            if nmask.map(|m| !m.get(i)).unwrap_or(false) {
                None
            } else {
                Some(&data[i])
            }
        })
    }

    /// Parallel iterator over a range of rows with null awareness.
    ///
    /// Iterates in parallel over the window `[start, end)`, yielding `None`
    /// for null entries and `Some(&T)` for valid values.
    pub fn par_iter_range_opt(
        &self,
        start: usize,
        end: usize,
    ) -> impl rayon::prelude::ParallelIterator<Item = Option<&T>> + '_ {
        use rayon::prelude::*;
        let nmask = self.null_mask();
        let data = &self.data;
        (start..end).into_par_iter().map(move |i| {
            if nmask.map(|m| !m.get(i)).unwrap_or(false) {
                None
            } else {
                Some(&data[i])
            }
        })
    }

    /// Unchecked parallel iterator over a range of rows.
    ///
    /// Iterates in parallel over the window `[start, end)` without bounds checks,
    /// yielding `&T` for every entry regardless of null status.
    /// Caller must ensure `[start, end)` is within bounds.
    #[inline]
    pub unsafe fn par_iter_range_unchecked(
        &self,
        start: usize,
        end: usize,
    ) -> impl rayon::prelude::ParallelIterator<Item = &T> + '_ {
        use rayon::prelude::*;
        let data = &self.data;
        (start..end)
            .into_par_iter()
            .map(move |i| unsafe { data.get_unchecked(i) })
    }

    /// Unchecked parallel iterator over a range with null awareness.
    ///
    /// Iterates in parallel over the window `[start, end)` without bounds checks
    /// but honouring the null-mask, yielding `None` for null entries and
    /// `Some(&T)` for valid values. Caller must ensure `[start, end)` is within bounds.
    #[inline]
    pub unsafe fn par_iter_range_opt_unchecked(
        &self,
        start: usize,
        end: usize,
    ) -> impl rayon::prelude::ParallelIterator<Item = Option<&T>> + '_
    where
        for<'r> &'r T: Send,
    {
        use rayon::prelude::*;
        let nmask = self.null_mask();
        let data = &self.data;
        (start..end).into_par_iter().map(move |i| unsafe {
            if nmask.map(|m| !m.get_unchecked(i)).unwrap_or(false) {
                None
            } else {
                Some(data.get_unchecked(i))
            }
        })
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structs::bitmask::Bitmask;
    use crate::traits::masked_array::MaskedArray;
    use crate::vec64;

    // -----------------------------------------------------------------------
    // Construction
    // -----------------------------------------------------------------------

    #[test]
    fn test_default() {
        let arr = DecimalArray::<i32>::default();
        assert_eq!(arr.data.len(), 0);
        assert!(arr.null_mask().is_none());
        assert_eq!(arr.precision, 0);
        assert_eq!(arr.scale, 0);
    }

    #[test]
    fn test_with_capacity() {
        let mut arr = DecimalArray::<i64>::with_capacity(8, true, 10, 2);
        assert_eq!(arr.data.len(), 0);
        assert!(arr.data.capacity() >= 8);
        assert!(arr.null_mask().is_some());
        assert_eq!(arr.precision, 10);
        assert_eq!(arr.scale, 2);
        assert_eq!(arr.null_count(), 0);

        arr.push(100);
        arr.push(200);
        assert_eq!(arr.null_count(), 0);

        arr.push_null();
        assert_eq!(arr.null_count(), 1);
    }

    #[test]
    fn test_from_slice() {
        let arr = DecimalArray::<i32>::from_slice(&[12345, 67890], 10, 2);
        assert_eq!(arr.len(), 2);
        assert_eq!(arr.precision, 10);
        assert_eq!(arr.scale, 2);
        assert_eq!(arr.get(0), Some(12345));
        assert_eq!(arr.get(1), Some(67890));
    }

    #[test]
    fn test_from_vec() {
        let arr = DecimalArray::<i64>::from_vec(vec![100, 200, 300], 5, 1);
        assert_eq!(arr.len(), 3);
        assert_eq!(arr.precision, 5);
        assert_eq!(arr.scale, 1);
    }

    #[test]
    fn test_new_with_null_mask() {
        let data = vec64![10i32, 20, 30];
        let mut mask = Bitmask::new_set_all(3, true);
        mask.set(1, false);
        let arr = DecimalArray::new(data, Some(mask), 5, 2);
        assert_eq!(arr.get(0), Some(10));
        assert_eq!(arr.get(1), None);
        assert_eq!(arr.get(2), Some(30));
    }

    // -----------------------------------------------------------------------
    // Push, get, set
    // -----------------------------------------------------------------------

    #[test]
    fn test_push_and_get_no_null_mask() {
        let mut arr = DecimalArray::<i64>::with_capacity(4, false, 10, 2);
        arr.push(12345);
        arr.push(-67890);
        assert_eq!(arr.get(0), Some(12345));
        assert_eq!(arr.get(1), Some(-67890));
        assert!(!arr.is_null(0));
        assert!(!arr.is_null(1));
    }

    #[test]
    fn test_push_and_get_with_null_mask() {
        let mut arr = DecimalArray::<i32>::with_capacity(3, true, 5, 1);
        arr.push(42);
        arr.push_null();
        arr.push(7);
        assert_eq!(arr.len(), 3);
        assert_eq!(arr.get(0), Some(42));
        assert_eq!(arr.get(1), None);
        assert_eq!(arr.get(2), Some(7));
        assert!(!arr.is_null(0));
        assert!(arr.is_null(1));
        assert!(!arr.is_null(2));
    }

    #[test]
    fn test_push_null_auto_mask() {
        let mut arr = DecimalArray::<i32>::from_slice(&[], 10, 2);
        arr.push_null();
        assert_eq!(arr.data, vec64![0]);
        assert!(arr.is_null(0));
        assert!(arr.null_mask().is_some());
    }

    #[test]
    fn test_set_and_set_null() {
        let mut arr = DecimalArray::<i32>::with_capacity(3, true, 10, 2);
        arr.push(100);
        arr.push(200);
        arr.push(300);
        arr.set(1, 222);
        assert_eq!(arr.get(1), Some(222));
        arr.set_null(2);
        assert_eq!(arr.get(2), None);
        assert!(arr.is_null(2));
    }

    #[test]
    fn test_out_of_bounds() {
        let arr = DecimalArray::<i64>::from_slice(&[], 10, 2);
        assert_eq!(arr.get(0), None);
        assert_eq!(arr.get(100), None);
    }

    // -----------------------------------------------------------------------
    // Bulk operations
    // -----------------------------------------------------------------------

    #[test]
    fn test_bulk_push_nulls() {
        let mut arr = DecimalArray::<i32>::with_capacity(8, true, 10, 2);
        arr.push(19);
        arr.push_nulls(3);
        assert_eq!(arr.len(), 4);
        assert_eq!(arr.get(0), Some(19));
        assert_eq!(arr.get(1), None);
        assert_eq!(arr.get(3), None);
        assert!(arr.is_null(2));
    }

    #[test]
    fn test_extend_from_slice() {
        let mut arr = DecimalArray::<i32>::with_capacity(10, false, 10, 2);
        arr.push(100);
        arr.extend_from_slice(&[200, 300, 400]);
        assert_eq!(arr.len(), 4);
        assert_eq!(arr.get(0), Some(100));
        assert_eq!(arr.get(3), Some(400));
    }

    #[test]
    fn test_extend_from_iter_with_capacity() {
        let mut arr = DecimalArray::<i64>::with_capacity(3, false, 10, 2);
        arr.extend_from_iter_with_capacity(vec![10i64, 20, 30].into_iter(), 3);
        assert_eq!(arr.len(), 3);
        assert_eq!(arr.get(0), Some(10));
        assert_eq!(arr.get(2), Some(30));
    }

    #[test]
    fn test_fill() {
        let arr = DecimalArray::<i32>::fill(42, 100);
        assert_eq!(arr.len(), 100);
        for i in 0..100 {
            assert_eq!(arr.get(i), Some(42));
        }
    }

    // -----------------------------------------------------------------------
    // Slice clone - precision/scale propagation
    // -----------------------------------------------------------------------

    #[test]
    fn test_slice_clone_propagates_precision_scale() {
        let mut arr = DecimalArray::<i32>::from_slice(&[10, 20, 30, 40, 50], 10, 3);
        arr.set_null_mask(Some(Bitmask::new_set_all(5, true)));
        arr.set_null(3);

        let sliced = arr.slice_clone(1, 3);
        assert_eq!(sliced.len(), 3);
        assert_eq!(sliced.precision, 10);
        assert_eq!(sliced.scale, 3);
        assert_eq!(sliced.get(0), Some(20));
        assert_eq!(sliced.get(1), Some(30));
        assert_eq!(sliced.get(2), None);
        assert_eq!(sliced.null_count(), 1);
    }

    // -----------------------------------------------------------------------
    // Append array - precision/scale validation
    // -----------------------------------------------------------------------

    #[test]
    fn test_append_array_matching_metadata() {
        let mut arr1 = DecimalArray::<i32>::from_slice(&[10, 20, 30], 10, 2);
        let arr2 = DecimalArray::<i32>::from_slice(&[40, 50], 10, 2);
        arr1.append_array(&arr2);
        assert_eq!(arr1.len(), 5);
        assert_eq!(arr1.get(0), Some(10));
        assert_eq!(arr1.get(4), Some(50));
    }

    #[test]
    #[should_panic(expected = "precision/scale mismatch")]
    fn test_append_array_precision_mismatch_panics() {
        let mut arr1 = DecimalArray::<i32>::from_slice(&[10], 10, 2);
        let arr2 = DecimalArray::<i32>::from_slice(&[20], 5, 2);
        arr1.append_array(&arr2);
    }

    #[test]
    #[should_panic(expected = "precision/scale mismatch")]
    fn test_append_array_scale_mismatch_panics() {
        let mut arr1 = DecimalArray::<i32>::from_slice(&[10], 10, 2);
        let arr2 = DecimalArray::<i32>::from_slice(&[20], 10, 3);
        arr1.append_array(&arr2);
    }

    #[test]
    fn test_append_array_with_nulls() {
        let mut arr1 = DecimalArray::<i32>::with_capacity(3, true, 10, 2);
        arr1.push(60);
        arr1.push_null();
        arr1.push(70);

        let mut arr2 = DecimalArray::<i32>::with_capacity(2, true, 10, 2);
        arr2.push_null();
        arr2.push(80);

        arr1.append_array(&arr2);
        assert_eq!(arr1.len(), 5);
        let vals: Vec<Option<i32>> = (0..arr1.len()).map(|i| arr1.get(i)).collect();
        assert_eq!(vals, vec![Some(60), None, Some(70), None, Some(80)]);
        assert_eq!(arr1.null_count(), 2);
    }

    // -----------------------------------------------------------------------
    // Split - precision/scale propagation
    // -----------------------------------------------------------------------

    #[test]
    fn test_split_propagates_precision_scale() {
        let arr = DecimalArray::<i64>::from_slice(&[100, 200, 300, 400], 12, 4);
        let (left, right) = arr.split(2).unwrap();
        assert_eq!(left.len(), 2);
        assert_eq!(right.len(), 2);
        assert_eq!(left.precision, 12);
        assert_eq!(left.scale, 4);
        assert_eq!(right.precision, 12);
        assert_eq!(right.scale, 4);
        assert_eq!(left.get(0), Some(100));
        assert_eq!(right.get(0), Some(300));
    }

    // -----------------------------------------------------------------------
    // Delete range
    // -----------------------------------------------------------------------

    #[test]
    fn test_delete_range() {
        let mut arr = DecimalArray::<i32>::from_slice(&[10, 20, 30, 40, 50], 10, 2);
        arr.delete_range(1, 3);
        assert_eq!(arr.len(), 3);
        assert_eq!(arr.get(0), Some(10));
        assert_eq!(arr.get(1), Some(40));
        assert_eq!(arr.get(2), Some(50));
    }

    // -----------------------------------------------------------------------
    // Insert rows
    // -----------------------------------------------------------------------

    #[test]
    fn test_insert_rows() {
        let mut arr = DecimalArray::<i32>::from_slice(&[10, 40, 50], 10, 2);
        let insert = DecimalArray::<i32>::from_slice(&[20, 30], 10, 2);
        arr.insert_rows(1, &insert).unwrap();
        assert_eq!(arr.len(), 5);
        let vals: Vec<Option<i32>> = (0..5).map(|i| arr.get(i)).collect();
        assert_eq!(
            vals,
            vec![Some(10), Some(20), Some(30), Some(40), Some(50)]
        );
    }

    // -----------------------------------------------------------------------
    // Display - scale-aware formatting
    // -----------------------------------------------------------------------

    #[test]
    fn test_format_decimal_value_positive_scale() {
        assert_eq!(format_decimal_value(12345i64, 2), "123.45");
        assert_eq!(format_decimal_value(-12345i64, 2), "-123.45");
        assert_eq!(format_decimal_value(5i32, 2), "0.05");
        assert_eq!(format_decimal_value(50i32, 2), "0.50");
        assert_eq!(format_decimal_value(0i32, 3), "0.000");
        assert_eq!(format_decimal_value(-1i64, 1), "-0.1");
    }

    #[test]
    fn test_format_decimal_value_zero_scale() {
        assert_eq!(format_decimal_value(12345i64, 0), "12345");
        assert_eq!(format_decimal_value(-99i32, 0), "-99");
        assert_eq!(format_decimal_value(0i32, 0), "0");
    }

    #[test]
    fn test_format_decimal_value_negative_scale() {
        assert_eq!(format_decimal_value(12345i64, -2), "1234500");
        assert_eq!(format_decimal_value(-5i32, -3), "-5000");
        assert_eq!(format_decimal_value(0i32, -1), "00");
    }

    #[test]
    fn test_display_positive_scale() {
        let arr = DecimalArray::<i64>::from_slice(&[12345, -67890, 5], 10, 2);
        let display = format!("{}", arr);
        assert!(display.contains("123.45"));
        assert!(display.contains("-678.90"));
        assert!(display.contains("0.05"));
        assert!(display.contains("precision: 10"));
        assert!(display.contains("scale: 2"));
    }

    #[test]
    fn test_display_zero_scale() {
        let arr = DecimalArray::<i32>::from_slice(&[100, 200], 5, 0);
        let display = format!("{}", arr);
        assert!(display.contains("100"));
        assert!(display.contains("200"));
    }

    #[test]
    fn test_display_negative_scale() {
        let arr = DecimalArray::<i32>::from_slice(&[12345], 10, -2);
        let display = format!("{}", arr);
        assert!(display.contains("1234500"));
    }

    #[test]
    fn test_display_with_nulls() {
        let mut arr = DecimalArray::<i32>::with_capacity(3, true, 10, 2);
        arr.push(12345);
        arr.push_null();
        arr.push(67890);
        let display = format!("{}", arr);
        assert!(display.contains("null"));
        assert!(display.contains("nulls: 1"));
    }

    // -----------------------------------------------------------------------
    // Shape
    // -----------------------------------------------------------------------

    #[test]
    fn test_shape() {
        let arr = DecimalArray::<i32>::from_slice(&[1, 2, 3], 5, 0);
        assert_eq!(arr.shape(), ShapeDim::Rank1(3));
    }

    // -----------------------------------------------------------------------
    // Concatenate
    // -----------------------------------------------------------------------

    #[test]
    fn test_concat_matching_scale() {
        let arr1 = DecimalArray::<i32>::from_slice(&[100, 200], 10, 2);
        let arr2 = DecimalArray::<i32>::from_slice(&[300, 400], 10, 2);
        let result = arr1.concat(arr2).unwrap();
        assert_eq!(result.len(), 4);
        assert_eq!(result.get(0), Some(100));
        assert_eq!(result.get(3), Some(400));
        assert_eq!(result.precision, 10);
        assert_eq!(result.scale, 2);
    }

    #[test]
    fn test_concat_mismatched_precision_errors() {
        let arr1 = DecimalArray::<i64>::from_slice(&[100], 8, 2);
        let arr2 = DecimalArray::<i64>::from_slice(&[200], 12, 2);
        let err = arr1.clone().concat(arr2.clone()).unwrap_err();
        assert!(
            format!("{}", err).contains("precision mismatch"),
            "Expected precision mismatch error, got: {}",
            err
        );
        // The mismatch is symmetric: the wider precision first is also an error.
        assert!(arr2.concat(arr1).is_err());
    }

    #[test]
    fn test_concat_mismatched_scale_errors() {
        let arr1 = DecimalArray::<i32>::from_slice(&[100], 10, 2);
        let arr2 = DecimalArray::<i32>::from_slice(&[200], 10, 3);
        let result = arr1.concat(arr2);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(
            format!("{}", err).contains("scale mismatch"),
            "Expected scale mismatch error, got: {}",
            err
        );
    }

    #[test]
    fn test_concat_with_nulls() {
        let mut arr1 = DecimalArray::<i32>::with_capacity(2, true, 10, 2);
        arr1.push(10);
        arr1.push_null();

        let mut arr2 = DecimalArray::<i32>::with_capacity(2, true, 10, 2);
        arr2.push_null();
        arr2.push(40);

        let result = arr1.concat(arr2).unwrap();
        assert_eq!(result.len(), 4);
        assert_eq!(result.get(0), Some(10));
        assert_eq!(result.get(1), None);
        assert_eq!(result.get(2), None);
        assert_eq!(result.get(3), Some(40));
        assert_eq!(result.null_count(), 2);
    }

    // -----------------------------------------------------------------------
    // Is empty and len
    // -----------------------------------------------------------------------

    #[test]
    fn test_is_empty_and_len() {
        let mut arr = DecimalArray::<i32>::from_slice(&[], 10, 2);
        assert!(arr.is_empty());
        arr.push(1);
        assert!(!arr.is_empty());
        assert_eq!(arr.len(), 1);
    }

    // -----------------------------------------------------------------------
    // Null mask replace
    // -----------------------------------------------------------------------

    #[test]
    fn test_null_mask_replace() {
        let mut arr = DecimalArray::<i32>::from_slice(&[9], 10, 2);
        let mut mask = Bitmask::new_set_all(1, false);
        mask.set(0, true);
        arr.set_null_mask(Some(mask));
        assert!(!arr.is_null(0));
    }

    // -----------------------------------------------------------------------
    // i128 type
    // -----------------------------------------------------------------------

    #[test]
    fn test_decimal128_basic() {
        let mut arr = DecimalArray::<i128>::with_capacity(4, true, 38, 10);
        arr.push(123456789012345);
        arr.push(-987654321098765);
        arr.push_null();
        arr.push(0);
        assert_eq!(arr.len(), 4);
        assert_eq!(arr.get(0), Some(123456789012345));
        assert_eq!(arr.get(1), Some(-987654321098765));
        assert_eq!(arr.get(2), None);
        assert_eq!(arr.get(3), Some(0));
        assert_eq!(arr.precision, 38);
        assert_eq!(arr.scale, 10);
    }

    #[test]
    fn test_decimal128_from_slice() {
        let arr = DecimalArray::<i128>::from_slice(&[100i128, 200, 300], 38, 18);
        assert_eq!(arr.len(), 3);
        assert_eq!(arr.precision, 38);
        assert_eq!(arr.scale, 18);
    }

    #[test]
    fn test_decimal128_display() {
        let arr = DecimalArray::<i128>::from_slice(&[12345i128], 38, 2);
        let display = format!("{}", arr);
        assert!(display.contains("123.45"));
    }

    #[test]
    fn test_decimal128_concat() {
        let arr1 = DecimalArray::<i128>::from_slice(&[100], 38, 10);
        let arr2 = DecimalArray::<i128>::from_slice(&[200], 38, 10);
        let result = arr1.concat(arr2).unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(result.get(0), Some(100));
        assert_eq!(result.get(1), Some(200));
    }

    #[test]
    fn test_decimal128_slice_clone() {
        let arr = DecimalArray::<i128>::from_slice(&[10, 20, 30, 40], 38, 5);
        let sliced = arr.slice_clone(1, 2);
        assert_eq!(sliced.len(), 2);
        assert_eq!(sliced.precision, 38);
        assert_eq!(sliced.scale, 5);
        assert_eq!(sliced.get(0), Some(20));
        assert_eq!(sliced.get(1), Some(30));
    }

    // -----------------------------------------------------------------------
    // i128 trait impls
    // -----------------------------------------------------------------------

    #[test]
    fn test_i128_integer_trait() {
        use crate::traits::type_unions::Integer;
        let val: i128 = 42;
        assert_eq!(val.to_usize(), 42usize);
        assert_eq!(i128::from_usize(99), 99i128);
    }

    #[test]
    fn test_i128_numeric_trait() {
        use crate::traits::type_unions::Numeric;
        fn is_numeric<T: Numeric>(_: T) {}
        is_numeric(42i128);
    }

    #[test]
    fn test_i128_primitive_trait() {
        use crate::traits::type_unions::Primitive;
        fn is_primitive<T: Primitive>(_: T) {}
        is_primitive(42i128);
    }

    // -----------------------------------------------------------------------
    // DecimalArray<i32> and DecimalArray<i64> also compile
    // -----------------------------------------------------------------------

    #[test]
    fn test_decimal32_basic() {
        let arr = DecimalArray::<i32>::from_slice(&[12345, -67890], 9, 4);
        assert_eq!(arr.len(), 2);
        assert_eq!(arr.get(0), Some(12345));
        assert_eq!(arr.get(1), Some(-67890));
        assert_eq!(arr.precision, 9);
        assert_eq!(arr.scale, 4);
    }

    #[test]
    fn test_decimal64_basic() {
        let arr = DecimalArray::<i64>::from_slice(&[1234567890, -9876543210], 18, 6);
        assert_eq!(arr.len(), 2);
        assert_eq!(arr.get(0), Some(1234567890));
        assert_eq!(arr.get(1), Some(-9876543210));
        assert_eq!(arr.precision, 18);
        assert_eq!(arr.scale, 6);
    }

    // -----------------------------------------------------------------------
    // Extend from slice with nulls
    // -----------------------------------------------------------------------

    #[test]
    fn test_extend_from_slice_with_nulls() {
        let mut arr = DecimalArray::<i32>::with_capacity(10, true, 10, 2);
        arr.push(100);
        arr.push_null();

        arr.extend_from_slice(&[200, 300, 400]);

        assert_eq!(arr.len(), 5);
        assert_eq!(arr.get(0), Some(100));
        assert_eq!(arr.get(1), None);
        assert_eq!(arr.get(2), Some(200));
        assert_eq!(arr.get(3), Some(300));
        assert_eq!(arr.get(4), Some(400));
    }

    // -----------------------------------------------------------------------
    // Append range
    // -----------------------------------------------------------------------

    #[test]
    fn test_append_range() {
        let mut arr1 = DecimalArray::<i32>::from_slice(&[10, 20], 10, 2);
        let arr2 = DecimalArray::<i32>::from_slice(&[30, 40, 50, 60], 10, 2);
        arr1.append_range(&arr2, 1, 2).unwrap();
        assert_eq!(arr1.len(), 4);
        assert_eq!(arr1.get(2), Some(40));
        assert_eq!(arr1.get(3), Some(50));
    }

    #[test]
    fn test_append_range_out_of_bounds() {
        let mut arr1 = DecimalArray::<i32>::from_slice(&[10], 10, 2);
        let arr2 = DecimalArray::<i32>::from_slice(&[20, 30], 10, 2);
        let result = arr1.append_range(&arr2, 1, 5);
        assert!(result.is_err());
    }

    // -----------------------------------------------------------------------
    // arrow_type
    // -----------------------------------------------------------------------

    #[test]
    fn test_arrow_type_decimal32() {
        use crate::ffi::arrow_dtype::ArrowType;
        let arr = DecimalArray::<i32>::from_slice(&[1], 9, 2);
        assert_eq!(arr.arrow_type(), ArrowType::Decimal32(9, 2));
    }

    #[test]
    fn test_arrow_type_decimal64() {
        use crate::ffi::arrow_dtype::ArrowType;
        let arr = DecimalArray::<i64>::from_slice(&[1], 18, 4);
        assert_eq!(arr.arrow_type(), ArrowType::Decimal64(18, 4));
    }

    #[test]
    fn test_arrow_type_decimal128() {
        use crate::ffi::arrow_dtype::ArrowType;
        let arr = DecimalArray::<i128>::from_slice(&[1], 38, 10);
        assert_eq!(arr.arrow_type(), ArrowType::Decimal128(38, 10));
    }

    // -----------------------------------------------------------------------
    // Widening From impls
    // -----------------------------------------------------------------------

    #[test]
    fn test_widen_decimal32_to_decimal64() {
        let arr32 = DecimalArray::<i32>::from_slice(&[12345, -67890], 9, 2);
        let arr64 = DecimalArray::<i64>::from(arr32);
        assert_eq!(arr64.len(), 2);
        assert_eq!(arr64.get(0), Some(12345i64));
        assert_eq!(arr64.get(1), Some(-67890i64));
        assert_eq!(arr64.precision, 9);
        assert_eq!(arr64.scale, 2);
    }

    #[test]
    fn test_widen_decimal64_to_decimal128() {
        let arr64 = DecimalArray::<i64>::from_slice(&[999999999999, -1], 18, 6);
        let arr128 = DecimalArray::<i128>::from(arr64);
        assert_eq!(arr128.len(), 2);
        assert_eq!(arr128.get(0), Some(999999999999i128));
        assert_eq!(arr128.get(1), Some(-1i128));
        assert_eq!(arr128.precision, 18);
        assert_eq!(arr128.scale, 6);
    }

    #[test]
    fn test_widen_preserves_null_mask() {
        let mut arr32 = DecimalArray::<i32>::with_capacity(3, true, 9, 2);
        arr32.push(100);
        arr32.push_null();
        arr32.push(300);
        let arr64 = DecimalArray::<i64>::from(arr32);
        assert_eq!(arr64.len(), 3);
        assert_eq!(arr64.get(0), Some(100i64));
        assert_eq!(arr64.get(1), None);
        assert_eq!(arr64.get(2), Some(300i64));
        assert_eq!(arr64.null_count(), 1);
    }

    // -----------------------------------------------------------------------
    // Arc<DecimalArray> MaskedArray delegation
    // -----------------------------------------------------------------------

    #[test]
    fn test_arc_masked_array_delegation() {
        let mut arc_arr = std::sync::Arc::new(
            DecimalArray::<i32>::from_slice(&[10, 20, 30], 9, 2),
        );
        assert_eq!(arc_arr.len(), 3);
        assert_eq!(arc_arr.get(0), Some(10));

        // Copy-on-write push
        arc_arr.push(40);
        assert_eq!(arc_arr.len(), 4);
        assert_eq!(arc_arr.get(3), Some(40));
    }

    // -----------------------------------------------------------------------
    // Consolidate view tuples
    // -----------------------------------------------------------------------

    #[cfg(feature = "chunked")]
    mod consolidate_tests {
        use super::*;
        use crate::traits::consolidate::Consolidate;

        #[test]
        fn consolidate_single_full_window() {
            let arr = DecimalArray::<i32>::from_slice(&[10, 20, 30], 10, 2);
            let views = vec![(&arr, 0, 3)];
            let result = views.consolidate();
            assert_eq!(result.len(), 3);
            assert_eq!(result.precision, 10);
            assert_eq!(result.scale, 2);
            assert_eq!(result.get(0), Some(10));
            assert_eq!(result.get(1), Some(20));
            assert_eq!(result.get(2), Some(30));
        }

        #[test]
        fn consolidate_windowed_offset() {
            let arr = DecimalArray::<i64>::from_slice(&[100, 200, 300, 400, 500], 18, 4);
            let views = vec![(&arr, 1, 3)];
            let result = views.consolidate();
            assert_eq!(result.len(), 3);
            assert_eq!(result.precision, 18);
            assert_eq!(result.scale, 4);
            assert_eq!(result.get(0), Some(200));
            assert_eq!(result.get(1), Some(300));
            assert_eq!(result.get(2), Some(400));
        }

        #[test]
        fn consolidate_multiple_windows() {
            let arr1 = DecimalArray::<i32>::from_slice(&[10, 20, 30], 10, 2);
            let arr2 = DecimalArray::<i32>::from_slice(&[40, 50], 10, 2);
            let views = vec![(&arr1, 0, 3), (&arr2, 0, 2)];
            let result = views.consolidate();
            assert_eq!(result.len(), 5);
            assert_eq!(result.precision, 10);
            assert_eq!(result.scale, 2);
            assert_eq!(result.get(0), Some(10));
            assert_eq!(result.get(4), Some(50));
        }

        #[test]
        fn consolidate_with_null_mask_propagation() {
            let mut arr1 = DecimalArray::<i32>::with_capacity(3, true, 10, 2);
            arr1.push(10);
            arr1.push_null();
            arr1.push(30);

            let arr2 = DecimalArray::<i32>::from_slice(&[40, 50], 10, 2);

            let views = vec![(&arr1, 0, 3), (&arr2, 0, 2)];
            let result = views.consolidate();
            assert_eq!(result.len(), 5);
            assert_eq!(result.get(0), Some(10));
            assert_eq!(result.get(1), None);
            assert_eq!(result.get(2), Some(30));
            assert_eq!(result.get(3), Some(40));
            assert_eq!(result.get(4), Some(50));
            assert_eq!(result.null_count(), 1);
        }

        #[test]
        fn consolidate_decimal128() {
            let arr = DecimalArray::<i128>::from_slice(&[100, 200, 300], 38, 10);
            let views = vec![(&arr, 1, 2)];
            let result = views.consolidate();
            assert_eq!(result.len(), 2);
            assert_eq!(result.precision, 38);
            assert_eq!(result.scale, 10);
            assert_eq!(result.get(0), Some(200i128));
            assert_eq!(result.get(1), Some(300i128));
        }

        #[test]
        fn consolidate_cross_chunk_with_nulls_in_both() {
            let mut arr1 = DecimalArray::<i64>::with_capacity(2, true, 18, 6);
            arr1.push(100);
            arr1.push_null();

            let mut arr2 = DecimalArray::<i64>::with_capacity(2, true, 18, 6);
            arr2.push_null();
            arr2.push(400);

            let views = vec![(&arr1, 0, 2), (&arr2, 0, 2)];
            let result = views.consolidate();
            assert_eq!(result.len(), 4);
            assert_eq!(result.get(0), Some(100));
            assert_eq!(result.get(1), None);
            assert_eq!(result.get(2), None);
            assert_eq!(result.get(3), Some(400));
            assert_eq!(result.null_count(), 2);
        }
    }

    // -----------------------------------------------------------------------
    // to_float64_array
    // -----------------------------------------------------------------------

    #[test]
    fn test_to_float64_array_basic() {
        // raw=12345, scale=2 -> 123.45
        let arr = DecimalArray::<i64>::from_slice(&[12345, -67890, 0], 10, 2);
        let f64_arr = arr.to_float64_array();
        assert_eq!(f64_arr.len(), 3);
        assert!((f64_arr.data[0] - 123.45).abs() < 1e-10);
        assert!((f64_arr.data[1] - (-678.90)).abs() < 1e-10);
        assert!((f64_arr.data[2] - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_to_float64_array_zero_scale() {
        let arr = DecimalArray::<i32>::from_slice(&[42, -7], 5, 0);
        let f64_arr = arr.to_float64_array();
        assert!((f64_arr.data[0] - 42.0).abs() < 1e-10);
        assert!((f64_arr.data[1] - (-7.0)).abs() < 1e-10);
    }

    #[test]
    fn test_to_float64_array_preserves_nulls() {
        let mut arr = DecimalArray::<i32>::with_capacity(3, true, 10, 2);
        arr.push(12345);
        arr.push_null();
        arr.push(67890);
        let f64_arr = arr.to_float64_array();
        assert_eq!(f64_arr.len(), 3);
        assert!(f64_arr.null_mask().is_some());
        let mask = f64_arr.null_mask().unwrap();
        assert!(mask.get(0));
        assert!(!mask.get(1));
        assert!(mask.get(2));
    }

    #[test]
    fn test_to_float64_array_i128() {
        let arr = DecimalArray::<i128>::from_slice(&[123456789012345i128], 38, 6);
        let f64_arr = arr.to_float64_array();
        assert!((f64_arr.data[0] - 123456789.012345).abs() < 1e-4);
    }

    // -----------------------------------------------------------------------
    // to_float32_array
    // -----------------------------------------------------------------------

    #[test]
    fn test_to_float32_array_basic() {
        let arr = DecimalArray::<i32>::from_slice(&[12345, -500], 10, 2);
        let f32_arr = arr.to_float32_array();
        assert_eq!(f32_arr.len(), 2);
        assert!((f32_arr.data[0] - 123.45).abs() < 0.01);
        assert!((f32_arr.data[1] - (-5.0)).abs() < 0.01);
    }

    #[test]
    fn test_to_float32_array_preserves_nulls() {
        let mut arr = DecimalArray::<i64>::with_capacity(2, true, 10, 2);
        arr.push(100);
        arr.push_null();
        let f32_arr = arr.to_float32_array();
        assert_eq!(f32_arr.len(), 2);
        assert!(f32_arr.null_mask().is_some());
        let mask = f32_arr.null_mask().unwrap();
        assert!(mask.get(0));
        assert!(!mask.get(1));
    }

    // -----------------------------------------------------------------------
    // to_int64_array
    // -----------------------------------------------------------------------

    #[test]
    fn test_to_int64_array_basic() {
        // raw=12345, scale=2 -> 12345/100 = 123 (truncating)
        let arr = DecimalArray::<i64>::from_slice(&[12345, -67890, 0], 10, 2);
        let i64_arr = arr.to_int64_array().unwrap();
        assert_eq!(i64_arr.len(), 3);
        assert_eq!(i64_arr.data[0], 123);
        assert_eq!(i64_arr.data[1], -678);
        assert_eq!(i64_arr.data[2], 0);
    }

    #[test]
    fn test_to_int64_array_truncation() {
        // raw=199, scale=2 -> 199/100 = 1 (truncated, not rounded)
        let arr = DecimalArray::<i32>::from_slice(&[199, -199], 5, 2);
        let i64_arr = arr.to_int64_array().unwrap();
        assert_eq!(i64_arr.data[0], 1);
        assert_eq!(i64_arr.data[1], -1);
    }

    #[test]
    fn test_to_int64_array_zero_scale() {
        let arr = DecimalArray::<i32>::from_slice(&[42, -7], 5, 0);
        let i64_arr = arr.to_int64_array().unwrap();
        assert_eq!(i64_arr.data[0], 42);
        assert_eq!(i64_arr.data[1], -7);
    }

    #[test]
    fn test_to_int64_array_preserves_nulls() {
        let mut arr = DecimalArray::<i64>::with_capacity(3, true, 10, 2);
        arr.push(12345);
        arr.push_null();
        arr.push(0);
        let i64_arr = arr.to_int64_array().unwrap();
        assert_eq!(i64_arr.len(), 3);
        assert!(i64_arr.null_mask().is_some());
        let mask = i64_arr.null_mask().unwrap();
        assert!(mask.get(0));
        assert!(!mask.get(1));
        assert!(mask.get(2));
    }

    #[test]
    fn test_to_int64_array_i128_overflow() {
        // i128 value too large for i64 after scaling
        let arr = DecimalArray::<i128>::from_slice(
            &[i128::MAX],
            38,
            0,
        );
        let result = arr.to_int64_array();
        assert!(result.is_err());
    }

    // -----------------------------------------------------------------------
    // to_int32_array
    // -----------------------------------------------------------------------

    #[test]
    fn test_to_int32_array_basic() {
        let arr = DecimalArray::<i64>::from_slice(&[12345, -500], 10, 2);
        let i32_arr = arr.to_int32_array().unwrap();
        assert_eq!(i32_arr.data[0], 123);
        assert_eq!(i32_arr.data[1], -5);
    }

    #[test]
    fn test_to_int32_array_overflow() {
        // raw=300000000000 / 100 = 3000000000, which exceeds i32::MAX
        let arr = DecimalArray::<i64>::from_slice(&[300_000_000_000], 18, 2);
        let result = arr.to_int32_array();
        assert!(result.is_err());
    }

    // -----------------------------------------------------------------------
    // to_uint64_array
    // -----------------------------------------------------------------------

    #[test]
    fn test_to_uint64_array_basic() {
        let arr = DecimalArray::<i64>::from_slice(&[12345, 0], 10, 2);
        let u64_arr = arr.to_uint64_array().unwrap();
        assert_eq!(u64_arr.data[0], 123);
        assert_eq!(u64_arr.data[1], 0);
    }

    #[test]
    fn test_to_uint64_array_negative_error() {
        let arr = DecimalArray::<i32>::from_slice(&[-100], 5, 0);
        let result = arr.to_uint64_array();
        assert!(result.is_err());
    }

    // -----------------------------------------------------------------------
    // to_uint32_array
    // -----------------------------------------------------------------------

    #[test]
    fn test_to_uint32_array_basic() {
        let arr = DecimalArray::<i32>::from_slice(&[50000, 0], 10, 2);
        let u32_arr = arr.to_uint32_array().unwrap();
        assert_eq!(u32_arr.data[0], 500);
        assert_eq!(u32_arr.data[1], 0);
    }

    #[test]
    fn test_to_uint32_array_negative_error() {
        let arr = DecimalArray::<i64>::from_slice(&[-1], 10, 0);
        let result = arr.to_uint32_array();
        assert!(result.is_err());
    }

    #[test]
    fn test_to_uint32_array_overflow() {
        // raw=500000000000 / 100 = 5000000000, which exceeds u32::MAX
        let arr = DecimalArray::<i64>::from_slice(&[500_000_000_000], 18, 2);
        let result = arr.to_uint32_array();
        assert!(result.is_err());
    }

    // -----------------------------------------------------------------------
    // from_integer_array
    // -----------------------------------------------------------------------

    #[test]
    fn test_from_integer_array_i64() {
        let ints = crate::IntegerArray::<i64>::from_slice(&[100, 200, 300]);
        let dec = DecimalArray::<i64>::from_integer_array(&ints, 10, 2).unwrap();
        assert_eq!(dec.len(), 3);
        assert_eq!(dec.precision, 10);
        assert_eq!(dec.scale, 2);
        // 100 * 100 = 10000
        assert_eq!(dec.data[0], 10000);
        assert_eq!(dec.data[1], 20000);
        assert_eq!(dec.data[2], 30000);
    }

    #[test]
    fn test_from_integer_array_i32_source() {
        let ints = crate::IntegerArray::<i32>::from_slice(&[5, -10]);
        let dec = DecimalArray::<i64>::from_integer_array(&ints, 10, 3).unwrap();
        // 5 * 1000 = 5000, -10 * 1000 = -10000
        assert_eq!(dec.data[0], 5000);
        assert_eq!(dec.data[1], -10000);
    }

    #[test]
    fn test_from_integer_array_preserves_nulls() {
        let mut ints = crate::IntegerArray::<i32>::with_capacity(3, true);
        ints.push(10);
        ints.push_null();
        ints.push(30);
        let dec = DecimalArray::<i64>::from_integer_array(&ints, 10, 2).unwrap();
        assert_eq!(dec.len(), 3);
        assert!(dec.null_mask().is_some());
        let mask = dec.null_mask().unwrap();
        assert!(mask.get(0));
        assert!(!mask.get(1));
        assert!(mask.get(2));
    }

    #[test]
    fn test_from_integer_array_overflow() {
        // i32::MAX * 10^9 overflows i32 range
        let ints = crate::IntegerArray::<i32>::from_slice(&[i32::MAX]);
        let result = DecimalArray::<i32>::from_integer_array(&ints, 10, 9);
        assert!(result.is_err());
    }

    #[test]
    fn test_from_integer_array_zero_scale() {
        let ints = crate::IntegerArray::<i64>::from_slice(&[42, -7]);
        let dec = DecimalArray::<i64>::from_integer_array(&ints, 5, 0).unwrap();
        assert_eq!(dec.data[0], 42);
        assert_eq!(dec.data[1], -7);
    }

    // -----------------------------------------------------------------------
    // rescale
    // -----------------------------------------------------------------------

    #[test]
    fn test_rescale_up() {
        // scale 2 -> 4: raw values multiply by 10^2 = 100
        let arr = DecimalArray::<i64>::from_slice(&[12345, -500], 10, 2);
        let rescaled = arr.rescale(4).unwrap();
        assert_eq!(rescaled.scale, 4);
        assert_eq!(rescaled.data[0], 1234500);
        assert_eq!(rescaled.data[1], -50000);
    }

    #[test]
    fn test_rescale_down() {
        // scale 4 -> 2: raw values divide by 10^2 = 100
        let arr = DecimalArray::<i64>::from_slice(&[1234500, -50099], 10, 4);
        let rescaled = arr.rescale(2).unwrap();
        assert_eq!(rescaled.scale, 2);
        assert_eq!(rescaled.data[0], 12345);
        // -50099 / 100 = -500 (truncating toward zero)
        assert_eq!(rescaled.data[1], -500);
    }

    #[test]
    fn test_rescale_no_change() {
        let arr = DecimalArray::<i32>::from_slice(&[12345], 10, 2);
        let rescaled = arr.rescale(2).unwrap();
        assert_eq!(rescaled.scale, 2);
        assert_eq!(rescaled.data[0], 12345);
    }

    #[test]
    fn test_rescale_preserves_nulls() {
        let mut arr = DecimalArray::<i64>::with_capacity(3, true, 10, 2);
        arr.push(12345);
        arr.push_null();
        arr.push(0);
        let rescaled = arr.rescale(4).unwrap();
        assert_eq!(rescaled.len(), 3);
        assert!(rescaled.null_mask().is_some());
        let mask = rescaled.null_mask().unwrap();
        assert!(mask.get(0));
        assert!(!mask.get(1));
        assert!(mask.get(2));
    }

    #[test]
    fn test_rescale_overflow() {
        // i32::MAX with scale 0, rescale to scale 9 would overflow i32
        let arr = DecimalArray::<i32>::from_slice(&[i32::MAX], 10, 0);
        let result = arr.rescale(9);
        assert!(result.is_err());
    }

    #[test]
    fn test_rescale_preserves_precision() {
        let arr = DecimalArray::<i64>::from_slice(&[100], 18, 2);
        let rescaled = arr.rescale(5).unwrap();
        assert_eq!(rescaled.precision, 18);
    }

    // -----------------------------------------------------------------------
    // Width conversions - explicit methods
    // -----------------------------------------------------------------------

    #[test]
    fn test_to_dec64_from_dec32() {
        let arr = DecimalArray::<i32>::from_slice(&[12345, -67890], 9, 2);
        let arr64 = arr.to_dec64();
        assert_eq!(arr64.len(), 2);
        assert_eq!(arr64.data[0], 12345i64);
        assert_eq!(arr64.data[1], -67890i64);
        assert_eq!(arr64.precision, 9);
        assert_eq!(arr64.scale, 2);
    }

    #[test]
    fn test_to_dec128_from_dec32() {
        let arr = DecimalArray::<i32>::from_slice(&[42, -99], 9, 3);
        let arr128 = arr.to_dec128();
        assert_eq!(arr128.len(), 2);
        assert_eq!(arr128.data[0], 42i128);
        assert_eq!(arr128.data[1], -99i128);
        assert_eq!(arr128.precision, 9);
        assert_eq!(arr128.scale, 3);
    }

    #[test]
    fn test_to_dec128_from_dec64() {
        let arr = DecimalArray::<i64>::from_slice(&[999_999_999_999, -1], 18, 6);
        let arr128 = arr.to_dec128();
        assert_eq!(arr128.len(), 2);
        assert_eq!(arr128.data[0], 999_999_999_999i128);
        assert_eq!(arr128.data[1], -1i128);
        assert_eq!(arr128.precision, 18);
        assert_eq!(arr128.scale, 6);
    }

    #[test]
    fn test_to_dec32_from_dec64_success() {
        let arr = DecimalArray::<i64>::from_slice(&[12345, -67890], 9, 2);
        let arr32 = arr.to_dec32().unwrap();
        assert_eq!(arr32.len(), 2);
        assert_eq!(arr32.data[0], 12345i32);
        assert_eq!(arr32.data[1], -67890i32);
        assert_eq!(arr32.precision, 9);
        assert_eq!(arr32.scale, 2);
    }

    #[test]
    fn test_to_dec32_from_dec64_overflow() {
        let arr = DecimalArray::<i64>::from_slice(&[i64::MAX], 18, 0);
        let result = arr.to_dec32();
        assert!(result.is_err());
    }

    #[test]
    fn test_to_dec64_from_dec128_success() {
        let arr = DecimalArray::<i128>::from_slice(&[12345i128, -67890], 38, 2);
        let arr64 = arr.to_dec64().unwrap();
        assert_eq!(arr64.len(), 2);
        assert_eq!(arr64.data[0], 12345i64);
        assert_eq!(arr64.data[1], -67890i64);
    }

    #[test]
    fn test_to_dec64_from_dec128_overflow() {
        let arr = DecimalArray::<i128>::from_slice(&[i128::MAX], 38, 0);
        let result = arr.to_dec64();
        assert!(result.is_err());
    }

    #[test]
    fn test_to_dec32_from_dec128_success() {
        let arr = DecimalArray::<i128>::from_slice(&[100i128, -200], 38, 2);
        let arr32 = arr.to_dec32().unwrap();
        assert_eq!(arr32.len(), 2);
        assert_eq!(arr32.data[0], 100i32);
        assert_eq!(arr32.data[1], -200i32);
    }

    #[test]
    fn test_to_dec32_from_dec128_overflow() {
        let arr = DecimalArray::<i128>::from_slice(&[i128::MAX], 38, 0);
        let result = arr.to_dec32();
        assert!(result.is_err());
    }

    #[test]
    fn test_width_conversion_preserves_nulls() {
        let mut arr = DecimalArray::<i32>::with_capacity(3, true, 9, 2);
        arr.push(100);
        arr.push_null();
        arr.push(300);

        // Widen to i64
        let arr64 = arr.to_dec64();
        assert_eq!(arr64.null_count(), 1);
        assert_eq!(arr64.get(0), Some(100i64));
        assert_eq!(arr64.get(1), None);
        assert_eq!(arr64.get(2), Some(300i64));

        // Narrow back to i32
        let arr32 = arr64.to_dec32().unwrap();
        assert_eq!(arr32.null_count(), 1);
        assert_eq!(arr32.get(0), Some(100i32));
        assert_eq!(arr32.get(1), None);
        assert_eq!(arr32.get(2), Some(300i32));
    }

    // -----------------------------------------------------------------------
    // Roundtrip: from_integer_array -> to_int_array
    // -----------------------------------------------------------------------

    #[test]
    fn test_roundtrip_integer_to_decimal_to_integer() {
        let ints = crate::IntegerArray::<i64>::from_slice(&[100, 200, -50]);
        let dec = DecimalArray::<i64>::from_integer_array(&ints, 10, 2).unwrap();
        let back = dec.to_int64_array().unwrap();
        assert_eq!(back.data[0], 100);
        assert_eq!(back.data[1], 200);
        assert_eq!(back.data[2], -50);
    }

    // -----------------------------------------------------------------------
    // Empty arrays
    // -----------------------------------------------------------------------

    #[test]
    fn test_conversions_on_empty_array() {
        let arr = DecimalArray::<i32>::from_slice(&[], 10, 2);
        assert_eq!(arr.to_float64_array().len(), 0);
        assert_eq!(arr.to_float32_array().len(), 0);
        assert_eq!(arr.to_int64_array().unwrap().len(), 0);
        assert_eq!(arr.to_int32_array().unwrap().len(), 0);
        assert_eq!(arr.to_uint64_array().unwrap().len(), 0);
        assert_eq!(arr.to_uint32_array().unwrap().len(), 0);
        assert_eq!(arr.rescale(5).unwrap().len(), 0);
        assert_eq!(arr.to_dec64().len(), 0);
        assert_eq!(arr.to_dec128().len(), 0);
    }

    #[test]
    fn try_new_matches_new() {
        use crate::{Array, arr_dec64};

        let values = vec64![12345i64, -67890];
        let arr = DecimalArray::<i64>::try_new(values.clone(), None, 10, 2).unwrap();
        assert_eq!(arr, DecimalArray::new(values, None, 10, 2));
        assert_eq!(Array::from_decimal64(arr), arr_dec64!(&[12345, -67890], 10, 2));

        let values = vec64![12345i64, 0];
        let mask = Bitmask::from_bools(&[true, false]);
        let arr = DecimalArray::<i64>::try_new(values.clone(), Some(mask.clone()), 10, 2).unwrap();
        assert_eq!(arr, DecimalArray::new(values, Some(mask.clone()), 10, 2));
        assert_eq!(Array::from_decimal64(arr), arr_dec64!(&[12345, 0], 10, 2; mask));
    }

    #[test]
    fn try_new_rejects_a_null_mask_of_another_length() {
        let mask = Bitmask::from_bools(&[true, false, true]);
        assert_eq!(
            DecimalArray::<i64>::try_new(vec64![12345i64, -67890], Some(mask), 10, 2).unwrap_err(),
            MinarrowError::ShapeError {
                message: "null mask length 3 does not match data length 2".to_string(),
            }
        );
    }
}
