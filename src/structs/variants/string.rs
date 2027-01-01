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

//! # **StringArray Module** - *Mid-Level, Inner Typed String Array*
//!
//! Arrow-compatible UTF-8, variable-length string array backed by a compact
//! `offsets + data (+ optional null_mask)` layout.
//!
//! ## Overview
//! - Supports Arrow’s `String` (`u32` offsets) and `LargeString` (`u64` offsets).
//! - Storage:
//!   - **offsets**: length = `len + 1`; i-th string = `data[offsets[i]..offsets[i+1]]`
//!   - **data**: concatenated UTF-8 bytes
//!   - **null_mask** *(optional)*: `Bitmask` where `1 = valid`, `0 = null`
//! - Zero-copy friendly and interops with the Arrow C Data Interface.
//! - Append-oriented API with reserve/resize helpers and fast conversions
//!   (e.g., to `CategoricalArray`).
//!
//! ## Features
//! - Builders: `from_slice`, `from_vec`, `from_vec64`, `from_parts`.
//! - Mutation: `push_str`, `set_str`, `push_null`, `push_nulls`, `reserve`, `resize`.
//! - Iteration: `iter_str*` (by value), optional parallel iterators behind `parallel_proc`.
//! - Conversions: `to_categorical_array()`.
//!
//! ## When to use
//! Use for variable-length UTF-8 text with Arrow interop, compact memory layout,
//! and high-throughput append/scan workloads.
//!
//! ## Note on string borrows
//! `MaskedArray::get` / `iter` return `&str` borrowed from `self` (via the
//! trait's GAT `CopyType<'a>`), so the borrow checker prevents the returned
//! references from outliving the array. The inherent `*_str` methods on this
//! type are equivalent and exist for backwards-compatibility.
use std::collections::HashMap;
use std::fmt::{Debug, Display, Formatter};
use std::mem::offset_of;
use std::ops::{Index, Range};
use std::str::from_utf8;
use std::sync::Arc;

use num_traits::{NumCast, Zero};
#[cfg(feature = "parallel_proc")]
use rayon::iter::ParallelIterator;

use crate::enums::error::MinarrowError;
use crate::enums::shape_dim::ShapeDim;
use crate::traits::concatenate::Concatenate;
use crate::traits::masked_array::MaskedArray;
use crate::traits::print::{MAX_PREVIEW, preview_len};
use crate::traits::shape::Shape;
use crate::traits::type_unions::Integer;
use crate::utils::{try_validate_null_mask_len, validate_null_mask_len};

#[cfg(feature = "shared_dict")]
use crate::structs::dictionary::Dictionary;
use crate::{
    Bitmask, Buffer, CategoricalArray, Length, Offset, StringAVT, impl_arc_masked_array, vec64,
};
use vec64::Vec64;

/// # StringArray
///
/// UTF-8 encoded, variable-length Arrow-compatible string array
///
/// ## Role
/// - Many will prefer the higher level `Array` type, which dispatches to this when
/// necessary.
/// - Can be used as a standalone array or as the text arm of `TextArray` / `Array`.
///
/// ## Fields
/// - **Offsets**: indices into the `data` buffer. The i-th string is at `data[offsets[i]..offsets[i+1]]`.
/// - **Data**: concatenated UTF-8 encoded bytes for all strings.
/// - **Null mask**: optional bit-packed bitmap (1=valid, 0=null).
///
/// ## Arrow compatibility
/// The `Apache Arrow` framework defines two string types:
/// - `String`: uses 32-bit offsets (`u32`)
/// - `LargeString`: uses 64-bit offsets (`u64`)
///
/// Specify either `u32` or `u64` as the generic parameter depending on the target
/// Arrow type. Doing so maintains a memory layout compatible with Arrow, enabling
/// zero-copy data transfer between this structure and Arrow arrays.
///
/// ## Offsets
/// Minarrow intentionally breaks from the Arrow specification at rest by using unsigned
/// rather than signed integers for string offsets. The Arrow documentation cites Java and
/// JVM compatibility as a reason to prefer signed integers. In Minarrow, this would mean a
/// cognitive type juggling penalty when converting between categorical and string types.
///
/// Instead, given `u32` and `i32` have the same bit representation between 0 and `i32::MAX`,
/// and `u64` and `i64` between 0 and `i64::MAX`, Minarrow reinterprets the bits at the FFI
/// boundary when moving into official Arrow, at no cost. The exception is `String32` arrays
/// with more than 2 GiB of text, where the export returns an error that suggests
/// `LargeString`.
///
/// ## Example
/// ```rust
/// use minarrow::{StringArray, MaskedArray, vec64};
///
/// let arr = StringArray::<u32>::from_vec64(vec64![
///     "alpha",
///     "beta",
///     "gamma"
/// ], None);
///
/// assert_eq!(arr.len(), 3);
/// assert_eq!(arr.get_str(0), Some("alpha"));
/// assert_eq!(arr.get_str(1), Some("beta"));
/// assert_eq!(arr.get_str(2), Some("gamma"));
/// ```
#[repr(C, align(64))]
#[derive(PartialEq, Clone)]
pub struct StringArray<T> {
    /// Offsets into the values buffer. The i-th string is at values[offsets[i]..offsets[i+1]].
    pub offsets: Buffer<T>,

    /// Concatenated UTF-8 byte values for all strings.
    pub data: Buffer<u8>,

    /// Optional null mask (bit-packed; 1=valid, 0=null). An empty mask means no nulls.
    pub(crate) null_mask: Bitmask,
}

// Fail the build if the array exceeds three 64-byte cache lines on
// 64-bit platforms.
#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<StringArray<u32>>() == 192);
const _: () = assert!(align_of::<StringArray<u32>>() == 64);

// Compile-time checks for the C-ABI compatible layout.
const _: () = assert!(offset_of!(StringArray<u32>, offsets) == 0);
const _: () = assert!(offset_of!(StringArray<u32>, data) == size_of::<Buffer<u32>>());
#[cfg(target_pointer_width = "64")]
const _: () = assert!(offset_of!(StringArray<u32>, null_mask) == 128);

impl<T: Integer> StringArray<T> {
    /// Constructs a new, empty array.
    ///
    /// # Panics
    /// Panics if the null mask length differs from the number of strings. Debug builds also
    /// panic on invalid offsets or UTF-8, whereas release builds skip those checks. Consider
    /// [`try_new`](Self::try_new) for untrusted data.
    #[inline]
    pub fn new(
        data: impl Into<Buffer<u8>>,
        null_mask: Option<Bitmask>,
        offsets: impl Into<Buffer<T>>,
    ) -> Self {
        let data: Buffer<u8> = data.into();
        let offsets: Buffer<T> = offsets.into();
        validate_null_mask_len(offsets.len() - 1, &null_mask);
        // Validate the offsets and UTF-8 in debug builds.
        if cfg!(debug_assertions) {
            return Self::try_new(data, null_mask, offsets)
                .unwrap_or_else(|e| panic!("StringArray::new: {e}"));
        }
        Self {
            data,
            null_mask: null_mask.unwrap_or_default(),
            offsets,
        }
    }

    /// Constructs a StringArray, returning an error on invalid offsets, UTF-8 or null mask.
    ///
    /// # Errors
    /// - `MinarrowError::ShapeError` if `offsets` is empty, or the null mask length differs
    ///   from the number of strings.
    /// - `MinarrowError::IndexError` if an offset is outside the data, is less than the
    ///   offset before it, or is not on a character boundary.
    /// - `MinarrowError::TypeError` if the strings are not valid UTF-8.
    pub fn try_new(
        data: impl Into<Buffer<u8>>,
        null_mask: Option<Bitmask>,
        offsets: impl Into<Buffer<T>>,
    ) -> Result<Self, MinarrowError> {
        let data: Buffer<u8> = data.into();
        let offsets: Buffer<T> = offsets.into();
        let positions = offsets.as_slice();
        let (Some(first), Some(last)) = (positions.first(), positions.last()) else {
            return Err(MinarrowError::ShapeError {
                message: "string offsets are empty, expected at least 1".to_string(),
            });
        };
        try_validate_null_mask_len(positions.len() - 1, &null_mask)?;
        if let Some(i) = positions.windows(2).position(|pair| pair[1] < pair[0]) {
            return Err(MinarrowError::IndexError(format!(
                "string offset {:?} at position {} is less than the previous offset {:?}",
                positions[i + 1], i + 1, positions[i]
            )));
        }
        let bytes = first
            .to_usize()
            .zip(last.to_usize())
            .and_then(|(start, end)| data.as_slice().get(start..end))
            .ok_or_else(|| {
                MinarrowError::IndexError(format!(
                    "string offsets {first:?} to {last:?} exceed the data length {}",
                    data.len()
                ))
            })?;
        let text = from_utf8(bytes).map_err(|e| MinarrowError::TypeError {
            from: "Buffer<u8>",
            to: "StringArray",
            message: Some(e.to_string()),
        })?;
        let start = Integer::to_usize(*first);
        if let Some(i) = positions
            .iter()
            .position(|&offset| !text.is_char_boundary(Integer::to_usize(offset) - start))
        {
            return Err(MinarrowError::IndexError(format!(
                "string offset {:?} at position {i} is not on a character boundary",
                positions[i]
            )));
        }
        Ok(Self {
            data,
            null_mask: null_mask.unwrap_or_default(),
            offsets,
        })
    }

    /// Constructs a contiguous StringArray from a slice of string slices (no nulls).
    #[inline]
    pub fn from_slice(slice: &[&str]) -> Self {
        let n = slice.len();
        let mut offsets = Vec64::with_capacity(n + 1);
        let mut data = Vec64::new();
        offsets.push(T::zero());
        for s in slice {
            data.extend_from_slice(s.as_bytes());
            offsets.push(NumCast::from(data.len()).expect("Offset conversion failed"));
        }
        Self {
            offsets: offsets.into(),
            data: data.into(),
            null_mask: Bitmask::default(),
        }
    }

    /// Constructs a StringArray with reserved capacity.
    #[inline]
    pub fn with_capacity(n_strings: usize, values_cap: usize, null_mask: bool) -> Self {
        let mut offsets = Vec64::with_capacity(n_strings + 1);
        offsets.push(T::zero());
        Self {
            offsets: offsets.into(),
            data: Vec64::with_capacity(values_cap).into(),
            null_mask: if null_mask {
                // All-valid (1) default - reserved null mask slots default to
                // valid under Arrow's 1=valid, 0=null convention.
                Bitmask::new_set_all(n_strings, true)
            } else {
                Bitmask::default()
            },
        }
    }

    /// Constructs a StringArray from an already aligned set of strings
    /// represented as `&str`, packed consecutively into a `Vec64<u8>`, and
    /// paired with offsets defining the start of each string.
    #[inline]
    pub fn from_vec64(strings: Vec64<&str>, null_mask: Option<Bitmask>) -> Self {
        let mut offsets = Vec64::with_capacity(strings.len() + 1);
        let mut data = Vec64::new();

        offsets.push(T::zero());
        for s in strings.iter() {
            let bytes = s.as_bytes();
            data.extend_from_slice(bytes);
            offsets.push(T::from_usize(data.len()));
        }

        Self {
            offsets: offsets.into(),
            data: data.into(),
            null_mask: null_mask.unwrap_or_default(),
        }
    }

    /// Constructs a StringArray from Vec64<String>
    #[inline]
    pub fn from_vec64_owned(strings: Vec64<String>, null_mask: Option<Bitmask>) -> Self {
        let mut offsets = Vec64::with_capacity(strings.len() + 1);
        let mut data = Vec64::new();

        offsets.push(T::zero());
        for s in strings.iter() {
            let bytes = s.as_bytes();
            data.extend_from_slice(bytes);
            offsets.push(T::from_usize(data.len()));
        }

        Self {
            offsets: offsets.into(),
            data: data.into(),
            null_mask: null_mask.unwrap_or_default(),
        }
    }

    /// Converts a standard `Vec<&str>` into a 64-byte aligned StringArray.
    #[inline]
    pub fn from_vec(strings: Vec<&str>, null_mask: Option<Bitmask>) -> Self {
        Self::from_vec64(strings.into(), null_mask)
    }

    /// Take ownership of **offsets**, **values**, and an optional null bitmap.
    /// The usual Arrow invariaLnts must hold (`offsets[0]==0`, last offset ==
    /// `data.len()`, monotonically non-decreasing).
    #[inline]
    pub fn from_parts(offsets: Vec64<T>, data: Vec64<u8>, null_mask: Option<Bitmask>) -> Self {
        debug_assert!(!offsets.is_empty() && offsets[0].to_usize() == 0);
        debug_assert_eq!(offsets.last().unwrap().to_usize(), Some(data.len()));
        Self {
            offsets: offsets.into(),
            data: data.into(),
            null_mask: null_mask.unwrap_or_default(),
        }
    }

    /// Returns the string value at the given index with the correct lifetime.
    ///
    /// # Panics
    /// Panics if the index is out-of-bounds or offsets are invalid.
    #[inline]
    pub fn get_str(&self, idx: usize) -> Option<&str> {
        if self.is_null(idx) {
            return None;
        }
        let start = self.offsets[idx].to_usize();
        let end = self.offsets[idx + 1].to_usize();
        Some(unsafe { std::str::from_utf8_unchecked(&self.data[start..end]) })
    }

    /// Sets the string at the given index, updating offsets, data buffer, and null mask.
    ///
    /// Panics if `idx >= self.len()`.
    #[inline]
    pub fn set_str(&mut self, idx: usize, value: &str) {
        assert!(idx < self.len(), "index out of bounds");

        let bytes = value.as_bytes();
        let old_end = self.offsets[idx + 1].to_usize();
        let old_start = self.offsets[idx].to_usize();
        let old_len = old_end - old_start;

        // Replace in-place if lengths match
        if old_len == bytes.len() {
            self.data.as_mut_slice()[old_start..old_end].copy_from_slice(bytes);
        } else {
            // Remove old slice and insert new string
            drop(self.data.splice(old_start..old_end, bytes.iter().copied()));

            let delta = bytes.len() as isize - old_len as isize;
            // Shared offsets copy on write before the shift
            let offsets = self.offsets.as_mut_slice();
            for offset in &mut offsets[idx + 1..] {
                *offset = T::from_usize((offset.to_usize() as isize + delta) as usize);
            }
        }

        // An absent mask means all values are valid, so only touch an existing mask.
        if let Some(mask) = self.null_mask_mut() {
            mask.set(idx, true);
        }
    }

    /// Like `set`, but skips bounds checks on `idx`.
    #[inline(always)]
    pub unsafe fn set_str_unchecked(&mut self, idx: usize, value: &str) {
        // append new bytes
        let bytes = value.as_bytes();
        let old_len = self.data.len();
        self.data.extend_from_slice(bytes);
        let new_len = self.data.len();

        // update offsets[idx]..offsets[idx+1]
        let off = &mut self.offsets;
        let t_old = T::from_usize(old_len);
        let t_new = T::from_usize(new_len);
        // assume offsets has length ≥ idx+2
        off.as_mut_slice()[idx] = t_old;
        off.as_mut_slice()[idx + 1] = t_new;

        // An absent mask means all values are valid, so only touch an existing mask.
        if let Some(mask) = self.null_mask_mut() {
            mask.set(idx, true);
        }
    }

    /// Appends a string value to the array without any bounds or safety checks.
    ///
    /// # Safety
    /// Caller must ensure that:
    /// - `self.offsets` has at least one value already (offset[0])
    /// - `self.offsets` and `self.null_mask` (if present) have sufficient capacity
    /// - `value` is valid UTF-8 (guaranteed by &str)
    #[inline(always)]
    pub unsafe fn push_str_unchecked(&mut self, value: &str) {
        let bytes = value.as_bytes();
        let current_offset = *self.offsets.last().unwrap(); // trusted by contract
        let next_offset = current_offset + unsafe { T::from(bytes.len()).unwrap_unchecked() };

        self.data.extend_from_slice(bytes);
        self.offsets.push(next_offset);

        let idx = self.len() - 1; // safe because we just pushed an offset
        if let Some(mask) = self.null_mask_mut() {
            unsafe { mask.set_unchecked(idx, true) };
        }
    }

    /// Returns the string value at the given index without bounds checks, with correct lifetime.
    ///
    /// # Safety
    /// This method does not perform bounds checking on either the `offsets` or the `data`.
    /// Caller must guarantee that `idx + 1 < self.offsets.len()` and that the byte range
    /// `data[offsets[idx]..offsets[idx + 1]]` is valid and represents valid UTF-8.
    ///
    /// # Returns
    /// A `&str` slice with the actual lifetime tied to `self`, or `None` if the value is null.
    ///
    /// # Undefined Behaviour
    /// Invoking this with an out-of-bounds index or invalid UTF-8 data results in UB.
    #[inline(always)]
    pub unsafe fn get_str_unchecked(&self, idx: usize) -> &str {
        if let Some(mask) = self.null_mask() {
            if !unsafe { mask.get_unchecked(idx) } {
                return "";
            }
        }

        let start = unsafe { self.offsets.get_unchecked(idx).to_usize().unwrap() };
        let end = unsafe { self.offsets.get_unchecked(idx + 1).to_usize().unwrap() };
        unsafe { std::str::from_utf8_unchecked(&self.data[start..end]) }
    }

    /// Returns an iterator over all values in the array, skipping null checks.
    #[inline]
    pub fn iter_str(&self) -> impl Iterator<Item = &str> + '_ {
        (0..self.len()).map(move |i| {
            let start = self.offsets[i].to_usize();
            let end = self.offsets[i + 1].to_usize();
            unsafe { std::str::from_utf8_unchecked(&self.data[start..end]) }
        })
    }

    /// Returns an iterator over `Option<&str>` values.
    #[inline]
    pub fn iter_str_opt(&self) -> impl Iterator<Item = Option<&str>> + '_ {
        (0..self.len()).map(move |i| {
            if self.is_null(i) {
                None
            } else {
                let start = self.offsets[i].to_usize();
                let end = self.offsets[i + 1].to_usize();
                Some(unsafe { std::str::from_utf8_unchecked(&self.data[start..end]) })
            }
        })
    }

    /// Returns an iterator over a range of `&str` values, skipping null checks.
    #[inline]
    pub fn iter_str_range(&self, offset: usize, len: usize) -> impl Iterator<Item = &str> + '_ {
        (offset..offset + len).map(move |i| {
            let start = self.offsets[i].to_usize();
            let end = self.offsets[i + 1].to_usize();
            unsafe { std::str::from_utf8_unchecked(&self.data[start..end]) }
        })
    }

    /// Returns an iterator over a range of `Option<&str>` values.
    #[inline]
    pub fn iter_str_opt_range(
        &self,
        offset: usize,
        len: usize,
    ) -> impl Iterator<Item = Option<&str>> + '_ {
        (offset..offset + len).map(move |i| {
            if self.is_null(i) {
                None
            } else {
                let start = self.offsets[i].to_usize();
                let end = self.offsets[i + 1].to_usize();
                Some(unsafe { std::str::from_utf8_unchecked(&self.data[start..end]) })
            }
        })
    }

    /// Pushes a string onto the array.
    #[inline]
    pub fn push_str(&mut self, value: &str) {
        let new_offset = T::from_usize(self.data.len() + value.len());
        self.data.extend_from_slice(value.as_bytes());
        self.offsets.push(new_offset);
        let idx = self.len() - 1;
        if let Some(m) = self.null_mask_mut() {
            m.set(idx, true);
        }
    }

    /// Bulk append - reserves for `count` more offsets and `byte_cap` more values.
    #[inline]
    pub fn reserve(&mut self, count: usize, byte_cap: usize) {
        self.offsets.reserve(count);
        let len = self.len();
        self.data.reserve(byte_cap);
        if let Some(m) = self.null_mask_mut() {
            m.ensure_capacity(len + count);
        }
    }

    /// Converts the `StringArray<T>` into a `CategoricalArray<T>`,
    /// preserving nulls and interning unique strings.
    pub fn to_categorical_array(&self) -> CategoricalArray<T> {
        let len = self.len();
        let mut uniques = Vec64::<String>::new();
        let mut dict = HashMap::<&str, usize>::new();
        let mut indices = Vec64::<T>::with_capacity(len);

        for i in 0..len {
            if self.is_null(i) {
                indices.push(T::from_usize(0));
                continue;
            }

            let start = self.offsets[i].to_usize();
            let end = self.offsets[i + 1].to_usize();
            let bytes = &self.data[start..end];
            let s = std::str::from_utf8(bytes).unwrap();

            let code = *dict.entry(s).or_insert_with(|| {
                let idx = uniques.len();
                uniques.push(s.to_string());
                idx
            });

            indices.push(T::from_usize(code));
        }

        CategoricalArray {
            data: indices.into(),
            #[cfg(not(feature = "shared_dict"))]
            unique_values: Vec64::from(uniques),
            #[cfg(feature = "shared_dict")]
            dictionary: Dictionary::from(Vec64::from(uniques)),
            null_mask: self.null_mask().cloned(),
        }
    }

    /// Raw‐bytes accessor
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        self.data.as_ref()
    }

    /// Slices the data values from offset to offset + length,
    /// as a &[u8] slice, whilst retaining those parameters for any
    /// downstream reconstruction.
    ///
    /// As this slices raw bytes one may prefer `view` which carries
    /// a reference to the whole object, but is not pre-sliced.
    pub fn slice_tuple(&self, offset: usize, len: usize) -> (&[u8], Offset, Length) {
        (&self.data.as_ref()[offset..offset + len], offset, len)
    }

    /// Returns strings `[offset, offset + len)` as a zero-copy window over
    /// their bytes when the data buffer is shared.
    ///
    /// The `len + 1` offsets are rebased to start at zero, which copies them.
    /// The null mask shares bytes when its window starts on a 64-byte
    /// boundary, see [`Bitmask::shared_window`], and is copied otherwise.
    /// Returns `None` when the data buffer is owned.
    pub(crate) fn shared_window(&self, offset: usize, len: usize) -> Option<Self> {
        assert!(offset + len <= self.len(), "slice out of bounds");
        let start_byte = self.offsets[offset].to_usize();
        let end_byte = self.offsets[offset + len].to_usize();
        let data = self.data.shared_window(start_byte, end_byte - start_byte)?;
        let mut offsets = Vec64::<T>::with_capacity(len + 1);
        for i in 0..=len {
            let relative = self.offsets[offset + i].to_usize() - start_byte;
            offsets.push(T::from(relative).unwrap());
        }
        let null_mask = self.null_mask().map(|m| {
            m.shared_window(offset, len)
                .unwrap_or_else(|| m.slice_clone(offset, len))
        });
        Some(StringArray {
            offsets: offsets.into(),
            data,
            null_mask: null_mask.unwrap_or_default(),
        })
    }

    /// Converts owned buffers for the string offsets, bytes, and null mask to
    /// shared storage.
    ///
    /// If any of these buffers are owned and the `Arc` has multiple strong
    /// references, the array is cloned before conversion.
    pub(crate) fn into_shared(self: Arc<Self>) -> Arc<Self> {
        let mask_owned = self.null_mask().is_some_and(|m| m.bits.is_owned());
        if !self.offsets.is_owned() && !self.data.is_owned() && !mask_owned {
            return self;
        }
        let arr = Arc::try_unwrap(self).unwrap_or_else(|arc| (*arc).clone());
        Arc::new(StringArray {
            offsets: arr.offsets.into_shared(),
            data: arr.data.into_shared(),
            null_mask: if mask_owned { arr.null_mask.into_shared() } else { arr.null_mask },
        })
    }
}

/// ⚠️ The string implementation of `MaskedArray` is primarily to support
/// the type contract, and null handling. Many of the methods have
/// `_str` variants e.g., `get_str` vs. `get`, etc., and are the preferred
/// methods for standard usage. These are inlined accordingly.
/// However, when building on top of the trait
/// contract, one should carefully review the core methods below as there
/// are lifetime workarounds implemented to ensure ergonomic usage within
/// all the *other* types, due to `String` behaving differently by default.
///
/// In any case, the recommended pattern is to enum match via `Array` to
/// the `_str` variants, as the below equivalents have not been inlined with
/// respect to binary size.
///
/// See below for further details.
impl<T: Integer> MaskedArray for StringArray<T> {
    type T = T;

    type Container = Buffer<u8>;

    type LogicalType = String;

    type CopyType<'a>
        = &'a str
    where
        Self: 'a;

    /// Removes the rows in `[start, end)`, shifting later rows left.
    ///
    /// Deletes the corresponding bytes from the values buffer and rebases
    /// the surviving tail offsets by the deleted byte width.
    ///
    /// # Panics
    /// Panics if `start > end` or `end > len`.
    fn delete_range(&mut self, start: usize, end: usize) {
        let len = self.len();
        assert!(
            start <= end,
            "StringArray::delete_range: start ({start}) > end ({end})"
        );
        assert!(
            end <= len,
            "StringArray::delete_range: end ({end}) > len ({len})"
        );
        if start == end {
            return;
        }
        let byte_start = self.offsets[start].to_usize();
        let byte_end = self.offsets[end].to_usize();
        self.data.delete_range(byte_start, byte_end);
        self.offsets.delete_range(start, end);
        if byte_end > byte_start {
            let delta = T::from_usize(byte_end - byte_start);
            for offset in &mut self.offsets.as_mut_slice()[start..] {
                *offset = *offset - delta;
            }
        }
        if let Some(mask) = self.null_mask_mut() {
            mask.delete_range(start, end);
        }
    }

    fn data(&self) -> &Self::Container {
        &self.data
    }

    fn data_mut(&mut self) -> &mut Self::Container {
        &mut self.data
    }

    /// Returns the string value at the given index, or `None` if the value is null.
    ///
    /// The returned `&str` borrows from `self` via the trait's `CopyType<'a>`,
    /// so the borrow checker will prevent it from outliving the array.
    ///
    /// # Panics
    /// Panics if offset values are inconsistent or indexing violates memory bounds.
    #[inline]
    fn get(&self, idx: usize) -> Option<&str> {
        if self.is_null(idx) {
            return None;
        }
        let start = self.offsets[idx].to_usize();
        let end = self.offsets[idx + 1].to_usize();

        Some(unsafe { std::str::from_utf8_unchecked(&self.data[start..end]) })
    }

    /// Sets the string at the given index, updating offsets, data buffer, and null mask.
    ///
    /// Prefer `set_str` when you have a `&str` to avoid the `String` allocation.
    ///
    /// Panics if `idx >= self.len()`.
    #[inline]
    fn set(&mut self, idx: usize, value: String) {
        self.set_str(idx, &value)
    }

    /// Returns the string value at the given index, or `None` if null,
    /// without bounds checking.
    ///
    /// # Safety
    /// - Caller must ensure `idx` is within bounds of `self.offsets`.
    /// - The offsets and data must be valid (monotonic, in-range).
    #[inline]
    unsafe fn get_unchecked(&self, idx: usize) -> Option<&str> {
        // null‐check
        if let Some(mask) = self.null_mask() {
            if !mask.get(idx) {
                return None;
            }
        }
        // slice out the bytes without checking offsets bounds
        let start = unsafe { self.offsets.get_unchecked(idx).to_usize().unwrap() };
        let end = unsafe { self.offsets.get_unchecked(idx + 1).to_usize().unwrap() };
        Some(unsafe { std::str::from_utf8_unchecked(&self.data[start..end]) })
    }

    /// Like `set`, but skips bounds checks on `idx`.
    ///
    /// Prefer `set_str_unchecked` when you have a `&str` to avoid the `String` allocation.
    #[inline]
    unsafe fn set_unchecked(&mut self, idx: usize, value: String) {
        unsafe { self.set_str_unchecked(idx, &value) };
    }

    /// Returns an iterator over all values in the array.
    ///
    /// The yielded `&str` items borrow from `self`. Nulls are not skipped here;
    /// use `iter_opt` to distinguish null entries.
    #[inline]
    fn iter(&self) -> impl Iterator<Item = &str> + '_ {
        (0..self.len()).map(move |i| {
            let start = self.offsets[i].to_usize();
            let end = self.offsets[i + 1].to_usize();
            unsafe { std::str::from_utf8_unchecked(&self.data[start..end]) }
        })
    }

    /// Returns an iterator over `Option<&str>` where null entries yield `None`.
    /// The yielded references borrow from `self`.
    #[inline]
    fn iter_opt(&self) -> impl Iterator<Item = Option<&str>> + '_ {
        (0..self.len()).map(move |i| {
            if self.is_null(i) {
                None
            } else {
                let start = self.offsets[i].to_usize();
                let end = self.offsets[i + 1].to_usize();
                Some(unsafe { std::str::from_utf8_unchecked(&self.data[start..end]) })
            }
        })
    }

    /// Returns an iterator over a range of `&str` values borrowed from `self`.
    #[inline]
    fn iter_range(&self, offset: usize, len: usize) -> impl Iterator<Item = &str> + '_ {
        (offset..offset + len).map(move |i| {
            let start = self.offsets[i].to_usize();
            let end = self.offsets[i + 1].to_usize();
            unsafe { std::str::from_utf8_unchecked(&self.data[start..end]) }
        })
    }

    /// Returns an iterator over a range of `Option<&str>` values borrowed from `self`.
    #[inline]
    fn iter_opt_range(&self, offset: usize, len: usize) -> impl Iterator<Item = Option<&str>> + '_ {
        (offset..offset + len).map(move |i| {
            if self.is_null(i) {
                None
            } else {
                let start = self.offsets[i].to_usize();
                let end = self.offsets[i + 1].to_usize();
                Some(unsafe { std::str::from_utf8_unchecked(&self.data[start..end]) })
            }
        })
    }

    /// Appends a string value to the array, updating offsets and null mask as required.
    ///
    /// Prefer `push_str` when you have a `&str` to avoid the `String` allocation.
    #[inline]
    fn push(&mut self, s: String) {
        self.push_str(&s)
    }

    /// Appends a `String` to the array without any bounds or safety checks.
    ///
    /// Prefer `push_str_unchecked` when you have a `&str` to avoid the `String` allocation.
    ///
    /// # Safety
    /// This forwards to `push_str_unchecked`, and has the same requirements.
    #[inline(always)]
    unsafe fn push_unchecked(&mut self, value: String) {
        unsafe { self.push_str_unchecked(&value) };
    }

    /// Appends a null value to the array, updating offsets and null mask as required.
    #[inline]
    fn push_null(&mut self) {
        let last = *self.offsets.last().unwrap();
        self.offsets.push(last);
        let idx = self.len() - 1;
        match self.null_mask_mut() {
            Some(m) => m.set(idx, false),
            None => {
                let mut nm = Bitmask::new_set_all(self.len(), true);
                nm.set(idx, false);
                self.set_null_mask(Some(nm));
            }
        }
    }

    /// Returns the total number of nulls.
    fn null_count(&self) -> usize {
        self.null_mask()
            .map(|mask| mask.null_count())
            .unwrap_or(0)
    }

    /// Returns a logical slice of the string array, as a new `StringArray` object,
    /// Copies the selected strings.
    ///
    /// For a non-copy slice view, see `slice` from the parent Array object
    /// or the `AsRef` trait implementation.
    fn slice_clone(&self, offset: usize, len: usize) -> Self {
        assert!(offset + len <= self.len(), "slice out of bounds");

        let start_byte = self.offsets[offset].to_usize();
        let end_byte = self.offsets[offset + len].to_usize();

        let sliced_data = Vec64::from_slice(&self.data[start_byte..end_byte]);
        let mut sliced_offsets = Vec64::<T>::with_capacity(len + 1);
        let base = self.offsets[offset].to_usize();
        for i in 0..=len {
            let relative = self.offsets[offset + i].to_usize() - base;
            sliced_offsets.push(T::from(relative).unwrap());
        }
        let sliced_mask = self
            .null_mask()
            .map(|mask| mask.slice_clone(offset, len));
        StringArray {
            offsets: sliced_offsets.into(),
            data: sliced_data.into(),
            null_mask: sliced_mask.unwrap_or_default(),
        }
    }

    /// Converts a `StringArray` with its window parameters
    /// to a `StringArrayView'a>` alias. Like a slice, but
    /// retains access to the `&StringArray`.
    ///
    /// `Offset` and `Length` are `usize` aliases.
    #[inline(always)]
    fn tuple_ref<'a>(&'a self, offset: Offset, len: Length) -> StringAVT<'a, T> {
        (&self, offset, len)
    }

    /// Resizes the array to contain `n` elements, each set to the provided logical string value.
    ///
    /// If `n` is greater than the current length, the `value` is appended repeatedly.
    /// If `n` is smaller, the array is truncated at the correct byte and offset boundary.
    ///
    /// The null mask is resized to match when there is one, and new strings are not null.
    ///
    /// # Panics
    /// Panics if `offsets` are invalid or not of length `self.len() + 1`.
    fn resize(&mut self, n: usize, value: String) {
        let current_len = self.len();
        let value_bytes = value.as_bytes();
        let value_len = value_bytes.len();

        let mut current_offset = if let Some(last) = self.offsets.last() {
            last.to_usize().unwrap()
        } else {
            0
        };

        if n > current_len {
            // New offsets continue from the last offset, therefore drop any unused bytes after it
            self.data.truncate(current_offset);
            self.offsets.reserve(n - current_len);
            self.data.reserve((n - current_len) * value_len);

            for _ in current_len..n {
                self.data.extend_from_slice(value_bytes);
                current_offset += value_len;
                self.offsets.push(T::from_usize(current_offset));
            }
        } else if n < current_len {
            let byte_end = self.offsets[n].to_usize();
            self.data.truncate(byte_end);
            self.offsets.truncate(n + 1);
        }
        if let Some(mask) = self.null_mask_mut() {
            if mask.len() > current_len {
                // Keep the rows that `with_capacity` reserved in the null mask.
                mask.set_range(n.min(current_len), n.max(current_len), true);
            } else {
                mask.resize(n, true);
            }
        }
    }

    /// Returns a reference to the null bitmask
    fn null_mask(&self) -> Option<&Bitmask> {
        (self.null_mask.len() != 0).then_some(&self.null_mask)
    }

    /// Returns a mutable reference to the null bitmask
    fn null_mask_mut(&mut self) -> Option<&mut Bitmask> {
        (self.null_mask.len() != 0).then_some(&mut self.null_mask)
    }

    /// Sets the null bitmask
    fn set_null_mask(&mut self, mask: Option<Bitmask>) {
        self.null_mask = mask.unwrap_or_default();
    }

    #[inline]
    unsafe fn push_null_unchecked(&mut self) {
        // first, append a default element
        let idx = self.len();
        // SAFETY: the caller ensures that the data and null mask have capacity for `idx`.
        unsafe { self.push_unchecked(Self::LogicalType::default()) };

        if let Some(mask) = self.null_mask_mut() {
            // mark null
            unsafe { mask.set_unchecked(idx, false) };
        } else {
            // initialise a new mask and mark this slot null
            let mut m = Bitmask::new_set_all(idx + 1, true);
            unsafe { m.set_unchecked(idx, false) };
            self.set_null_mask(Some(m));
        }
    }

    /// Sets the null mask at a specific index to null
    #[inline]
    fn set_null(&mut self, idx: usize) {
        if let Some(nmask) = &mut self.null_mask_mut() {
            nmask.set(idx, false);
        } else {
            let mut m = Bitmask::new_set_all(self.len(), true);
            m.set(idx, false);
            self.set_null_mask(Some(m));
        }
    }

    /// Sets the null mask at a specific index to null without bounds checks
    unsafe fn set_null_unchecked(&mut self, idx: usize) {
        if let Some(mask) = self.null_mask_mut() {
            mask.set(idx, false);
        } else {
            let mut m = Bitmask::new_set_all(self.len(), true);
            m.set(idx, false);
            self.set_null_mask(Some(m));
        }
    }

    /// Appends `n` null string values to the array.
    ///
    /// This extends both the `offsets` and `null_mask`. The `data` buffer remains unchanged
    /// because null entries have no payload.
    #[inline]
    fn push_nulls(&mut self, n: usize) {
        let start = self.len();
        let end = start + n;

        // Extend offsets with duplicates of the last offset value.
        let last = *self.offsets.last().unwrap_or(&T::from_usize(0));
        self.offsets.resize(end + 1, last);

        if let Some(mask) = self.null_mask_mut() {
            mask.set_range(start, end, false);
        } else {
            let mut m = Bitmask::new_set_all(end, true);
            m.set_range(start, end, false);
            self.set_null_mask(Some(m));
        }
    }

    /// Appends `n` null values to the array without performing bounds checks on the mask.
    ///
    /// # Safety
    /// The caller must ensure that the mask and offset buffers have or will have sufficient capacity.
    #[inline]
    unsafe fn push_nulls_unchecked(&mut self, n: usize) {
        let start = self.len();
        let end = start + n;

        let last = *self.offsets.last().unwrap_or(&T::from_usize(0));
        self.offsets.resize(end + 1, last);

        if let Some(mask) = self.null_mask_mut() {
            mask.resize(end, true);
            for i in 0..n {
                unsafe { mask.set_unchecked(start + i, false) };
            }
        } else {
            let mut m = Bitmask::new_set_all(end, true);
            for i in start..end {
                unsafe { m.set_unchecked(i, false) };
            }
            self.set_null_mask(Some(m));
        }
    }

    /// Returns the length of the string buffer offsets
    fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    /// String arrays consolidate by copying, because every string array's
    /// offsets start at zero and the offsets of `other` therefore never
    /// continue those of `self` within one allocation.
    fn adjacent_window(&self, _other: &Self) -> Option<Self> {
        None
    }

    /// Appends all values (and null mask if present) from `other` to `self`.
    fn append_array(&mut self, other: &Self) {
        let orig_len = self.len();
        let other_len = other.len();
        if other_len == 0 {
            return;
        }

        let prev_last_offset = *self
            .offsets
            .last()
            .expect("StringArray must have at least one offset");
        // New offsets continue from the last offset, therefore drop any unused bytes after it
        self.data.truncate(prev_last_offset.to_usize());

        // Byte range in other's data buffer
        let src_byte_start = other.offsets[0].to_usize();
        let src_byte_end = other.offsets[other_len].to_usize();
        // Adding offsets can overflow, therefore check that the combined text fits the offset type
        T::from_usize(prev_last_offset.to_usize() + src_byte_end - src_byte_start);
        self.data
            .extend_from_slice(&other.data[src_byte_start..src_byte_end]);

        for off in other.offsets.iter().skip(1) {
            let new_offset = prev_last_offset + (*off - other.offsets[0]);
            self.offsets.push(new_offset);
        }

        match (self.null_mask_mut(), other.null_mask()) {
            (Some(self_mask), Some(other_mask)) => {
                self_mask.extend_from_bitmask(other_mask);
            }
            (Some(self_mask), None) => {
                self_mask.resize(orig_len + other_len, true);
            }
            (None, Some(other_mask)) => {
                let mut mask = Bitmask::new_set_all(orig_len, true);
                mask.extend_from_bitmask(other_mask);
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
    ) -> Result<(), MinarrowError> {
        if len == 0 {
            return Ok(());
        }
        if offset + len > other.len() {
            return Err(MinarrowError::IndexError(format!(
                "append_range: offset {} + len {} exceeds source length {}",
                offset,
                len,
                other.len()
            )));
        }
        let orig_len = self.len();

        let prev_last_offset = *self
            .offsets
            .last()
            .expect("StringArray must have at least one offset");
        // New offsets continue from the last offset, therefore drop any unused bytes after it
        self.data.truncate(prev_last_offset.to_usize());

        // Byte range in other's data buffer for rows [offset..offset+len)
        let src_byte_start = other.offsets[offset].to_usize();
        let src_byte_end = other.offsets[offset + len].to_usize();
        // Adding offsets can overflow, therefore check that the combined text fits the offset type
        let total_bytes = prev_last_offset.to_usize() + src_byte_end - src_byte_start;
        T::try_from_usize(total_bytes)?;
        self.data
            .extend_from_slice(&other.data[src_byte_start..src_byte_end]);

        // Rebase offsets relative to self's current end
        let base = other.offsets[offset];
        for i in 1..=len {
            let new_offset = prev_last_offset + (other.offsets[offset + i] - base);
            self.offsets.push(new_offset);
        }

        // Null mask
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

    /// Inserts all values from `other` into `self` at the specified index.
    ///
    /// This is an O(n) operation for StringArray due to variable-length data.
    fn insert_rows(&mut self, index: usize, other: &Self) -> Result<(), MinarrowError> {
        use crate::enums::error::MinarrowError;

        let orig_len = self.len();
        let other_len = other.len();

        if index > orig_len {
            return Err(MinarrowError::IndexError(format!(
                "Index {} out of bounds for array of length {}",
                index, orig_len
            )));
        }

        if other_len == 0 {
            return Ok(());
        }

        // Get byte ranges for insertion point
        let insert_byte_offset = self.offsets[index].to_usize();
        let other_base = other.offsets[0].to_usize();
        let other_end = other.offsets[other_len].to_usize();
        let other_data_len = other_end - other_base;

        // The conversions below panic on overflow, therefore return an error before any change
        let total_bytes = self.offsets[orig_len].to_usize() + other_data_len;
        T::try_from_usize(total_bytes)?;

        // Build new data using Vec64
        let mut new_data = Vec64::with_capacity(self.data.len() + other_data_len);
        new_data.extend_from_slice(&self.data.as_ref()[..insert_byte_offset]);
        new_data.extend_from_slice(&other.data[other_base..other_end]);
        new_data.extend_from_slice(&self.data.as_ref()[insert_byte_offset..]);
        self.data = new_data.into();

        // Build new offsets using Vec64
        let mut new_offsets = Vec64::with_capacity(orig_len + other_len + 1);
        new_offsets.extend_from_slice(&self.offsets.as_ref()[..=index]);

        // Add other's offsets with adjustment
        for &off in other.offsets.as_ref().iter().skip(1) {
            new_offsets.push(T::from_usize(
                insert_byte_offset + off.to_usize() - other_base,
            ));
        }

        // Add remaining self offsets adjusted by other's data length
        for &off in self.offsets.as_ref().iter().skip(index + 1) {
            new_offsets.push(T::from_usize(off.to_usize() + other_data_len));
        }

        self.offsets = new_offsets.into();

        // Handle null masks with unchecked operations after validation
        match (self.null_mask_mut(), other.null_mask()) {
            (Some(self_mask), Some(other_mask)) => {
                let mut new_mask = Bitmask::new_set_all(orig_len + other_len, true);
                for i in 0..index {
                    unsafe {
                        new_mask.set_unchecked(i, self_mask.get_unchecked(i));
                    }
                }
                for i in 0..other_len {
                    unsafe {
                        new_mask.set_unchecked(index + i, other_mask.get_unchecked(i));
                    }
                }
                for i in index..orig_len {
                    unsafe {
                        new_mask.set_unchecked(other_len + i, self_mask.get_unchecked(i));
                    }
                }
                *self_mask = new_mask;
            }
            (Some(self_mask), None) => {
                let mut new_mask = Bitmask::new_set_all(orig_len + other_len, true);
                for i in 0..index {
                    unsafe {
                        new_mask.set_unchecked(i, self_mask.get_unchecked(i));
                    }
                }
                for i in index..orig_len {
                    unsafe {
                        new_mask.set_unchecked(other_len + i, self_mask.get_unchecked(i));
                    }
                }
                *self_mask = new_mask;
            }
            (None, Some(other_mask)) => {
                let mut new_mask = Bitmask::new_set_all(orig_len + other_len, true);
                for i in 0..other_len {
                    unsafe {
                        new_mask.set_unchecked(index + i, other_mask.get_unchecked(i));
                    }
                }
                self.set_null_mask(Some(new_mask));
            }
            (None, None) => {}
        }

        Ok(())
    }

    /// Splits the StringArray at the specified index, consuming self and returning two arrays.
    fn split(mut self, index: usize) -> Result<(Self, Self), MinarrowError> {
        use crate::enums::error::MinarrowError;

        let orig_len = self.len();

        if index == 0 || index >= orig_len {
            return Err(MinarrowError::IndexError(format!(
                "Split index {} out of valid range (0, {})",
                index, orig_len
            )));
        }

        // Split at byte boundary for the given string index
        let split_offset = self.offsets[index];
        let split_byte_offset = split_offset.to_usize();

        // Split the data buffer
        let after_data = self.data.split_off(split_byte_offset);

        // Split offsets
        let mut after_offsets = self.offsets.split_off(index);
        // The split offset ends the first half and starts the second, therefore both keep a copy
        self.offsets.push(split_offset);

        // Adjust after_offsets to start from 0
        let base_offset = after_offsets[0];
        for off in &mut after_offsets {
            *off = T::from_usize(off.to_usize() - base_offset.to_usize());
        }

        // Split null mask
        let after_mask = self.null_mask_mut().map(|mask| mask.split_off(index));

        let after = StringArray {
            data: after_data,
            offsets: after_offsets,
            null_mask: after_mask.unwrap_or_default(),
        };

        Ok((self, after))
    }

    /// Extends the string array from an iterator with pre-allocated capacity.
    /// Reserves capacity for both the string data buffer and offset array to minimise reallocations.
    fn extend_from_iter_with_capacity<I>(&mut self, iter: I, additional_capacity: usize)
    where
        I: Iterator<Item = Self::LogicalType>,
    {
        // New strings start at the end of the data, therefore drop any unused bytes after the last offset
        self.data.truncate((*self.offsets.last().unwrap()).to_usize());
        self.data.reserve(additional_capacity);
        self.offsets.reserve(additional_capacity);
        let values: Vec<Self::LogicalType> = iter.collect();
        let start_len = self.len();
        let total_bytes: usize = values.iter().map(|s| s.len()).sum();

        // Extend data and offsets to proper length
        let current_data_len = self.data.len();
        self.data.resize(current_data_len + total_bytes, 0);
        self.offsets
            .resize(start_len + values.len() + 1, T::from_usize(0));
        // Extend null mask if it exists
        if let Some(mask) = self.null_mask_mut() {
            mask.resize(start_len + values.len(), true);
        }

        // Now use unchecked operations since we have proper length
        let mut byte_offset = current_data_len;
        for (i, value) in values.iter().enumerate() {
            let string_bytes = value.as_bytes();
            let offset_idx = start_len + i;

            // Set the offset for this string
            {
                let offsets = self.offsets.as_mut_slice();
                offsets[offset_idx] = T::from_usize(byte_offset);
            }

            // Copy string bytes
            {
                let data = self.data.as_mut_slice();
                data[byte_offset..byte_offset + string_bytes.len()].copy_from_slice(string_bytes);
            }

            byte_offset += string_bytes.len();

            if let Some(mask) = self.null_mask_mut() {
                unsafe { mask.set_unchecked(offset_idx, true) };
            }
        }

        // Set final offset
        {
            let offsets = self.offsets.as_mut_slice();
            offsets[start_len + values.len()] = T::from_usize(byte_offset);
        }
    }

    /// Extends the string array from a slice of string values.
    /// Calculates total byte requirements upfront for optimal memory allocation,
    /// then adds each string maintaining offset array consistency.
    fn extend_from_slice(&mut self, slice: &[Self::LogicalType]) {
        let start_len = self.len();
        let total_bytes: usize = slice.iter().map(|s| s.len()).sum();
        // New strings start at the end of the data, therefore drop any unused bytes after the last offset
        self.data.truncate((*self.offsets.last().unwrap()).to_usize());
        self.data.reserve(total_bytes);
        self.offsets.reserve(slice.len());

        // Extend data and offsets to proper length
        let current_data_len = self.data.len();
        self.data.resize(current_data_len + total_bytes, 0);
        self.offsets
            .resize(start_len + slice.len() + 1, T::from_usize(0));
        // Extend null mask if it exists
        if let Some(mask) = self.null_mask_mut() {
            mask.resize(start_len + slice.len(), true);
        }

        // Now use unchecked operations since we have proper length
        let mut byte_offset = current_data_len;
        for (i, value) in slice.iter().enumerate() {
            let string_bytes = value.as_bytes();
            let offset_idx = start_len + i;

            // Set the offset for this string
            {
                let offsets = self.offsets.as_mut_slice();
                offsets[offset_idx] = T::from_usize(byte_offset);
            }

            // Copy string bytes
            {
                let data = self.data.as_mut_slice();
                data[byte_offset..byte_offset + string_bytes.len()].copy_from_slice(string_bytes);
            }

            byte_offset += string_bytes.len();

            if let Some(mask) = self.null_mask_mut() {
                unsafe { mask.set_unchecked(offset_idx, true) };
            }
        }

        // Set final offset
        {
            let offsets = self.offsets.as_mut_slice();
            offsets[start_len + slice.len()] = T::from_usize(byte_offset);
        }
    }

    /// Creates a new string array filled with the specified string repeated `count` times.
    /// Pre-calculates total byte requirements for efficient memory allocation
    /// and builds the array with consistent offset spacing.
    fn fill(value: Self::LogicalType, count: usize) -> Self {
        let total_bytes = value.len() * count;
        let mut array = StringArray::<T> {
            offsets: Vec64::<T>::zeros(count + 1).into(),
            data: Vec64::<u8>::zeros(total_bytes).into(),
            null_mask: Bitmask::default(),
        };

        let string_bytes = value.as_bytes();
        let string_len = string_bytes.len();

        // Now use unchecked operations since we have proper length
        for i in 0..count {
            let byte_offset = i * string_len;

            // Set the offset for this string
            {
                let offsets = array.offsets.as_mut_slice();
                offsets[i] = T::from_usize(byte_offset);
            }

            // Copy string bytes
            {
                let data = array.data.as_mut_slice();
                data[byte_offset..byte_offset + string_len].copy_from_slice(string_bytes);
            }
        }

        // Set final offset
        {
            let offsets = array.offsets.as_mut_slice();
            offsets[count] = T::from_usize(total_bytes);
        }

        array
    }
}

#[cfg(feature = "parallel_proc")]
impl<T: Integer + Send + Sync> StringArray<T> {
    /// Parallel iterator over all string elements. Nulls are yielded as `""` (empty).
    #[inline]
    pub fn par_iter(&self) -> impl ParallelIterator<Item = &str> + '_ {
        use rayon::prelude::*;
        let data = &self.data;
        let offsets = &self.offsets;
        let null_mask = self.null_mask();
        (0..self.len()).into_par_iter().map(move |i| {
            if null_mask.map(|m| !m.get(i)).unwrap_or(false) {
                ""
            } else {
                let s = offsets[i].to_usize();
                let e = offsets[i + 1].to_usize();
                unsafe { std::str::from_utf8_unchecked(&data[s..e]) }
            }
        })
    }

    /// Parallel iterator over Option<&str>, yields None if value is null.
    #[inline]
    pub fn par_iter_opt(&self) -> impl ParallelIterator<Item = Option<&str>> + '_ {
        self.par_iter_range_opt(0, self.len())
    }

    /// Zero-copy parallel iterator over window [start, end)
    #[inline]
    pub fn par_iter_range(
        &self,
        start: usize,
        end: usize,
    ) -> impl ParallelIterator<Item = &str> + '_ {
        use rayon::prelude::*;
        let data = &self.data;
        let offsets = &self.offsets;
        let null_mask = self.null_mask();
        debug_assert!(start <= end && end <= self.len());
        (start..end).into_par_iter().map(move |i| {
            if null_mask.map(|m| !m.get(i)).unwrap_or(false) {
                ""
            } else {
                let s = offsets[i].to_usize();
                let e = offsets[i + 1].to_usize();
                unsafe { std::str::from_utf8_unchecked(&data[s..e]) }
            }
        })
    }

    /// Parallel iterator over window [start, end), None if null
    #[inline]
    pub fn par_iter_range_opt(
        &self,
        start: usize,
        end: usize,
    ) -> impl ParallelIterator<Item = Option<&str>> + '_ {
        use rayon::prelude::*;
        let data = &self.data;
        let offsets = &self.offsets;
        let null_mask = self.null_mask();
        debug_assert!(start <= end && end <= self.len());
        (start..end).into_par_iter().map(move |i| {
            if null_mask.map(|m| !m.get(i)).unwrap_or(false) {
                None
            } else {
                let s = offsets[i].to_usize();
                let e = offsets[i + 1].to_usize();
                Some(unsafe { std::str::from_utf8_unchecked(&data[s..e]) })
            }
        })
    }

    /// Zero-copy parallel iterator over window [start, end) without bounds checks
    #[inline]
    pub unsafe fn par_iter_range_unchecked(
        &self,
        start: usize,
        end: usize,
    ) -> impl rayon::prelude::ParallelIterator<Item = &str> + '_ {
        use rayon::prelude::*;
        let data = &self.data;
        let offsets = &self.offsets;
        let null_mask = self.null_mask();
        (start..end).into_par_iter().map(move |i| {
            if null_mask.map(|m| !m.get(i)).unwrap_or(false) {
                ""
            } else {
                let s = unsafe { *offsets.get_unchecked(i) }.to_usize();
                let e = unsafe { *offsets.get_unchecked(i + 1) }.to_usize();
                unsafe { std::str::from_utf8_unchecked(&data[s..e]) }
            }
        })
    }

    /// Parallel iterator over window [start, end) without bounds checks. None if null.
    #[inline]
    pub unsafe fn par_iter_range_opt_unchecked(
        &self,
        start: usize,
        end: usize,
    ) -> impl rayon::prelude::ParallelIterator<Item = Option<&str>> + '_ {
        use rayon::prelude::*;
        let data = &self.data;
        let offsets = &self.offsets;
        let null_mask = self.null_mask();
        (start..end).into_par_iter().map(move |i| {
            if null_mask.map(|m| !m.get(i)).unwrap_or(false) {
                None
            } else {
                let s = unsafe { *offsets.get_unchecked(i) }.to_usize();
                let e = unsafe { *offsets.get_unchecked(i + 1) }.to_usize();
                Some(unsafe { std::str::from_utf8_unchecked(&data[s..e]) })
            }
        })
    }
}

impl_arc_masked_array!(
    Inner = StringArray<T>,
    T = T,
    Container = Buffer<u8>,
    LogicalType = String,
    CopyType = &'a str,
    BufferT = u8,
    Variant = TextArray,
    Bound = Integer,
);

impl<T: Integer> Shape for StringArray<T> {
    fn shape(&self) -> ShapeDim {
        ShapeDim::Rank1(self.len())
    }
}

#[cfg(feature = "chunked")]
impl<'a, T: Integer> crate::traits::consolidate::Consolidate
    for Vec<crate::aliases::StringAVT<'a, T>>
{
    type Output = StringArray<T>;

    /// Consolidate a vector of `(StringArray<T>, offset, len)` view tuples
    /// into one contiguous `StringArray<T>`. Reads bytes directly from
    /// each source buffer in the `[offsets[offset], offsets[offset+len])`
    /// byte range, and rewrites offsets shifted by the running byte
    /// count to maintain Arrow's monotonic-offset invariant.
    fn consolidate(self) -> StringArray<T> {
        use crate::structs::bitmask::Bitmask;
        use crate::traits::consolidate::extend_null_mask;
        use crate::traits::masked_array::MaskedArray;

        assert!(
            !self.is_empty(),
            "consolidate() called on empty Vec<StringAVT>"
        );

        let total_len: usize = self.iter().map(|(_, _, len)| *len).sum();
        let has_nulls = self.iter().any(|(arr, _, _)| arr.null_mask().is_some());

        let mut result_offsets: Vec64<T> = Vec64::with_capacity(total_len + 1);
        let mut result_data: Vec64<u8> = Vec64::new();
        let mut result_mask: Option<Bitmask> = if has_nulls {
            Some(Bitmask::default())
        } else {
            None
        };
        let mut current_len = 0;

        result_offsets.push(T::default());

        for (arr, offset, len) in &self {
            let offsets = arr.offsets.as_slice();
            let data = arr.data.as_slice();

            let start_idx = *offset;
            let end_idx = *offset + *len;
            let byte_start = offsets[start_idx].to_usize();
            let byte_end = offsets[end_idx].to_usize();
            let current_data_len = (*result_offsets.last().unwrap()).to_usize();

            result_data.extend_from_slice(&data[byte_start..byte_end]);

            for i in (start_idx + 1)..=end_idx {
                let adjusted =
                    T::from_usize((offsets[i].to_usize() - byte_start) + current_data_len);
                result_offsets.push(adjusted);
            }

            extend_null_mask(
                &mut result_mask,
                current_len,
                arr.null_mask(),
                *offset,
                *len,
            );
            current_len += *len;
        }

        StringArray::<T>::from_parts(result_offsets, result_data, result_mask)
    }
}

impl<T: Integer> Concatenate for StringArray<T> {
    fn concat(
        mut self,
        other: Self,
    ) -> core::result::Result<Self, crate::enums::error::MinarrowError> {
        // `append_array` panics on overflow, therefore return an error before calling it
        let total_bytes = self.offsets[self.len()].to_usize()
            + other.offsets[other.len()].to_usize()
            - other.offsets[0].to_usize();
        T::try_from_usize(total_bytes)?;
        // Consume other and extend self with its data
        self.append_array(&other);
        Ok(self)
    }
}

impl<T: Zero> Default for StringArray<T> {
    fn default() -> Self {
        Self {
            offsets: vec64![T::zero()].into(),
            data: Vec64::new().into(),
            null_mask: Bitmask::default(),
        }
    }
}

// Byte access is via `as_slice`, `AsRef<[u8]>` and `AsMut<[u8]>`. StringArray
// holds strings, so it does not deref to `[u8]`, as a byte-slice deref would bind
// `len`, `iter` and index to the data buffer rather than the element surface.
impl<T> AsRef<[u8]> for StringArray<T> {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.data.as_ref()
    }
}

impl<T> AsMut<[u8]> for StringArray<T> {
    #[inline]
    fn as_mut(&mut self) -> &mut [u8] {
        self.data.as_mut()
    }
}

impl<T: Integer> Index<usize> for StringArray<T> {
    type Output = str;

    /// Returns the string at the specified index.
    ///
    /// # Panics
    /// Panics if the index is out-of-bounds or the data is not valid UTF-8.
    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        let start = self.offsets[index].to_usize();
        let end = self.offsets[index + 1].to_usize();
        std::str::from_utf8(&self.data[start..end]).expect("Invalid UTF-8")
    }
}

impl<T: crate::traits::type_unions::Integer> Index<Range<usize>> for StringArray<T> {
    type Output = str;

    #[inline]
    fn index(&self, range: Range<usize>) -> &Self::Output {
        let start = self.offsets[range.start].to_usize();
        let end = self.offsets[range.end].to_usize();
        unsafe { std::str::from_utf8_unchecked(&self.data[start..end]) }
    }
}

impl<T: Debug> Debug for StringArray<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StringArray")
            .field("offsets", &self.offsets)
            .field("data", &self.data)
            .field("null_mask", &(self.null_mask.len() != 0).then_some(&self.null_mask))
            .finish()
    }
}

impl<T> Display for StringArray<T>
where
    T: Integer,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let len = self.len();
        let nulls = self.null_count();

        writeln!(
            f,
            "StringArray [{} values]s] (dtype: string, nulls: {})",
            len, nulls
        )?;

        write!(f, "[")?;

        let shown = preview_len(f, len, MAX_PREVIEW);
        for i in 0..shown {
            if i > 0 {
                write!(f, ", ")?;
            }

            match self.get_str(i) {
                Some(s) => write!(f, "\"{}\"", s)?,
                None => write!(f, "null")?,
            }
        }

        if shown < len {
            write!(f, ", … ({} total)", len)?;
        }

        write!(f, "]")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enums::error::KernelError;

    fn offsets<T: Integer>(slice: &[u64]) -> Vec64<T> {
        slice.iter().map(|&x| T::from(x).unwrap()).collect()
    }

    #[test]
    fn test_new_and_with_capacity_u32() {
        let arr: StringArray<u32> = StringArray::default();
        assert_eq!(arr.len(), 0);
        assert_eq!(arr.offsets, offsets(&[0]));
        assert!(arr.data.is_empty());
        assert!(arr.null_mask().is_none());

        let mut arr: StringArray<u32> = StringArray::with_capacity(10, 64, true);
        assert_eq!(arr.len(), 0);
        assert_eq!(arr.offsets, offsets(&[0]));
        assert!(arr.data.capacity() >= 64);
        assert!(arr.offsets.capacity() >= 11);
        assert!(arr.null_mask().is_some());

        // Reserved null-mask slots must default to valid (1).
        assert_eq!(arr.null_count(), 0);

        arr.push_str("hello");
        arr.push_str("world");
        assert_eq!(arr.null_count(), 0);

        arr.push_null();
        assert_eq!(arr.null_count(), 1);
    }

    #[test]
    fn test_push_and_get_u32() {
        let mut arr: StringArray<u32> = StringArray::with_capacity(3, 16, false);
        arr.push_str("foo");
        arr.push_str("bar");
        arr.push_str("baz");
        assert_eq!(arr.len(), 3);
        assert_eq!(arr.get(0), Some("foo"));
        assert_eq!(arr.get(1), Some("bar"));
        assert_eq!(arr.get(2), Some("baz"));
        assert_eq!(arr.data, Vec64::from(b"foobarbaz" as &[u8]));
        assert!(!arr.is_null(0));
        assert!(!arr.is_null(2));
    }

    #[test]
    fn test_push_and_get_with_null_mask_u32() {
        let mut arr: StringArray<u32> = StringArray::with_capacity(2, 8, true);
        arr.push_str("abc");
        arr.push_null();
        arr.push_str("def");
        assert_eq!(arr.len(), 3);
        assert_eq!(arr.get(0), Some("abc"));
        assert_eq!(arr.get(1), None);
        assert_eq!(arr.get(2), Some("def"));
        assert!(!arr.is_null(0));
        assert!(arr.is_null(1));
        assert!(!arr.is_null(2));
        assert_eq!(arr.offsets, offsets(&[0, 3, 3, 6]));
    }

    #[test]
    fn test_push_null_auto_mask_u32() {
        let mut arr: StringArray<u32> = StringArray::default();
        arr.push_str("cat");
        arr.push_null();
        arr.push_str("dog");
        assert_eq!(arr.get(1), None);
        assert!(arr.null_mask().is_some());
        assert_eq!(arr.get(2), Some("dog"));
    }

    #[test]
    fn test_offsets_and_values_alignment_u32() {
        let mut arr: StringArray<u32> = StringArray::default();
        arr.push_str("a");
        arr.push_str("bc");
        arr.push_str("d");
        assert_eq!(arr.offsets, offsets(&[0, 1, 3, 4]));
        assert_eq!(arr.data, Vec64::from(b"abcd" as &[u8]));
    }

    #[test]
    fn test_is_empty_u32() {
        let arr: StringArray<u32> = StringArray::default();
        assert!(arr.is_empty());
        let mut arr: StringArray<u32> = StringArray::default();
        arr.push_str("foo");
        assert!(!arr.is_empty());
    }

    #[test]
    fn test_reserve_u32() {
        let mut arr: StringArray<u32> = StringArray::with_capacity(1, 1, true);
        let old_cap = arr.offsets.capacity();
        arr.reserve(20, 100);
        assert!(arr.offsets.capacity() >= old_cap);
        assert!(arr.data.capacity() >= 100);
        assert!(arr.null_mask().unwrap().capacity() >= ((20 + 7) / 8));
    }

    #[test]
    fn test_bulk_push_and_masking_u32() {
        let mut arr: StringArray<u32> = StringArray::with_capacity(4, 16, true);
        arr.push_str("foo");
        arr.push_str("bar");
        arr.push_null();
        arr.push_str("baz");
        assert_eq!(arr.len(), 4);
        assert_eq!(arr.get(0), Some("foo"));
        assert_eq!(arr.get(2), None);
        assert_eq!(arr.get(3), Some("baz"));
        assert!(arr.null_mask().is_some());
    }

    #[test]
    fn test_offsets_do_not_grow_too_fast_u32() {
        let mut arr: StringArray<u32> = StringArray::default();
        for _ in 0..100 {
            arr.push_str("x");
        }
        assert_eq!(arr.offsets.len(), 101);
        assert_eq!(arr.data.len(), 100);
        for i in 0..100 {
            assert_eq!(arr.get(i), Some("x"));
        }
    }

    #[test]
    fn test_null_mask_not_present_u32() {
        let mut arr: StringArray<u32> = StringArray::with_capacity(2, 10, false);
        arr.push_str("a");
        arr.push_str("b");
        assert!(arr.null_mask().is_none());
        assert_eq!(arr.get(1), Some("b"));
        assert!(!arr.is_null(1));
    }

    #[test]
    fn test_new_and_with_capacity_u64() {
        let arr: StringArray<u64> = StringArray::default();
        assert_eq!(arr.len(), 0);
        assert_eq!(arr.offsets, offsets(&[0]));
        assert!(arr.data.is_empty());
        assert!(arr.null_mask().is_none());

        let mut arr: StringArray<u64> = StringArray::with_capacity(10, 64, true);
        assert_eq!(arr.len(), 0);
        assert_eq!(arr.offsets, offsets(&[0]));
        assert!(arr.data.capacity() >= 64);
        assert!(arr.offsets.capacity() >= 11);
        assert!(arr.null_mask().is_some());

        // Reserved null-mask slots must default to valid (1).
        assert_eq!(arr.null_count(), 0);

        arr.push_str("hello");
        arr.push_str("world");
        assert_eq!(arr.null_count(), 0);

        arr.push_null();
        assert_eq!(arr.null_count(), 1);
    }

    #[test]
    fn test_push_and_get_u64() {
        let mut arr: StringArray<u64> = StringArray::with_capacity(3, 16, false);
        arr.push_str("foo");
        arr.push_str("bar");
        arr.push_str("baz");
        assert_eq!(arr.len(), 3);
        assert_eq!(arr.get(0), Some("foo"));
        assert_eq!(arr.get(1), Some("bar"));
        assert_eq!(arr.get(2), Some("baz"));
        assert_eq!(arr.data, Vec64::from(b"foobarbaz" as &[u8]));
        assert!(!arr.is_null(0));
        assert!(!arr.is_null(2));
    }

    #[test]
    fn test_offsets_and_values_alignment_u64() {
        let mut arr: StringArray<u64> = StringArray::default();
        arr.push_str("a");
        arr.push_str("bc");
        arr.push_str("d");
        assert_eq!(arr.offsets, offsets(&[0, 1, 3, 4]));
        assert_eq!(arr.data, Vec64::from(b"abcd" as &[u8]));
    }

    #[test]
    fn test_string_array_slice() {
        let mut arr = StringArray::<u32>::default();
        arr.push_str("apple");
        arr.push_str("banana");
        arr.push_str("cherry");
        arr.push_null();
        arr.push_str("date");

        let sliced = arr.slice_clone(1, 3);
        assert_eq!(sliced.len(), 3);
        assert_eq!(sliced.get(0), Some("banana"));
        assert_eq!(sliced.get(1), Some("cherry"));
        assert_eq!(sliced.get(2), None); // was null
        assert_eq!(sliced.null_count(), 1);
    }

    #[test]
    fn test_to_categorical_array_roundtrip() {
        let strings = vec!["foo", "bar", "foo", "", "bar"];
        let mask = Bitmask::from_bools(&[true, true, true, false, true]);

        let input =
            StringArray::<u32>::from_vec(strings.iter().map(|s| *s).collect(), Some(mask.clone()));

        let cat: CategoricalArray<u32> = input.to_categorical_array();
        let restored = cat.to_string_array();

        for i in 0..input.len() {
            assert_eq!(input.get(i), restored.get(i), "Mismatch at index {}", i);
        }

        assert_eq!(restored.null_mask().unwrap().as_slice(), mask.as_slice());
    }

    #[test]
    fn test_resize_truncate_and_extend() {
        let mut arr = StringArray::<u32>::from_slice(&["a", "bb", "ccc"]);
        arr.resize(2, "ignored".to_string());
        assert_eq!(arr.len(), 2);
        assert_eq!(arr.get(0), Some("a"));
        assert_eq!(arr.get(1), Some("bb"));

        arr.resize(5, "x".to_string());
        assert_eq!(arr.len(), 5);
        assert_eq!(arr.get(2), Some("x"));
        assert_eq!(arr.get(3), Some("x"));
        assert_eq!(arr.get(4), Some("x"));
    }

    #[test]
    fn test_push_nulls_and_mask_updates() {
        let mut arr: StringArray<u32> = StringArray::with_capacity(0, 0, true);
        arr.push_nulls(3);
        assert_eq!(arr.len(), 3);
        assert!(arr.is_null(0));
        assert!(arr.is_null(1));
        assert!(arr.is_null(2));
        assert_eq!(arr.get(0), None);
        assert_eq!(arr.get(1), None);
        assert_eq!(arr.get(2), None);
        assert_eq!(arr.offsets, offsets(&[0, 0, 0, 0]));
    }

    #[test]
    fn test_resize_edge_cases() {
        let mut arr: StringArray<u32> = StringArray::default();
        arr.resize(0, "abc".to_string());
        assert_eq!(arr.len(), 0);
        assert_eq!(arr.offsets, offsets(&[0]));

        arr.resize(2, "hi".to_string());
        assert_eq!(arr.len(), 2);
        assert_eq!(arr.get(0), Some("hi"));
        assert_eq!(arr.get(1), Some("hi"));
        assert_eq!(arr.offsets, offsets(&[0, 2, 4]));
        assert_eq!(arr.data, Vec64::from(b"hihi" as &[u8]));
    }

    #[test]
    fn test_batch_extend_from_iter_with_capacity() {
        let mut arr = StringArray::<u32>::default();
        let data = vec!["hello".to_string(), "world".to_string(), "test".to_string()];

        arr.extend_from_iter_with_capacity(data.into_iter(), 20); // pre-allocate byte capacity

        assert_eq!(arr.len(), 3);
        assert_eq!(arr.get(0), Some("hello"));
        assert_eq!(arr.get(1), Some("world"));
        assert_eq!(arr.get(2), Some("test"));
    }

    #[test]
    fn test_batch_extend_from_slice_calculates_bytes() {
        let mut arr = StringArray::<u32>::with_capacity(10, 50, true);
        arr.push("start".to_string());
        arr.push_null();

        let data = &["alpha".to_string(), "beta".to_string(), "gamma".to_string()];
        arr.extend_from_slice(data);

        assert_eq!(arr.len(), 5);
        assert_eq!(arr.get(0), Some("start"));
        assert_eq!(arr.get(1), None);
        assert_eq!(arr.get(2), Some("alpha"));
        assert_eq!(arr.get(3), Some("beta"));
        assert_eq!(arr.get(4), Some("gamma"));
        assert!(arr.null_count() >= 1); // At least the initial null
    }

    #[test]
    fn test_batch_fill_repeated_string() {
        let arr = StringArray::<u32>::fill("repeated".to_string(), 50);

        assert_eq!(arr.len(), 50);
        assert_eq!(arr.null_count(), 0);
        for i in 0..50 {
            assert_eq!(arr.get(i), Some("repeated"));
        }

        // Verify efficient memory usage: 50 * "repeated".len() bytes + offsets
        let expected_bytes = 50 * "repeated".len();
        assert_eq!(arr.data.len(), expected_bytes);
    }

    #[test]
    fn test_batch_operations_empty_strings() {
        let mut arr = StringArray::<u32>::default();
        let data = &["".to_string(), "non-empty".to_string(), "".to_string()];

        arr.extend_from_slice(data);

        assert_eq!(arr.len(), 3);
        assert_eq!(arr.get(0), Some(""));
        assert_eq!(arr.get(1), Some("non-empty"));
        assert_eq!(arr.get(2), Some(""));
    }

    #[test]
    fn test_batch_fill_large_strings() {
        let large_string = "x".repeat(1000);
        let arr = StringArray::<u32>::fill(large_string.clone(), 10);

        assert_eq!(arr.len(), 10);
        for i in 0..10 {
            assert_eq!(arr.get(i), Some(large_string.as_str()));
        }
        assert_eq!(arr.data.len(), 10000); // 10 * 1000 bytes
    }

    #[test]
    fn test_string_array_concat() {
        let arr1 = StringArray::<u32>::from_slice(&["hello", "world"]);
        let arr2 = StringArray::<u32>::from_slice(&["foo", "bar"]);

        let result = arr1.concat(arr2).unwrap();

        assert_eq!(result.len(), 4);
        assert_eq!(result.get_str(0), Some("hello"));
        assert_eq!(result.get_str(1), Some("world"));
        assert_eq!(result.get_str(2), Some("foo"));
        assert_eq!(result.get_str(3), Some("bar"));
    }

    #[test]
    fn test_string_array_concat_with_nulls() {
        let mut arr1 = StringArray::<u32>::with_capacity(3, 16, true);
        arr1.push_str("first");
        arr1.push_null();
        arr1.push_str("second");

        let mut arr2 = StringArray::<u32>::with_capacity(2, 16, true);
        arr2.push_str("third");
        arr2.push_null();

        let result = arr1.concat(arr2).unwrap();

        assert_eq!(result.len(), 5);
        assert_eq!(result.get_str(0), Some("first"));
        assert_eq!(result.get_str(1), None);
        assert_eq!(result.get_str(2), Some("second"));
        assert_eq!(result.get_str(3), Some("third"));
        assert_eq!(result.get_str(4), None);
        assert_eq!(result.null_count(), 2);
    }

    #[test]
    fn test_set_str_on_shared_buffers_copies_on_write() {
        use crate::structs::shared_buffer::SharedBuffer;

        // Zero-copy offsets and values, as in columns loaded from a snapshot
        let source = StringArray::<u32>::from_slice(&["ab", "cd", "ef"]);
        let offset_bytes: Vec64<u8> = source
            .offsets
            .as_slice()
            .iter()
            .flat_map(|offset| offset.to_le_bytes())
            .collect();
        let data_bytes: Vec64<u8> = source.data.as_slice().iter().copied().collect();
        let mut arr = StringArray::<u32>::new(
            Buffer::from_shared(SharedBuffer::from_vec64(data_bytes)),
            None,
            Buffer::<u32>::from_shared(SharedBuffer::from_vec64(offset_bytes)),
        );
        assert!(arr.offsets.is_shared(), "the offsets must start on shared storage");
        assert!(arr.data.is_shared(), "the values must start on shared storage");

        // An equal-length value writes the values in place
        arr.set_str(1, "xy");
        // A longer value shifts the offsets after it
        arr.set_str(0, "longer");

        assert_eq!(arr.get_str(0), Some("longer"));
        assert_eq!(arr.get_str(1), Some("xy"));
        assert_eq!(arr.get_str(2), Some("ef"));
        assert_eq!(arr.len(), 3);
    }

    #[test]
    fn try_new_matches_new() {
        use crate::{Array, arr_str32, arr_str32_opt};

        let data = Vec64::from_slice("aéb".as_bytes());
        let arr = StringArray::<u32>::try_new(data.clone(), None, vec64![0u32, 1, 3, 4]).unwrap();
        assert_eq!(arr, StringArray::new(data, None, vec64![0u32, 1, 3, 4]));
        assert_eq!(Array::from_string32(arr), arr_str32!["a", "é", "b"]);

        let data = Vec64::from_slice(b"abcd");
        let mask = Some(Bitmask::from_bools(&[true, false, true]));
        let offsets = vec64![0u32, 2, 2, 4];
        let arr = StringArray::try_new(data.clone(), mask.clone(), offsets.clone()).unwrap();
        assert_eq!(arr, StringArray::new(data, mask, offsets));
        assert_eq!(Array::from_string32(arr), arr_str32_opt![Some("ab"), None::<&str>, Some("cd")]);
    }

    #[test]
    fn try_new_accepts_empty_arrays() {
        let arr = StringArray::<u32>::try_new(vec64![], None, vec64![0u32]).unwrap();
        assert_eq!(arr, StringArray::default());
    }

    #[test]
    fn try_new_accepts_bytes_outside_the_offsets() {
        // The bytes before the first offset and after the last are not part of any string
        let data = Vec64::from_slice(b"\xFFabc\xFF");
        let arr = StringArray::<u32>::try_new(data.clone(), None, vec64![1u32, 3, 4]).unwrap();
        assert_eq!(arr, StringArray::new(data, None, vec64![1u32, 3, 4]));
        assert_eq!(arr.get_str(0), Some("ab"));
        assert_eq!(arr.get_str(1), Some("c"));
    }

    #[test]
    fn insert_rows_copies_only_the_bytes_within_the_offsets() {
        use crate::{Array, arr_str32};

        for data in [b"XXabc".as_slice(), b"XXabcYY"] {
            let other = StringArray::new(Vec64::from_slice(data), None, vec64![2u32, 3, 5]);
            let mut arr = arr_str32!["p", "q"];
            arr.insert_rows(1, &Array::from_string32(other)).unwrap();
            assert_eq!(arr, arr_str32!["p", "a", "bc", "q"]);
        }
    }

    #[test]
    fn split_keeps_every_string() {
        use crate::{Array, arr_str32_opt};

        // A null on each side of the split
        let arr = arr_str32_opt!(Some("p"), None::<&str>, Some("qr"), None::<&str>, Some("s"));
        let (left, right) = arr.str().split(3).unwrap();
        assert_eq!(left.str32().null_mask().unwrap().len(), 3);
        assert_eq!(Array::TextArray(left), arr_str32_opt!(Some("p"), None::<&str>, Some("qr")));
        assert_eq!(Array::TextArray(right), arr_str32_opt!(None::<&str>, Some("s")));

        // Unused bytes before the first string and after the last
        let data = Vec64::from_slice(b"XXpqrsYY");
        let arr = StringArray::new(data, None, vec64![2u32, 3, 5, 6]);
        for index in [1, 2] {
            let (left, right) = arr.clone().split(index).unwrap();
            assert_eq!(left.len(), index);
            let strings: Vec<&str> = left.iter_str().chain(right.iter_str()).collect();
            assert_eq!(strings, ["p", "qr", "s"]);
        }
    }

    /// Runs every method that changes the strings on arrays with unused bytes before the
    /// first offset, after the last offset, and both. Each result must equal the result
    /// for the same strings without unused bytes.
    fn check_unused_bytes<T: Integer>() {
        type Method<T> = fn(&mut StringArray<T>, &StringArray<T>);
        let methods: [(&str, Method<T>); 18] = [
            ("append_array", |arr, other| arr.append_array(other)),
            ("append_range", |arr, other| arr.append_range(other, 1, 2).unwrap()),
            ("insert_rows at the start", |arr, other| arr.insert_rows(0, other).unwrap()),
            ("insert_rows in the middle", |arr, other| arr.insert_rows(1, other).unwrap()),
            ("insert_rows at the end", |arr, other| arr.insert_rows(3, other).unwrap()),
            ("push_null", |arr, _| arr.push_null()),
            ("push_nulls", |arr, _| arr.push_nulls(2)),
            ("extend_from_slice", |arr, _| {
                arr.extend_from_slice(&["new".to_string(), "er".to_string()])
            }),
            ("extend_from_iter_with_capacity", |arr, _| {
                arr.extend_from_iter_with_capacity(["new".to_string(), "er".to_string()].into_iter(), 5)
            }),
            ("resize to more strings", |arr, _| arr.resize(5, "new".to_string())),
            ("resize to fewer strings", |arr, _| arr.resize(2, "new".to_string())),
            ("set_str of equal length", |arr, _| arr.set_str(2, "t")),
            ("set_str of another length", |arr, _| arr.set_str(0, "longer")),
            ("set_str at the end", |arr, _| arr.set_str(2, "longer")),
            ("delete_range at the start", |arr, _| arr.delete_range(0, 1)),
            ("delete_range at the end", |arr, _| arr.delete_range(1, 3)),
            ("split, first half", |arr, _| *arr = arr.clone().split(2).unwrap().0),
            ("split, second half", |arr, _| *arr = arr.clone().split(1).unwrap().1),
        ];

        // The strings are "p", "qr" and "s", with "qr" null when there is a mask
        let build = |(before, after): (&str, &str), masked: bool, shared: bool| {
            let data = Vec64::from_slice(format!("{before}pqrs{after}").as_bytes());
            let start = before.len() as u64;
            let mask = masked.then(|| Bitmask::from_bools(&[true, false, true]));
            let offsets = offsets::<T>(&[start, start + 1, start + 3, start + 4]);
            let arr = StringArray::<T>::new(data, mask, offsets);
            if shared { Arc::unwrap_or_clone(Arc::new(arr).into_shared()) } else { arr }
        };

        let normal = ("", "");
        let inputs = [normal, ("XX", ""), ("", "YY"), ("XX", "YY")];
        for (name, method) in methods {
            // Only the append and insert methods read `other`
            let reads_other = name.starts_with("append") || name.starts_with("insert");
            let other_inputs = if reads_other { &inputs[..] } else { &inputs[..1] };
            for (masked, shared) in [(false, false), (false, true), (true, false), (true, true)] {
                let run = |arr_bytes, other_bytes| {
                    let mut arr = build(arr_bytes, masked, shared);
                    method(&mut arr, &build(other_bytes, masked, shared));
                    arr.iter_opt().map(|s| s.map(str::to_string)).collect::<Vec<_>>()
                };
                let expected = run(normal, normal);
                for arr_bytes in inputs {
                    for &other_bytes in other_inputs {
                        assert_eq!(
                            run(arr_bytes, other_bytes),
                            expected,
                            "{name}, unused bytes {arr_bytes:?}, other {other_bytes:?}, \
                             masked {masked}, shared {shared}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn unused_bytes_do_not_change_the_strings() {
        check_unused_bytes::<u32>();
        check_unused_bytes::<u64>();
    }

    #[test]
    fn try_new_rejects_empty_offsets() {
        assert_eq!(
            StringArray::<u32>::try_new(vec64![], None, vec64![]).unwrap_err(),
            MinarrowError::ShapeError {
                message: "string offsets are empty, expected at least 1".to_string(),
            }
        );
    }

    // `i8` offsets reach their limit at 127 bytes, therefore the strings can be short
    #[test]
    fn text_over_the_offset_limit_returns_an_error() {
        let arr = StringArray::<i8>::from_slice(&[&"x".repeat(64)]);
        let overflow = MinarrowError::from(KernelError::Overflow("128 does not fit i8".to_string()));
        assert_eq!(arr.clone().append_range(&arr, 0, 1).unwrap_err(), overflow);
        assert_eq!(arr.clone().insert_rows(0, &arr).unwrap_err(), overflow);
        assert_eq!(arr.clone().concat(arr).unwrap_err(), overflow);
    }

    #[test]
    #[should_panic(expected = "overflow casting usize -> offset type")]
    fn push_str_panics_on_text_over_the_offset_limit() {
        StringArray::<i8>::from_slice(&[&"x".repeat(64)]).push_str(&"x".repeat(64));
    }

    #[test]
    #[should_panic(expected = "overflow casting usize -> offset type")]
    fn append_array_panics_on_text_over_the_offset_limit() {
        let arr = StringArray::<i8>::from_slice(&[&"x".repeat(64)]);
        arr.clone().append_array(&arr);
    }

    #[test]
    fn try_new_rejects_a_null_mask_of_another_length() {
        let mask = Bitmask::from_bools(&[true, false, true]);
        assert_eq!(
            StringArray::try_new(Vec64::from_slice(b"ab"), Some(mask), vec64![0u32, 1, 2])
                .unwrap_err(),
            MinarrowError::ShapeError {
                message: "null mask length 3 does not match data length 2".to_string(),
            }
        );
    }

    #[test]
    fn try_new_rejects_invalid_offsets() {
        let error = |offsets: Vec64<i32>| {
            StringArray::try_new(Vec64::from_slice("aébc".as_bytes()), None, offsets).unwrap_err()
        };
        for (offsets, message) in [
            (vec64![6, 7], "string offsets 6 to 7 exceed the data length 5"),
            (vec64![-1, 2], "string offsets -1 to 2 exceed the data length 5"),
            (vec64![0, 6], "string offsets 0 to 6 exceed the data length 5"),
            (
                vec64![0, 4, 1, 5],
                "string offset 1 at position 2 is less than the previous offset 4",
            ),
            (vec64![0, 2, 5], "string offset 2 at position 1 is not on a character boundary"),
        ] {
            assert_eq!(error(offsets), MinarrowError::IndexError(message.to_string()));
        }
    }

    #[test]
    fn try_new_rejects_invalid_utf8() {
        let error = |message: &str| MinarrowError::TypeError {
            from: "Buffer<u8>",
            to: "StringArray",
            message: Some(message.to_string()),
        };
        let data = Vec64::from_slice(b"ab\xFFcd");
        let offsets = vec64![0u32, 2, 3, 5];
        assert_eq!(
            StringArray::try_new(data.clone(), None, offsets.clone()).unwrap_err(),
            error("invalid utf-8 sequence of 1 bytes from index 2")
        );
        // Bytes in null slots are validated as well
        let mask = Bitmask::from_bools(&[true, false, true]);
        assert_eq!(
            StringArray::try_new(data, Some(mask), offsets).unwrap_err(),
            error("invalid utf-8 sequence of 1 bytes from index 2")
        );
        // The offsets end in the middle of a character
        assert_eq!(
            StringArray::try_new(Vec64::from_slice("aé".as_bytes()), None, vec64![0u32, 2])
                .unwrap_err(),
            error("incomplete utf-8 byte sequence from index 1")
        );
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "invalid utf-8 sequence of 1 bytes from index 1")]
    fn new_panics_on_invalid_utf8_in_debug_builds() {
        StringArray::new(Vec64::from_slice(b"a\xFF"), None, vec64![0u32, 2]);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "string offsets 0 to 3 exceed the data length 2")]
    fn new_panics_on_invalid_offsets_in_debug_builds() {
        StringArray::new(Vec64::from_slice(b"ab"), None, vec64![0u32, 3]);
    }

    #[cfg(not(debug_assertions))]
    #[test]
    fn new_skips_string_checks_in_release_builds() {
        let arr = StringArray::new(Vec64::from_slice(b"ab"), None, vec64![0u32, 3]);
        assert_eq!(arr.len(), 1);
    }
}

#[cfg(test)]
#[cfg(feature = "parallel_proc")]
mod parallel_tests {
    use super::*;

    #[test]
    fn test_stringarray_par_iter_no_nulls() {
        let arr = StringArray::<u32>::from_slice(&["foo", "bar", "baz"]);
        let mut got: Vec<&str> = arr.par_iter().collect();
        got.sort();
        assert_eq!(got, vec!["bar", "baz", "foo"]);
    }

    #[test]
    fn test_stringarray_par_iter_opt_with_nulls() {
        let mut arr = StringArray::<u32>::with_capacity(3, 10, true);
        arr.push_str("a");
        arr.push_null();
        arr.push_str("b");
        let mut got: Vec<Option<&str>> = arr.par_iter_opt().collect();
        // Parallel order is not guaranteed.
        got.sort_by_key(|x| x.map(|s| s.to_owned()));
        assert_eq!(got, vec![None, Some("a"), Some("b")]);
    }

    #[test]
    fn test_stringarray_par_iter_with_nulls_yields_empty() {
        let mut arr = StringArray::<u32>::with_capacity(3, 10, true);
        arr.push_str("xx");
        arr.push_null();
        arr.push_str("yy");
        let got: Vec<&str> = arr.par_iter().collect();
        // Should yield ["xx", "", "yy"] in some order
        assert_eq!(got.iter().filter(|&&s| s == "").count(), 1);
        assert!(got.contains(&"xx"));
        assert!(got.contains(&"yy"));
    }

    #[test]
    fn test_stringarray_par_iter_range_unchecked() {
        let arr = StringArray::<u32>::from_slice(&["foo", "bar", "baz", "qux"]);
        let out: Vec<&str> = unsafe { arr.par_iter_range_unchecked(1, 4).collect() };
        assert_eq!(out, vec!["bar", "baz", "qux"]);
    }

    #[test]
    fn test_stringarray_par_iter_range_opt_unchecked() {
        let mut arr = StringArray::<u32>::from_slice(&["a", "b", "c", "d", "e"]);
        // Null mask: only positions 1,3 valid
        arr.set_null_mask(Some(Bitmask::from_bools(&[false, true, false, true, false])));
        let out: Vec<Option<&str>> = unsafe { arr.par_iter_range_opt_unchecked(1, 5).collect() };
        assert_eq!(
            out,
            vec![
                Some("b"), // 1 (valid)
                None,      // 2 (null)
                Some("d"), // 3 (valid)
                None       // 4 (null)
            ]
        );
    }

    #[test]
    fn test_append_array_stringarray() {
        use crate::traits::masked_array::MaskedArray;
        // Build first array: ["ab", "c"]
        let mut arr1 = StringArray::<u32>::from_slice(&["ab", "c"]);
        // Build second array: ["de", "", "fgh"]
        let mut arr2 = StringArray::<u32>::from_slice(&["de", "", "fgh"]);
        arr2.set_null(1);

        // Validate before append
        assert_eq!(arr1.len(), 2);
        assert_eq!(arr2.len(), 3);
        assert_eq!(arr2.get_str(1), None);
        assert_eq!(arr2.get_str(2), Some("fgh"));

        // Append
        arr1.append_array(&arr2);

        // After append: ["ab", "c", "de", None, "fgh"]
        assert_eq!(arr1.len(), 5);
        let values: Vec<Option<&str>> = (0..5).map(|i| arr1.get_str(i)).collect();
        assert_eq!(
            values,
            vec![Some("ab"), Some("c"), Some("de"), None, Some("fgh"),]
        );

        // Validate offset rebasing (each offset should be increasing, last == data.len())
        let last_offset = arr1.offsets.last().cloned().unwrap();
        assert_eq!(last_offset, arr1.data.len() as u32);

        // Validate null mask
        assert_eq!(arr1.null_count(), 1);
        assert!(!arr1.null_mask().unwrap().get(3)); // 3rd appended value is null
        assert!(arr1.null_mask().unwrap().get(2));
        assert!(arr1.null_mask().unwrap().get(4));
    }

    #[test]
    fn test_set_str_without_mask_keeps_others_valid() {
        // A StringArray with no null mask treats every element as valid.
        let mut arr: StringArray<u32> = StringArray::default();
        arr.push_str("a");
        arr.push_str("b");
        arr.push_str("c");
        assert!(arr.null_mask().is_none());

        arr.set_str(1, "z");

        assert!(arr.null_mask().is_none());
        assert_eq!(arr.get(0), Some("a"));
        assert_eq!(arr.get(1), Some("z"));
        assert_eq!(arr.get(2), Some("c"));
        assert_eq!(arr.null_count(), 0);
    }

}
