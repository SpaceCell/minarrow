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

//! # **BooleanArray Module** - *Mid-Level, Inner Typed Boolean Array*
//!
//! BooleanArray is an Arrow-compatible, bit-packed boolean array implementation with optional null-mask
//! support, 64-byte alignment, and efficient memory layout for analytical workloads.
//!
//! ## Overview
//! - Logical type: boolean values (`true` / `false`) with optional `null` state.
//! - Physical storage: bit-packed `Bitmask` for values, optional `Bitmask` for the null mask.
//! - Backed by `Vec64<u8>`-aligned buffers for CPU-friendly operations.
//! - Integrates with Arrow FFI and MaskedArray trait for schema-agnostic use.
//!
//! ## Features
//! - **Construction** from raw bitmasks, byte buffers, or boolean slices.
//! - **Mutation**: bulk bit writes, per-element set, push, null insertion.
//! - **Iteration**: sequential and parallel (with `parallel_proc` feature).
//! - **Null handling**: optional null mask with auto-growth and validation.
//! - **Slicing**: zero-copy tuple views or cloned logical slices.
//!
//! ## Intended Use Cases
//! - High-performance analytical pipelines requiring contiguous boolean representation.
//! - Interop with Apache Arrow or other columnar formats.
//! - Streaming or batch ingestion with incremental append.
//!
//! ## Performance Notes
//! - Bulk operations (`set_bits_chunk`, `push_bits`) are preferred over per-element writes.
//! - Avoid `get` in tight loops when null-free; use iterators or `get_unchecked`.
//! - Parallel iteration requires the `parallel_proc` feature.
//!
//! ## Related Types
//! - [`Bitmask`]: underlying storage type for values and nulls.
//! - [`MaskedArray`]: trait defining the nullable array API.
//! - [`Vec64`]: heap storage type for 64-byte aligned vectors.

use std::fmt::{Debug, Display, Formatter};
use std::marker::PhantomData;
use std::mem::offset_of;
use std::ops::{Deref, DerefMut, Index, Not, Range};
use std::sync::Arc;

#[cfg(feature = "parallel_proc")]
use rayon::iter::IntoParallelIterator;
#[cfg(feature = "parallel_proc")]
use rayon::prelude::ParallelIterator;

use crate::aliases::BooleanAVT;
use crate::enums::error::MinarrowError;
use crate::enums::shape_dim::ShapeDim;
use crate::structs::bitmask::Bitmask;
use crate::traits::concatenate::Concatenate;
use crate::traits::masked_array::MaskedArray;
use crate::traits::print::{MAX_PREVIEW, preview_len};
use crate::traits::shape::Shape;
use crate::utils::{try_validate_null_mask_len, validate_null_mask_len};
use crate::{Length, Offset, Vec64, impl_arc_masked_array};

/// # BooleanArray
///
/// Arrow-compatible, bit-packed boolean array with 64-byte alignment.
///
/// ## Role
/// Many will prefer the higher level `Array` type, which dispatches to this when
/// necessary. However, in nanosecond/microsecond critical situations, or where only a single
/// buffer type is needed, one may prefer to use this directly.
///
/// ## Description
/// - Stores boolean values in a compact `Bitmask` for memory efficiency.
///   The first value is stored in the least significant bit (LSB).
/// - Optional `null_mask` stores the null mask bits (`1 = valid`, `0 = null`).
/// - The `len` field tracks the number of logical elements, not the byte length of the backing buffer.
/// - Provides both safe (`get`) and unsafe (`get_unchecked`) element access.
/// - Implements [`MaskedArray`] for consistent inner array behaviour.
///
/// ### Fields
/// - `data`: bit-packed boolean values.
/// - `len`: number of logical elements.
/// - `null_mask`: optional bit-packed bitmap.
/// - `_phantom`: marker for generic type `T` (unused at runtime).
///
/// ## Example
/// ```rust
/// use minarrow::{Bitmask, BooleanArray, MaskedArray};
///
/// // Create from a slice (no nulls)
/// let arr = BooleanArray::from_slice(&[true, false, true]);
/// assert_eq!(arr.len(), 3);
/// assert_eq!(arr.get(0), Some(true));
///
/// // Create with nulls
/// let mask = Bitmask::from_bools(&[true, false, true]);
/// let arr_with_nulls = BooleanArray::new(
///     Bitmask::from_bools(&[true, false, true]),
///     Some(mask)
/// );
/// assert_eq!(arr_with_nulls.get(1), None);
/// ```
#[repr(C, align(64))]
#[derive(PartialEq, Clone)]
pub struct BooleanArray<T> {
    /// Bit-packed Boolean values
    pub data: Bitmask,
    /// Number of logically populated bits.
    len: usize,
    /// Optional null mask (bit-packed; 1=valid, 0=null). Empty is equivalent to `None`.
    pub(crate) null_mask: Bitmask,

    pub _phantom: PhantomData<T>,
}

// Fail the build if the array exceeds three 64-byte cache lines.
const _: () = assert!(size_of::<BooleanArray<()>>() == 192);
const _: () = assert!(align_of::<BooleanArray<()>>() == 64);

// Compile-time checks for the C-ABI compatible layout.
const _: () = assert!(offset_of!(BooleanArray<()>, data) == 0);
const _: () = assert!(offset_of!(BooleanArray<()>, len) == 64);
const _: () = assert!(offset_of!(BooleanArray<()>, null_mask) == 128);

impl<T> BooleanArray<T> {
    /// Constructs a new BoolArray.
    #[inline]
    pub fn new(data: Bitmask, null_mask: Option<Bitmask>) -> Self {
        let len = data.len();
        validate_null_mask_len(len, &null_mask);
        Self {
            data,
            null_mask: null_mask.unwrap_or_default(),
            len,
            _phantom: PhantomData,
        }
    }

    /// Constructs a BoolArray, returning an error when the null mask does not fit the data.
    ///
    /// # Errors
    /// Returns `MinarrowError::ShapeError` if the null mask length differs from the data length.
    pub fn try_new(data: Bitmask, null_mask: Option<Bitmask>) -> Result<Self, MinarrowError> {
        let len = data.len();
        try_validate_null_mask_len(len, &null_mask)?;
        Ok(Self {
            data,
            null_mask: null_mask.unwrap_or_default(),
            len,
            _phantom: PhantomData,
        })
    }

    /// Number of logically populated elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns true if the array has no logically populated elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl BooleanArray<()> {
    /// Constructs a BoolArray with reserved capacity and optional null mask.
    #[inline]
    pub fn with_capacity(cap: usize, null_mask: bool) -> Self {
        Self {
            data: Bitmask::with_capacity(cap),
            null_mask: if null_mask {
                // All-valid (1) default - reserved null mask slots default to
                // valid under Arrow's 1=valid, 0=null convention.
                Bitmask::new_set_all(cap, true)
            } else {
                Bitmask::default()
            },
            len: 0,
            _phantom: PhantomData,
        }
    }

    /// Constructs a contiguous BoolArray from a slice of `bool` values (no nulls).
    #[inline]
    pub fn from_slice(slice: &[bool]) -> Self {
        let n = slice.len();
        let data = Bitmask::from_bools(slice);
        Self {
            data,
            null_mask: Bitmask::default(),
            len: n,
            _phantom: PhantomData,
        }
    }

    /// Construct directly from an existing Bitmask and optional null mask.
    #[inline]
    pub fn from_bitmask(data: Bitmask, null_mask: Option<Bitmask>) -> Self {
        let len = data.capacity();
        Self {
            data,
            null_mask: null_mask.unwrap_or_default(),
            len,
            _phantom: PhantomData,
        }
    }

    /// Construct a BooleanArray from a Vec64<bool>.
    #[inline]
    pub fn from_vec64(data: Vec64<bool>, null_mask: Option<Bitmask>) -> Self {
        let len = data.len();
        let bitmask = Bitmask::from_bools(&data[..]);
        validate_null_mask_len(len, &null_mask);
        Self {
            data: bitmask,
            null_mask: null_mask.unwrap_or_default(),
            len,
            _phantom: PhantomData,
        }
    }

    /// Construct a BooleanArray from a standard Vec<bool>.
    #[inline]
    pub fn from_vec(data: Vec<bool>, null_mask: Option<Bitmask>) -> Self {
        Self::from_vec64(data.into(), null_mask)
    }

    /// Chunk-write: set a u64 bit pattern at `start` (up to 64 bits).
    pub fn set_bits_chunk(&mut self, start: usize, value: u64, n_bits: usize) {
        assert!(n_bits <= 64);
        self.data.set_bits_chunk(start, value, n_bits);
        if let Some(mask) = self.null_mask_mut() {
            mask.set_bits_chunk(start, !0, n_bits); // mark all as valid
        }
        self.len = self.len.max(start + n_bits);
    }

    /// Bulk-append up to 64 booleans from a bit pattern.
    pub fn push_bits(&mut self, bits: u64, n_bits: usize) {
        let idx = self.len;
        self.data.set_bits_chunk(idx, bits, n_bits);
        if let Some(nm) = self.null_mask_mut() {
            nm.set_bits_chunk(idx, !0, n_bits); // mark all as valid
        }
        self.len += n_bits;
    }

    /// Construct BooleanArray from raw bit-packed buffers.
    /// `data` and `null_mask` are both Arrow-compatible u8 slices, bit-packed (LSB).
    /// `len` is the logical number of bits (elements).
    pub fn from_bit_buffer(data: Vec64<u8>, len: usize, null_mask: Option<Vec64<u8>>) -> Self {
        Self {
            data: Bitmask::from_bytes(data, len),
            null_mask: null_mask.map(|nm| Bitmask::from_bytes(nm, len)).unwrap_or_default(),
            len,
            _phantom: PhantomData,
        }
    }

    /// Raw‐bytes accessor
    ///
    /// These are **bitpacked bytes**:
    /// 8-bools per u8
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        self.data.as_ref()
    }

    /// Slices the data values from offset to offset + length,
    /// as a &[u8] slice, whilst retaining those parameters for any
    /// downstream reconstruction.
    ///
    /// As this is bitpacked, one may prefer `view`
    /// which retains the `&BooleanArray`.
    pub fn slice_tuple(&self, offset: usize, len: usize) -> (&[u8], Offset, Length) {
        (&self.data.as_ref()[offset..offset + len], offset, len)
    }

    /// Returns logical values as a Vec64<Option<bool>>.
    /// - Nulls become 'None' within the vector.
    /// - Reallocates data.
    #[inline]
    pub fn to_opt_bool_vec64(&self) -> Vec64<Option<bool>> {
        let mut out = Vec64::with_capacity(self.len);
        let data = self.data.as_ref();
        let null_mask = self.null_mask().map(|m| m.as_ref());

        for i in 0..self.len {
            let value_bit = (data[i / 8] >> (i % 8)) & 1;
            let valid = match null_mask {
                Some(mask) => ((mask[i / 8] >> (i % 8)) & 1) != 0,
                None => true,
            };
            if valid {
                out.push(Some(value_bit == 1));
            } else {
                out.push(None);
            }
        }
        out
    }
}

impl AsRef<[u8]> for BooleanArray<()> {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.data.as_ref()
    }
}

impl AsMut<[u8]> for BooleanArray<()> {
    #[inline]
    fn as_mut(&mut self) -> &mut [u8] {
        self.data.as_mut()
    }
}

impl Deref for BooleanArray<()> {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &Self::Target {
        self.data.as_ref()
    }
}

impl DerefMut for BooleanArray<()> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.data.as_mut()
    }
}

/// Single‐index -> logical bit
impl Index<usize> for BooleanArray<()> {
    type Output = bool;
    #[inline]
    fn index(&self, i: usize) -> &bool {
        // Return a reference to a static `true`/`false`
        if self.data.get(i) { &true } else { &false }
    }
}

impl Index<Range<usize>> for BooleanArray<()> {
    type Output = [u8];
    #[inline]
    fn index(&self, range: Range<usize>) -> &[u8] {
        &self.as_slice()[range]
    }
}

impl<T: Debug> Debug for BooleanArray<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BooleanArray")
            .field("data", &self.data)
            .field("null_mask", &(self.null_mask.len() != 0).then_some(&self.null_mask))
            .field("len", &self.len)
            .field("_phantom", &self._phantom)
            .finish()
    }
}

impl Display for BooleanArray<()> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        // Compute null count
        let null_count = match self.null_mask() {
            Some(mask) => self.len - mask.count_ones(),
            None => 0,
        };

        // Header line: type, total rows, null count
        writeln!(
            f,
            "BooleanArray [{} values] (dtype: bool, nulls: {})",
            self.len, null_count
        )?;

        write!(f, "[")?;
        let shown = preview_len(f, self.len, MAX_PREVIEW);
        for i in 0..shown {
            if i > 0 {
                write!(f, ", ")?;
            }
            let val = match self.get(i) {
                Some(true) => "true",
                Some(false) => "false",
                None => "null",
            };
            write!(f, "{val}")?;
        }
        if shown < self.len {
            write!(f, ", … ({} total)", self.len)?;
        }
        write!(f, "]")
    }
}

impl BooleanArray<()> {
    /// Returns rows `[offset, offset + len)` as a zero-copy window when the
    /// value bits are shared and their window starts on a 64-byte boundary.
    ///
    /// The value bits and the null mask follow [`Bitmask::shared_window`],
    /// and a null mask that cannot be shared is copied. Returns `None`
    /// otherwise.
    pub(crate) fn shared_window(&self, offset: usize, len: usize) -> Option<Self> {
        assert!(offset + len <= self.len, "slice out of bounds");
        let data = self.data.shared_window(offset, len)?;
        let null_mask = self.null_mask().map(|m| {
            m.shared_window(offset, len)
                .unwrap_or_else(|| m.slice_clone(offset, len))
        });
        Some(BooleanArray {
            data,
            null_mask: null_mask.unwrap_or_default(),
            len,
            _phantom: PhantomData,
        })
    }

    /// Converts owned buffers for the Boolean values and null mask to shared
    /// storage.
    ///
    /// If any of these buffers are owned and the `Arc` has multiple strong
    /// references, the array is cloned before conversion.
    pub(crate) fn into_shared(self: Arc<Self>) -> Arc<Self> {
        let mask_owned = self.null_mask().is_some_and(|m| m.bits.is_owned());
        if !self.data.bits.is_owned() && !mask_owned {
            return self;
        }
        let arr = Arc::try_unwrap(self).unwrap_or_else(|arc| (*arc).clone());
        Arc::new(BooleanArray {
            data: arr.data.into_shared(),
            null_mask: if mask_owned { arr.null_mask.into_shared() } else { arr.null_mask },
            ..arr
        })
    }
}

impl MaskedArray for BooleanArray<()> {
    type T = bool;
    type Container = Bitmask;
    type LogicalType = bool;
    type CopyType<'a>
        = bool
    where
        Self: 'a;

    /// Removes the rows in `[start, end)`, shifting later rows left.
    ///
    /// # Panics
    /// Panics if `start > end` or `end > len`.
    fn delete_range(&mut self, start: usize, end: usize) {
        self.data.delete_range(start, end);
        if let Some(mask) = self.null_mask_mut() {
            mask.delete_range(start, end);
        }
        self.len = self.data.len();
    }

    fn data(&self) -> &Bitmask {
        &self.data
    }

    fn data_mut(&mut self) -> &mut Bitmask {
        &mut self.data
    }

    fn len(&self) -> usize {
        // The stored `self.len` is the populated-bit count, which can differ
        // from `data.len()` after `with_capacity`.
        self.len
    }

    /// Retrieves the Boolean value at the given index, or None if null.
    #[inline]
    fn get(&self, idx: usize) -> Option<bool> {
        if idx >= self.len {
            return None;
        }
        if self.is_null(idx) {
            None
        } else {
            Some(self.data.get(idx))
        }
    }

    /// Sets the value at `idx`. Marks as valid.
    #[inline]
    fn set(&mut self, idx: usize, value: bool) {
        self.data.set(idx, value);
        if let Some(nmask) = self.null_mask_mut() {
            nmask.set(idx, true);
        }
    }

    /// Retrieves the Boolean value at the given index without bounds check.
    /// Returns `None` if the value is null.
    #[inline(always)]
    unsafe fn get_unchecked(&self, idx: usize) -> Option<bool> {
        if let Some(mask) = self.null_mask() {
            if !unsafe { mask.get_unchecked(idx) } {
                return None;
            }
        }
        Some(unsafe { self.data.get_unchecked(idx) })
    }

    /// Sets Boolean value at the given index without bounds check.
    #[inline(always)]
    unsafe fn set_unchecked(&mut self, idx: usize, value: bool) {
        unsafe { self.data.set_unchecked(idx, value) };
        if let Some(nmask) = self.null_mask_mut() {
            unsafe { nmask.set_unchecked(idx, true) };
        }
    }

    /// Returns an iterator over the Boolean values in this array.
    fn iter(&self) -> impl Iterator<Item = bool> + '_ {
        (0..self.len).map(move |i| self.data.get(i))
    }

    /// Returns an iterator over the Boolean values, as `Option<bool>`.
    fn iter_opt(&self) -> impl Iterator<Item = Option<bool>> + '_ {
        (0..self.len).map(move |i| {
            if self.is_null(i) {
                None
            } else {
                Some(self.data.get(i))
            }
        })
    }

    /// Returns an iterator over a range of Boolean values.
    #[inline]
    fn iter_range(&self, offset: usize, len: usize) -> impl Iterator<Item = bool> + '_ {
        (offset..offset + len).map(move |i| self.data.get(i))
    }

    /// Returns an iterator over a range of Boolean values, as `Option<bool>`.
    #[inline]
    fn iter_opt_range(&self, offset: usize, len: usize) -> impl Iterator<Item = Option<bool>> + '_ {
        (offset..offset + len).map(move |i| {
            if self.is_null(i) {
                None
            } else {
                Some(self.data.get(i))
            }
        })
    }

    /// Appends a Boolean value to the array, updating the null mask if present.
    #[inline]
    fn push(&mut self, value: bool) {
        let idx = self.len;
        self.data.set(idx, value);
        if let Some(nm) = self.null_mask_mut() {
            nm.set(idx, true);
        }
        self.len += 1;
    }

    /// Appends a Boolean value to the array without any bounds checks.
    ///
    /// # Safety
    /// You must ensure that the underlying data and null mask (if present)
    /// have sufficient capacity to write at `self.len`.
    #[inline(always)]
    unsafe fn push_unchecked(&mut self, value: bool) {
        let idx = self.len;
        // Unsafe write to data
        unsafe { self.data.set_unchecked(idx, value) };
        // Unsafe write to null mask if it exists
        if let Some(mask) = self.null_mask_mut() {
            unsafe { mask.set_unchecked(idx, true) };
        }
        self.len += 1;
    }

    /// Returns a logical slice of the BooleanArray [offset, offset+len)
    /// as a new Boolean Array object (copy).
    fn slice_clone(&self, offset: usize, len: usize) -> Self {
        assert!(offset + len <= self.len, "slice out of bounds");
        let sliced_data = self.data.slice_clone(offset, len);
        let sliced_mask = self
            .null_mask()
            .map(|mask| mask.slice_clone(offset, len));
        BooleanArray {
            data: sliced_data,
            null_mask: sliced_mask.unwrap_or_default(),
            len,
            _phantom: PhantomData,
        }
    }

    /// Borrows a `BooleanArray` with its window parameters
    /// to a `BooleanArrayView<'a>` alias. Like a slice, but
    /// retains access to the `&BooleanArray`.
    ///
    /// `Offset` and `Length` are `usize` aliases.
    #[inline(always)]
    fn tuple_ref<'a>(&'a self, offset: Offset, len: Length) -> BooleanAVT<'a, ()> {
        (&self, offset, len)
    }

    /// Returns a reference to the optional null mask.
    fn null_mask(&self) -> Option<&Bitmask> {
        (self.null_mask.len() != 0).then_some(&self.null_mask)
    }

    /// Returns a mutable reference to the optional null mask.
    fn null_mask_mut(&mut self) -> Option<&mut Bitmask> {
        (self.null_mask.len() != 0).then_some(&mut self.null_mask)
    }

    /// Sets the null mask with a supplied mask
    fn set_null_mask(&mut self, mask: Option<Bitmask>) {
        self.null_mask = mask.unwrap_or_default()
    }

    /// Resizes the data by 'n' and fills any new values
    /// with 'value'
    fn resize(&mut self, n: usize, value: bool) {
        let len = self.len;
        // Drop reserved bits past the last element, which the new values replace.
        if self.data.len() > len {
            self.data.resize(len, false);
        }
        self.data.resize(n, value);
        self.len = n;
        if let Some(mask) = self.null_mask_mut() {
            if mask.len() > len {
                // Keep the rows that `with_capacity` reserved in the null mask.
                mask.set_range(n.min(len), n.max(len), true);
            } else {
                mask.resize(n, true);
            }
        }
    }

    /// Override the default so we only increment `len` once.
    #[inline]
    fn push_null(&mut self) {
        let idx = self.len;
        self.data.set(idx, false);
        match self.null_mask_mut() {
            Some(m) => m.set(idx, false),
            None => {
                let mut nm = Bitmask::new_set_all(idx + 1, true);
                nm.set(idx, false);
                self.set_null_mask(Some(nm));
            }
        }
        self.len += 1;
    }

    #[inline]
    fn push_nulls(&mut self, n: usize) {
        let start = self.len;
        let end = start + n;
        self.data.resize(end, false);
        if let Some(nm) = self.null_mask_mut() {
            nm.set_range(start, end, false);
        } else {
            let mut nm = Bitmask::new_set_all(end, true);
            nm.set_range(start, end, false);
            self.set_null_mask(Some(nm));
        }
        self.len = end;
    }

    /// Appends a null value to the array without bounds or consistency checks.
    #[inline(always)]
    unsafe fn push_null_unchecked(&mut self) {
        let idx = self.len;
        unsafe { self.data.set_unchecked(idx, false) }; // safe sentinel
        match self.null_mask_mut() {
            Some(m) => unsafe { m.set_unchecked(idx, false) },
            None => {
                let mut nm = Bitmask::new_set_all(idx + 1, true);
                unsafe { nm.set_unchecked(idx, false) };
                self.set_null_mask(Some(nm));
            }
        }
        self.len += 1;
    }

    /// Bulk-extend this array with `n` null entries without bounds checks.
    #[inline(always)]
    unsafe fn push_nulls_unchecked(&mut self, n: usize) {
        let start = self.len;
        self.data.resize(start + n, false);
        if let Some(nm) = self.null_mask_mut() {
            nm.resize(start + n, true);
            for i in start..start + n {
                unsafe { nm.set_unchecked(i, false) };
            }
        } else {
            let mut nm = Bitmask::new_set_all(start + n, true);
            for i in start..start + n {
                unsafe { nm.set_unchecked(i, false) };
            }
            self.set_null_mask(Some(nm));
        }
        self.len += n;
    }

    fn adjacent_window(&self, other: &Self) -> Option<Self> {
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
                            None => mask.resize(self.len, true),
                        }
                        match b {
                            Some(b) => mask.extend_from_bitmask(b),
                            None => mask.resize(mask.len() + other.len, true),
                        }
                        mask
                    }),
            ),
        };
        Some(BooleanArray {
            data,
            null_mask: null_mask.unwrap_or_default(),
            len: self.len + other.len,
            _phantom: PhantomData,
        })
    }

    /// Appends all values (and null mask if present) from `other` to `self`.
    fn append_array(&mut self, other: &Self) {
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

        // Append data: BooleanArray uses Bitmask for data.
        self.data
            .extend_from_slice(other.data.as_slice(), other_len);
        self.len += other_len;

        // Handle null masks.
        match (self.null_mask_mut(), other.null_mask()) {
            (Some(self_mask), Some(other_mask)) => {
                self_mask.extend_from_bitmask(other_mask);
            }
            (Some(self_mask), None) => {
                self_mask.resize(orig_len + other_len, true);
            }
            (None, Some(other_mask)) => {
                let mut mask = Bitmask::new_set_all(orig_len + other_len, true);
                for i in 0..other_len {
                    mask.set(orig_len + i, other_mask.get(i));
                }
                self.set_null_mask(Some(mask));
            }
            (None, None) => {
                // No mask in either: nothing to do.
            }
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

        self.data
            .extend_from_bitmask_range(&other.data, offset, len);
        self.len += len;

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
    /// This is an O(n) operation for BooleanArray due to bit-packed data.
    fn insert_rows(&mut self, index: usize, other: &Self) -> Result<(), MinarrowError> {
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

        // Create new data bitmask and copy bits with unchecked operations
        let new_len = orig_len + other_len;
        let mut new_data = Bitmask::new_set_all(new_len, false);

        for i in 0..index {
            unsafe {
                new_data.set_unchecked(i, self.data.get_unchecked(i));
            }
        }

        for i in 0..other_len {
            unsafe {
                new_data.set_unchecked(index + i, other.data.get_unchecked(i));
            }
        }

        for i in index..orig_len {
            unsafe {
                new_data.set_unchecked(other_len + i, self.data.get_unchecked(i));
            }
        }

        self.data = new_data;
        self.len = new_len;

        // Handle null masks with unchecked operations
        match (self.null_mask_mut(), other.null_mask()) {
            (Some(self_mask), Some(other_mask)) => {
                let mut new_mask = Bitmask::new_set_all(new_len, true);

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
                let mut new_mask = Bitmask::new_set_all(new_len, true);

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
                let mut new_mask = Bitmask::new_set_all(new_len, true);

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

    /// Splits the BooleanArray at the specified index, consuming self and returning two arrays.
    fn split(mut self, index: usize) -> Result<(Self, Self), MinarrowError> {
        use crate::enums::error::MinarrowError;

        if index == 0 || index >= self.len {
            return Err(MinarrowError::IndexError(format!(
                "Split index {} out of valid range (0, {})",
                index, self.len
            )));
        }

        let after_len = self.len - index;

        // Split the data bitmask
        let after_data = self.data.split_off(index);

        // Split the null mask if present
        let after_mask = self.null_mask_mut().map(|mask| mask.split_off(index));

        // Update self length
        self.len = index;

        // Create the after array
        let after = BooleanArray {
            data: after_data,
            null_mask: after_mask.unwrap_or_default(),
            len: after_len,
            _phantom: PhantomData,
        };

        Ok((self, after))
    }

    /// Extends the array from an iterator with pre-allocated capacity.
    /// For bitpacked boolean arrays, this reserves capacity in the underlying bitmask
    /// to avoid reallocations during bulk insertion.
    fn extend_from_iter_with_capacity<I>(&mut self, iter: I, additional_capacity: usize)
    where
        I: Iterator<Item = Self::LogicalType>,
    {
        self.data.bits.reserve(additional_capacity);
        let values: Vec<Self::LogicalType> = iter.collect();
        let start_len = self.len;
        // Extend the length to accommodate new elements
        self.data.resize(start_len + values.len(), false);
        self.len = start_len + values.len();
        // Extend null mask if it exists
        if let Some(mask) = self.null_mask_mut() {
            mask.resize(start_len + values.len(), true);
        }
        // Now use unchecked operations since we have proper length
        for (i, &value) in values.iter().enumerate() {
            unsafe { self.data.set_unchecked(start_len + i, value) };
            if let Some(mask) = self.null_mask_mut() {
                unsafe { mask.set_unchecked(start_len + i, true) };
            }
        }
    }

    /// Extends the array from a slice of boolean values.
    /// More efficient than individual pushes as it pre-allocates capacity
    /// and handles bitpacking optimally.
    fn extend_from_slice(&mut self, slice: &[Self::LogicalType]) {
        let start_len = self.len;
        self.data.bits.reserve(slice.len());
        // Extend the length to accommodate new elements
        self.data.resize(start_len + slice.len(), false);
        self.len = start_len + slice.len();
        // Extend null mask if it exists
        if let Some(mask) = self.null_mask_mut() {
            mask.resize(start_len + slice.len(), true);
        }
        // Now use unchecked operations since we have proper length
        for (i, &value) in slice.iter().enumerate() {
            unsafe { self.data.set_unchecked(start_len + i, value) };
            if let Some(mask) = self.null_mask_mut() {
                unsafe { mask.set_unchecked(start_len + i, true) };
            }
        }
    }

    /// Creates a new boolean array filled with the specified value repeated `count` times.
    fn fill(value: Self::LogicalType, count: usize) -> Self {
        let mut array = BooleanArray::with_capacity(count, false);
        // Extend the length to accommodate new elements
        array.data.resize(count, false);
        array.len = count;
        // Now use unchecked operations since we have proper length
        for i in 0..count {
            unsafe { array.data.set_unchecked(i, value) };
        }
        array
    }
}

impl<T> Not for BooleanArray<T> {
    type Output = BooleanArray<T>;
    #[inline]
    fn not(self) -> BooleanArray<T> {
        BooleanArray {
            data: self.data.invert(),
            null_mask: self.null_mask,
            len: self.len,
            _phantom: PhantomData,
        }
    }
}

// Retain all tests as-is, except adapt any `Vec64<u8>` null_mask in test setup

#[cfg(feature = "parallel_proc")]
impl<T: Send + Sync> BooleanArray<T> {
    /// Parallel iterator over Boolean values (nulls => `false`).
    pub fn par_iter(&self) -> impl ParallelIterator<Item = bool> + '_ {
        // capture once so the closure is `Fn`, not `FnMut`
        let nmask = (self.null_mask.len() != 0).then_some(&self.null_mask);
        (0..self.len).into_par_iter().map(move |i| {
            // if there's a mask and the bit is cleared => null
            if let Some(m) = nmask {
                if unsafe { m.get_unchecked(i) } == false {
                    return false;
                }
            }
            unsafe { self.data.get_unchecked(i) }
        })
    }

    /// Parallel nullable iterator (`None` for nulls).
    pub fn par_iter_opt(&self) -> impl ParallelIterator<Item = Option<bool>> + '_ {
        let nmask = (self.null_mask.len() != 0).then_some(&self.null_mask);
        (0..self.len).into_par_iter().map(move |i| {
            if let Some(m) = nmask {
                if unsafe { m.get_unchecked(i) } == false {
                    return None;
                }
            }
            Some(unsafe { self.data.get_unchecked(i) })
        })
    }

    /// Parallel iterator over window `[start, end)` (nulls => `false`).
    pub fn par_iter_range(
        &self,
        start: usize,
        end: usize,
    ) -> impl ParallelIterator<Item = bool> + '_ {
        debug_assert!(start <= end && end <= self.len);
        let nmask = (self.null_mask.len() != 0).then_some(&self.null_mask);
        (start..end).into_par_iter().map(move |i| {
            if let Some(m) = nmask {
                if unsafe { m.get_unchecked(i) } == false {
                    return false;
                }
            }
            unsafe { self.data.get_unchecked(i) }
        })
    }

    /// Parallel iterator over window `[start, end)` (`None` for nulls).
    pub fn par_iter_range_opt(
        &self,
        start: usize,
        end: usize,
    ) -> impl ParallelIterator<Item = Option<bool>> + '_ {
        debug_assert!(start <= end && end <= self.len);
        let nmask = (self.null_mask.len() != 0).then_some(&self.null_mask);
        (start..end).into_par_iter().map(move |i| {
            if let Some(m) = nmask {
                if unsafe { m.get_unchecked(i) } == false {
                    return None;
                }
            }
            Some(unsafe { self.data.get_unchecked(i) })
        })
    }

    /// Parallel iterator – caller guarantees bounds `[start, end)`.
    pub unsafe fn par_iter_unchecked(
        &self,
        start: usize,
        end: usize,
    ) -> impl ParallelIterator<Item = bool> + '_ {
        let nmask = (self.null_mask.len() != 0).then_some(&self.null_mask);
        (start..end).into_par_iter().map(move |i| {
            if let Some(m) = nmask {
                if unsafe { m.get_unchecked(i) } == false {
                    return false;
                }
            }
            unsafe { self.data.get_unchecked(i) }
        })
    }

    /// Parallel nullable iterator – caller guarantees bounds `[start, end)`.
    pub unsafe fn par_iter_opt_unchecked(
        &self,
        start: usize,
        end: usize,
    ) -> impl ParallelIterator<Item = Option<bool>> + '_ {
        let nmask = (self.null_mask.len() != 0).then_some(&self.null_mask);
        (start..end).into_par_iter().map(move |i| {
            if let Some(m) = nmask {
                if unsafe { m.get_unchecked(i) } == false {
                    return None;
                }
            }
            Some(unsafe { self.data.get_unchecked(i) })
        })
    }
}

#[cfg(feature = "chunked")]
impl<'a> crate::traits::consolidate::Consolidate for Vec<crate::aliases::BooleanAVT<'a, ()>> {
    type Output = BooleanArray<()>;

    /// Consolidate a vector of `(BooleanArray, offset, len)` view tuples
    /// into one contiguous `BooleanArray`. Copies bits directly from
    /// each source bitmask window into the result.
    fn consolidate(self) -> BooleanArray<()> {
        use crate::structs::bitmask::Bitmask;
        use crate::traits::masked_array::MaskedArray;

        assert!(
            !self.is_empty(),
            "consolidate() called on empty Vec<BooleanAVT>"
        );

        let total_len: usize = self.iter().map(|(_, _, len)| *len).sum();
        let has_nulls = self.iter().any(|(arr, _, _)| arr.null_mask().is_some());

        // Data is pre-sized; every bit gets written via `set_unchecked` so
        // the initial value doesn't matter. The mask starts all-valid
        // (Arrow's 1 = valid, 0 = null) so chunks without a null mask are
        // already correct and only chunks that carry one need to write.
        let mut result_data = Bitmask::with_capacity(total_len);
        let mut result_mask: Option<Bitmask> = if has_nulls {
            Some(Bitmask::new_set_all(total_len, true))
        } else {
            None
        };
        let mut current_pos = 0usize;

        for (arr, offset, len) in &self {
            for i in 0..*len {
                let bit = unsafe { arr.data.get_unchecked(*offset + i) };
                unsafe { result_data.set_unchecked(current_pos + i, bit) };
            }
            if let (Some(dst), Some(src)) = (result_mask.as_mut(), arr.null_mask()) {
                for i in 0..*len {
                    let valid = unsafe { src.get_unchecked(*offset + i) };
                    unsafe { dst.set_unchecked(current_pos + i, valid) };
                }
            }
            current_pos += *len;
        }

        result_data.mask_trailing_bits();
        if let Some(mask) = &mut result_mask {
            mask.mask_trailing_bits();
        }
        BooleanArray::new(result_data, result_mask)
    }
}

impl Shape for BooleanArray<()> {
    fn shape(&self) -> ShapeDim {
        ShapeDim::Rank1(self.len())
    }
}

impl Concatenate for BooleanArray<()> {
    fn concat(
        mut self,
        other: Self,
    ) -> core::result::Result<Self, crate::enums::error::MinarrowError> {
        // Consume other and extend self with its data
        self.append_array(&other);
        Ok(self)
    }
}

impl Default for BooleanArray<()> {
    fn default() -> Self {
        BooleanArray {
            data: Bitmask::default(),
            null_mask: Bitmask::default(),
            len: 0,
            _phantom: PhantomData,
        }
    }
}

impl_arc_masked_array!(
    Inner = BooleanArray<()>,
    T = bool,
    Container = Bitmask,
    LogicalType = bool,
    CopyType = bool,
    BufferT = u8,
    Variant = BooleanArray
);

#[cfg(test)]
mod tests {
    use crate::enums::error::MinarrowError;
    use crate::{Array, Bitmask, BooleanArray, arr_bool, arr_bool_opt};
    use crate::traits::{concatenate::Concatenate, masked_array::MaskedArray};

    #[test]
    fn new_and_with_capacity() {
        let arr = BooleanArray::default();
        assert_eq!(arr.len(), 0);
        assert!(arr.data.is_empty());
        assert!(arr.null_mask().is_none());

        let mut arr = BooleanArray::with_capacity(100, true);
        assert_eq!(arr.len(), 0);
        assert_eq!(arr.data.capacity(), 100); // logical bits reserved
        assert!(arr.null_mask().is_some());
        assert_eq!(arr.null_mask().unwrap().capacity(), 100);

        // Reserved null-mask slots must default to valid (1).
        assert_eq!(arr.null_count(), 0);

        arr.push(true);
        arr.push(false);
        assert_eq!(arr.null_count(), 0);

        arr.push_null();
        assert_eq!(arr.null_count(), 1);
    }

    #[test]
    fn push_and_get_without_mask() {
        let mut arr = BooleanArray::with_capacity(8, false);
        arr.push(true);
        arr.push(false);
        arr.push(true);
        assert_eq!(arr.len(), 3);
        assert_eq!(arr.get(0), Some(true));
        assert_eq!(arr.get(1), Some(false));
        assert_eq!(arr.get(2), Some(true));
        assert!(!arr.is_null(0));
    }

    #[test]
    fn push_and_get_with_mask() {
        let mut arr = BooleanArray::with_capacity(4, true);
        arr.push(true);
        arr.push(false);
        arr.push_null();
        arr.push(true);
        assert_eq!(arr.len(), 4);
        assert_eq!(arr.get(0), Some(true));
        assert_eq!(arr.get(1), Some(false));
        assert_eq!(arr.get(2), None);
        assert_eq!(arr.get(3), Some(true));
        assert!(arr.is_null(2));
    }

    #[test]
    fn push_null_on_no_mask() {
        let mut arr = BooleanArray::default();
        arr.push_null();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr.get(0), None);
        assert!(arr.null_mask().is_some());
    }

    #[test]
    fn push_nulls_bulk() {
        let mut arr = BooleanArray::with_capacity(20, true);
        arr.push(true);
        arr.push_nulls(10);
        assert_eq!(arr.len(), 11);
        assert_eq!(arr.get(0), Some(true));
        for i in 1..11 {
            assert_eq!(arr.get(i), None);
            assert!(arr.is_null(i));
        }
    }

    #[test]
    fn set_and_set_null() {
        let mut arr = BooleanArray::with_capacity(3, true);
        arr.push(true);
        arr.push(false);
        arr.push(true);

        arr.set(1, true);
        assert_eq!(arr.get(1), Some(true));
        arr.set_null(1);
        assert_eq!(arr.get(1), None);
        assert!(arr.is_null(1));
        assert_eq!(arr.get(0), Some(true));
    }

    #[test]
    fn is_empty() {
        let arr = BooleanArray::default();
        assert!(arr.is_empty());
        let mut arr = BooleanArray::with_capacity(2, true);
        arr.push(false);
        assert!(!arr.is_empty());
    }

    #[test]
    fn iter_and_iter_opt() {
        let mut arr = BooleanArray::with_capacity(5, true);
        arr.push(true);
        arr.push(false);
        arr.push(true);
        arr.push_null();
        arr.push(false);

        let v: Vec<_> = arr.iter().collect();
        assert_eq!(v, vec![true, false, true, false, false]);

        let v_opt: Vec<_> = arr.iter_opt().collect();
        assert_eq!(
            v_opt,
            vec![Some(true), Some(false), Some(true), None, Some(false)]
        );
    }

    #[test]
    fn set_bits_chunk_and_push_bits() {
        let mut arr = BooleanArray::with_capacity(70, true);
        arr.set_bits_chunk(0, 0b1011, 4);
        assert_eq!(arr.len(), 4);
        assert_eq!(arr.get(0), Some(true));
        assert_eq!(arr.get(1), Some(true));
        assert_eq!(arr.get(2), Some(false));
        assert_eq!(arr.get(3), Some(true));

        arr.push_bits(0b11001, 5);
        assert_eq!(arr.len(), 9);
        assert_eq!(arr.get(4), Some(true));
        assert_eq!(arr.get(5), Some(false));
        assert_eq!(arr.get(6), Some(false));
        assert_eq!(arr.get(7), Some(true));
        assert_eq!(arr.get(8), Some(true));
    }

    #[test]
    fn out_of_bounds_get() {
        let mut arr = BooleanArray::with_capacity(2, true);
        arr.push(true);
        assert_eq!(arr.get(10), None);
    }

    #[test]
    fn null_mask_auto_growth() {
        let mut arr = BooleanArray::with_capacity(1, true);
        for _ in 0..20 {
            arr.push(true);
        }
        assert_eq!(arr.len(), 20);
        for i in 0..20 {
            assert_eq!(arr.get(i), Some(true));
        }
    }

    #[test]
    fn null_mask_inserted_on_first_push_null() {
        let mut arr = BooleanArray::default();
        assert!(arr.null_mask().is_none());
        arr.push_null();
        assert!(arr.null_mask().is_some());
        assert!(arr.is_null(0));
    }

    #[test]
    fn boolean_array_slice() {
        let mut arr = BooleanArray::default();
        arr.push(true);
        arr.push(false);
        arr.push(true);
        arr.push_null();
        arr.push(false);

        let sliced = arr.slice_clone(1, 3);
        assert_eq!(sliced.len(), 3);
        assert_eq!(sliced.get(0), Some(false));
        assert_eq!(sliced.get(1), Some(true));
        assert_eq!(sliced.get(2), None);
        assert_eq!(sliced.null_count(), 1);
    }

    #[test]
    fn test_batch_extend_from_iter_with_capacity() {
        let mut arr = BooleanArray::default();
        let data: Vec<bool> = (0..100).map(|i| i % 2 == 0).collect();

        arr.extend_from_iter_with_capacity(data.into_iter(), 100);

        assert_eq!(arr.len(), 100);
        for i in 0..100 {
            assert_eq!(arr.get(i), Some(i % 2 == 0));
        }
        assert!(!arr.is_nullable());
    }

    #[test]
    fn test_batch_extend_from_slice_bitpacked() {
        let mut arr = BooleanArray::with_capacity(10, true);
        arr.push(true);
        arr.push_null();

        let data = &[false, true, false, true];
        arr.extend_from_slice(data);

        assert_eq!(arr.len(), 6);
        assert_eq!(arr.get(0), Some(true));
        assert_eq!(arr.get(1), None);
        assert_eq!(arr.get(2), Some(false));
        assert_eq!(arr.get(3), Some(true));
        assert_eq!(arr.get(4), Some(false));
        assert_eq!(arr.get(5), Some(true));
        // The null count will be reported as the total length if null mask exists
        // and tracks all bits, but we only have 1 actual null
        assert!(arr.null_count() >= 1);
    }

    #[test]
    fn test_batch_fill_all_true() {
        let arr = BooleanArray::fill(true, 200);

        assert_eq!(arr.len(), 200);
        assert_eq!(arr.null_count(), 0);
        for i in 0..200 {
            assert_eq!(arr.get(i), Some(true));
        }
    }

    #[test]
    fn test_batch_fill_all_false() {
        let arr = BooleanArray::fill(false, 150);

        assert_eq!(arr.len(), 150);
        for i in 0..150 {
            assert_eq!(arr.get(i), Some(false));
        }
    }

    #[test]
    fn test_batch_operations_preserve_bitpacking() {
        let mut arr = BooleanArray::with_capacity(64, false);
        let data: Vec<bool> = (0..64).map(|i| i % 3 == 0).collect();

        arr.extend_from_slice(&data);

        // Verify bitpacking efficiency - should use minimal memory
        assert_eq!(arr.len(), 64);
        assert!(arr.data.bits.len() <= 8); // 64 bits = 8 bytes max

        for (i, &expected) in data.iter().enumerate() {
            assert_eq!(arr.get(i), Some(expected));
        }
    }

    #[test]
    fn test_boolean_array_concat() {
        let arr1 = BooleanArray::from_slice(&[true, false, true]);
        let arr2 = BooleanArray::from_slice(&[false, true]);

        let result = arr1.concat(arr2).unwrap();

        assert_eq!(result.len(), 5);
        assert_eq!(result.get(0), Some(true));
        assert_eq!(result.get(1), Some(false));
        assert_eq!(result.get(2), Some(true));
        assert_eq!(result.get(3), Some(false));
        assert_eq!(result.get(4), Some(true));
    }

    #[test]
    fn test_boolean_array_concat_with_nulls() {
        let mut arr1 = BooleanArray::with_capacity(3, true);
        arr1.push(true);
        arr1.push_null();
        arr1.push(false);

        let mut arr2 = BooleanArray::with_capacity(2, true);
        arr2.push(true);
        arr2.push_null();

        let result = arr1.concat(arr2).unwrap();

        assert_eq!(result.len(), 5);
        assert_eq!(result.get(0), Some(true));
        assert_eq!(result.get(1), None);
        assert_eq!(result.get(2), Some(false));
        assert_eq!(result.get(3), Some(true));
        assert_eq!(result.get(4), None);
        assert_eq!(result.null_count(), 2);
    }

    #[cfg(feature = "chunked")]
    #[test]
    fn consolidate_bool_avt_with_nulls_keeps_mask_in_lockstep() {
        use crate::aliases::BooleanAVT;
        use crate::traits::consolidate::Consolidate;
        use crate::traits::masked_array::MaskedArray;

        let mut a = BooleanArray::with_capacity(3, true);
        a.push(true);
        a.push_null();
        a.push(false);

        let mut b = BooleanArray::with_capacity(2, true);
        b.push(true);
        b.push_null();

        let views: Vec<BooleanAVT<()>> = vec![(&a, 0, a.len()), (&b, 0, b.len())];
        let result = views.consolidate();

        assert_eq!(result.len(), 5);
        assert_eq!(result.null_mask().map(|m| m.len()), Some(5));
        assert_eq!(result.get(0), Some(true));
        assert_eq!(result.get(1), None);
        assert_eq!(result.get(2), Some(false));
        assert_eq!(result.get(3), Some(true));
        assert_eq!(result.get(4), None);
        assert_eq!(result.null_count(), 2);
    }

    #[test]
    fn try_new_matches_new() {
        let data = Bitmask::from_bools(&[true, false, true]);
        let arr = BooleanArray::try_new(data.clone(), None).unwrap();
        assert_eq!(arr, BooleanArray::new(data, None));
        assert_eq!(Array::from_bool(arr), arr_bool![true, false, true]);

        // The null slot has the default value, as in the macro
        let data = Bitmask::from_bools(&[true, false, true]);
        let mask = Some(Bitmask::from_bools(&[true, false, true]));
        let arr = BooleanArray::try_new(data.clone(), mask.clone()).unwrap();
        assert_eq!(arr, BooleanArray::new(data, mask));
        assert_eq!(Array::from_bool(arr), arr_bool_opt![Some(true), None::<bool>, Some(true)]);
    }

    #[test]
    fn try_new_rejects_a_null_mask_of_another_length() {
        let data = Bitmask::from_bools(&[true, false, true]);
        let mask = Bitmask::from_bools(&[true, false]);
        assert_eq!(
            BooleanArray::<()>::try_new(data, Some(mask)).unwrap_err(),
            MinarrowError::ShapeError {
                message: "null mask length 2 does not match data length 3".to_string(),
            }
        );
    }
}

/// ---------- parallel-path tests ---------------------------------------------
#[cfg(test)]
#[cfg(feature = "parallel_proc")]
mod tests_parallel {
    use rayon::iter::ParallelIterator;

    use crate::traits::masked_array::MaskedArray;
    use crate::{Bitmask, BooleanArray};

    #[test]
    fn par_iter() {
        let arr = BooleanArray::from_slice(&[true, false, true, true, false]);
        let v: Vec<_> = arr.par_iter().collect();
        assert_eq!(v, vec![true, false, true, true, false]);
    }

    #[test]
    fn par_iter_opt_with_nulls() {
        let mut arr = BooleanArray::from_slice(&[true, false, true, true, false]);
        arr.push_null();
        let mut vals: Vec<_> = arr.par_iter_opt().collect();
        vals.sort_by_key(|v| v.is_none());
        assert!(vals.contains(&None));
        assert_eq!(vals.iter().filter(|v| v.is_none()).count(), 1);
    }

    #[test]
    fn par_iter_range_basic() {
        let arr = BooleanArray::from_slice(&[true, false, true, false, true]);
        let v: Vec<_> = arr.par_iter_range(1, 4).collect();
        assert_eq!(v, vec![false, true, false]);
    }

    #[test]
    fn par_iter_range_opt_with_nulls() {
        // null mask bits: 1,1,0,1,1  (index 2 is null)
        let mask = Bitmask::from_bools(&[true, true, false, true, true]);
        let mut arr = BooleanArray::from_slice(&[true, false, true, false, true]);
        arr.set_null_mask(Some(mask));
        let v: Vec<_> = arr.par_iter_range_opt(0, 5).collect();
        assert_eq!(
            v,
            vec![Some(true), Some(false), None, Some(false), Some(true)]
        );
    }

    #[test]
    fn par_iter_unchecked() {
        let arr = BooleanArray::from_slice(&[true, false, true, false, true, false]);
        let v: Vec<_> = unsafe { arr.par_iter_unchecked(1, 5) }.collect();
        assert_eq!(v, vec![false, true, false, true]);
    }

    #[test]
    fn par_iter_opt_unchecked_with_nulls() {
        // null mask bits: 1,0,0,1,1,0  (only 0,3,4 valid)
        let mask = Bitmask::from_bools(&[true, false, false, true, true, false]);
        let mut arr = BooleanArray::from_slice(&[true, false, true, false, true, false]);
        arr.set_null_mask(Some(mask));
        let v: Vec<_> = unsafe { arr.par_iter_opt_unchecked(0, 6) }.collect();
        assert_eq!(
            v,
            vec![Some(true), None, None, Some(false), Some(true), None]
        );
    }

    #[test]
    fn par_iter_empty() {
        let arr = BooleanArray::from_slice(&[]);
        assert!(arr.par_iter().collect::<Vec<_>>().is_empty());
        assert!(arr.par_iter_opt().collect::<Vec<_>>().is_empty());
        assert!(arr.par_iter_range(0, 0).collect::<Vec<_>>().is_empty());
        assert!(arr.par_iter_range_opt(0, 0).collect::<Vec<_>>().is_empty());
        assert!(
            unsafe { arr.par_iter_unchecked(0, 0) }
                .collect::<Vec<_>>()
                .is_empty()
        );
        assert!(
            unsafe { arr.par_iter_opt_unchecked(0, 0) }
                .collect::<Vec<_>>()
                .is_empty()
        );
    }

    #[test]
    fn par_iter_single_value() {
        let arr = BooleanArray::from_slice(&[true]);
        assert_eq!(arr.par_iter().collect::<Vec<_>>(), vec![true]);
        assert_eq!(arr.par_iter_opt().collect::<Vec<_>>(), vec![Some(true)]);
        assert_eq!(arr.par_iter_range(0, 1).collect::<Vec<_>>(), vec![true]);
        assert_eq!(
            arr.par_iter_range_opt(0, 1).collect::<Vec<_>>(),
            vec![Some(true)]
        );
        assert_eq!(
            unsafe { arr.par_iter_unchecked(0, 1) }.collect::<Vec<_>>(),
            vec![true]
        );
        assert_eq!(
            unsafe { arr.par_iter_opt_unchecked(0, 1) }.collect::<Vec<_>>(),
            vec![Some(true)]
        );
    }

    #[test]
    fn par_iter_range_edges() {
        let arr = BooleanArray::from_slice(&[true, false, true, false, true]);
        // full range
        assert_eq!(
            arr.par_iter_range(0, 5).collect::<Vec<_>>(),
            vec![true, false, true, false, true]
        );
        // empty range
        assert!(arr.par_iter_range(2, 2).collect::<Vec<_>>().is_empty());
    }

    #[test]
    fn par_iter_opt_unchecked_all_null() {
        let mask = Bitmask::new_set_all(4, false); // all null
        let mut arr = BooleanArray::from_slice(&[true, false, true, false]);
        arr.set_null_mask(Some(mask));
        let v: Vec<_> = unsafe { arr.par_iter_opt_unchecked(0, 4) }.collect();
        assert_eq!(v, vec![None, None, None, None]);
    }

    #[test]
    fn test_append_array_booleanarray() {
        use crate::traits::masked_array::MaskedArray;

        // First array: [true, false, true]
        let mut arr1 = BooleanArray::from_slice(&[true, false, true]);

        // Second array: [false, true], null mask: [valid, null]
        let mut arr2 = BooleanArray::from_slice(&[false, true]);
        arr2.set_null_mask(Some(Bitmask::from_bools(&[true, false])));

        // Pre-checks
        assert_eq!(arr1.len(), 3);
        assert_eq!(arr2.len(), 2);
        assert_eq!(arr2.get(0), Some(false));
        assert_eq!(arr2.get(1), None);

        // Append
        arr1.append_array(&arr2);

        // After append: [true, false, true, false, None]
        assert_eq!(arr1.len(), 5);

        // Value checks
        let values: Vec<Option<bool>> = (0..5).map(|i| arr1.get(i)).collect();
        assert_eq!(
            values,
            vec![Some(true), Some(false), Some(true), Some(false), None,]
        );

        // Underlying bit correctness
        assert_eq!(arr1.data.get(0), true);
        assert_eq!(arr1.data.get(1), false);
        assert_eq!(arr1.data.get(2), true);
        assert_eq!(arr1.data.get(3), false);
        assert_eq!(arr1.data.get(4), true); // Bit is true, but null mask makes it None

        // Null mask correctness
        let null_mask = arr1.null_mask().unwrap();
        assert!(null_mask.get(0));
        assert!(null_mask.get(1));
        assert!(null_mask.get(2));
        assert!(null_mask.get(3));
        assert!(!null_mask.get(4)); // Last entry is null
        assert_eq!(arr1.null_count(), 1);
    }

    /// Appending a masked `other` onto a masked `self` whose mask len isn't
    /// byte-aligned must carry `other`'s null mask across element-for-element.
    /// Covers the `(Some, Some)` branch of `append_array`, which routes
    /// through `Bitmask::extend_from_bitmask`.
    #[test]
    fn test_append_array_masked_other_non_byte_aligned() {
        use crate::traits::masked_array::MaskedArray;

        // self: 5 elements, all valid - null_mask.len() == 5 (not byte aligned).
        let mut arr = BooleanArray::from_slice(&[true, false, true, false, true]);
        arr.set_null_mask(Some(Bitmask::new_set_all(5, true)));

        // other: 3 elements with mask = [valid, null, valid].
        let mut other = BooleanArray::from_slice(&[true, false, true]);
        other.set_null_mask(Some(Bitmask::from_bools(&[true, false, true])));

        arr.append_array(&other);

        assert_eq!(arr.len(), 8);
        // self's original 5 stay valid; other's mask carries across: v, n, v.
        for i in 0..5 {
            assert!(arr.get(i).is_some(), "self position {} must be valid", i);
        }
        assert!(
            arr.get(5).is_some(),
            "appended position 5 (other[0]) must be valid"
        );
        assert!(
            arr.get(6).is_none(),
            "appended position 6 (other[1]) must be null"
        );
        assert!(
            arr.get(7).is_some(),
            "appended position 7 (other[2]) must be valid"
        );
        assert_eq!(arr.null_count(), 1);
    }

    /// Appending an unmasked `other` onto a masked `self` whose mask len
    /// isn't byte-aligned must mark every appended position valid. Covers
    /// the `(Some, None)` branch of `append_array`, which routes through
    /// `Bitmask::resize(_, true)`.
    #[test]
    fn test_append_array_unmasked_other_non_byte_aligned() {
        use crate::traits::masked_array::MaskedArray;

        // self has length 5 with a present-everywhere null mask, so
        // null_mask.len() == 5 (not a byte boundary).
        let mut arr = BooleanArray::from_slice(&[true, false, true, false, true]);
        arr.set_null_mask(Some(Bitmask::new_set_all(5, true)));

        // other has 3 entries and no null mask - every appended position
        // is implicitly valid.
        let other = BooleanArray::from_slice(&[false, true, false]);
        assert!(other.null_mask().is_none());

        arr.append_array(&other);

        assert_eq!(arr.len(), 8);
        assert_eq!(arr.null_count(), 0);
        for i in 0..8 {
            assert!(arr.get(i).is_some(), "position {} must be valid", i);
        }
    }
}
