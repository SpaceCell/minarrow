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

//! # **BitmaskV Module** - *Windowed View over an Bitmask*
//!
//! `BitmaskV` is a **logical, zero-copy, read-only window** into a contiguous
//! region of a [`Bitmask`].
//!
//! ## Purpose
//! - **Indexable** and **bounds-checked** access to a subset of a bit-packed mask.
//! - All logical indices are **relative to the window**.
//! - Avoids copying - borrows the parent mask by reference.
//!
//! ## Behaviour
//! - All operations remap indices internally to the correct positions in the parent mask.
//! - Window slicing (`slice`) is O(1) - pointer and metadata updates only.
//! - Uses a lifetime which can be elided in many engine cases. However, if one needs to copy
//!   it from there it is a deep clone. Given the backing buffer is a bitpacked `u8`, this is a
//!   materially smaller penalty compared to other Minarrow buffers. This design avoids otherwise
//!   threading `Arc<Bitmask>` through every strongly typed array variant which penalises the
//!   default case disproportionately.
//! - Use [`to_bitmask`](BitmaskV::to_bitmask) for a materialised copy of the view.
//!
//! ## Threading
//! - Thread-safe by virtue of immutability - no interior mutability.
//!
//! ## Performance Notes
//! - The view borrows the parent mask, so constructing or slicing it avoids allocating.
//!   Materialise with [`to_bitmask`](BitmaskV::to_bitmask) when an owned, windowed
//!   copy is required.
//!
//! ## Related
//! - [`Bitmask`] - the full mask structure this views into.
//! - [`BitmaskVT`] - the tuple form returned by [`as_tuple`](BitmaskV::as_tuple).

use std::fmt::{self, Debug, Display, Formatter};
use std::ops::Index;

#[cfg(feature = "views")]
use crate::ArrayV;
use crate::enums::error::MinarrowError;
use crate::enums::shape_dim::ShapeDim;
use crate::kernels::bitmask::dispatch::iter_window_bits;
use crate::traits::print::{MAX_PREVIEW, preview_len};
use crate::traits::shape::Shape;
use crate::{Array, Bitmask, BitmaskVT, BooleanArray};

/// # BitmaskView
///
/// Zero-copy, bounds-checked window over a [`Bitmask`].
///
/// ## Fields
/// - `bitmask`: borrowed reference to the backing [`Bitmask`].
/// - `offset`: start bit position in the parent mask.
/// - `len`: number of bits in the view.
///
/// ## Behaviour
/// - All indexing is **relative** to the view's start.
/// - All accesses are in-bounds (panics if violated).
/// - No allocation or buffer copying occurs when creating or slicing views.
///
/// ## Example
/// ```rust
/// use minarrow::Bitmask;
/// use minarrow::BitmaskV;
///
/// let mask = Bitmask::from_bools(&[true, false, true, true, false]);
/// let view = BitmaskV::new(&mask, 1, 3); // window: false, true, true
///
/// assert_eq!(view.len(), 3);
/// assert!(!view.get(0));
/// assert!(view.get(1));
/// assert!(view.get(2));
/// ```
#[derive(Clone, Copy, PartialEq)]
pub struct BitmaskV<'a> {
    /// The **outer bitmask** that this view is derived from - we retain a reference to it.
    /// Importantly, this is the ***full bitmask*** - not the *view*, and thus should not be
    /// accessed as though it were the view subset.
    pub bitmask: &'a Bitmask,
    /// The index offset from 0 that for where this view starts from the outer bitmask
    pub offset: usize,
    /// The bitmask length
    len: usize,
}

impl<'a> BitmaskV<'a> {
    /// Construct a view over `bitmask[offset..offset+len)`.
    #[inline]
    pub fn new(bitmask: &'a Bitmask, offset: usize, len: usize) -> Self {
        let bm_len = bitmask.len();
        assert!(
            len <= bm_len && offset <= bm_len - len,
            "BitmaskView: out of bounds (offset = {offset}, len = {len}, bitmask.len = {bm_len})"
        );
        Self {
            bitmask,
            offset,
            len,
        }
    }

    /// Construct a view over `bitmask[offset..offset+len)`, returning an error when the
    /// window is out of bounds.
    ///
    /// # Errors
    /// Returns `MinarrowError::IndexError` if the window exceeds the bitmask.
    pub fn try_new(bitmask: &'a Bitmask, offset: usize, len: usize) -> Result<Self, MinarrowError> {
        let bm_len = bitmask.len();
        if !offset.checked_add(len).is_some_and(|end| end <= bm_len) {
            return Err(MinarrowError::IndexError(format!(
                "view window (offset {offset}, len {len}) exceeds bitmask length {bm_len}"
            )));
        }
        Ok(Self {
            bitmask,
            offset,
            len,
        })
    }

    /// Returns the length (number of bits) in the view.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns true if the view is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the value at logical index `i` within the view.
    #[inline]
    pub fn get(&self, i: usize) -> bool {
        assert!(
            i < self.len,
            "BitmaskView: index {i} out of bounds for window len {}",
            self.len
        );
        self.bitmask.get(self.offset + i)
    }

    /// Returns the value at logical index `i` within the view, skipping the
    /// bounds check.
    ///
    /// Element-wise kernels read a flagged null_mask (valid) bit per row, so the checked
    /// [`get`](Self::get) costs a comparison in the innermost loop. This is
    /// the unchecked counterpart for loops that have already established
    /// `i < len`.
    ///
    /// # Safety
    /// `i` must be less than the view's length.
    #[inline]
    pub unsafe fn get_unchecked(&self, i: usize) -> bool {
        unsafe { self.bitmask.get_unchecked(self.offset + i) }
    }

    /// Returns a slice of the bitmask’s bytes
    /// Due to the booleans being bitpacked in a u8,
    /// the slice retains:\
    /// *Pos 0*: **Buffer**: The bitpacked u8 buffer.\
    /// *Pos 1*: **Offset**: Bit offset indicating where it starts in that byte.\
    /// *Pos 2*: **Length**: Logical length in bits of the slice
    #[inline]
    pub fn as_bytes_window(&self) -> (&[u8], usize, usize) {
        self.bitmask.slice(self.offset, self.len)
    }

    /// Returns an owned `Bitmask` for the window.
    ///
    /// If the view covers the entire backing bitmask, returns a clone of the
    /// underlying `Bitmask` (cheap for `Shared` storage; a byte memcpy for
    /// `Owned` storage). Otherwise falls back to bit-by-bit `slice_clone`,
    /// which has to honour bit alignment across the window boundary.
    #[inline]
    pub fn to_bitmask(&self) -> Bitmask {
        if self.offset == 0 && self.len == self.bitmask.len() {
            return (*self.bitmask).clone();
        }
        self.bitmask.slice_clone(self.offset, self.len)
    }

    /// Returns an iterator over all set bits (indices relative to the window).
    ///
    /// The scan walks the backing mask one 64-bit word at a time from the
    /// window's bit offset, so a word with no set bits costs a single
    /// comparison and each set bit is located through a trailing-zeros
    /// count.
    pub fn iter_set(&self) -> impl Iterator<Item = usize> + '_ {

        // Exception case verifies per bit ensuring atomic consistency
        #[cfg(feature = "lbuffer")]
        if self.bitmask.is_lbuffer_backed() {
            return Box::new((0..self.len).filter(move |&i| self.get(i)))
                as Box<dyn Iterator<Item = usize> + '_>;
        }

        let scan = iter_window_bits((self.bitmask, self.offset, self.len), true);

        #[cfg(feature = "lbuffer")]
        return Box::new(scan) as Box<dyn Iterator<Item = usize> + '_>;
        #[cfg(not(feature = "lbuffer"))]
        return scan;
    }

    /// Returns an iterator over all cleared bits (indices relative to the window).
    ///
    /// The scan walks the backing mask one 64-bit word at a time from the
    /// window's bit offset, so a fully valid word costs a single comparison
    /// and each null is located through a trailing-zeros count.
    pub fn iter_cleared(&self) -> impl Iterator<Item = usize> + '_ {

        // Exception case verifies per bit ensuring atomic consistency
        #[cfg(feature = "lbuffer")]
        if self.bitmask.is_lbuffer_backed() {
            return Box::new((0..self.len).filter(move |&i| !self.get(i)))
                as Box<dyn Iterator<Item = usize> + '_>;
        }

        let scan = iter_window_bits((self.bitmask, self.offset, self.len), false);

        #[cfg(feature = "lbuffer")]
        return Box::new(scan) as Box<dyn Iterator<Item = usize> + '_>;
        #[cfg(not(feature = "lbuffer"))]
        return scan;
    }

    /// Counts number of set bits in the view.
    pub fn count_ones(&self) -> usize {
        self.iter_set().count()
    }

    /// Counts number of cleared bits in the view.
    pub fn count_zeros(&self) -> usize {
        self.iter_cleared().count()
    }

    /// Returns true if all bits in the view are set.
    #[inline]
    pub fn all_set(&self) -> bool {
        self.count_ones() == self.len
    }

    /// Returns true if all bits in the view are cleared.
    #[inline]
    pub fn all_unset(&self) -> bool {
        self.count_zeros() == self.len
    }

    /// Returns true if any bit in the view is cleared.
    #[inline]
    pub fn has_cleared(&self) -> bool {
        !self.all_set()
    }

    /// Returns true if any bit in the view is set.
    #[inline]
    pub fn any_set(&self) -> bool {
        self.count_ones() > 0
    }

    /// Slices the view further by logical offset and len (relative to this window).
    #[inline]
    pub fn slice(&self, offset: usize, len: usize) -> Self {
        assert!(
            len <= self.len && offset <= self.len - len,
            "BitmaskView::slice: out of bounds (offset = {offset}, len = {len}, view len = {})",
            self.len
        );
        Self {
            bitmask: self.bitmask,
            offset: self.offset + offset,
            len,
        }
    }

    /// Returns the exclusive end row index of the window (relative to bitmask).
    #[inline]
    pub fn end(&self) -> usize {
        self.offset + self.len
    }

    /// Returns the underlying window as a tuple: (&Bitmask, offset, len).
    #[inline]
    pub fn as_tuple(&self) -> BitmaskVT<'a> {
        (self.bitmask, self.offset, self.len)
    }
}

impl<'a> Index<usize> for BitmaskV<'a> {
    type Output = bool;

    /// Returns a reference to a constant `true` or `false` value depending on the bit at `index`.
    ///
    /// Note: This does **not** return a reference into the underlying bitmask storage.
    /// The reference points to a compiler-promoted static constant, so its address is
    /// unrelated to the internal buffer. Use [`Self::get`] if you need the value directly.
    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        static TRUE_CONST: bool = true;
        static FALSE_CONST: bool = false;
        if self.get(index) {
            &TRUE_CONST
        } else {
            &FALSE_CONST
        }
    }
}

impl<'a> Debug for BitmaskV<'a> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("BitmaskView")
            .field("offset", &self.offset)
            .field("len", &self.len)
            .field("set_count", &self.count_ones())
            .field("unset_count", &self.count_zeros())
            .finish()
    }
}

impl<'a> Display for BitmaskV<'a> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let len = self.len;
        let offset = self.offset;
        let set = self.count_ones();
        let unset = len - set;

        writeln!(
            f,
            "BitmaskView [{} bits] (offset: {}, set: {}, unset: {})",
            len, offset, set, unset
        )?;

        let limit = preview_len(f, len, MAX_PREVIEW);
        write!(f, "  ")?;
        for i in 0..limit {
            let symbol = if self.get(i) { '1' } else { '.' };
            write!(f, "{symbol}")?;
        }
        if limit < len {
            write!(f, "... ({} more bits)", len - limit)?;
        }
        writeln!(f)?;

        Ok(())
    }
}

impl<'a> Shape for BitmaskV<'a> {
    fn shape(&self) -> ShapeDim {
        ShapeDim::Rank1(self.len())
    }
}

/// View over the full bitmask with zero offset.
impl<'a> From<&'a Bitmask> for BitmaskV<'a> {
    #[inline]
    fn from(bitmask: &'a Bitmask) -> Self {
        let len = bitmask.len();
        Self::new(bitmask, 0, len)
    }
}

/// View over a BooleanArray's data bitmask with zero offset.
impl<'a, T> From<&'a BooleanArray<T>> for BitmaskV<'a> {
    #[inline]
    fn from(arr: &'a BooleanArray<T>) -> Self {
        let len = arr.data.len();
        Self::new(&arr.data, 0, len)
    }
}

/// Extract the boolean data from an Array. Panics if not a BooleanArray variant.
impl<'a> From<&'a Array> for BitmaskV<'a> {
    #[inline]
    fn from(arr: &'a Array) -> Self {
        let Array::BooleanArray(arc) = arr else {
            panic!("BitmaskV: expected BooleanArray");
        };
        let len = arc.data.len();
        Self::new(&arc.data, 0, len)
    }
}

/// Extract the boolean data from an ArrayV, preserving the view's offset and length.
/// Panics if the underlying array is not a BooleanArray variant.
#[cfg(feature = "views")]
impl<'a> From<&'a ArrayV> for BitmaskV<'a> {
    #[inline]
    fn from(av: &'a ArrayV) -> Self {
        let Array::BooleanArray(arc) = &av.array else {
            panic!("BitmaskV: expected BooleanArray");
        };
        Self::new(&arc.data, av.offset, av.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Bitmask;

    #[test]
    fn test_bitmask_view_basic_access() {
        // 8 bits: 1 0 1 0 1 0 1 0
        let bits = [true, false, true, false, true, false, true, false];
        let mask = Bitmask::from_bools(&bits);

        let view = BitmaskV::new(&mask, 0, 8);
        assert_eq!(view.len(), 8);
        for i in 0..8 {
            assert_eq!(view.get(i), bits[i]);
            assert_eq!(view[i], bits[i]);
        }
        assert_eq!(view.count_ones(), 4);
        assert_eq!(view.count_zeros(), 4);
        assert!(!view.is_empty());
        assert!(!view.all_set());
        assert!(!view.all_unset());
        assert!(view.any_set());
        assert!(view.has_cleared());
        assert_eq!(view.end(), 8);

        // All iter_set/iter_cleared
        let set_indices: Vec<_> = view.iter_set().collect();
        assert_eq!(set_indices, vec![0, 2, 4, 6]);
        let unset_indices: Vec<_> = view.iter_cleared().collect();
        assert_eq!(unset_indices, vec![1, 3, 5, 7]);
    }

    #[test]
    fn test_bitmask_view_offset_and_window() {
        // bits: 1 1 0 0 1 1 0 0
        let bits = [true, true, false, false, true, true, false, false];
        let mask = Bitmask::from_bools(&bits);

        // view over [2..6): 0 0 1 1
        let view = BitmaskV::new(&mask, 2, 4);
        assert_eq!(view.len(), 4);
        assert_eq!(
            (0..4).map(|i| view.get(i)).collect::<Vec<_>>(),
            vec![false, false, true, true]
        );
        assert_eq!(view.count_ones(), 2);
        assert_eq!(view.count_zeros(), 2);

        // view.as_bytes_window returns the correct window
        let (bytes, bit_offset, len) = view.as_bytes_window();
        assert!(len == 4 && bit_offset < 8 && !bytes.is_empty());
    }

    #[test]
    fn test_bitmask_view_slice_and_to_bitmask() {
        // 10 bits: 1 1 1 0 0 0 1 0 1 1
        let bits = [
            true, true, true, false, false, false, true, false, true, true,
        ];
        let mask = Bitmask::from_bools(&bits);

        let view = BitmaskV::new(&mask, 2, 6); // [2..8): 1 0 0 0 1 0
        assert_eq!(view.len(), 6);
        assert_eq!(view.get(0), true);
        assert_eq!(view.get(1), false);
        assert_eq!(view.get(5), false);

        let subview = view.slice(2, 3); // [4..7): 0 0 1
        assert_eq!(subview.len(), 3);
        assert_eq!(subview.get(0), false);
        assert_eq!(subview.get(1), false);
        assert_eq!(subview.get(2), true);

        let new_mask = subview.to_bitmask();
        let expected = Bitmask::from_bools(&[false, false, true]);
        assert_eq!(new_mask, expected);
    }

    #[test]
    fn test_bitmask_view_empty_and_single_bit() {
        let mask = Bitmask::from_bools(&[]);
        let view = BitmaskV::new(&mask, 0, 0);
        assert_eq!(view.len(), 0);
        assert!(view.is_empty());
        assert!(view.all_set()); // vacuously true
        assert!(view.all_unset()); // vacuously true

        let mask2 = Bitmask::from_bools(&[true]);
        let view2 = BitmaskV::new(&mask2, 0, 1);
        assert_eq!(view2.len(), 1);
        assert!(!view2.is_empty());
        assert_eq!(view2.get(0), true);
        assert!(view2.all_set());
        assert!(!view2.all_unset());
        assert!(!view2.has_cleared());
        assert!(view2.any_set());
    }

    #[test]
    #[should_panic(expected = "BitmaskView: out of bounds")]
    fn test_bitmask_view_out_of_bounds() {
        let mask = Bitmask::from_bools(&[true, false, true]);
        let _ = BitmaskV::new(&mask, 2, 2); // Exceeds mask length (should panic)
    }

    #[test]
    #[should_panic(expected = "BitmaskView: index 3 out of bounds")]
    fn test_bitmask_view_get_oob() {
        let mask = Bitmask::from_bools(&[true, false, true, true]);
        let view = BitmaskV::new(&mask, 1, 2);
        let _ = view.get(3); // out-of-window
    }

    #[test]
    fn test_bitmask_view_debug() {
        let bits = [true, false, true, false];
        let mask = Bitmask::from_bools(&bits);
        let view = BitmaskV::new(&mask, 0, 4);
        let dbg = format!("{:?}", view);
        assert!(dbg.contains("BitmaskView"));
        assert!(dbg.contains("offset"));
        assert!(dbg.contains("set_count"));
    }

    #[test]
    fn test_to_bitmask_full_coverage_matches_source() {
        let bits = [true, false, true, false, true];
        let mask = Bitmask::from_bools(&bits);
        let view = BitmaskV::new(&mask, 0, 5);
        let out = view.to_bitmask();

        assert_eq!(out.len(), 5);
        for (i, expected) in bits.iter().enumerate() {
            assert_eq!(out.get(i), *expected, "bit {} mismatched", i);
        }
        assert_eq!(
            out, mask,
            "full-coverage to_bitmask should equal the source bitmask"
        );
    }

    #[test]
    fn test_to_bitmask_windowed_matches_slice() {
        let bits = [true, false, true, false, true, false];
        let mask = Bitmask::from_bools(&bits);
        let view = BitmaskV::new(&mask, 2, 3);
        let out = view.to_bitmask();

        assert_eq!(out.len(), 3);
        // Window is bits[2..5] = [true, false, true]
        assert!(out.get(0));
        assert!(!out.get(1));
        assert!(out.get(2));
    }

    #[test]
    fn test_iterators_match_per_bit_definition_across_offsets() {
        let n = 200;
        let bits: Vec<bool> = (0..n).map(|i| (i * 7 + i / 13) % 3 == 0).collect();
        let mask = Bitmask::from_bools(&bits);

        for offset in [0, 1, 5, 7, 8, 63, 64, 65, 127, 128, 130] {
            for len in [0, 1, 3, 63, 64, 65, n - offset] {
                if offset + len > n {
                    continue;
                }
                let view = BitmaskV::new(&mask, offset, len);
                let set: Vec<usize> = view.iter_set().collect();
                let expected_set: Vec<usize> =
                    (0..len).filter(|&i| bits[offset + i]).collect();
                assert_eq!(set, expected_set, "iter_set at offset {offset} len {len}");

                let cleared: Vec<usize> = view.iter_cleared().collect();
                let expected_cleared: Vec<usize> =
                    (0..len).filter(|&i| !bits[offset + i]).collect();
                assert_eq!(
                    cleared, expected_cleared,
                    "iter_cleared at offset {offset} len {len}"
                );
            }
        }
    }

    #[test]
    fn test_iterators_uniform_windows() {
        let all_set = Bitmask::from_bools(&[true; 130]);
        let view = BitmaskV::new(&all_set, 3, 120);
        assert_eq!(view.iter_cleared().count(), 0);
        assert_eq!(view.iter_set().count(), 120);

        let all_clear = Bitmask::from_bools(&[false; 130]);
        let view = BitmaskV::new(&all_clear, 3, 120);
        assert_eq!(view.iter_set().count(), 0);
        assert_eq!(
            view.iter_cleared().collect::<Vec<_>>(),
            (0..120).collect::<Vec<_>>()
        );
    }

    #[test]
    fn try_new_matches_new() {

        let mask = Bitmask::from_bools(&[true, false, true]);
        let view = BitmaskV::try_new(&mask, 1, 2).unwrap();
        assert_eq!(view, BitmaskV::new(&mask, 1, 2));
        assert_eq!(view.len(), 2);
        // An empty window at the end of the bitmask is valid
        assert_eq!(BitmaskV::try_new(&mask, 3, 0).unwrap(), BitmaskV::new(&mask, 3, 0));
    }

    #[test]
    fn try_new_rejects_windows_out_of_bounds() {

        let mask = Bitmask::from_bools(&[true, false, true]);
        for (offset, len) in [(2, 2), (4, 0), (0, 4), (usize::MAX, 1), (1, usize::MAX)] {
            assert_eq!(
                BitmaskV::try_new(&mask, offset, len).unwrap_err(),
                MinarrowError::IndexError(format!(
                    "view window (offset {offset}, len {len}) exceeds bitmask length 3"
                ))
            );
        }
    }
}
