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

//! # Dictionary Module
//!
//! Shared, append-only string dictionary for categorical arrays.
//!
//! Available with the `shared_dict` feature. Without this feature,
//! `CategoricalArray<T>` stores unique values directly in
//! `unique_values: Vec64<Utf8>`.
//!
//! ## Structure
//!
//! `Dictionary<T>` holds an `Arc<DictionaryInner<T>>`. Cloning increments
//! the reference count. All clones share the same storage and see updates.
//!
//! The inner dictionary contains:
//!
//! - `values: AppendOnlyVec<Utf8>` stores values by code in a fixed,
//!   contiguous allocation. It never reallocates, so entries retain their
//!   addresses for the dictionary's lifetime. Readers access published
//!   entries without locking. Writers reserve slots concurrently and
//!   publish them in order, keeping the readable entries contiguous.
//!
//! - `index: ShardedIndex<T>` maps strings to codes. It contains 64
//!   hash tables with a mutex for each. A string's hash determines which shard
//!   to use, allowing different shards to be accessed independently.
//!
//! - `index_state` and `rebuild_lock` are used to rebuild the index after
//!   the values were borrowed for editing.
//!
//! The layout is C-ABI compatible.
//!
//! ## Adding a value
//!
//! 1. Hash the string using the seeds shared by every shard.
//! 2. Select a shard using the low bits of the hash and lock its mutex.
//! 3. Look up the string in the shard's hash table. The table stores the
//!    codes, and strings are compared through `values`.
//! 4. If the string exists, return its code.
//! 5. Otherwise, reserve a slot and append the string to `values`.
//!    Slot reservation uses a compare-and-swap loop that enforces the
//!    configured capacity, including when writers append concurrently.
//! 6. Publish the value, add its code to the shard,
//!    release the mutex and return the code.
//!
//! ## Permanent mappings
//!
//! After a string is assigned a code, the mapping remains unchanged.
//! Entries are never reordered, replaced or removed, unless the values are edited
//! through `try_values_iter_mut`, which requires the only handle to the dictionary.

use std::collections::HashMap;
use std::fmt;
use std::mem::offset_of;
use std::sync::Arc;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};

use ::vec64::Vec64;

use self::append_only_vec::AppendOnlyVec;
use self::mutex::UNLOCKED;
use self::sharded_index::ShardedIndex;
use crate::structs::utf8::{Utf8, Utf8s};
use crate::traits::type_unions::Integer;

mod append_only_vec;
mod futex;
mod hash;
mod mutex;
mod sharded_index;
mod slots;

/// Errors arising from mutating a `Dictionary<T>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DictionaryError {
    /// The new cardinality would exceed the capacity of the index type `T`
    /// (e.g. 256 entries for `u8`). The dictionary is left unchanged and
    /// no slot is reserved.
    Overflow,
}

impl fmt::Display for DictionaryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Overflow => write!(
                f,
                "dictionary cardinality would exceed the capacity of the index type"
            ),
        }
    }
}

impl std::error::Error for DictionaryError {}

/// The values were never borrowed for editing, and the index is complete.
const NEVER_EDITED: u32 = 0;
/// The values were borrowed for editing, which emptied the index.
const NEEDS_REBUILD: u32 = 1;
/// The index is complete again. This stays set until the next edit.
const REBUILT: u32 = 2;

/// Backing storage for a `Dictionary<T>`. Held behind the dictionary's
/// `Arc`. Reads of the value array via `values()` are lock-free;
/// `add_cat` briefly takes a per-shard mutex for the check-and-insert
/// step.
#[repr(C)]
pub struct DictionaryInner<T: Integer> {
    /// Code-indexed string array. Lock-free reads; lock-free multi-writer
    /// `push_bounded` under the categorical's width cap.
    values: AppendOnlyVec<Utf8>,
    /// Reverse lookup, sharded.
    index: ShardedIndex<T>,
    /// `NEVER_EDITED`, `NEEDS_REBUILD` or `REBUILT`.
    index_state: AtomicU32,
    /// Lock for rebuilding `index`. See `mutex.rs`.
    rebuild_lock: AtomicU32,
}

// Compile-time checks for the C-ABI compatible layout.
const _: () = {
    let index = size_of::<AppendOnlyVec<Utf8>>();
    let index_state = index + size_of::<ShardedIndex<u32>>();
    assert!(align_of::<DictionaryInner<u32>>() == 64);
    assert!(size_of::<DictionaryInner<u32>>() == index_state + 64);
    assert!(offset_of!(DictionaryInner<u32>, values) == 0);
    assert!(offset_of!(DictionaryInner<u32>, index) == index);
    assert!(offset_of!(DictionaryInner<u32>, index_state) == index_state);
    assert!(offset_of!(DictionaryInner<u32>, rebuild_lock) == index_state + 4);
};
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<DictionaryInner<u32>>() == 1280);
    assert!(offset_of!(DictionaryInner<u32>, index) == 640);
    assert!(offset_of!(DictionaryInner<u32>, index_state) == 1216);
    assert!(offset_of!(DictionaryInner<u32>, rebuild_lock) == 1220);
};

impl<T: Integer> Default for DictionaryInner<T> {
    fn default() -> Self {
        Self::with_capacity(max_cap::<T>())
    }
}

impl<T: Integer> DictionaryInner<T> {
    // The dictionary's capacity is fixed because `AppendOnlyVec` never reallocates.
    // When full, `push` returns `None` and `add_cat` returns
    // `DictionaryError::Overflow`.
    fn with_capacity(cap: usize) -> Self {
        Self {
            values: AppendOnlyVec::with_capacity(cap),
            index: ShardedIndex::default(),
            index_state: AtomicU32::new(NEVER_EDITED),
            rebuild_lock: AtomicU32::new(UNLOCKED),
        }
    }

    /// Adds the code of a published value to the index, unless an equal value is
    /// there already. Lookups of repeated values therefore return the first code.
    fn index_code(&self, value: &str, code: T) {
        let shard = self.index.lock(self.index.hash_one(value));
        if shard.find(|code| self.values[Integer::to_usize(code)] == value).is_none() {
            shard.insert(code);
        }
    }

    /// Completes the index, if the values were borrowed for editing since it was
    /// last complete.
    #[inline]
    fn restore_index(&self) {
        // `Acquire` pairs with the store in `rebuild_index`, which follows the last
        // entry.
        if self.index_state.load(Acquire) == NEEDS_REBUILD {
            self.rebuild_index();
        }
    }

    /// Adds the code of every value to the index. Other threads that need the
    /// index wait until it is complete.
    #[cold]
    fn rebuild_index(&self) {
        let _lock = mutex::lock(&self.rebuild_lock);
        // Another thread may have rebuilt the index before this one acquired the lock.
        if self.index_state.load(Relaxed) != NEEDS_REBUILD {
            return;
        }
        // No values are added in the meantime, because `add_cat` waits for the
        // index first.
        for (i, s) in self.values.iter() {
            self.index_code(s, T::from_usize(i));
        }
        self.index_state.store(REBUILT, Release);
    }
}

/// Append-only string dictionary backing `CategoricalArray<T>` under
/// `shared_dict`. Cloning a `Dictionary` is an Arc bump on the underlying
/// inner; both clones observe the same updates immediately. `add_cat`
/// takes `&self` and is concurrent-safe across many writers without
/// global serialisation.
#[repr(transparent)]
#[derive(Clone)]
pub struct Dictionary<T: Integer> {
    inner: Arc<DictionaryInner<T>>,
}

// Compile-time checks for the C-ABI compatible layout.
const _: () = {
    assert!(size_of::<Dictionary<u32>>() == size_of::<usize>());
    assert!(offset_of!(Dictionary<u32>, inner) == 0);
};

impl<T: Integer> Default for Dictionary<T> {
    fn default() -> Self {
        Self {
            inner: Arc::new(DictionaryInner::default()),
        }
    }
}

impl<T: Integer> Dictionary<T> {
    /// Empty dictionary in a fresh sharing group.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }
    
    /// Creates an empty dictionary in a new sharing group with a fixed capacity
    /// of `cap` values.
    ///
    /// Use this when the dictionary may exceed the default capacity of
    /// 1 048 576 values for `u32` and `u64` codes, such as a dictionary shared
    /// across batches containing millions of distinct values.
    ///
    /// Unlike `Vec::with_capacity`, the capacity cannot grow. `add_cat` returns
    /// `DictionaryError::Overflow` when the dictionary is full.
    /// Address space for `cap` values is reserved at construction; memory is
    /// committed as values are added.
    ///
    /// # Panics
    /// Panics if `cap` exceeds the number of codes `T` can represent.
    pub fn with_capacity(cap: usize) -> Self {
        let codes = T::max_value().to_usize().saturating_add(1);
        assert!(
            cap <= codes,
            "Dictionary capacity {cap} exceeds the {codes} codes of {}",
            std::any::type_name::<T>()
        );
        Self {
            inner: Arc::new(DictionaryInner::with_capacity(cap)),
        }
    }

    /// Builds a dictionary from an ordered list of values. Deduplicates
    /// while preserving first-occurrence order, and builds the reverse
    /// index alongside. Panics if the input contains more unique values
    /// than the capacity of `T`.
    pub fn from_values(values: impl Into<Vec64<String>>) -> Self {
        let values: Vec64<String> = values.into();
        let d = Self::default();
        let cap = d.inner.values.capacity();
        for s in values {
            let shard = d.inner.index.lock(d.inner.index.hash_one(&s));
            if shard.find(|code| d.inner.values[Integer::to_usize(code)] == s).is_some() {
                continue;
            }
            assert!(
                d.inner.values.count() < cap,
                "Dictionary input has more unique values than the capacity of {} ({})",
                std::any::type_name::<T>(),
                cap
            );
            // SAFETY: assert above guarantees `reserved < cap` and `d` is
            // only accessible to this thread, so push is the sole pending
            // writer on this slot.
            let idx = unsafe { d.inner.values.push(s.into()).unwrap_unchecked() };
            shard.insert(T::from_usize(idx));
        }
        d
    }

    /// Borrow the published prefix of the value array as a slice.
    /// Lock-free; indexing returns a string, which derefs to `&str`
    /// for the lifetime of `&self`. Concurrent pushes may publish
    /// additional slots after this call returns; those are visible to
    /// subsequent invocations.
    ///
    /// Use `to_vec()` for a `Vec<String>`, such as for functions that expect
    /// a `&[String]`.
    #[inline]
    pub fn values(&self) -> &Utf8s {
        Utf8s::from_slice(self.inner.values.as_slice())
    }

    /// Number of entries currently visible to readers.
    #[inline]
    pub fn len(&self) -> usize {
        self.inner.values.count()
    }

    /// True if empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Code for `s` if present at the moment of the call, otherwise `None`.
    pub fn lookup(&self, s: &str) -> Option<T> {
        self.inner.restore_index();
        let shard = self.inner.index.lock(self.inner.index.hash_one(s));
        shard.find(|code| self.inner.values[Integer::to_usize(code)] == s)
    }

    /// Adds `value` to the dictionary atomically and returns its code.
    /// Concurrent-safe via `&self`. Returns
    /// `Err(DictionaryError::Overflow)` if the new cardinality would
    /// exceed the capacity of `T`, leaving the dictionary unchanged and
    /// no slot reserved.
    pub fn add_cat(&self, value: &str) -> Result<T, DictionaryError> {
        self.inner.restore_index();
        let shard = self.inner.index.lock(self.inner.index.hash_one(value));
        if let Some(code) = shard.find(|code| self.inner.values[Integer::to_usize(code)] == value) {
            return Ok(code);
        }
        let idx = self
            .inner
            .values
            .push(value.into())
            .ok_or(DictionaryError::Overflow)?;
        let code = T::from_usize(idx);
        shard.insert(code);
        Ok(code)
    }

    /// Absorb `cat` into this sharing group.
    ///
    /// Interns the values that `cat`'s codes refer to, remaps `cat`'s data
    /// buffer when any of those codes changed, and rebinds `cat`'s
    /// dictionary to a clone of `self`.
    ///
    /// ## Behaviour
    /// - Chunks that already share this dictionary are left unchanged.
    /// - Only the values behind the chunk's non-null codes are interned,
    ///   which keeps the cost proportional to the chunk rather than to the
    ///   size of its dictionary.
    /// - Codes under null positions are left as they are.
    /// - When interning overflows the code width, the chunk keeps its own
    ///   dictionary.
    pub fn add_remap_cat(&self, cat: &mut crate::CategoricalArray<T>) {
        if cat.dictionary.shares_with(self) {
            return;
        }
        let incoming = cat.dictionary.values();
        let null_mask = cat.null_mask.as_ref();
        let mut shifted = false;
        let mut remap: HashMap<usize, T> = HashMap::new();
        for (i, code) in cat.data.iter().enumerate() {
            if null_mask.is_some_and(|m| !m.get(i)) {
                continue;
            }
            let code = Integer::to_usize(*code);
            if remap.contains_key(&code) {
                continue;
            }
            let Ok(new_code) = self.add_cat(&incoming[code]) else {
                return;
            };
            shifted |= new_code.to_usize() != code;
            remap.insert(code, new_code);
        }
        if shifted {
            for (i, code) in cat.data.as_mut_slice().iter_mut().enumerate() {
                if null_mask.is_none_or(|m| m.get(i)) {
                    *code = remap[&Integer::to_usize(*code)];
                }
            }
        }
        cat.dictionary = self.clone();
    }

    /// True if `self`'s values at the moment of the call are a prefix of
    /// `other`'s. Every code valid against `self` decodes to the same
    /// string in `other`.
    pub fn is_prefix_of(&self, other: &Self) -> bool {
        let a = &self.inner.values;
        let b = &other.inner.values;
        if a.count() > b.count() {
            return false;
        }
        for (i, s) in a.iter() {
            match b.get(i) {
                Some(t) if t.as_str() == s.as_str() => {}
                _ => return false,
            }
        }
        true
    }

    /// True if `self` and `other` are clones of the same dictionary, so
    /// updates through one are visible through the other.
    #[inline]
    pub fn shares_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Detach this dictionary from its sharing group. Future mutations are
    /// independent of the original group; the data is preserved.
    ///
    /// User-only; no internal call sites. Use when you want to keep the
    /// current entries but stop receiving updates from the group.
    pub fn detach_to_owned(&mut self) {
        // The default capacity is too small for dictionaries that were created with a
        // larger one.
        let cap = self.inner.values.capacity().max(max_cap::<T>());
        let fresh = DictionaryInner::<T>::with_capacity(cap);
        for (_, s) in self.inner.values.iter() {
            // SAFETY: fresh dict's cap is at least the source dict's cap, so push
            // always succeeds.
            let idx = unsafe { fresh.values.push(s.clone_utf8()).unwrap_unchecked() };
            fresh.index_code(s, T::from_usize(idx));
        }
        self.inner = Arc::new(fresh);
    }

    /// Mutable iteration over the dictionary's values when this handle
    /// has exclusive ownership of its inner allocation (Arc refcount 1).
    /// Returns `None` when other Arc clones still exist; callers in
    /// that situation must explicitly `detach_to_owned` first, accepting
    /// that the resulting handle is decoupled from the sharing group.
    ///
    /// Mutating an existing entry replaces the string that every code
    /// assigned at that position decodes to; codes against the old value
    /// no longer mean what they previously meant. For adding new values,
    /// `add_cat` is the append-only path.
    ///
    /// `lookup` and `add_cat` find the edited values. The next call to one of
    /// them rebuilds the index.
    ///
    /// Use the methods of `&mut str` for edits that keep the length of the text. To
    /// change the length, use `.into()` to assign a `&str` or `String`.
    pub fn try_values_iter_mut(&mut self) -> Option<std::slice::IterMut<'_, Utf8>> {
        Arc::get_mut(&mut self.inner).map(|inner| {
            inner.index = ShardedIndex::default();
            *inner.index_state.get_mut() = NEEDS_REBUILD;
            inner.values.iter_mut()
        })
    }
}

impl<T: Integer> PartialEq for Dictionary<T> {
    fn eq(&self, other: &Self) -> bool {
        if Arc::ptr_eq(&self.inner, &other.inner) {
            return true;
        }
        let a = &self.inner.values;
        let b = &other.inner.values;
        if a.count() != b.count() {
            return false;
        }
        for (i, s) in a.iter() {
            match b.get(i) {
                Some(t) if t.as_str() == s.as_str() => {}
                _ => return false,
            }
        }
        true
    }
}

impl<T: Integer> std::fmt::Debug for Dictionary<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dictionary")
            .field("len", &self.inner.values.count())
            .finish()
    }
}

impl<T: Integer> From<Vec64<String>> for Dictionary<T> {
    fn from(values: Vec64<String>) -> Self {
        Self::from_values(values)
    }
}

impl<T: Integer> From<Vec<String>> for Dictionary<T> {
    fn from(values: Vec<String>) -> Self {
        Self::from_values(Vec64::from(values))
    }
}

impl<T: Integer, S: Into<String>> FromIterator<S> for Dictionary<T> {
    fn from_iter<I: IntoIterator<Item = S>>(iter: I) -> Self {
        let owned: Vec64<String> =
            Vec64::from(iter.into_iter().map(Into::into).collect::<Vec<_>>());
        Self::from_values(owned)
    }
}

/// Practical entry cap used by `Dictionary::default()`. Narrow widths
/// receive their natural cap; `u32`/`u64` receive a soft cap of
/// `1 << 20` (1 048 576) entries because preallocating their natural
/// cap would reserve ~100 GB+ of virtual address space per dictionary
/// (allocators reject the request even with overcommit). Dictionaries
/// that need a larger cap must be created with `Dictionary::with_capacity`.
///
/// `u8 -> 256`, `u16 -> 65 536`, `u32/u64 -> 1 048 576`.
const DEFAULT_WIDE_CAP: usize = 1 << 20;

#[inline]
fn max_cap<T: Integer>() -> usize {
    let type_max = T::max_value().to_usize().saturating_add(1);
    if type_max > DEFAULT_WIDE_CAP {
        DEFAULT_WIDE_CAP
    } else {
        type_max
    }
}

// =============================================================================
// CategoryManagerT - dictionary holder independent of code width.
// =============================================================================

/// Holds a `Dictionary` of any supported code width, allowing parent containers
/// (`SuperTable`, `SuperArray`) to store an entry per categorical column without
/// a type parameter for each column's width. Each variant holds the column's
/// typed `Dictionary`. Cloning increments the underlying `Arc` reference count.
#[derive(Debug, Clone)]
pub enum CategoryManagerT {
    #[cfg(feature = "default_categorical_8")]
    U8(Dictionary<u8>),
    #[cfg(feature = "extended_categorical")]
    U16(Dictionary<u16>),
    U32(Dictionary<u32>),
    #[cfg(feature = "extended_categorical")]
    U64(Dictionary<u64>),
}

impl CategoryManagerT {
    /// Install a fresh dispatch from a batch's categorical column by
    /// cloning the chunk's dictionary (Arc bump). Subsequent chunks
    /// added through `add_remap_cat` merge their values into this
    /// dictionary and rebind themselves to share the same Arc.
    ///
    /// Returns `None` if the array is not categorical at any enabled width.
    pub fn install_from(array: &mut crate::Array) -> Option<Self> {
        use crate::{Array, TextArray};
        match array {
            Array::TextArray(TextArray::Categorical32(arc)) => {
                Some(CategoryManagerT::U32(arc.dictionary.clone()))
            }
            #[cfg(feature = "default_categorical_8")]
            Array::TextArray(TextArray::Categorical8(arc)) => {
                Some(CategoryManagerT::U8(arc.dictionary.clone()))
            }
            #[cfg(feature = "extended_categorical")]
            Array::TextArray(TextArray::Categorical16(arc)) => {
                Some(CategoryManagerT::U16(arc.dictionary.clone()))
            }
            #[cfg(feature = "extended_categorical")]
            Array::TextArray(TextArray::Categorical64(arc)) => {
                Some(CategoryManagerT::U64(arc.dictionary.clone()))
            }
            _ => None,
        }
    }

    /// Returns true if `array` is categorical and has the same code width and
    /// dictionary as this dispatch.
    pub fn shares_with(&self, array: &crate::Array) -> bool {
        use crate::{Array, TextArray};
        match (self, array) {
            (CategoryManagerT::U32(d), Array::TextArray(TextArray::Categorical32(arc))) => {
                arc.dictionary.shares_with(d)
            }
            #[cfg(feature = "default_categorical_8")]
            (CategoryManagerT::U8(d), Array::TextArray(TextArray::Categorical8(arc))) => {
                arc.dictionary.shares_with(d)
            }
            #[cfg(feature = "extended_categorical")]
            (CategoryManagerT::U16(d), Array::TextArray(TextArray::Categorical16(arc))) => {
                arc.dictionary.shares_with(d)
            }
            #[cfg(feature = "extended_categorical")]
            (CategoryManagerT::U64(d), Array::TextArray(TextArray::Categorical64(arc))) => {
                arc.dictionary.shares_with(d)
            }
            _ => false,
        }
    }

    /// Dispatches on the dispatch variant and the array's categorical
    /// width, calling `Dictionary::add_remap_cat` on the matching pair.
    /// Width mismatch is a schema error upstream and is treated as a
    /// no-op here. Arrays that already share the dictionary are not
    /// copied.
    pub fn add_remap_cat(&self, array: &mut crate::Array) {
        use crate::{Array, TextArray};
        match (self, array) {
            (CategoryManagerT::U32(d), Array::TextArray(TextArray::Categorical32(arc))) => {
                if !arc.dictionary.shares_with(d) {
                    d.add_remap_cat(Arc::make_mut(arc));
                }
            }
            #[cfg(feature = "default_categorical_8")]
            (CategoryManagerT::U8(d), Array::TextArray(TextArray::Categorical8(arc))) => {
                if !arc.dictionary.shares_with(d) {
                    d.add_remap_cat(Arc::make_mut(arc));
                }
            }
            #[cfg(feature = "extended_categorical")]
            (CategoryManagerT::U16(d), Array::TextArray(TextArray::Categorical16(arc))) => {
                if !arc.dictionary.shares_with(d) {
                    d.add_remap_cat(Arc::make_mut(arc));
                }
            }
            #[cfg(feature = "extended_categorical")]
            (CategoryManagerT::U64(d), Array::TextArray(TextArray::Categorical64(arc))) => {
                if !arc.dictionary.shares_with(d) {
                    d.add_remap_cat(Arc::make_mut(arc));
                }
            }
            _ => {}
        }
    }

    /// Install or merge a sequence of categorical chunks into `slot`.
    ///
    /// If `slot` is `None`, the first categorical chunk seeds it via
    /// `install_from`. Subsequent chunks are merged through
    /// `add_remap_cat`, which adds each chunk's dictionary values into
    /// the shared store and remaps codes if the union shifted them.
    /// Non-categorical chunks are skipped.
    ///
    /// This is the entry point for parent containers (`SuperTable`,
    /// `SuperArray`) that hold a per-column manager slot. The per-chunk
    /// install / merge dichotomy lives here so the parent does not
    /// need to express it.
    pub fn add_remap_cats<'a, I>(slot: &mut Option<Self>, chunks: I)
    where
        I: IntoIterator<Item = &'a mut crate::Array>,
    {
        for chunk in chunks {
            match slot {
                Some(m) => m.add_remap_cat(chunk),
                None => *slot = Self::install_from(chunk),
            }
        }
    }

    /// Number of entries currently in the dispatch's dictionary.
    pub fn len(&self) -> usize {
        match self {
            #[cfg(feature = "default_categorical_8")]
            CategoryManagerT::U8(d) => d.len(),
            #[cfg(feature = "extended_categorical")]
            CategoryManagerT::U16(d) => d.len(),
            CategoryManagerT::U32(d) => d.len(),
            #[cfg(feature = "extended_categorical")]
            CategoryManagerT::U64(d) => d.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Array, TextArray};

    #[test]
    fn empty_dictionary_starts_empty() {
        let d: Dictionary<u32> = Dictionary::new();
        assert_eq!(d.len(), 0);
        assert!(d.is_empty());
        assert_eq!(d.lookup("anything"), None);
    }

    #[test]
    fn intern_assigns_dense_sequential_codes() {
        let d: Dictionary<u32> = Dictionary::new();
        assert_eq!(d.add_cat("a"), Ok(0));
        assert_eq!(d.add_cat("b"), Ok(1));
        assert_eq!(d.add_cat("c"), Ok(2));
        assert_eq!(d.add_cat("a"), Ok(0));
        assert_eq!(d.len(), 3);
        let values: Vec<&str> = d.values().iter().map(|s| s.as_str()).collect();
        assert_eq!(values, vec!["a", "b", "c"]);
    }

    #[test]
    fn clones_share_state() {
        let d: Dictionary<u32> = Dictionary::new();
        let cloned = d.clone();
        assert!(d.shares_with(&cloned));
        // Update through one is visible through the other.
        assert_eq!(d.add_cat("a"), Ok(0));
        let values: Vec<&str> = cloned.values().iter().map(|s| s.as_str()).collect();
        assert_eq!(values, vec!["a"]);
    }

    #[test]
    fn detach_breaks_sharing() {
        let a: Dictionary<u32> = Dictionary::new();
        let _ = a.add_cat("x").unwrap();
        let mut b = a.clone();
        b.detach_to_owned();
        assert_eq!(a.values().get(0).map(|s| s.as_str()), Some("x"));
        assert_eq!(b.values().get(0).map(|s| s.as_str()), Some("x"));
        assert!(!a.shares_with(&b));
        let _ = b.add_cat("y").unwrap();
        assert_eq!(a.len(), 1);
        assert_eq!(b.len(), 2);
    }

    #[test]
    fn is_prefix_of_recognises_prefix() {
        let a: Dictionary<u32> = Dictionary::from_iter(["x", "y"]);
        let b: Dictionary<u32> = Dictionary::from_iter(["x", "y", "z"]);
        assert!(a.is_prefix_of(&b));
        assert!(!b.is_prefix_of(&a));
        let c: Dictionary<u32> = Dictionary::from_iter(["x", "z"]);
        assert!(!a.is_prefix_of(&c));
    }

    /// Narrow-width cap is honoured exactly: 256 successful interns,
    /// the 257th returns Overflow with no leaked slot.
    #[test]
    fn intern_returns_overflow_at_u8_cap() {
        let d: Dictionary<u8> = Dictionary::new();
        for i in 0..256u32 {
            d.add_cat(&format!("v{i}")).unwrap();
        }
        assert_eq!(d.add_cat("overflow"), Err(DictionaryError::Overflow));
        assert_eq!(d.len(), 256);
    }

    /// Many threads concurrently interning into the same u8 dictionary
    /// must collectively succeed 256 times and not exceed the
    /// cap. No leaked slots or double-assigned codes.
    #[test]
    fn concurrent_intern_under_u8_cap_no_leaks() {
        use std::sync::Arc;
        use std::thread;

        let d: Arc<Dictionary<u8>> = Arc::new(Dictionary::new());
        let mut handles = Vec::new();
        for t in 0..16 {
            let d = Arc::clone(&d);
            handles.push(thread::spawn(move || {
                let mut successes = 0u32;
                let mut overflows = 0u32;
                for i in 0..100 {
                    let s = format!("t{t}_v{i}");
                    match d.add_cat(&s) {
                        Ok(_) => successes += 1,
                        Err(DictionaryError::Overflow) => overflows += 1,
                    }
                }
                (successes, overflows)
            }));
        }
        let (mut total_succ, mut total_ovf) = (0u32, 0u32);
        for h in handles {
            let (s, o) = h.join().unwrap();
            total_succ += s;
            total_ovf += o;
        }
        assert_eq!(d.len(), 256);
        assert_eq!(total_succ, 256);
        assert_eq!(total_ovf, 16 * 100 - 256);
    }

    /// Many threads interning distinct novel strings into a wide dict;
    /// every string ends up represented once.
    #[test]
    fn concurrent_intern_distinct_strings_no_duplicates() {
        use std::sync::Arc;
        use std::thread;

        let d: Arc<Dictionary<u32>> = Arc::new(Dictionary::new());
        let mut handles = Vec::new();
        for t in 0..8 {
            let d = Arc::clone(&d);
            handles.push(thread::spawn(move || {
                for i in 0..500 {
                    let _ = d.add_cat(&format!("t{t}_v{i}")).unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(d.len(), 8 * 500);
    }

    fn categorical(codes: &[u32], dictionary: &Dictionary<u32>) -> crate::CategoricalArray<u32> {
        crate::CategoricalArray::new_existing_dict(
            Vec64::from_slice(codes),
            dictionary.clone(),
            None,
        )
    }

    // Chunks already in the sharing group add no entries and keeps their codes.
    #[test]
    fn add_remap_cat_leaves_a_shared_chunk_unchanged() {
        let d: Dictionary<u32> = Dictionary::new();
        for s in ["a", "b", "c"] {
            d.add_cat(s).unwrap();
        }
        let mut cat = categorical(&[2, 0, 1], &d);
        d.add_remap_cat(&mut cat);
        assert_eq!(d.len(), 3);
        assert_eq!(cat.indices(), &[2, 0, 1]);
        assert!(cat.dictionary.shares_with(&d));
    }

    // Only the values the chunk's codes refer to are interned, and the codes
    // are remapped onto the shared dictionary.
    #[test]
    fn add_remap_cat_interns_only_the_values_in_use() {
        let shared: Dictionary<u32> = Dictionary::new();
        shared.add_cat("x").unwrap();
        let own: Dictionary<u32> = Dictionary::new();
        for i in 0..10_000 {
            own.add_cat(&format!("v{i}")).unwrap();
        }
        let mut cat = categorical(&[9_999, 5, 9_999], &own);
        shared.add_remap_cat(&mut cat);
        assert_eq!(shared.len(), 3);
        assert_eq!(cat.indices(), &[1, 2, 1]);
        assert_eq!(cat.get_str(0), Some("v9999"));
        assert_eq!(cat.get_str(1), Some("v5"));
        assert!(cat.dictionary.shares_with(&shared));
    }

    // Codes in shared storage, such as decoded IPC buffers, are copied before
    // they are remapped.
    #[test]
    fn add_remap_cat_remaps_codes_in_shared_storage() {
        let shared: Dictionary<u32> = Dictionary::new();
        shared.add_cat("x").unwrap();
        let own: Dictionary<u32> = Dictionary::new();
        own.add_cat("y").unwrap();
        own.add_cat("z").unwrap();
        let array = Array::from_categorical32(categorical(&[1, 0, 1], &own)).into_shared();
        let Array::TextArray(TextArray::Categorical32(arc)) = array else {
            panic!("the array stays a Categorical32");
        };
        let mut cat = Arc::try_unwrap(arc).expect("one reference");
        assert!(cat.data.is_shared());
        shared.add_remap_cat(&mut cat);
        assert_eq!(cat.indices(), &[1, 2, 1]);
        assert_eq!(cat.get_str(0), Some("z"));
        assert_eq!(cat.get_str(1), Some("y"));
        assert!(cat.dictionary.shares_with(&shared));
    }

    // Codes under null positions are not read, including out-of-range
    // sentinels written by other producers.
    #[test]
    fn add_remap_cat_skips_codes_under_nulls() {
        let shared: Dictionary<u32> = Dictionary::new();
        shared.add_cat("x").unwrap();
        let own: Dictionary<u32> = Dictionary::new();
        own.add_cat("y").unwrap();
        let mut cat = categorical(&[0, u32::MAX], &own);
        let mut mask = crate::Bitmask::new_set_all(2, true);
        mask.set(1, false);
        cat.null_mask = Some(mask);
        shared.add_remap_cat(&mut cat);
        assert_eq!(shared.len(), 2);
        assert_eq!(cat.get_str(0), Some("y"));
        assert_eq!(cat.get_str(1), None);
    }

    // Dictionaries sized past the default cap holds every value, keep each
    // value's code, and overflow once their capacity is reached.
    #[test]
    fn with_capacity_holds_values_past_the_default_cap() {
        let n = 1_500_000;
        let d: Dictionary<u32> = Dictionary::with_capacity(n);
        for i in 0..n {
            assert_eq!(d.add_cat(&format!("SYM{i:07}")), Ok(i as u32));
        }
        assert_eq!(d.len(), n);
        assert_eq!(d.lookup("SYM1499999"), Some(1_499_999));
        assert_eq!(d.add_cat("SYM0000000"), Ok(0));
        assert_eq!(d.add_cat("one more"), Err(DictionaryError::Overflow));

        // Codes past the default cap read back through a categorical array.
        let cat = crate::CategoricalArray::new_existing_dict(
            Vec64::from_slice(&[1_499_999u32, 1_048_576, 0]),
            d.clone(),
            None,
        );
        assert_eq!(cat.get_str(0), Some("SYM1499999"));
        assert_eq!(cat.get_str(1), Some("SYM1048576"));
        assert_eq!(cat.get_str(2), Some("SYM0000000"));
    }

    #[test]
    #[should_panic(expected = "exceeds the 256 codes")]
    fn with_capacity_beyond_the_code_width_panics() {
        let _ = Dictionary::<u8>::with_capacity(257);
    }
    // Values are edited in place, and are then found by their new text only.
    #[test]
    fn edited_values_are_found() {
        let mut d: Dictionary<u32> = Dictionary::from_iter(["a", "b", "c"]);
        let first = d.values()[0].as_ptr();
        for value in d.try_values_iter_mut().expect("the only handle") {
            value.make_ascii_uppercase();
        }
        assert_eq!(d.values()[0].as_ptr(), first);
        assert_eq!(d.values(), &["A", "B", "C"]);
        assert_eq!(d.lookup("B"), Some(1));
        assert_eq!(d.lookup("b"), None);
        assert_eq!(d.add_cat("C"), Ok(2));
        assert_eq!(d.add_cat("b"), Ok(3));

        *d.try_values_iter_mut().unwrap().next().unwrap() = "a longer value".into();
        assert_eq!(d.add_cat("a longer value"), Ok(0));
        assert_eq!(d.add_cat("A"), Ok(4));
        assert_eq!(d.values(), &["a longer value", "B", "C", "b", "A"]);

        let shared = d.clone();
        assert!(d.try_values_iter_mut().is_none());
        assert_eq!(shared.lookup("C"), Some(2));
    }

    // Edits can leave equal values under several codes. The first one is found, and
    // detaching keeps every code.
    #[test]
    fn repeated_values_return_their_first_code() {
        let mut d: Dictionary<u32> = Dictionary::from_iter(["a", "b", "c"]);
        for value in d.try_values_iter_mut().unwrap().skip(1) {
            *value = "same".into();
        }
        assert_eq!(d.lookup("same"), Some(1));
        d.detach_to_owned();
        assert_eq!(d.values(), &["a", "same", "same"]);
        assert_eq!(d.lookup("same"), Some(1));
        assert_eq!(d.add_cat("new"), Ok(3));
    }

    // Threads compete to rebuild the index, and agree on every code.
    #[test]
    fn threads_agree_after_an_edit() {
        use std::sync::Barrier;
        use std::thread;

        let (rounds, n) = if cfg!(miri) { (2, 20) } else { (200, 500) };
        for _ in 0..rounds {
            let mut d: Dictionary<u32> = Dictionary::from_iter((0..n).map(|i| format!("old {i}")));
            for value in d.try_values_iter_mut().unwrap() {
                *value = value.replace("old", "new").into();
            }
            let start = Barrier::new(4);
            thread::scope(|scope| {
                for t in 0..4 {
                    let (d, start) = (d.clone(), &start);
                    scope.spawn(move || {
                        start.wait();
                        for i in 0..n {
                            let i = (i + t * 7) % n;
                            assert_eq!(d.add_cat(&format!("new {i}")), Ok(i));
                            assert_eq!(d.lookup(&format!("old {i}")), None);
                        }
                        d.add_cat("added").unwrap()
                    });
                }
            });
            assert_eq!(d.len(), n as usize + 1);
        }
    }

    // Detaching keeps every value of a dictionary that exceeds the default cap.
    #[test]
    fn detach_keeps_values_past_the_default_cap() {
        let n = DEFAULT_WIDE_CAP + 10;
        let mut d: Dictionary<u32> = Dictionary::with_capacity(n);
        for i in 0..n {
            d.add_cat(&i.to_string()).unwrap();
        }
        let original = d.clone();
        d.detach_to_owned();
        assert!(!d.shares_with(&original));
        assert_eq!(d, original);
        assert_eq!(d.lookup(&(n - 1).to_string()), Some(n as u32 - 1));
    }
}
