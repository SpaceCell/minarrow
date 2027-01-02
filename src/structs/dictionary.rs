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
//! ## Structure
//!
//! Categorical arrays hold an `Arc<Dictionary<T>>`. Cloning the `Arc` increments
//! the reference count. All clones share the same storage and see updates.
//!
//! The dictionary contains:
//!
//! - `values: AppendOnlyVec<Utf8>` stores values by code in a fixed,
//!   contiguous allocation. It never reallocates, so entries retain their
//!   addresses for the dictionary's lifetime. Readers access published
//!   entries without locking. Writers reserve slots concurrently and
//!   publish them in order, keeping the readable entries contiguous.
//!   See `AppendOnlyVec` in `vec64`.
//!
//! - `index: ShardedIndex<T>` maps strings to codes. It stores the codes and part
//!   of each string's hash, and compares strings through `values`. Finding a string
//!   does not lock. A string's hash determines which of the 64 shards to lock when
//!   adding it, allowing strings to be added to different shards independently.
//!   See `sharded_index.rs`.
//!
//! ## Adding a value
//!
//! 1. Hash the string using the seeds of the index.
//! 2. Look up the string in the index. If it exists, return its code.
//! 3. Otherwise, lock the shard for the hash.
//! 4. Look up the string again, in case another thread has added it in the
//!    meantime. If it exists, return its code.
//! 5. Otherwise, reserve a slot and append the string to `values`.
//!    Slot reservation enforces the configured capacity, including when
//!    writers append concurrently.
//! 6. Publish the value, add its code to the shard, release the lock and
//!    return the code. The value is published first because other threads read it
//!    as soon as they find the code.
//!
//! ## Permanent mappings
//!
//! After a string is assigned a code, the mapping remains unchanged.
//! Entries are never reordered, replaced or removed.
//!
//! The exception is `try_values_iter_mut`, which edits strings in place while
//! nothing else uses the dictionary. This empties the index, and the next
//! `lookup` or `add_cat` rebuilds it.

mod futex;
mod mutex;
mod sharded_index;
mod slots;

use std::collections::HashMap;
use std::fmt;
use std::mem::offset_of;
use std::ops::DerefMut;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::AtomicU32;

use ::vec64::{AppendOnlyVec, Vec64};

use self::mutex::UNLOCKED;
use self::sharded_index::ShardedIndex;
use crate::structs::utf8::{Utf8, Utf8s};
use crate::traits::type_unions::Integer;

/// Errors arising from mutating a `Dictionary<T>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DictionaryError {
    /// The dictionary is full. It is left unchanged and no slot is reserved.
    Overflow,
}

impl fmt::Display for DictionaryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Overflow => write!(f, "the dictionary is full"),
        }
    }
}

impl std::error::Error for DictionaryError {}

/// The strings were never borrowed for editing, and the index is complete.
const NEVER_EDITED: u32 = 0;
/// The strings were borrowed for editing, which emptied the index.
const NEEDS_REBUILD: u32 = 1;
/// The index is complete again. This stays set until the next edit.
const REBUILT: u32 = 2;

/// Append-only string dictionary backing `CategoricalArray<T>`. Arrays share
/// it through an `Arc`, and all clones of the `Arc` observe the same updates
/// immediately. `add_cat` takes `&self` and is concurrent-safe across many
/// writers without global serialisation.
///
/// Reads of the value array via `values()`, and lookups of existing
/// strings, are lock-free; `add_cat` briefly takes a per-shard mutex for the
/// check-and-insert step of a new string.
#[repr(C)]
pub struct Dictionary<T: Integer> {
    /// Code-indexed string array. Lock-free reads; lock-free multi-writer
    /// `push_bounded` under the categorical's width cap.
    values: AppendOnlyVec<Utf8>,
    /// Reverse lookup, sharded.
    index: ShardedIndex<T>,
    /// Whether `index` must be rebuilt, or has been, because the strings were
    /// borrowed for editing: `NEVER_EDITED`, `NEEDS_REBUILD` or `REBUILT`.
    index_state: AtomicU32,
    /// Lock for rebuilding `index`. See `mutex.rs`.
    rebuild_lock: AtomicU32,
}

// Compile-time checks for the C-ABI compatible layout.
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<Arc<Dictionary<u32>>>() == 8);
    assert!(size_of::<Dictionary<u32>>() == 1280);
    assert!(align_of::<Dictionary<u32>>() == 64);
    assert!(offset_of!(Dictionary<u32>, values) == 0);
    assert!(offset_of!(Dictionary<u32>, index) == 640);
    assert!(offset_of!(Dictionary<u32>, index_state) == 1216);
    assert!(offset_of!(Dictionary<u32>, rebuild_lock) == 1220);
};

impl<T: Integer> Default for Dictionary<T> {
    fn default() -> Self {
        Self::with_capacity(max_cap::<T>())
    }
}

impl<T: Integer> Dictionary<T> {
    /// Adds the code of a published string to the index. Repeated strings keep
    /// their first code.
    fn index_code(&self, s: &str, code: T) {
        let shard = self.index.lock(self.index.hash_one(s));
        if shard.find(|code| self.values[Integer::to_usize(code)] == s).is_none() {
            shard.insert(code);
        }
    }

    /// Completes the index if the strings were edited, after a search that found nothing.
    ///
    /// Returns true if the strings have ever been edited. Repeat the search in that
    /// case, as the index may have been rebuilt while it ran.
    fn restore_index(&self) -> bool {
        // `Acquire` pairs with the store in `rebuild_index`, which follows the last
        // entry.
        match self.index_state.load(Acquire) {
            NEVER_EDITED => return false,
            NEEDS_REBUILD => self.rebuild_index(),
            _ => {}
        }
        true
    }

    /// Adds the code of every string to the index. Other threads that need the
    /// index wait until it is complete.
    #[cold]
    fn rebuild_index(&self) {
        mutex::lock(&self.rebuild_lock);
        let result = catch_unwind(AssertUnwindSafe(|| {
            // Another thread may have rebuilt the index before this one took the lock.
            if self.index_state.load(Relaxed) != NEEDS_REBUILD {
                return;
            }
            // No strings are added in the meantime, because `add_cat` waits for the
            // index first.
            for (i, s) in self.values.iter() {
                self.index_code(s, T::from_usize(i));
            }
            self.index_state.store(REBUILT, Release);
        }));
        // SAFETY: this thread holds the lock.
        unsafe { mutex::unlock(&self.rebuild_lock) };
        if let Err(panic) = result {
            // The next search tries again, and keeps the codes that were added.
            resume_unwind(panic);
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
    /// Consider this when the dictionary may exceed the default capacity of
    /// 65,536 values, such as a dictionary shared across batches containing
    /// millions of distinct values.
    ///
    /// Unlike `Vec::with_capacity`, the capacity cannot grow. `add_cat` returns
    /// `DictionaryError::Overflow` when the dictionary is full.
    /// Address space for `cap` values is reserved at construction; memory is
    /// committed as values are added.
    ///
    /// # Panics
    /// Panics if `cap` exceeds the number of codes `T` can represent.
    pub fn with_capacity(cap: usize) -> Self {
        let codes = max_codes::<T>();
        assert!(
            cap <= codes,
            "Dictionary capacity {cap} exceeds the {codes} codes of {}",
            std::any::type_name::<T>()
        );
        // The dictionary's capacity is fixed because `AppendOnlyVec` never reallocates.
        // When full, `push` returns `None` and `add_cat` returns
        // `DictionaryError::Overflow`.
        Self {
            values: AppendOnlyVec::with_capacity(cap),
            index: ShardedIndex::default(),
            index_state: AtomicU32::new(NEVER_EDITED),
            rebuild_lock: AtomicU32::new(UNLOCKED),
        }
    }

    /// Builds a dictionary from an ordered list of values. Deduplicates
    /// while preserving first-occurrence order, and builds the reverse
    /// index alongside. Panics if the input contains more unique values
    /// than the capacity of `T`.
    pub fn from_values(values: impl Into<Vec64<String>>) -> Self {
        let values: Vec64<String> = values.into();
        let cap = values.len().clamp(max_cap::<T>(), max_codes::<T>());
        let d = Self::with_capacity(cap);
        for s in values {
            let index = &d.index;
            let hash = index.hash_one(&s);
            // One lookup is sufficient, as no other thread has access to `d` yet.
            if index
                .find(hash, |code| d.values[Integer::to_usize(code)] == s)
                .is_some()
            {
                continue;
            }
            let shard = index.lock(hash);
            assert!(
                d.values.count() < cap,
                "Dictionary input has more unique values than the capacity of {} ({})",
                std::any::type_name::<T>(),
                cap
            );
            // SAFETY: assert above guarantees `reserved < cap` and `d` is
            // only accessible to this thread, so push is the sole pending
            // writer on this slot.
            let idx = unsafe { d.values.push(s.into()).unwrap_unchecked() };
            shard.insert(T::from_usize(idx));
        }
        d
    }

    /// Borrow the published prefix of the value array as a slice.
    /// Lock-free; indexing returns a string, which derefs to `&str`
    /// for the lifetime of `&self`. Concurrent pushes may publish
    /// additional slots after this call returns; those are visible to
    /// subsequent invocations.
    #[inline]
    pub fn values(&self) -> &Utf8s {
        Utf8s::from_slice(self.values.as_slice())
    }

    /// Number of entries currently visible to readers.
    #[inline]
    pub fn len(&self) -> usize {
        self.values.count()
    }

    /// True if empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Code for `s` if present at the moment of the call, otherwise `None`.
    pub fn lookup(&self, s: &str) -> Option<T> {
        let index = &self.index;
        let hash = index.hash_one(s);
        let find = || index.find(hash, |code| self.values[Integer::to_usize(code)] == s);
        find().or_else(|| if self.restore_index() { find() } else { None })
    }

    /// Adds `value` to the dictionary atomically and returns its code.
    /// Concurrent-safe via `&self`. Returns
    /// `Err(DictionaryError::Overflow)` if the new cardinality would
    /// exceed the capacity of `T`, leaving the dictionary unchanged and
    /// no slot reserved.
    pub fn add_cat(&self, value: &str) -> Result<T, DictionaryError> {
        let index = &self.index;
        let hash = index.hash_one(value);
        let eq = |code: T| self.values[Integer::to_usize(code)] == value;
        if let Some(code) = index.find(hash, eq) {
            return Ok(code);
        }
        // The search is repeated below, with the lock.
        self.restore_index();
        let shard = index.lock(hash);
        // Another thread may have added the string before this one took the lock.
        if let Some(code) = shard.find(eq) {
            return Ok(code);
        }
        let idx = self
            .values
            .push(value.into())
            .ok_or(DictionaryError::Overflow)?;
        let code = T::from_usize(idx);
        // Record the code after publishing the string, as other threads read it once
        // they find the code.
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
    /// - When this dictionary is full, the chunk keeps its own dictionary and codes.
    ///
    /// # Errors
    /// Returns `DictionaryError::Overflow` if this dictionary is full.
    pub fn add_remap_cat(
        self: &Arc<Self>,
        cat: &mut crate::CategoricalArray<T>,
    ) -> Result<(), DictionaryError> {
        if cat.dictionary.shares_with(self) {
            return Ok(());
        }
        let incoming = cat.dictionary.values();
        let null_mask = Some(&cat.null_mask).filter(|m| !m.is_empty());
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
            let new_code = self.add_cat(&incoming[code])?;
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
        Ok(())
    }

    /// True if `self`'s values at the moment of the call are a prefix of
    /// `other`'s. Every code valid against `self` decodes to the same
    /// string in `other`.
    pub fn is_prefix_of(&self, other: &Self) -> bool {
        let a = &self.values;
        let b = &other.values;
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

    /// True if `self` and `other` are clones of the same `Arc`, so
    /// updates through one are visible through the other.
    #[inline]
    pub fn shares_with(self: &Arc<Self>, other: &Arc<Self>) -> bool {
        Arc::ptr_eq(self, other)
    }

    /// Detach this dictionary from its sharing group. Future mutations are
    /// independent of the original group; the data is preserved.
    ///
    /// User-only; no internal call sites. Use when you want to keep the
    /// current entries but stop receiving updates from the group.
    pub fn detach_to_owned(self: &mut Arc<Self>) {
        let cap = self.values.capacity().max(max_cap::<T>());
        let fresh = Dictionary::<T>::with_capacity(cap);
        for (_, s) in self.values.iter() {
            // SAFETY: fresh dict's cap is at least the source dict's cap,
            // so push always succeeds.
            let idx = unsafe { fresh.values.push(s.clone_utf8()).unwrap_unchecked() };
            fresh.index_code(s, T::from_usize(idx));
        }
        *self = Arc::new(fresh);
    }

    /// Mutable iteration over the dictionary's values when this handle
    /// has exclusive ownership of the dictionary (Arc refcount 1).
    /// Returns `None` when other Arc clones still exist; callers in
    /// that situation must explicitly `detach_to_owned` first, accepting
    /// that the resulting handle is decoupled from the sharing group.
    ///
    /// Mutating an existing entry replaces the string that every code
    /// assigned at that position decodes to; codes against the old value
    /// no longer mean what they previously meant. For adding new values,
    /// `add_cat` is the append-only path.
    ///
    /// `lookup` and `add_cat` find strings by their edited text, and return the first
    /// code if edits make two strings equal. The next call to either of them rebuilds
    /// the index.
    pub fn try_values_iter_mut(
        self: &mut Arc<Self>,
    ) -> Option<
        impl DoubleEndedIterator<Item = impl DerefMut<Target = String> + fmt::Display + fmt::Debug>
        + ExactSizeIterator,
    > {
        Arc::get_mut(self).map(|dictionary| {
            // The index is emptied before the edits, as the strings can still be
            // borrowed once the iterator is dropped.
            dictionary.index = ShardedIndex::default();
            *dictionary.index_state.get_mut() = NEEDS_REBUILD;
            Utf8::strings_mut(dictionary.values.as_mut_slice())
        })
    }
}

impl<T: Integer> PartialEq for Dictionary<T> {
    fn eq(&self, other: &Self) -> bool {
        if ptr::eq(self, other) {
            return true;
        }
        let a = &self.values;
        let b = &other.values;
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
            .field("len", &self.values.count())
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

/// Default capacity for codes wider than `u8`, used by `Dictionary::default()`.
///
/// It reserves about 1.6 MB of virtual address space in advance. Dictionaries that require
/// a larger capacity are created with `Dictionary::with_capacity`.
const DEFAULT_WIDE_CAP: usize = 1 << 16;

/// Number of codes that `T` can represent.
#[inline]
pub(crate) fn max_codes<T: Integer>() -> usize {
    T::max_value().to_usize().saturating_add(1)
}

/// Default capacity for codes of type `T`: 256 for `u8`, and 65,536 for wider types.
#[inline]
pub(crate) fn max_cap<T: Integer>() -> usize {
    max_codes::<T>().min(DEFAULT_WIDE_CAP)
}

// =============================================================================
// CategoryManagerT - dictionary holder independent of code width.
// =============================================================================

/// Holds a `Dictionary` of any supported code width, allowing parent containers
/// (`SuperTable`, `SuperArray`) to return the dictionary of a categorical column without
/// a type parameter for each column's width. Each variant holds the column's
/// typed `Dictionary`. Cloning increments the underlying `Arc` reference count.
#[derive(Debug, Clone)]
pub enum CategoryManagerT {
    #[cfg(feature = "default_categorical_8")]
    U8(Arc<Dictionary<u8>>),
    #[cfg(feature = "extended_categorical")]
    U16(Arc<Dictionary<u16>>),
    U32(Arc<Dictionary<u32>>),
    #[cfg(feature = "extended_categorical")]
    U64(Arc<Dictionary<u64>>),
}

impl CategoryManagerT {
    /// Install a fresh dispatch from a batch's categorical column by
    /// cloning the chunk's dictionary (Arc bump). Subsequent chunks
    /// added through `add_remap_cat` merge their values into this
    /// dictionary and rebind themselves to share the same Arc.
    ///
    /// Returns `None` if the array is not categorical at any enabled width.
    pub fn install_from(array: &crate::Array) -> Option<Self> {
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

    /// Returns true if both arrays are categorical with the same code width, and
    /// share a single dictionary.
    #[inline]
    pub(crate) fn ptr_eq(a: &crate::Array, b: &crate::Array) -> bool {
        use crate::{Array, TextArray};
        let (Array::TextArray(a), Array::TextArray(b)) = (a, b) else {
            return false;
        };
        match (a, b) {
            (TextArray::Categorical32(a), TextArray::Categorical32(b)) => {
                a.dictionary.shares_with(&b.dictionary)
            }
            #[cfg(feature = "default_categorical_8")]
            (TextArray::Categorical8(a), TextArray::Categorical8(b)) => {
                a.dictionary.shares_with(&b.dictionary)
            }
            #[cfg(feature = "extended_categorical")]
            (TextArray::Categorical16(a), TextArray::Categorical16(b)) => {
                a.dictionary.shares_with(&b.dictionary)
            }
            #[cfg(feature = "extended_categorical")]
            (TextArray::Categorical64(a), TextArray::Categorical64(b)) => {
                a.dictionary.shares_with(&b.dictionary)
            }
            _ => false,
        }
    }

    /// Dispatches on the dispatch variant and the array's categorical
    /// width, calling `Dictionary::add_remap_cat` on the matching pair.
    /// Width mismatch is a schema error upstream and is treated as a
    /// no-op here. Arrays that already share the dictionary are not
    /// copied.
    ///
    /// # Errors
    /// Returns `DictionaryError::Overflow` if this dictionary is full. The array then
    /// keeps its own dictionary and codes.
    pub fn add_remap_cat(&self, array: &mut crate::Array) -> Result<(), DictionaryError> {
        use crate::{Array, TextArray};
        match (self, array) {
            (CategoryManagerT::U32(d), Array::TextArray(TextArray::Categorical32(arc))) => {
                if !arc.dictionary.shares_with(d) {
                    d.add_remap_cat(Arc::make_mut(arc))?;
                }
            }
            #[cfg(feature = "default_categorical_8")]
            (CategoryManagerT::U8(d), Array::TextArray(TextArray::Categorical8(arc))) => {
                if !arc.dictionary.shares_with(d) {
                    d.add_remap_cat(Arc::make_mut(arc))?;
                }
            }
            #[cfg(feature = "extended_categorical")]
            (CategoryManagerT::U16(d), Array::TextArray(TextArray::Categorical16(arc))) => {
                if !arc.dictionary.shares_with(d) {
                    d.add_remap_cat(Arc::make_mut(arc))?;
                }
            }
            #[cfg(feature = "extended_categorical")]
            (CategoryManagerT::U64(d), Array::TextArray(TextArray::Categorical64(arc))) => {
                if !arc.dictionary.shares_with(d) {
                    d.add_remap_cat(Arc::make_mut(arc))?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Merges the dictionary of `incoming` into that of the first categorical array in
    /// `arrays`.
    ///
    /// No changes are made if both arrays already share a dictionary, or if `arrays` does
    /// not contain a categorical array.
    ///
    /// # Errors
    /// Returns `DictionaryError::Overflow` if the dictionary in `arrays` is full.
    /// `incoming` then keeps its own dictionary and codes, and can still be read.
    pub(crate) fn merge_into(
        arrays: &[crate::Array],
        incoming: &mut crate::Array,
    ) -> Result<(), DictionaryError> {
        if !incoming.is_categorical_array() {
            return Ok(());
        }
        let Some(first) = arrays.iter().find(|array| array.is_categorical_array()) else {
            return Ok(());
        };
        if !Self::ptr_eq(first, incoming) {
            if let Some(manager) = Self::install_from(first) {
                manager.add_remap_cat(incoming)?;
            }
        }
        Ok(())
    }

    /// Merges the dictionaries of `arrays` into that of the first categorical array.
    ///
    /// # Errors
    /// Returns `DictionaryError::Overflow` if that dictionary is full. Arrays that do not
    /// fit keep their own dictionary and codes, and can still be read. The others are
    /// merged.
    pub(crate) fn merge_all(arrays: &mut [crate::Array]) -> Result<(), DictionaryError> {
        let Some(manager) = arrays.iter().find_map(Self::install_from) else {
            return Ok(());
        };
        let mut result = Ok(());
        for array in arrays {
            result = result.and(manager.add_remap_cat(array));
        }
        result
    }

    /// Moves `arrays` to a new dictionary with capacity for all of their values.
    ///
    /// Consolidation uses this when the arrays do not fit into the dictionary of the first
    /// one. Other arrays that share the previous dictionaries are not affected.
    ///
    /// # Panics
    /// Panics if the values exceed the number of codes that the code type can represent,
    /// such as 256 for `u8`.
    pub(crate) fn merge_new(arrays: Vec<&mut crate::Array>) {
        let mut managers: Vec<Self> = Vec::new();
        for array in &arrays {
            if !managers.iter().any(|manager| manager.shares_with(array)) {
                managers.extend(Self::install_from(array));
            }
        }
        // Only values that a row refers to are added.
        let rows = arrays.iter().map(|array| array.len()).sum();
        let cap = managers.iter().map(Self::len).sum::<usize>().min(rows);
        let (manager, codes, code_type) = match managers.first() {
            #[cfg(feature = "default_categorical_8")]
            Some(Self::U8(_)) => {
                let codes = max_codes::<u8>();
                let dictionary = Arc::new(Dictionary::with_capacity(cap.min(codes)));
                (Self::U8(dictionary), codes, "u8")
            }
            #[cfg(feature = "extended_categorical")]
            Some(Self::U16(_)) => {
                let codes = max_codes::<u16>();
                let dictionary = Arc::new(Dictionary::with_capacity(cap.min(codes)));
                (Self::U16(dictionary), codes, "u16")
            }
            Some(Self::U32(_)) => {
                let codes = max_codes::<u32>();
                let dictionary = Arc::new(Dictionary::with_capacity(cap.min(codes)));
                (Self::U32(dictionary), codes, "u32")
            }
            #[cfg(feature = "extended_categorical")]
            Some(Self::U64(_)) => {
                let codes = max_codes::<u64>();
                let dictionary = Arc::new(Dictionary::with_capacity(cap.min(codes)));
                (Self::U64(dictionary), codes, "u64")
            }
            None => return,
        };
        for array in arrays {
            // SAFETY: the new dictionary has capacity for every value, unless the code type
            // cannot represent that many. No result of this type is valid in that case, and
            // continuing would return incorrect strings. This therefore panics.
            if manager.add_remap_cat(array).is_err() {
                panic!(
                    "The categorical values exceed the {codes} codes of {code_type}. \
                     Consider a larger code type."
                );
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
    use crate::{Array, CategoricalArray, TextArray, vec64};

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
        let d: Arc<Dictionary<u32>> = Arc::new(Dictionary::new());
        let cloned = d.clone();
        assert!(d.shares_with(&cloned));
        // Update through one is visible through the other.
        assert_eq!(d.add_cat("a"), Ok(0));
        let values: Vec<&str> = cloned.values().iter().map(|s| s.as_str()).collect();
        assert_eq!(values, vec!["a"]);
    }

    #[test]
    fn detach_breaks_sharing() {
        let a: Arc<Dictionary<u32>> = Arc::new(Dictionary::new());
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

    // Published strings keep their codes and are found while other threads add more.
    #[test]
    fn lookup_finds_every_published_string_while_the_dictionary_grows() {
        use std::thread;

        const TOTAL: usize = 2 * 5_000;
        let d: Dictionary<u32> = Dictionary::new();
        thread::scope(|scope| {
            for t in 0..2 {
                let d = &d;
                scope.spawn(move || {
                    for i in 0..TOTAL / 2 {
                        let value = format!("t{t}_v{i}");
                        let code = d.add_cat(&value).unwrap();
                        assert_eq!(d.values()[code as usize], value);
                        assert_eq!(d.lookup(&value), Some(code));
                        assert_eq!(d.add_cat(&value), Ok(code));
                    }
                });
            }
            for _ in 0..2 {
                scope.spawn(|| {
                    let mut checked = 0;
                    while checked < TOTAL {
                        // The string of the last code can be visible shortly before
                        // the code is, which `add_cat` waits for.
                        let values = d.values();
                        for (code, value) in values.iter().enumerate().skip(checked) {
                            assert_eq!(d.add_cat(value), Ok(code as u32));
                            assert_eq!(d.lookup(value), Some(code as u32));
                        }
                        checked = values.len();
                        assert_eq!(d.lookup("absent"), None);
                    }
                });
            }
        });
        assert_eq!(d.len(), TOTAL);
    }

    fn categorical(
        codes: &[u32],
        dictionary: &Arc<Dictionary<u32>>,
    ) -> crate::CategoricalArray<u32> {
        crate::CategoricalArray::new_existing_dict(
            Vec64::from_slice(codes),
            dictionary.clone(),
            None,
        )
    }

    // Chunks already in the sharing group add no entries and keeps their codes.
    #[test]
    fn add_remap_cat_leaves_a_shared_chunk_unchanged() {
        let d: Arc<Dictionary<u32>> = Arc::new(Dictionary::new());
        for s in ["a", "b", "c"] {
            d.add_cat(s).unwrap();
        }
        let mut cat = categorical(&[2, 0, 1], &d);
        d.add_remap_cat(&mut cat).unwrap();
        assert_eq!(d.len(), 3);
        assert_eq!(cat.indices(), &[2, 0, 1]);
        assert!(cat.dictionary.shares_with(&d));
    }

    // Only the values the chunk's codes refer to are interned, and the codes
    // are remapped onto the shared dictionary.
    #[test]
    fn add_remap_cat_interns_only_the_values_in_use() {
        let shared: Arc<Dictionary<u32>> = Arc::new(Dictionary::new());
        shared.add_cat("x").unwrap();
        let own: Arc<Dictionary<u32>> = Arc::new(Dictionary::new());
        for i in 0..10_000 {
            own.add_cat(&format!("v{i}")).unwrap();
        }
        let mut cat = categorical(&[9_999, 5, 9_999], &own);
        shared.add_remap_cat(&mut cat).unwrap();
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
        let shared: Arc<Dictionary<u32>> = Arc::new(Dictionary::new());
        shared.add_cat("x").unwrap();
        let own: Arc<Dictionary<u32>> = Arc::new(Dictionary::new());
        own.add_cat("y").unwrap();
        own.add_cat("z").unwrap();
        let array = Array::from_categorical32(categorical(&[1, 0, 1], &own)).into_shared();
        let Array::TextArray(TextArray::Categorical32(arc)) = array else {
            panic!("the array stays a Categorical32");
        };
        let mut cat = Arc::try_unwrap(arc).expect("one reference");
        assert!(cat.data.is_shared());
        shared.add_remap_cat(&mut cat).unwrap();
        assert_eq!(cat.indices(), &[1, 2, 1]);
        assert_eq!(cat.get_str(0), Some("z"));
        assert_eq!(cat.get_str(1), Some("y"));
        assert!(cat.dictionary.shares_with(&shared));
    }

    // Codes under null positions are not read, including out-of-range
    // sentinels written by other producers.
    #[test]
    fn add_remap_cat_skips_codes_under_nulls() {
        let shared: Arc<Dictionary<u32>> = Arc::new(Dictionary::new());
        shared.add_cat("x").unwrap();
        let own: Arc<Dictionary<u32>> = Arc::new(Dictionary::new());
        own.add_cat("y").unwrap();
        let mut cat = categorical(&[0, u32::MAX], &own);
        let mut mask = crate::Bitmask::new_set_all(2, true);
        mask.set(1, false);
        cat.null_mask = mask;
        shared.add_remap_cat(&mut cat).unwrap();
        assert_eq!(shared.len(), 2);
        assert_eq!(cat.get_str(0), Some("y"));
        assert_eq!(cat.get_str(1), None);
    }

    // Dictionaries built from a longer list have capacity for all of it, and others have the
    // default capacity.
    #[test]
    fn dictionaries_have_the_default_capacity_or_that_of_their_values() {
        assert_eq!(Dictionary::<u8>::new().values.capacity(), 256);
        assert_eq!(Dictionary::<u32>::new().values.capacity(), 65_536);
        let small: Dictionary<u32> = ["Perth", "Sydney"].into_iter().collect();
        assert_eq!(small.values.capacity(), 65_536);

        let n = 65_537;
        let values: Vec64<String> = (0..n).map(|i| i.to_string()).collect();
        let d: Dictionary<u32> = Dictionary::from_values(values.clone());
        assert_eq!((d.len(), d.values.capacity()), (n, n));
        let array = CategoricalArray::<u32>::new(vec64![65_536, 0], values, None);
        assert_eq!((array.get_str(0), array.get_str(1)), (Some("65536"), Some("0")));
    }

    #[test]
    fn add_remap_cat_returns_an_error_when_the_dictionary_is_full() {
        let full: Arc<Dictionary<u32>> = Arc::new(Dictionary::with_capacity(1));
        full.add_cat("Perth").unwrap();
        let own = Arc::new(Dictionary::from_iter(["Sydney", "Perth"]));
        let mut cat = categorical(&[0, 1], &own);
        assert_eq!(full.add_remap_cat(&mut cat), Err(DictionaryError::Overflow));
        assert!(cat.dictionary.shares_with(&own));
        assert_eq!(cat.iter_str().collect::<Vec<_>>(), ["Sydney", "Perth"]);

        let mut cat = categorical(&[1, 1], &own);
        assert_eq!(full.add_remap_cat(&mut cat), Ok(()));
        assert!(cat.dictionary.shares_with(&full));
        assert_eq!(cat.indices(), &[0, 0]);
    }

    // Dictionaries sized past the default cap holds every value, keep each
    // value's code, and overflow once their capacity is reached.
    #[test]
    fn with_capacity_holds_values_past_the_default_cap() {
        let n = 1_500_000;
        let d: Arc<Dictionary<u32>> = Arc::new(Dictionary::with_capacity(n));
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

    // Detaching restores the default capacity of dictionaries created with less.
    #[test]
    fn detached_small_dictionaries_can_grow() {
        let mut small: Arc<Dictionary<u32>> = Arc::new(Dictionary::with_capacity(1));
        small.add_cat("a").unwrap();
        assert_eq!(small.add_cat("b"), Err(DictionaryError::Overflow));
        small.detach_to_owned();
        assert_eq!(small.add_cat("b"), Ok(1));
        assert_eq!(small.values.capacity(), DEFAULT_WIDE_CAP);
    }

    #[test]
    #[should_panic(expected = "exceeds the 256 codes")]
    fn with_capacity_beyond_the_code_width_panics() {
        let _ = Dictionary::<u8>::with_capacity(257);
    }

    /// Edits string `i` in place.
    fn edit<T: Integer>(d: &mut Arc<Dictionary<T>>, i: usize, value: &str) {
        *d.try_values_iter_mut().unwrap().nth(i).unwrap() = value.to_owned();
    }

    #[test]
    fn strings_edited_in_place_are_found() {
        fn check<T: Integer>() {
            let mut d: Arc<Dictionary<T>> = Arc::new(Dictionary::from_iter(["a", "b"]));
            edit(&mut d, 0, "a2");
            assert_eq!(d.lookup("a"), None);
            assert_eq!(d.lookup("a2"), Some(T::from_usize(0)));
            assert_eq!(d.lookup("b"), Some(T::from_usize(1)));

            // `add_cat` is the first call after an edit.
            edit(&mut d, 1, "b2");
            assert_eq!(d.add_cat("b2"), Ok(T::from_usize(1)));
            assert_eq!(d.add_cat("a2"), Ok(T::from_usize(0)));
            assert_eq!(d.len(), 2);

            // The old text is a new string, also when it is the first to be added.
            edit(&mut d, 1, "b3");
            assert_eq!(d.add_cat("b2"), Ok(T::from_usize(2)));
            assert_eq!(d.lookup("b3"), Some(T::from_usize(1)));
            assert_eq!(d.values(), &["a2", "b3", "b2"]);
        }
        check::<u8>();
        check::<u16>();
        check::<u32>();
        check::<u64>();
    }

    #[test]
    fn edits_that_repeat_a_string_keep_its_first_code() {
        let mut d: Arc<Dictionary<u32>> = Arc::new(Dictionary::from_iter(["a", "b", "c"]));
        edit(&mut d, 1, "a");
        assert_eq!(d.lookup("a"), Some(0));
        assert_eq!(d.lookup("b"), None);
        edit(&mut d, 0, "c");
        assert_eq!(d.values(), &["c", "a", "c"]);
        assert_eq!(d.add_cat("c"), Ok(0));
        assert_eq!(d.add_cat("a"), Ok(1));

        // A detached copy has the same codes.
        let mut copy = d.clone();
        copy.detach_to_owned();
        assert_eq!(copy.values(), d.values());
        assert_eq!(copy.lookup("c"), Some(0));
        assert_eq!(copy.lookup("a"), Some(1));
        assert_eq!(copy.add_cat("b"), Ok(3));

        // The second code is found when the first string changes again.
        drop(copy);
        edit(&mut d, 0, "x");
        assert_eq!(d.lookup("c"), Some(2));
        assert_eq!(d.lookup("x"), Some(0));
    }

    #[test]
    fn strings_are_found_after_several_edits() {
        let mut d: Arc<Dictionary<u32>> = Arc::new(Dictionary::from_iter(["a", "b"]));
        edit(&mut d, 0, "x");
        edit(&mut d, 0, "b");
        edit(&mut d, 1, "a");
        assert_eq!(d.lookup("a"), Some(1));
        assert_eq!(d.lookup("b"), Some(0));
        assert_eq!(d.lookup("x"), None);

        // The strings are borrowed, and do not change.
        assert_eq!(d.try_values_iter_mut().unwrap().count(), 2);
        assert_eq!(d.lookup("b"), Some(0));
        assert_eq!(d.lookup("c"), None);
        assert_eq!(d.add_cat("a"), Ok(1));
        assert_eq!(d.add_cat("c"), Ok(2));

        let mut empty: Arc<Dictionary<u32>> = Arc::new(Dictionary::new());
        assert!(empty.try_values_iter_mut().unwrap().next().is_none());
        assert_eq!(empty.lookup("a"), None);
        assert_eq!(empty.add_cat("a"), Ok(0));
        assert_eq!(empty.lookup("a"), Some(0));
    }

    // Replace each string with the next one.
    #[test]
    fn dictionaries_of_every_size_can_be_edited() {
        for n in [1, 2, 15, 16, 17, 18, 100, 5_000] {
            let mut d: Arc<Dictionary<u32>> = Arc::new((0..n).map(|i| i.to_string()).collect());
            for (i, mut value) in d.try_values_iter_mut().unwrap().enumerate() {
                *value = ((i + 1) % n).to_string();
            }
            for i in 0..n {
                assert_eq!(d.lookup(&((i + 1) % n).to_string()), Some(i as u32));
            }
            assert_eq!(d.lookup("absent"), None);
            assert_eq!(d.add_cat("new"), Ok(n as u32));
            assert_eq!(d.len(), n + 1);
        }
    }

    #[test]
    fn other_methods_use_the_edited_strings() {
        let mut d: Arc<Dictionary<u32>> = Arc::new(Dictionary::from_iter(["a", "b"]));
        edit(&mut d, 0, "x");
        assert_eq!(*d, Dictionary::from_iter(["x", "b"]));
        assert_ne!(*d, Dictionary::from_iter(["a", "b"]));
        assert!(d.is_prefix_of(&Dictionary::from_iter(["x", "b", "c"])));
        assert!(!Dictionary::from_iter(["a"]).is_prefix_of(&d));

        // Joining an edited dictionary, before anything else searches it.
        let mut cat = categorical(&[1, 0], &Arc::new(Dictionary::from_iter(["b", "x"])));
        d.add_remap_cat(&mut cat).unwrap();
        assert_eq!(cat.indices(), &[0, 1]);
        assert_eq!(d.len(), 2);

        // Joining a chunk with an edited dictionary, where two strings are equal.
        let mut own: Arc<Dictionary<u32>> = Arc::new(Dictionary::from_iter(["p", "q", "b"]));
        edit(&mut own, 1, "p");
        let mut cat = categorical(&[1, 0, 2], &own);
        d.add_remap_cat(&mut cat).unwrap();
        assert_eq!(cat.indices(), &[2, 2, 1]);
        assert_eq!(d.values(), &["x", "b", "p"]);
    }

    // Searches are repeated when another thread rebuilds the index while they run.
    #[test]
    fn a_search_from_before_the_rebuild_is_repeated() {
        let mut d: Arc<Dictionary<u32>> = Arc::new(Dictionary::from_iter(["a", "b"]));
        assert!(!d.restore_index());
        edit(&mut d, 0, "x");
        let index = &d.index;
        let find = || index.find(index.hash_one("x"), |code| d.values()[code as usize] == "x");
        assert_eq!(find(), None);
        assert_eq!(d.lookup("b"), Some(1));
        assert_eq!(d.index_state.load(Relaxed), REBUILT);
        assert!(d.restore_index());
        assert_eq!(find(), Some(0));
    }

    // Threads that search at the same time after an edit find every string.
    #[test]
    fn threads_find_and_add_strings_right_after_an_edit() {
        use std::sync::Barrier;
        use std::thread;

        const THREADS: usize = 8;
        for round in 0..300 {
            let n = [3, 16, 17, 400][round % 4];
            let mut d: Arc<Dictionary<u32>> =
                Arc::new((0..n).map(|i| format!("old {i}")).collect());
            for (i, mut value) in d.try_values_iter_mut().unwrap().enumerate() {
                *value = format!("edited {i}");
            }
            let start = Barrier::new(THREADS);
            thread::scope(|scope| {
                for t in 0..THREADS {
                    let (d, start) = (&d, &start);
                    scope.spawn(move || {
                        // The threads start at different strings.
                        let position = |i: usize| (i + t * n / THREADS) % n;
                        let first = format!("edited {}", position(0));
                        start.wait();
                        let found = if t % 2 == 0 { d.lookup(&first) } else { d.add_cat(&first).ok() };
                        assert_eq!(found, Some(position(0) as u32));
                        for i in (0..n).map(position) {
                            let value = format!("edited {i}");
                            assert_eq!(d.lookup(&value), Some(i as u32));
                            assert_eq!(d.add_cat(&value), Ok(i as u32));
                        }
                        assert_eq!(d.lookup("old 0"), None);
                        let shared = d.add_cat("shared").unwrap();
                        assert_eq!(d.values()[shared as usize], "shared");
                        let own = d.add_cat(&format!("own {t}")).unwrap();
                        assert_eq!(d.lookup(&format!("own {t}")), Some(own));
                    });
                }
            });
            assert_eq!(d.len(), n + 1 + THREADS);
        }
    }
}
