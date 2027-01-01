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
//! `unique_values: Vec64<String>`.
//!
//! ## Structure
//!
//! `Dictionary<T>` holds an `Arc<DictionaryInner<T>>`. Cloning increments
//! the reference count. All clones share the same storage and see updates.
//!
//! The inner dictionary contains:
//!
//! - `values: AppendOnlyVec<String>` stores values by code in a fixed,
//!   contiguous allocation. It never reallocates, so entries retain their
//!   addresses for the dictionary's lifetime. Readers access published
//!   entries without locking. Writers reserve slots concurrently and
//!   publish them in order, keeping the readable entries contiguous.
//!
//! - `index: ShardedIndex<T>` maps strings to codes. It contains 64
//!   `Mutex<HashMap<_, _>>` shards. A string's hash determines which shard
//!   to use, allowing different shards to be accessed independently.
//!
//! ## Adding a value
//!
//! 1. Hash the string using the shared `ahash::RandomState` with
//!    `fast_dict`, or `DefaultHasher` otherwise.
//! 2. Select a shard using the low bits of the hash and lock its mutex.
//! 3. Look up the string in the shard's `HashMap<String, T>`.
//!    With `fast_dict`, `raw_entry_mut().from_hash(...)` uses the
//!    precomputed hash. Otherwise, lookup uses `HashMap::get`.
//! 4. If the string exists, return its code.
//! 5. Otherwise, reserve a slot and append the string to `values`.
//!    Slot reservation uses a compare-and-swap loop that enforces the
//!    configured capacity, including when writers append concurrently.
//! 6. Publish the value, add its string-to-code mapping to the shard,
//!    release the mutex and return the code.
//!
//! ## Permanent mappings
//!
//! After a string is assigned a code, the mapping remains unchanged.
//! Entries are never reordered, replaced or removed.
//!
//! The exception is `try_values_iter_mut`, which edits strings in place while
//! nothing else uses the dictionary. This empties the index, and the next
//! `lookup` or `add_cat` rebuilds it.

#[cfg(not(feature = "fast_dict"))]
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::fmt;
#[cfg(not(feature = "fast_dict"))]
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Once};

use ::vec64::Vec64;

use crate::traits::type_unions::Integer;
use ::vec64::AppendOnlyVec;

// Shard mutex. `fast_dict` swaps to `parking_lot::Mutex` for a
// faster uncontended fast path (~5 ns vs std's ~15 ns).
#[cfg(feature = "fast_dict")]
type ShardMutex<T> = parking_lot::Mutex<T>;
#[cfg(not(feature = "fast_dict"))]
type ShardMutex<T> = std::sync::Mutex<T>;

// Inner per-shard hashmap. Stores `(String, T)` per entry. Both
// configurations share this shape: the duplicate string in the
// hashmap key keeps the eq check on the hot probe path to one
// contiguous cache-line load, which matters at large dictionary
// cardinality where the `AppendOnlyVec` storage spills past L3.
//
// `fast_dict` uses `hashbrown::HashMap` so the `add_cat` / `lookup`
// paths can call `raw_entry_mut().from_hash(...)` with the
// precomputed `ahash` hash and skip the inner map's hashing pass.
// Plain `shared_dict` falls back to `std::HashMap` (or `ahash::AHashMap`
// under `fast_hash`), which re-hashes the input string on lookup.
#[cfg(feature = "fast_dict")]
type IndexMap<T> = hashbrown::HashMap<String, T, ahash::RandomState>;
#[cfg(all(not(feature = "fast_dict"), feature = "fast_hash"))]
type IndexMap<T> = ahash::AHashMap<String, T>;
#[cfg(all(not(feature = "fast_dict"), not(feature = "fast_hash")))]
type IndexMap<T> = std::collections::HashMap<String, T>;

/// Number of shards in the reverse string-to-code index. 64 means
/// distinct novel strings spread cheaply across the index without
/// serialising on a single mutex.
const N_INDEX_SHARDS: usize = 64;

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

/// Sharded reverse index. Each shard holds its slice of strings under a
/// `Mutex`, selected via the low bits of a `BuildHasher` hash so
/// contention is spread across shards rather than serialising on a
/// single mutex.
///
/// Under `fast_dict` the shard-selection hasher is an
/// `ahash::RandomState` shared across every shard's inner `HashMap`,
/// so the hash bits used for shard selection are bit-identical to the
/// hash bits the map would compute internally - letting `add_cat` /
/// `lookup` reach the inner via `raw_entry_mut().from_hash(...)` with
/// one hash pass instead of two.
struct ShardedIndex<T: Integer> {
    #[cfg(feature = "fast_dict")]
    hasher: ahash::RandomState,
    shards: Box<[ShardMutex<IndexMap<T>>; N_INDEX_SHARDS]>,
}

impl<T: Integer> Default for ShardedIndex<T> {
    fn default() -> Self {
        #[cfg(feature = "fast_dict")]
        {
            // One `ahash::RandomState` per dictionary. It seeds both
            // the outer shard-selection hash and every shard's inner
            // HashMap, so the precomputed hash we pass to
            // `raw_entry_mut().from_hash(...)` matches the bits the
            // inner map would have computed on its own. The inner
            // map's HashMap<String, T> rebuckets on resize via
            // `hash(&String)` against this same seed - bit-identical
            // to the external hash, so entries stay findable.
            let hasher = ahash::RandomState::new();
            let shards: [ShardMutex<IndexMap<T>>; N_INDEX_SHARDS] =
                std::array::from_fn(|_| ShardMutex::new(IndexMap::with_hasher(hasher.clone())));
            Self {
                hasher,
                shards: Box::new(shards),
            }
        }
        #[cfg(not(feature = "fast_dict"))]
        {
            let shards: [ShardMutex<IndexMap<T>>; N_INDEX_SHARDS] =
                std::array::from_fn(|_| ShardMutex::new(IndexMap::default()));
            Self {
                shards: Box::new(shards),
            }
        }
    }
}

impl<T: Integer> ShardedIndex<T> {
    /// Shard index for `s`. Used by the paths that don't have the
    /// `fast_dict` feature; with `fast_dict`, `add_cat` and `lookup`
    /// compute the hash inline so the same `u64` serves both shard
    /// selection and the `raw_entry_mut().from_hash(...)` probe.
    #[cfg(not(feature = "fast_dict"))]
    #[inline]
    #[allow(clippy::unused_self)]
    fn shard_for(&self, s: &str) -> usize {
        let mut h = DefaultHasher::new();
        s.hash(&mut h);
        (h.finish() as usize) % N_INDEX_SHARDS
    }
}

/// Backing storage for a `Dictionary<T>`. Held behind the dictionary's
/// `Arc`. Reads of the value array via `values()` are lock-free;
/// `add_cat` briefly takes a per-shard mutex for the check-and-insert
/// step.
pub struct DictionaryInner<T: Integer> {
    /// Code-indexed string array. Lock-free reads; lock-free multi-writer
    /// `push_bounded` under the categorical's width cap.
    pub values: AppendOnlyVec<String>,
    /// Reverse lookup, sharded.
    index: ShardedIndex<T>,
    /// `None` until the strings are borrowed for editing, which empties `index`.
    /// Completes when their codes are in `index` again.
    reindex: Option<Once>,
}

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
            reindex: None,
        }
    }

    /// Records the code of `s`. Equal strings keep the lowest code, as in
    /// `from_values`.
    fn index_code(&self, s: &str, code: T) {
        #[cfg(feature = "fast_dict")]
        let mut g = {
            let shard_idx = (self.index.hasher.hash_one(s) as usize) & (N_INDEX_SHARDS - 1);
            self.index.shards[shard_idx].lock()
        };
        #[cfg(not(feature = "fast_dict"))]
        let mut g = {
            let shard = &self.index.shards[self.index.shard_for(s)];
            shard.lock().unwrap_or_else(|p| {
                shard.clear_poison();
                p.into_inner()
            })
        };
        g.entry(s.to_owned()).or_insert(code);
    }

    /// Rebuilds the index if the strings were borrowed for editing since it was
    /// built. Other threads that call this wait until every code is recorded.
    #[inline]
    fn restore_index(&self) {
        if let Some(reindex) = &self.reindex {
            // An earlier attempt that panicked is repeated, and keeps the codes
            // that it recorded.
            reindex.call_once_force(|_| {
                for (i, s) in self.values.iter() {
                    self.index_code(s, T::from_usize(i));
                }
            });
        }
    }
}

/// Append-only string dictionary backing `CategoricalArray<T>` under
/// `shared_dict`. Cloning a `Dictionary` is an Arc bump on the underlying
/// inner; both clones observe the same updates immediately. `add_cat`
/// takes `&self` and is concurrent-safe across many writers without
/// global serialisation.
#[derive(Clone)]
pub struct Dictionary<T: Integer> {
    inner: Arc<DictionaryInner<T>>,
}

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
            #[cfg(feature = "fast_dict")]
            {
                use hashbrown::hash_map::RawEntryMut;
                let values_ref = &d.inner.values;
                let hash = d.inner.index.hasher.hash_one(&s);
                let shard_idx = (hash as usize) & (N_INDEX_SHARDS - 1);
                let shard = &d.inner.index.shards[shard_idx];
                let mut g = shard.lock();
                match g
                    .raw_entry_mut()
                    .from_hash(hash, |k: &String| k.as_str() == s.as_str())
                {
                    RawEntryMut::Occupied(_) => continue,
                    RawEntryMut::Vacant(vac) => {
                        assert!(
                            values_ref.count() < cap,
                            "Dictionary input has more unique values than the capacity of {} ({})",
                            std::any::type_name::<T>(),
                            cap
                        );
                        // SAFETY: assert above guarantees `reserved < cap`
                        // and we hold the shard mutex, so push is the
                        // sole pending writer on this slot.
                        let idx = unsafe { values_ref.push(s.clone()).unwrap_unchecked() };
                        vac.insert_hashed_nocheck(hash, s, T::from_usize(idx));
                    }
                }
            }
            #[cfg(not(feature = "fast_dict"))]
            {
                let shard = &d.inner.index.shards[d.inner.index.shard_for(&s)];
                // Suppress poison and clear the flag so later lock calls
                // take the Ok path. Each critical section is a single
                // hashmap+vec op, atomic at the data-structure level, so
                // a previous panic cannot leave observable inconsistency.
                let mut g = shard.lock().unwrap_or_else(|p| {
                    shard.clear_poison();
                    p.into_inner()
                });
                if g.get(&s).is_some() {
                    continue;
                }
                assert!(
                    d.inner.values.count() < cap,
                    "Dictionary input has more unique values than the capacity of {} ({})",
                    std::any::type_name::<T>(),
                    cap
                );
                // SAFETY: assert above guarantees `reserved < cap` and we
                // hold the shard mutex, so push is the sole pending
                // writer on this slot.
                let idx = unsafe { d.inner.values.push(s.clone()).unwrap_unchecked() };
                g.insert(s, T::from_usize(idx));
            }
        }
        d
    }

    /// Borrow the published prefix of the value array as a slice.
    /// Lock-free; indexing returns `&String`, which derefs to `&str`
    /// for the lifetime of `&self`. Concurrent pushes may publish
    /// additional slots after this call returns; those are visible to
    /// subsequent invocations.
    #[inline]
    pub fn values(&self) -> &[String] {
        self.inner.values.as_slice()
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
        #[cfg(feature = "fast_dict")]
        {
            let hash = self.inner.index.hasher.hash_one(s);
            let shard_idx = (hash as usize) & (N_INDEX_SHARDS - 1);
            let shard = &self.inner.index.shards[shard_idx];
            let g = shard.lock();
            // Look up the entry using the precomputed hash to avoid rehashing.
            // The equality callback compares the stored `String` directly
            // against the input.
            g.raw_entry()
                .from_hash(hash, |k: &String| k.as_str() == s)
                .map(|(_, v)| *v)
        }
        #[cfg(not(feature = "fast_dict"))]
        {
            let shard = &self.inner.index.shards[self.inner.index.shard_for(s)];
            // Suppress poison and clear the flag so later lock calls
            // take the Ok path. Each critical section operates on the
            // HashMap and the AppendOnlyVec atomically with respect to
            // the data structures, so a panic in a previous holder
            // cannot leave the inner state observably inconsistent.
            shard
                .lock()
                .unwrap_or_else(|p| {
                    shard.clear_poison();
                    p.into_inner()
                })
                .get(s)
                .copied()
        }
    }

    /// Adds `value` to the dictionary atomically and returns its code.
    /// Concurrent-safe via `&self`. Returns
    /// `Err(DictionaryError::Overflow)` if the new cardinality would
    /// exceed the capacity of `T`, leaving the dictionary unchanged and
    /// no slot reserved.
    pub fn add_cat(&self, value: &str) -> Result<T, DictionaryError> {
        self.inner.restore_index();
        #[cfg(feature = "fast_dict")]
        {
            use hashbrown::hash_map::RawEntryMut;
            let hash = self.inner.index.hasher.hash_one(value);
            let shard_idx = (hash as usize) & (N_INDEX_SHARDS - 1);
            let shard = &self.inner.index.shards[shard_idx];
            let mut g = shard.lock();
            // Probe with the precomputed hash so the inner map does
            // not re-hash. The eq callback compares the stored `String`
            // key directly against the input - one contiguous read on
            // the hash-bucket entry.
            match g
                .raw_entry_mut()
                .from_hash(hash, |k: &String| k.as_str() == value)
            {
                RawEntryMut::Occupied(e) => Ok(*e.get()),
                RawEntryMut::Vacant(vac) => {
                    // Allocate the owned string once and share between
                    // the value-array push and the hashmap insert.
                    let owned = value.to_owned();
                    let idx = self
                        .inner
                        .values
                        .push(owned.clone())
                        .ok_or(DictionaryError::Overflow)?;
                    let code = T::from_usize(idx);
                    vac.insert_hashed_nocheck(hash, owned, code);
                    Ok(code)
                }
            }
        }
        #[cfg(not(feature = "fast_dict"))]
        {
            let shard = &self.inner.index.shards[self.inner.index.shard_for(value)];
            let mut g = shard.lock().unwrap_or_else(|p| {
                shard.clear_poison();
                p.into_inner()
            });
            if let Some(&code) = g.get(value) {
                return Ok(code);
            }
            // Without `fast_dict` the string is stored twice, in the
            // value array and as the hashmap key - the price of the
            // simpler stable-std design without `raw_entry`.
            let idx = self
                .inner
                .values
                .push(value.to_owned())
                .ok_or(DictionaryError::Overflow)?;
            let code = T::from_usize(idx);
            g.insert(value.to_owned(), code);
            Ok(code)
        }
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
    ///   dictionary, and none of its values are added to this one. Values can
    ///   still be added when another thread fills the dictionary during the call.
    pub fn add_remap_cat(&self, cat: &mut crate::CategoricalArray<T>) {
        if cat.dictionary.shares_with(self) {
            return;
        }
        let incoming = cat.dictionary.values();
        let null_mask = cat.null_mask.as_ref();
        let capacity = self.inner.values.capacity();
        // Add new values as they are found when there is room for all of them. Otherwise,
        // collect them first and only add them if they fit.
        let has_room = incoming.len().min(cat.data.len()) <= capacity - self.len();
        let mut new_codes: Vec<usize> = Vec::new();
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
            if !has_room && self.lookup(&incoming[code]).is_none() {
                new_codes.push(code);
                remap.insert(code, T::from_usize(0));
                continue;
            }
            let Ok(new_code) = self.add_cat(&incoming[code]) else {
                return;
            };
            shifted |= new_code.to_usize() != code;
            remap.insert(code, new_code);
        }
        if new_codes.len() > capacity - self.len() {
            return;
        }
        for code in new_codes {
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
        let cap = self.inner.values.capacity().max(max_cap::<T>());
        let fresh = Dictionary::<T>::with_capacity(cap);
        for (_, s) in self.inner.values.iter() {
            // SAFETY: fresh dict's cap matches the source dict's cap,
            // so push always succeeds.
            let idx = unsafe { fresh.inner.values.push(s.clone()).unwrap_unchecked() };
            fresh.inner.index_code(s, T::from_usize(idx));
        }
        self.inner = fresh.inner;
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
    /// `lookup` and `add_cat` find edited strings by their new text. If two strings
    /// are now equal, they return the lower code. The next search rebuilds the index,
    /// which takes longer for large dictionaries.
    pub fn try_values_iter_mut(&mut self) -> Option<std::slice::IterMut<'_, String>> {
        Arc::get_mut(&mut self.inner).map(|inner| {
            // The index is emptied before the edits, as the strings can still be
            // borrowed once the iterator is dropped.
            inner.index = ShardedIndex::default();
            inner.reindex = Some(Once::new());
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

    // Tests that a remap that does not fit leaves the dictionary and the chunk unchanged.
    #[test]
    fn add_remap_cat_overflow_leaves_the_dictionary_unchanged() {
        let shared: Dictionary<u32> = Dictionary::with_capacity(3);
        shared.add_cat("a").unwrap();
        shared.add_cat("b").unwrap();
        let own: Dictionary<u32> = Dictionary::from_iter(["b", "x", "y"]);
        let mut cat = categorical(&[0, 1, 2], &own);
        shared.add_remap_cat(&mut cat);
        assert_eq!(shared.values(), &["a", "b"]);
        assert_eq!(cat.indices(), &[0, 1, 2]);
        assert!(cat.dictionary.shares_with(&own));

        // Fill the remaining space.
        let mut cat = categorical(&[1, 0, 1], &own);
        shared.add_remap_cat(&mut cat);
        assert_eq!(shared.values(), &["a", "b", "x"]);
        assert_eq!(cat.indices(), &[2, 1, 2]);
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

    // Tests that detaching keeps the values of a dictionary above the default capacity.
    #[test]
    fn detach_keeps_values_past_the_default_cap() {
        let n = DEFAULT_WIDE_CAP + 1;
        let source: Dictionary<u32> = Dictionary::with_capacity(n);
        for i in 0..n {
            source.add_cat(&format!("SYM{i:07}")).unwrap();
        }
        let mut detached = source.clone();
        detached.detach_to_owned();
        assert!(!detached.shares_with(&source));
        assert_eq!(detached.len(), n);
        assert_eq!(detached.lookup("SYM1048576"), Some(1_048_576));
        assert_eq!(detached.values()[n - 1], "SYM1048576");
        assert_eq!(detached.inner.values.capacity(), n);

        let mut small: Dictionary<u32> = Dictionary::with_capacity(1);
        small.add_cat("a").unwrap();
        small.detach_to_owned();
        assert_eq!(small.add_cat("b"), Ok(1));
        assert_eq!(small.inner.values.capacity(), DEFAULT_WIDE_CAP);
    }

    #[test]
    #[should_panic(expected = "exceeds the 256 codes")]
    fn with_capacity_beyond_the_code_width_panics() {
        let _ = Dictionary::<u8>::with_capacity(257);
    }

    fn edit<T: Integer>(d: &mut Dictionary<T>, i: usize, value: &str) {
        *d.try_values_iter_mut().unwrap().nth(i).unwrap() = value.to_owned();
    }

    #[test]
    fn strings_edited_in_place_are_found() {
        fn check<T: Integer>() {
            let mut d: Dictionary<T> = Dictionary::from_iter(["a", "b"]);
            edit(&mut d, 0, "a2");
            assert_eq!(d.lookup("a"), None);
            assert_eq!(d.lookup("a2"), Some(T::from_usize(0)));
            assert_eq!(d.lookup("b"), Some(T::from_usize(1)));

            // Editing again must also work when `add_cat` is called before `lookup`.
            edit(&mut d, 1, "b2");
            assert_eq!(d.add_cat("b2"), Ok(T::from_usize(1)));
            assert_eq!(d.add_cat("a2"), Ok(T::from_usize(0)));
            assert_eq!(d.len(), 2);

            // The previous text is no longer in the dictionary, and can be added again.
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
        let mut d: Dictionary<u32> = Dictionary::from_iter(["a", "b", "c"]);
        edit(&mut d, 1, "a");
        assert_eq!(d.lookup("a"), Some(0));
        assert_eq!(d.lookup("b"), None);
        edit(&mut d, 0, "c");
        assert_eq!(d.values(), &["c", "a", "c"]);
        assert_eq!(d.add_cat("c"), Ok(0));
        assert_eq!(d.add_cat("a"), Ok(1));

        // Detaching must not change any codes.
        let mut copy = d.clone();
        copy.detach_to_owned();
        assert_eq!(copy.values(), d.values());
        assert_eq!(copy.lookup("c"), Some(0));
        assert_eq!(copy.lookup("a"), Some(1));
        assert_eq!(copy.add_cat("b"), Ok(3));

        // The higher code is found once the other string changes again.
        drop(copy);
        edit(&mut d, 0, "x");
        assert_eq!(d.lookup("c"), Some(2));
        assert_eq!(d.lookup("x"), Some(0));
    }

    // Swapping strings between codes catches any code that is still found by its old text.
    #[test]
    fn dictionaries_of_every_size_can_be_edited() {
        for n in [1, 2, 20, 100, 5_000] {
            let mut d: Dictionary<u32> = (0..n).map(|i| i.to_string()).collect();
            for (i, value) in d.try_values_iter_mut().unwrap().enumerate() {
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
        let mut d: Dictionary<u32> = Dictionary::from_iter(["a", "b"]);
        edit(&mut d, 0, "x");
        assert_eq!(d, Dictionary::from_iter(["x", "b"]));
        assert_ne!(d, Dictionary::from_iter(["a", "b"]));
        assert!(d.is_prefix_of(&Dictionary::from_iter(["x", "b", "c"])));
        assert!(!Dictionary::from_iter(["a"]).is_prefix_of(&d));

        // Joining must not depend on an earlier lookup to rebuild the index.
        let mut cat = categorical(&[1, 0], &Dictionary::from_iter(["b", "x"]));
        d.add_remap_cat(&mut cat);
        assert_eq!(cat.indices(), &[0, 1]);
        assert_eq!(d.len(), 2);

        // Equal strings in the incoming dictionary map to the same code.
        let mut own: Dictionary<u32> = Dictionary::from_iter(["p", "q", "b"]);
        edit(&mut own, 1, "p");
        let mut cat = categorical(&[1, 0, 2], &own);
        d.add_remap_cat(&mut cat);
        assert_eq!(cat.indices(), &[2, 2, 1]);
        assert_eq!(d.values(), &["x", "b", "p"]);
    }

    // Concurrent lookups straight after an edit all find their strings.
    #[test]
    fn threads_find_and_add_strings_right_after_an_edit() {
        use std::sync::Barrier;
        use std::thread;

        const THREADS: usize = 8;
        for round in 0..300 {
            let n = [3, 20, 100, 400][round % 4];
            let mut d: Dictionary<u32> = (0..n).map(|i| format!("old {i}")).collect();
            for (i, value) in d.try_values_iter_mut().unwrap().enumerate() {
                *value = format!("edited {i}");
            }
            let start = Barrier::new(THREADS);
            thread::scope(|scope| {
                for t in 0..THREADS {
                    let (d, start) = (&d, &start);
                    scope.spawn(move || {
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
