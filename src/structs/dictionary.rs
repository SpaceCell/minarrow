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
//! - `ptr` and `len` are used to read strings by code, without locking. Strings that
//!   were added recently are read through `values` the first time, which updates `len`.
//!
//! - `values` refers to the current buffer, an `AppendOnlyVec<Utf8>` that stores
//!   values by code in a contiguous allocation. Writers reserve slots concurrently
//!   and publish them in order, keeping the readable entries contiguous.
//!   See `AppendOnlyVec` in `vec64`.
//!
//! - `next` refers to the same buffer, except while a full buffer is being
//!   replaced. See "Doubling the capacity" below.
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
//!    When every slot is in use, append it to a buffer of twice the size.
//! 6. Publish the value, add its code to the shard, release the lock and
//!    return the code. The value is published first because other threads read it
//!    as soon as they find the code.
//!
//! ## Doubling the capacity
//!
//! Buffers have a fixed capacity. When the current buffer is full, `next` is set to a
//! replacement with twice the capacity. One thread copies the strings to the first half,
//! while all threads can add new strings to the second half. The codes do not change, and
//! the replacement becomes the current buffer once the copy is complete.
//!
//! ```text
//! Current buffer, full (4,096)     Replacement (8,192)
//! [ 0 .................. 4095 ]    [ 0 ......... 4095 | 4096 ......... 8191 ]
//!              |                       ^ one thread       ^ new strings,
//!              +------- copied --------+ copies this        from every thread
//! ```
//!
//! - Strings are found by text or by code without waiting for the copy. Only codes past
//!   the end of the current buffer are read from `next`, as its first half may be
//!   incomplete.
//! - `values()` returns one list, and therefore waits for the copy.
//! - Threads that add strings only wait if the second half is full before the first is
//!   copied. The copying thread adds its own string and releases its shard first.
//! - Nothing can be added to a full buffer, which makes the copy complete.
//! - Only one thread replaces each buffer, as `next` is exchanged against the address of
//!   the full one. Replaced buffers are kept until the dictionary is dropped or edited,
//!   because other threads may still be reading them. This also prevents their addresses
//!   from being reused.
//!
//! The largest capacity is the number of codes that `T` can represent.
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
use std::hint::spin_loop;
use std::mem::{ManuallyDrop, offset_of};
use std::ops::DerefMut;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::ptr::{self, NonNull, copy_nonoverlapping, null_mut};
use std::sync::Arc;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicUsize};
use std::thread::{sleep, yield_now};
use std::time::Duration;

use ::vec64::{AppendOnlyVec, Vec64};

use self::mutex::UNLOCKED;
use self::sharded_index::{ShardGuard, ShardedIndex};
use crate::structs::utf8::{Utf8, Utf8s};
use crate::traits::type_unions::Integer;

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
/// check-and-insert step of a new string. The capacity doubles when the
/// dictionary is full, and `values()` waits while the strings are copied.
#[repr(C)]
pub struct Dictionary<T: Integer> {
    /// Code-indexed string array. Lock-free reads.
    ptr: AtomicPtr<Utf8>,
    /// Number of strings that can be read through `ptr`. Strings that were added
    /// recently are counted the first time that one of them is read.
    len: AtomicUsize,
    /// Reverse lookup, sharded.
    index: ShardedIndex<T>,
    /// Whether `index` must be rebuilt, or has been, because the strings were
    /// borrowed for editing: `NEVER_EDITED`, `NEEDS_REBUILD` or `REBUILT`.
    index_state: AtomicU32,
    /// Lock for rebuilding `index`. See `mutex.rs`.
    rebuild_lock: AtomicU32,
    /// The current buffer that `ptr` refers to, with every string from code 0.
    values: AtomicPtr<Values>,
    /// Same as `values`, except while a full buffer is being replaced. This is the
    /// replacement in that case, where the strings below its starting index may not be
    /// copied yet.
    next: AtomicPtr<Values>,
}

/// One buffer of strings. The strings belong to the dictionary, which drops them once.
#[repr(C)]
struct Values {
    strings: AppendOnlyVec<ManuallyDrop<Utf8>>,
    /// The buffer that this one replaced, or null.
    previous: *mut Values,
}

// Compile-time checks for the C-ABI compatible layout.
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<Arc<Dictionary<u32>>>() == 8);
    assert!(size_of::<Dictionary<u32>>() == 704);
    assert!(align_of::<Dictionary<u32>>() == 64);
    assert!(offset_of!(Dictionary<u32>, ptr) == 0);
    assert!(offset_of!(Dictionary<u32>, len) == 8);
    assert!(offset_of!(Dictionary<u32>, values) == 648);
    assert!(offset_of!(Dictionary<u32>, next) == 656);
    assert!(offset_of!(Dictionary<u32>, index) == 64);
    assert!(offset_of!(Dictionary<u32>, index_state) == 640);
    assert!(offset_of!(Dictionary<u32>, rebuild_lock) == 644);

    assert!(size_of::<Values>() == 704);
    assert!(align_of::<Values>() == 64);
    assert!(offset_of!(Values, strings) == 0);
    assert!(offset_of!(Values, previous) == 640);
};

impl Values {
    /// Appends a copy of `value`, which is not dropped. Returns its index, or `None` if
    /// the buffer is full.
    ///
    /// # Safety
    /// The caller must not use or drop `value` after an index is returned.
    #[inline]
    unsafe fn push(&self, value: &ManuallyDrop<Utf8>) -> Option<usize> {
        // SAFETY: only one of the copies is used, as the caller guarantees.
        self.strings.push(unsafe { ptr::read(value) })
    }

    /// Returns the strings as a list.
    ///
    /// # Safety
    /// Every string must have been written, including those that are copied from the
    /// previous buffer.
    #[inline]
    unsafe fn as_utf8s(&self) -> &Utf8s {
        // SAFETY: `ManuallyDrop<Utf8>` has the layout of `Utf8`.
        Utf8s::from_slice(unsafe { &*(ptr::from_ref(self.strings.as_slice()) as *const [Utf8]) })
    }
}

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
        if shard.find(|code| self.get(Integer::to_usize(code)).is_some_and(|v| v == s)).is_none() {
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
            for (i, s) in self.values().iter().enumerate() {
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

    /// Appends `value` to the current buffer, and returns its code. Returns `value` if the
    /// buffer is full.
    #[inline]
    fn push(&self, value: Utf8) -> Result<usize, Utf8> {
        let value = ManuallyDrop::new(value);
        // SAFETY: buffers are freed when the dictionary is dropped.
        unsafe { (*self.values.load(Acquire)).push(&value) }
            .ok_or_else(|| ManuallyDrop::into_inner(value))
    }

    /// Adds `value` and its code when the current buffer is full, by replacing the buffer.
    ///
    /// The shard is released before the strings are copied, which allows other threads to
    /// continue adding to it.
    #[cold]
    fn push_full(&self, value: Utf8, shard: ShardGuard<'_, T>) -> Result<T, DictionaryError> {
        let value = ManuallyDrop::new(value);
        let mut checks = 0;
        loop {
            let current = self.values.load(Acquire);
            // SAFETY: buffers are freed when the dictionary is dropped.
            if let Some(code) = unsafe { (*current).push(&value) } {
                let code = T::from_usize(code);
                shard.insert(code);
                return Ok(code);
            }
            let Some((next, started)) = self.replacement(current) else {
                drop(ManuallyDrop::into_inner(value));
                return Err(DictionaryError::Overflow);
            };
            // SAFETY: as above.
            if let Some(code) = unsafe { (*next).push(&value) } {
                let code = T::from_usize(code);
                shard.insert(code);
                if started {
                    self.finish_switch(next);
                }
                return Ok(code);
            }
            // The second half is full as well. Finish the switch, or wait for the thread
            // that started it.
            if started {
                self.finish_switch(next);
            }
            while self.values.load(Acquire) == current {
                back_off(&mut checks);
            }
        }
    }

    /// Returns the replacement of the full buffer `current`, and whether this call started
    /// the switch. Returns `None` if `current` has room for every code of `T`.
    #[cold]
    fn replacement(&self, current: *mut Values) -> Option<(*mut Values, bool)> {
        let next = self.next.load(Acquire);
        if next != current {
            return Some((next, false));
        }
        // SAFETY: buffers are freed when the dictionary is dropped.
        let cap = unsafe { (*current).strings.capacity() };
        if cap >= max_codes::<T>() {
            return None;
        }
        let larger = cap.saturating_mul(2).clamp(1, max_codes::<T>());
        let new = Box::into_raw(Box::new(Values {
            // SAFETY: `finish_switch` writes the slots below `cap` before `values` refers
            // to them, and `get` does not read them from `next`.
            strings: unsafe { AppendOnlyVec::new_at(larger, cap) },
            previous: current,
        }));
        match self.next.compare_exchange(current, new, AcqRel, Acquire) {
            Ok(_) => Some((new, true)),
            Err(other) => {
                // SAFETY: `new` was not shared with other threads.
                drop(unsafe { Box::from_raw(new) });
                Some((other, false))
            }
        }
    }

    /// Copies the strings of the full buffer into the first half of `new`, and makes `new`
    /// the current buffer. Called by the one thread that set `next`.
    #[cold]
    fn finish_switch(&self, new: *mut Values) {
        // SAFETY: buffers are freed when the dictionary is dropped. Replacements always
        // have a previous buffer.
        let (from, to) = unsafe { (&(*(*new).previous).strings, &(*new).strings) };
        let cap = from.capacity();
        // Every slot of `current` is reserved. Wait for the threads that are writing
        // theirs.
        let mut checks = 0;
        while from.count() < cap {
            back_off(&mut checks);
        }
        // SAFETY: all `cap` slots of `from` are initialised, and no thread writes to them
        // again. `push` only writes to slots of `to` from `cap` upwards.
        unsafe { copy_nonoverlapping(from.slots_ptr(), to.slots_ptr(), cap) };
        // `ptr` is set first, as `len` can include later strings once `values` is set.
        self.ptr.store(to.slots_ptr().cast(), Release);
        self.values.store(new, Release);
    }

    /// Returns the string of `code`.
    #[inline]
    pub(crate) fn get(&self, code: usize) -> Option<&Utf8> {
        if code < self.len.load(Acquire) {
            // SAFETY: `len` strings are initialised in the buffer that `ptr` referred to
            // when `len` was set, and in every later one. Buffers are freed when the
            // dictionary is dropped. The pointer is never null, and stating this removes a
            // check in the callers.
            return Some(unsafe {
                NonNull::new_unchecked(self.ptr.load(Acquire)).add(code).as_ref()
            });
        }
        self.get_recent(code)
    }

    /// Reads a string that `len` does not include yet, and updates `len`.
    #[cold]
    fn get_recent(&self, code: usize) -> Option<&Utf8> {
        loop {
            let current = self.values.load(Acquire);
            // SAFETY: buffers are freed when the dictionary is dropped.
            let strings = unsafe { (*current).strings.as_slice() };
            if let Some(value) = strings.get(code) {
                // Another thread can store a lower count. Reads that it excludes come here.
                self.len.store(strings.len(), Release);
                return Some(value);
            }
            let next = self.next.load(Acquire);
            if next == current {
                // There is no switch, and no such code.
                return None;
            }
            // SAFETY: as above. Replacements always have a previous buffer.
            let (next, start) =
                unsafe { (&(*next).strings, (*(*next).previous).strings.capacity()) };
            if code >= start {
                return next.get(code).map(|value| &**value);
            }
            // SAFETY: as above.
            if code < unsafe { (*current).strings.capacity() } {
                // The slot is reserved, and not written yet.
                return None;
            }
            // Another switch has started since `current` was loaded. Look again.
        }
    }
}

impl<T: Integer> Drop for Dictionary<T> {
    fn drop(&mut self) {
        // No switch is in progress, because it runs inside `add_cat(&self)`.
        let mut values = *self.values.get_mut();
        // SAFETY: the current buffer contains every string, and earlier buffers contain
        // copies of the same ones. No references remain.
        unsafe {
            for value in (*values).strings.as_mut_slice() {
                ManuallyDrop::drop(value);
            }
            while !values.is_null() {
                let buffer = Box::from_raw(values);
                values = buffer.previous;
            }
        }
    }
}

/// Pauses between checks of a condition. The first ones spin, later ones yield, and the
/// rest sleep briefly.
#[cold]
fn back_off(checks: &mut u32) {
    if *checks < 100 {
        spin_loop();
    } else if *checks < 200 || cfg!(target_family = "wasm") {
        // Browser main threads do not support blocking sleep.
        yield_now();
    } else {
        sleep(Duration::from_micros(50));
    }
    *checks = checks.saturating_add(1);
}

impl<T: Integer> Dictionary<T> {
    /// Empty dictionary in a fresh sharing group.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }
    
    /// Creates an empty dictionary in a new sharing group with capacity for
    /// `cap` values.
    ///
    /// Consider this when the dictionary is expected to exceed the default
    /// capacity of 4,096 values for `u16`, `u32` and `u64` codes, such as a
    /// dictionary shared across batches containing millions of distinct values.
    ///
    /// The capacity doubles when the dictionary is full, for every array that
    /// shares it. `add_cat` returns `DictionaryError::Overflow` when all codes of
    /// `T` are in use.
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
        let values = Box::into_raw(Box::new(Values {
            strings: AppendOnlyVec::with_capacity(cap),
            previous: null_mut(),
        }));
        // SAFETY: the buffer was allocated above.
        let strings = unsafe { (*values).strings.slots_ptr() };
        Self {
            ptr: AtomicPtr::new(strings.cast()),
            len: AtomicUsize::new(0),
            values: AtomicPtr::new(values),
            next: AtomicPtr::new(values),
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
        let cap = values.len().max(max_cap::<T>()).min(max_codes::<T>());
        let d = Self::with_capacity(cap);
        for s in values {
            let index = &d.index;
            let hash = index.hash_one(&s);
            // One lookup is sufficient, as no other thread has access to `d` yet.
            if index
                .find(hash, |code| d.get(Integer::to_usize(code)).is_some_and(|v| *v == s))
                .is_some()
            {
                continue;
            }
            let shard = index.lock(hash);
            let idx = d.push(s.into()).unwrap_or_else(|_| {
                panic!(
                    "Dictionary input has more unique values than the capacity of {} ({})",
                    std::any::type_name::<T>(),
                    cap
                )
            });
            shard.insert(T::from_usize(idx));
        }
        d
    }

    /// Borrow the published prefix of the value array as a slice.
    /// Lock-free, except that it waits while another thread copies the values into a
    /// larger buffer; indexing returns a string, which derefs to `&str`
    /// for the lifetime of `&self`. Concurrent pushes may publish
    /// additional slots after this call returns; those are visible to
    /// subsequent invocations.
    #[inline]
    pub fn values(&self) -> &Utf8s {
        let mut checks = 0;
        loop {
            let current = self.values.load(Acquire);
            if self.next.load(Acquire) == current {
                // SAFETY: buffers are freed when the dictionary is dropped, and every
                // string is in the current one.
                return unsafe { (*current).as_utf8s() };
            }
            back_off(&mut checks);
        }
    }

    /// Number of entries currently visible to readers.
    #[inline]
    pub fn len(&self) -> usize {
        self.values().len()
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
        let eq = |code: T| self.get(Integer::to_usize(code)).is_some_and(|v| v == s);
        let find = || index.find(hash, eq);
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
        let eq = |code: T| self.get(Integer::to_usize(code)).is_some_and(|v| v == value);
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
        match self.push(value.into()) {
            Ok(idx) => {
                let code = T::from_usize(idx);
                // Record the code after publishing the string, as other threads read it
                // once they find the code.
                shard.insert(code);
                Ok(code)
            }
            Err(value) => self.push_full(value, shard),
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
    ///
    /// # Errors
    /// Returns `DictionaryError::Overflow` if the values exceed the capacity of `T`.
    /// The chunk then keeps its own dictionary.
    pub fn add_remap_cat(
        self: &Arc<Self>,
        cat: &mut crate::CategoricalArray<T>,
    ) -> Result<(), DictionaryError> {
        if cat.dictionary.shares_with(self) {
            return Ok(());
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
        let a = self.values();
        let b = other.values();
        if a.len() > b.len() {
            return false;
        }
        for (i, s) in a.iter().enumerate() {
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
        // SAFETY: buffers are freed when the dictionary is dropped.
        let cap = unsafe { (*self.values.load(Acquire)).strings.capacity() };
        let fresh = Dictionary::<T>::with_capacity(cap.max(max_cap::<T>()));
        for s in self.values().iter() {
            let idx = fresh.push(s.clone_utf8()).expect("the capacity is the same");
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
            // SAFETY: buffers are freed when the dictionary is dropped, and nothing else
            // is using them.
            let values = unsafe { &mut **dictionary.values.get_mut() };
            // Free the earlier buffers, as their strings refer to text that edits can
            // free.
            while !values.previous.is_null() {
                // SAFETY: as above.
                let buffer = unsafe { Box::from_raw(values.previous) };
                values.previous = buffer.previous;
            }
            // SAFETY: `ManuallyDrop<Utf8>` has the layout of `Utf8`.
            Utf8::strings_mut(unsafe {
                &mut *(ptr::from_mut(values.strings.as_mut_slice()) as *mut [Utf8])
            })
        })
    }
}

impl<T: Integer> PartialEq for Dictionary<T> {
    fn eq(&self, other: &Self) -> bool {
        if ptr::eq(self, other) {
            return true;
        }
        let a = self.values();
        let b = other.values();
        if a.len() != b.len() {
            return false;
        }
        for (i, s) in a.iter().enumerate() {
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
            .field("len", &self.len())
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

/// Starting capacity used by `Dictionary::default()`. `u8` receives its
/// natural cap, and wider types receive `1 << 12` (4 096) entries, which
/// is about 100 KB. The capacity doubles when the dictionary is full.
///
/// `u8 -> 256`, `u16/u32/u64 -> 4 096`.
const DEFAULT_WIDE_CAP: usize = 1 << 12;

/// Number of codes that `T` can represent.
#[inline]
fn max_codes<T: Integer>() -> usize {
    T::max_value().to_usize().saturating_add(1)
}

#[inline]
fn max_cap<T: Integer>() -> usize {
    let type_max = max_codes::<T>();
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
    /// Returns `DictionaryError::Overflow` if the values exceed the capacity of the
    /// index type. The array then keeps its own dictionary.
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
    /// Returns `DictionaryError::Overflow` if the values exceed the capacity of the
    /// index type. `incoming` then keeps its own dictionary, and can still be read.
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
    /// Returns `DictionaryError::Overflow` if the values exceed the capacity of the
    /// index type. Arrays that do not fit keep their own dictionary, and can still be
    /// read. The others are merged.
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
        cat.null_mask = Some(mask);
        shared.add_remap_cat(&mut cat).unwrap();
        assert_eq!(shared.len(), 2);
        assert_eq!(cat.get_str(0), Some("y"));
        assert_eq!(cat.get_str(1), None);
    }

    // Dictionaries sized past the default cap holds every value, keep each
    // value's code, and double their capacity once it is reached.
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
        assert_eq!(d.add_cat("one more"), Ok(n as u32));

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
        small.detach_to_owned();
        assert_eq!(small.add_cat("b"), Ok(1));
        assert_eq!(capacity(&small), DEFAULT_WIDE_CAP);
    }

    fn capacity<T: Integer>(d: &Dictionary<T>) -> usize {
        // SAFETY: buffers are freed when the dictionary is dropped.
        unsafe { (*d.values.load(Acquire)).strings.capacity() }
    }

    // Arrays that share the dictionary see the new strings, and lists from before remain
    // readable.
    #[test]
    fn full_dictionaries_double_their_capacity() {
        let d: Arc<Dictionary<u32>> = Arc::new(Dictionary::with_capacity(2));
        let all = ["Perth", "Sydney", "Hobart", "Darwin", "Cairns"];
        assert_eq!((d.add_cat(all[0]), d.add_cat(all[1])), (Ok(0), Ok(1)));
        let array = categorical(&[4, 0, 2], &d);
        let before = d.values();
        assert_eq!(capacity(&d), 2);
        for (code, city) in all.iter().enumerate().skip(2) {
            assert_eq!(d.add_cat(city), Ok(code as u32));
        }
        assert_eq!(capacity(&d), 8);
        assert_eq!(d.values(), &all);
        assert_eq!(before, &all[..2]);
        assert!(all.iter().enumerate().all(|(i, city)| d.lookup(city) == Some(i as u32)));
        assert_eq!(array.iter_str().collect::<Vec<_>>(), ["Cairns", "Perth", "Hobart"]);

        let empty: Dictionary<u32> = Dictionary::with_capacity(0);
        assert_eq!(empty.add_cat("Perth"), Ok(0));
        assert_eq!(empty.values(), &["Perth"]);
    }

    #[test]
    fn growing_stops_at_the_code_width() {
        let d: Dictionary<u8> = Dictionary::with_capacity(3);
        for i in 0..256 {
            assert_eq!(d.add_cat(&i.to_string()), Ok(i as u8));
        }
        assert_eq!(d.add_cat("256"), Err(DictionaryError::Overflow));
        assert_eq!(d.add_cat("255"), Ok(255));
        assert_eq!((d.len(), capacity(&d)), (256, 256));
    }

    #[test]
    fn from_values_has_room_for_every_value() {
        let n = 2 * DEFAULT_WIDE_CAP + 1;
        let d: Dictionary<u32> = (0..n).map(|i| i.to_string()).collect();
        assert_eq!((d.len(), capacity(&d)), (n, n));
        assert_eq!(d.lookup(&(n - 1).to_string()), Some(n as u32 - 1));
    }

    // Earlier buffers refer to the text that an edit replaces. They are freed first.
    #[test]
    fn strings_can_be_edited_between_switches() {
        let mut d: Arc<Dictionary<u32>> = Arc::new(Dictionary::with_capacity(1));
        for i in 0..5 {
            d.add_cat(&format!("value {i}")).unwrap();
        }
        for mut value in d.try_values_iter_mut().unwrap() {
            value.push_str(", with more text");
        }
        for i in 5..20 {
            assert_eq!(d.add_cat(&format!("value {i}")), Ok(i));
        }
        edit(&mut d, 0, "price");
        assert_eq!(d.lookup("price"), Some(0));
        assert_eq!(d.lookup("value 4, with more text"), Some(4));
        assert_eq!(d.lookup("value 19"), Some(19));
        assert_eq!(d.len(), 20);
    }

    // Stop between setting `next` and copying the strings. Only the whole list, and strings
    // that fit in neither buffer, wait for the copy. The results are compared once nothing
    // waits, which lets the test end if it fails.
    #[test]
    fn strings_are_read_and_added_during_a_switch() {
        use std::thread;

        let d: Dictionary<u32> = Dictionary::with_capacity(2);
        d.add_cat("Perth").unwrap();
        d.add_cat("Sydney").unwrap();
        let current = d.values.load(Acquire);
        let new = Box::into_raw(Box::new(Values {
            // SAFETY: `finish_switch` is called below.
            strings: unsafe { AppendOnlyVec::new_at(4, 2) },
            previous: current,
        }));
        d.next.store(new, Release);

        let added = [d.add_cat("Hobart"), d.add_cat("Darwin"), d.add_cat("Perth")];
        let found = ["Perth", "Darwin", "Cairns"].map(|city| d.lookup(city));
        let read = [0, 1, 2, 3, 4].map(|code| d.get(code).map(|city| city.to_string()));
        let (waiting, last, len) = thread::scope(|scope| {
            let last = scope.spawn(|| d.add_cat("Cairns"));
            let list = scope.spawn(|| d.values().len());
            sleep(Duration::from_millis(20));
            let waiting = !last.is_finished() && !list.is_finished();
            d.finish_switch(new);
            (waiting, last.join().unwrap(), list.join().unwrap())
        });
        assert_eq!(added, [Ok(2), Ok(3), Ok(0)]);
        assert_eq!(found, [Some(0), Some(3), None]);
        let read = read.each_ref().map(|city| city.as_deref());
        assert_eq!(read, [Some("Perth"), Some("Sydney"), Some("Hobart"), Some("Darwin"), None]);
        assert!(waiting);
        assert_eq!(last, Ok(4));
        assert!((4..=5).contains(&len));
        assert_eq!(d.values(), &["Perth", "Sydney", "Hobart", "Darwin", "Cairns"]);
    }

    // Stop a thread that found the buffer full, until others have replaced it.
    #[test]
    fn full_buffers_are_replaced_once() {
        use std::sync::Barrier;
        use std::thread;

        for count in [3, 20] {
            let d: Dictionary<u32> = Dictionary::with_capacity(2);
            d.add_cat("value 0").unwrap();
            d.add_cat("value 1").unwrap();
            let (stopped, replaced) = (Barrier::new(2), Barrier::new(2));
            let (rejected, current, next) = thread::scope(|scope| {
                let thread = scope.spawn(|| {
                    let current = d.values.load(Acquire);
                    let value = ManuallyDrop::new(Utf8::from(""));
                    // SAFETY: the buffer is allocated, and empty text does not allocate.
                    let rejected = unsafe { (*current).push(&value).is_none() };
                    stopped.wait();
                    replaced.wait();
                    let (next, _) = d.replacement(current).unwrap();
                    (rejected, current as usize, next as usize)
                });
                stopped.wait();
                let added = (2..count).all(|i| d.add_cat(&format!("value {i}")) == Ok(i));
                replaced.wait();
                assert!(added);
                thread.join().unwrap()
            });
            assert!(rejected);
            assert_eq!(next, d.values.load(Acquire) as usize);
            assert_eq!(next, d.next.load(Acquire) as usize);
            // The same applies to a thread that stops right before the exchange.
            let current = current as *mut Values;
            assert!(d.next.compare_exchange(current, null_mut(), AcqRel, Acquire).is_err());
            assert_eq!(d.add_cat("one more"), Ok(count));
            assert!((0..count).all(|i| d.lookup(&format!("value {i}")) == Some(i)));
        }
    }

    // Threads add their own strings and the same ones, and read all of them by code, by
    // text and as a list. No thread waits for another, which lets the test end if one fails.
    #[test]
    fn threads_add_and_read_while_the_dictionary_grows() {
        use std::sync::Barrier;
        use std::thread;

        let (rounds, threads, each) = if cfg!(miri) { (2, 3, 12) } else { (200, 8, 300) };
        for round in 0..rounds {
            let d: Arc<Dictionary<u32>> = Arc::new(Dictionary::with_capacity(round % 5));
            let start = Barrier::new(threads);
            thread::scope(|scope| {
                for t in 0..threads {
                    let (d, start) = (&d, &start);
                    scope.spawn(move || {
                        let mut array = categorical(&[], d);
                        start.wait();
                        let first = d.values();
                        let first_strings = first.to_vec();
                        for i in 0..each {
                            let own = format!("thread {t} value {i}");
                            let shared = format!("value {i}");
                            for value in [&own, &shared] {
                                let code = array.push_str(value);
                                assert_eq!(d.get(code as usize).unwrap(), value);
                                assert_eq!(d.lookup(value), Some(code));
                                assert_eq!(d.add_cat(value), Ok(code));
                                assert_eq!(array.get_str(array.len() - 1), Some(value.as_str()));
                            }
                            if i % 4 == 0 {
                                let code = array.indices()[i] as usize;
                                assert_eq!(array.unique_values()[code], *array.get_str(i).unwrap());
                            }
                            // Strings of other threads are complete as soon as they are found.
                            let other = format!("thread {} value {i}", (t + 1) % threads);
                            if let Some(code) = d.lookup(&other) {
                                assert_eq!(d.get(code as usize).unwrap(), &other);
                            }
                        }
                        assert_eq!(first, &first_strings);
                        for (i, value) in array.iter_str().enumerate() {
                            let expected = match i % 2 {
                                0 => format!("thread {t} value {}", i / 2),
                                _ => format!("value {}", i / 2),
                            };
                            assert_eq!(value, expected);
                        }
                    });
                }
            });
            assert_eq!(d.len(), threads * each + each);
            for (code, value) in d.values().iter().enumerate() {
                assert_eq!(d.lookup(value), Some(code as u32));
            }
        }
    }

    // Threads use up every code, starting from a small capacity.
    #[test]
    fn threads_fill_a_growing_dictionary_to_the_code_width() {
        use std::thread;

        let (threads, each) = if cfg!(miri) { (3, 100) } else { (8, 100) };
        let d: Dictionary<u8> = Dictionary::with_capacity(1);
        let add = |t| (0..each).filter(|i| d.add_cat(&format!("{t} {i}")).is_ok()).count();
        let added: usize = thread::scope(|scope| {
            let add = &add;
            let threads: Vec<_> = (0..threads).map(|t| scope.spawn(move || add(t))).collect();
            threads.into_iter().map(|thread| thread.join().unwrap()).sum()
        });
        assert_eq!((added, d.len()), (256, 256));
        assert!((0..256).all(|code| d.lookup(&d.values()[code]) == Some(code as u8)));
    }

    // The values of the first array stay readable when the other ones do not fit.
    #[test]
    fn add_remap_cat_returns_an_error_beyond_the_code_width() {
        let shared: Arc<Dictionary<u8>> = Arc::new((0..200).map(|i| i.to_string()).collect());
        let values: Vec<String> = (200..300).map(|i| i.to_string()).collect();
        let mut cat = crate::CategoricalArray::<u8>::from_values(values.iter().map(|s| s.as_str()));
        assert_eq!(shared.add_remap_cat(&mut cat), Err(DictionaryError::Overflow));
        assert!(!cat.dictionary.shares_with(&shared));
        assert!(cat.iter_str().eq(values.iter().map(|s| s.as_str())));
        assert!((0..200).all(|i| shared.values()[i] == i.to_string()));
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
