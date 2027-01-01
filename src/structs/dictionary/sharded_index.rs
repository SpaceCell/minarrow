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

//! # Sharded index
//!
//! Finds the code of a string in a [`Dictionary`](super::Dictionary), with a C-ABI
//! compatible layout.
//!
//! ## Structure
//! - `sharded_index.rs`: the index, its 64 shards, and the guard of a locked shard
//! - `slots.rs`: the hash tables that the shards search
//! - `hash.rs`: the string hash and its seeds
//! - `mutex.rs`: the lock of a shard
//! - `futex.rs`: puts waiting threads to sleep, and wakes them
//!
//! ## Context
//! The dictionary stores its strings by code. The index stores the codes, and
//! reads a string through the dictionary to compare it. The hash of a string selects
//! its shard, which lets threads use different shards at the same time.
//!
//! The lock is held from the lookup until the code of a new string is recorded.
//! Threads that add the same string therefore receive the same code.
//!
//! ## Small dictionaries
//! The shards are allocated with the index, and have room for 3 strings each before
//! they allocate arrays of their own. Indexes without shards are valid as well. They
//! store up to 16 strings in the index itself, with one lock, and allocate the shards
//! when there are more.
//!
//! ## Memory
//! The memory comes from the global allocator.

use std::array;
use std::cell::UnsafeCell;
use std::marker::PhantomData;
use std::mem::offset_of;
use std::ptr::{from_ref, null_mut};
use std::sync::atomic::Ordering::{Acquire, Release};
use std::sync::atomic::{AtomicPtr, AtomicU32};

use super::hash::RandomState;
use super::mutex::{self, MutexGuard, UNLOCKED};
use super::slots::{AtomicWord, FIRST_LOG2, HAS_NARROW, SLOTS_ALIGN, Slots, insert};
use crate::traits::type_unions::Integer;

/// Number of low hash bits that select the shard.
pub(super) const SHARD_BITS: u32 = 6;

/// Number of shards in the reverse string-to-code index. 64 means
/// distinct novel strings spread cheaply across the index without
/// serialising on a single mutex.
const N_INDEX_SHARDS: usize = 1 << SHARD_BITS;

/// Number of strings that an index without shards has room for.
const SMALL_STRINGS: usize = 16;

/// Base 2 logarithm of the number of slots for those strings. At least half of
/// them are empty.
const SMALL_LOG2: usize = 5;

/// Position of a hash's shard.
#[inline(always)]
fn shard_of(hash: u64) -> usize {
    (hash as usize) & (N_INDEX_SHARDS - 1)
}

/// Slots of an index without shards, with two words each.
#[repr(C, align(64))]
struct SmallSlots([AtomicWord; 2 << SMALL_LOG2]);

/// First array of a shard, with one word for each slot.
#[repr(C, align(32))]
struct FirstSlots([AtomicWord; 1 << FIRST_LOG2]);

// Compile-time checks for the C-ABI compatible layout.
const _: () = {
    assert!(size_of::<SmallSlots>() == 64 * size_of::<AtomicWord>());
    assert!(align_of::<SmallSlots>() == 64);
    assert!(size_of::<FirstSlots>() == 32);
    assert!(align_of::<FirstSlots>() == 32);

    // The arrays store their size in the low bits of their address.
    assert!(align_of::<SmallSlots>() >= SLOTS_ALIGN);
    assert!(align_of::<FirstSlots>() >= SLOTS_ALIGN);
};

/// Lock of one shard, the number of its entries, and its first slots.
///
/// Shards start on separate cache lines, which keeps threads that use different
/// shards from slowing each other down.
#[repr(C, align(64))]
struct Shard {
    /// State of the lock. See [`mutex`].
    lock: AtomicU32,
    /// Number of entries in the shard's current array of narrow slots.
    items: UnsafeCell<u32>,
    /// Number of entries in the shard's current array of wide slots.
    wide_items: UnsafeCell<u32>,
    /// Current array of wide slots, as [`Slots`]. Null until it is needed.
    wide: AtomicPtr<AtomicWord>,
    first: FirstSlots,
}

// Compile-time checks for the C-ABI compatible layout.
const _: () = {
    assert!(size_of::<Shard>() == 64);
    assert!(align_of::<Shard>() == 64);
    assert!(offset_of!(Shard, lock) == 0);
    assert!(offset_of!(Shard, items) == 4);
    assert!(offset_of!(Shard, wide_items) == 8);
    assert!(offset_of!(Shard, wide) == 8 + size_of::<usize>());
    assert!(offset_of!(Shard, first) == 32);
};

/// The shards of an index, in one allocation.
#[repr(C)]
struct Shards {
    shards: [Shard; N_INDEX_SHARDS],
    /// Current array of narrow slots of each shard, as [`Slots`].
    slots: [AtomicPtr<AtomicWord>; N_INDEX_SHARDS],
}

// Compile-time checks for the C-ABI compatible layout.
const _: () = {
    let word = size_of::<usize>();
    assert!(size_of::<Shards>() == N_INDEX_SHARDS * (64 + word));
    assert!(align_of::<Shards>() == 64);
    assert!(offset_of!(Shards, shards) == 0);
    assert!(offset_of!(Shards, slots) == N_INDEX_SHARDS * 64);
};

impl Shards {
    /// Allocates empty shards. `Box::from_raw` frees them.
    fn create() -> *mut Self {
        let shards = Box::into_raw(Box::<Self>::new_uninit()).cast::<Self>();
        // SAFETY: the allocation is valid for writes, and every field is written.
        // The pointers to the first slots derive from the allocation.
        unsafe {
            let first = (&raw mut (*shards).shards).cast::<Shard>();
            for i in 0..N_INDEX_SHARDS {
                first.add(i).write(Shard {
                    lock: AtomicU32::new(UNLOCKED),
                    items: UnsafeCell::new(0),
                    wide_items: UnsafeCell::new(0),
                    wide: AtomicPtr::new(null_mut()),
                    first: FirstSlots(array::from_fn(|_| AtomicWord::new(0))),
                });
            }
            (&raw mut (*shards).slots).write(array::from_fn(|i| {
                let start = (&raw mut (*first.add(i)).first).cast();
                AtomicPtr::new(Slots::<false>::from_start(start, FIRST_LOG2).into_ptr())
            }));
        }
        shards
    }

    /// Code for the string with this hash, if present.
    ///
    /// # Safety
    /// The current thread must hold the lock of the shard for `hash`.
    #[inline(always)]
    unsafe fn find<T: Integer>(
        &self,
        hash: u64,
        eq: &mut impl FnMut(u64) -> bool,
    ) -> Option<u64> {
        let shard = shard_of(hash);
        // SAFETY: the arrays are only freed with the shards.
        unsafe {
            if HAS_NARROW {
                let code = Slots::<false>::current(&self.slots[shard]).find(hash, eq);
                if code.is_some() || size_of::<T>() <= size_of::<u32>() {
                    return code;
                }
            }
            Slots::<true>::current(&self.shards[shard].wide).find(hash, eq)
        }
    }

    /// Number of narrow slots that `find` checks to reach an entry.
    ///
    /// # Safety
    /// The shards must not be freed during the call, and must contain the entry.
    #[cfg(test)]
    unsafe fn slots_checked(&self, hash: u64, code: u64) -> usize {
        // SAFETY: the caller guarantees the same.
        unsafe { Slots::<false>::current(&self.slots[shard_of(hash)]).slots_checked(hash, code) }
    }

    /// Records a code in the shard for `hash`.
    ///
    /// # Safety
    /// The current thread must hold the lock of the shard, or have the only access to
    /// the shards.
    #[inline(always)]
    unsafe fn insert(&self, hash: u64, code: u64) {
        let i = shard_of(hash);
        let shard = &self.shards[i];
        // SAFETY: the caller guarantees the same.
        unsafe {
            if HAS_NARROW && code <= u32::MAX as u64 {
                insert::<false>(&self.slots[i], &shard.items, hash, code);
            } else {
                insert::<true>(&shard.wide, &shard.wide_items, hash, code);
            }
        }
    }
}

/// Sharded reverse index. Each shard holds the codes of its strings under a
/// mutex, selected via the low bits of the hash so contention is spread
/// across shards rather than serialising on a single mutex.
#[repr(C, align(64))]
pub(super) struct ShardedIndex<T: Integer> {
    hasher: RandomState,
    /// Allocated by `Box`. Null for an index without shards, which stores its strings
    /// in `small`.
    shards: AtomicPtr<Shards>,
    /// Lock for adding strings while `shards` is null. See [`mutex`].
    small_lock: AtomicU32,
    /// Number of entries in `small`.
    small_items: UnsafeCell<u32>,
    /// Slots that are used while `shards` is null, for up to `SMALL_STRINGS` strings.
    small: SmallSlots,
    codes: PhantomData<T>,
}

// Compile-time checks for the C-ABI compatible layout.
const _: () = {
    let word = size_of::<usize>();
    assert!(align_of::<ShardedIndex<u32>>() == 64);
    assert!(offset_of!(ShardedIndex<u32>, hasher) == 0);
    assert!(offset_of!(ShardedIndex<u32>, shards) == 32);
    assert!(offset_of!(ShardedIndex<u32>, small_lock) == 32 + word);
    assert!(offset_of!(ShardedIndex<u32>, small_items) == 36 + word);
    assert!(offset_of!(ShardedIndex<u32>, small) == 64);
    assert!(size_of::<ShardedIndex<u32>>() == 64 + size_of::<SmallSlots>());
};

// SAFETY: slots are written through atomics, and `small_items` while its lock is
// held. The index owns its memory, and its codes can move between threads.
unsafe impl<T: Integer + Send> Send for ShardedIndex<T> {}
unsafe impl<T: Integer + Send> Sync for ShardedIndex<T> {}

impl<T: Integer> Default for ShardedIndex<T> {
    fn default() -> Self {
        Self {
            hasher: RandomState::new(),
            shards: AtomicPtr::new(Shards::create()),
            small_lock: AtomicU32::new(UNLOCKED),
            small_items: UnsafeCell::new(0),
            small: SmallSlots(array::from_fn(|_| AtomicWord::new(0))),
            codes: PhantomData,
        }
    }
}

impl<T: Integer> ShardedIndex<T> {
    /// The shards, or `None` for an index without them.
    #[inline(always)]
    fn shards(&self) -> Option<&Shards> {
        // SAFETY: shards are complete before they are stored, and are not freed
        // until the index is dropped. `Acquire` pairs with the store in
        // `create_shards`.
        unsafe { self.shards.load(Acquire).as_ref() }
    }

    /// The array that is used while there are no shards.
    #[inline(always)]
    fn small(&self) -> Slots<true> {
        Slots::from_start(from_ref(&self.small).cast_mut().cast(), SMALL_LOG2)
    }

    /// Calculates the hash of `s`, which selects both its shard and its place in
    /// the shard's slots.
    #[inline(always)]
    pub(super) fn hash_one(&self, s: &str) -> u64 {
        self.hasher.hash_one(s)
    }

    /// Locks the shard for `hash`, and returns a guard that finds and adds strings with
    /// that hash. The lock is released when the guard is dropped, including after a
    /// panic.
    ///
    /// While another thread holds the lock, this spins briefly and then sleeps
    /// until the lock is released.
    #[inline]
    pub(super) fn lock(&self, hash: u64) -> ShardGuard<'_, T> {
        let shards = match self.shards() {
            Some(shards) => shards,
            None => {
                let lock = mutex::lock(&self.small_lock);
                // Another thread may have allocated the shards before this one acquired
                // the lock.
                match self.shards() {
                    Some(shards) => shards,
                    None => return ShardGuard { index: self, hash, shards: None, _lock: lock },
                }
            }
        };
        let lock = mutex::lock(&shards.shards[shard_of(hash)].lock);
        ShardGuard { index: self, hash, shards: Some(shards), _lock: lock }
    }

    /// Allocates the shards, and copies the entries of `small` and a new entry to
    /// them.
    ///
    /// # Safety
    /// The caller must hold `small_lock`, and `shards` must be null.
    #[cold]
    #[inline(never)]
    unsafe fn create_shards(&self, hash: u64, code: u64) {
        let shards = Shards::create();
        // SAFETY: other threads do not see the shards until they are stored, and
        // the lock prevents changes to `small`.
        unsafe {
            self.small().for_each_hash(|hash, code| (*shards).insert(hash, code));
            (*shards).insert(hash, code);
        }
        self.shards.store(shards, Release);
    }
}

impl<T: Integer> Drop for ShardedIndex<T> {
    fn drop(&mut self) {
        let shards = *self.shards.get_mut();
        if shards.is_null() {
            return;
        }
        // SAFETY: `&mut self` provides exclusive access, and neither the arrays
        // nor the shards are used again. The arrays are freed before the shards
        // that refer to them, which were allocated by `Box`.
        unsafe {
            for i in 0..N_INDEX_SHARDS {
                Slots::<false>::current(&(*shards).slots[i]).free();
                Slots::<true>::current(&(*shards).shards[i].wide).free();
            }
            drop(Box::from_raw(shards));
        }
    }
}

/// Exclusive access to the locked shard of one hash. Dropping it releases the lock.
pub(super) struct ShardGuard<'a, T: Integer> {
    index: &'a ShardedIndex<T>,
    hash: u64,
    /// `None` for an index without shards, which is locked through `small_lock`.
    shards: Option<&'a Shards>,
    _lock: MutexGuard<'a>,
}

impl<T: Integer> ShardGuard<'_, T> {
    /// Code for the string with this guard's hash, if present.
    ///
    /// `eq` receives the code of each entry with a matching hash, and returns
    /// true if that code's string is the one being looked up.
    #[inline]
    pub(super) fn find(&self, mut eq: impl FnMut(T) -> bool) -> Option<T> {
        let mut eq = |code: u64| eq(T::from_usize(code as usize));
        // SAFETY: the lock is held, and the slots are not freed until the index is
        // dropped.
        let code = unsafe {
            match self.shards {
                Some(shards) => shards.find::<T>(self.hash, &mut eq),
                None => self.index.small().find(self.hash, &mut eq),
            }
        };
        code.map(|code| T::from_usize(code as usize))
    }

    /// Records the code of the string, which is not in the shard yet, and
    /// releases the lock. The string must be published before this call.
    #[inline]
    pub(super) fn insert(self, code: T) {
        let code = Integer::to_usize(code) as u64;
        // SAFETY: the lock is held. It is the lock of the hash's shard, or
        // `small_lock` if there are no shards.
        unsafe {
            if let Some(shards) = self.shards {
                shards.insert(self.hash, code);
                return;
            }
            let items = self.index.small_items.get();
            if (*items as usize) < SMALL_STRINGS {
                self.index.small().write(self.hash, code);
                *items += 1;
            } else {
                self.index.create_shards(self.hash, code);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::mem::replace;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::ptr::null_mut;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
    use std::thread::{self, sleep};
    use std::time::Duration;

    use super::super::append_only_vec::AppendOnlyVec;
    use super::super::futex;
    use super::super::mutex::{CONTENDED, LOCKED, UNLOCKED};
    use super::{SMALL_STRINGS, ShardedIndex};
    use crate::traits::type_unions::Integer;

    /// Creates an index without shards.
    fn without_shards() -> ShardedIndex<u32> {
        let mut index = ShardedIndex::default();
        let shards = replace(index.shards.get_mut(), null_mut());
        // SAFETY: the shards were allocated by `Box`, and nothing else refers to them.
        drop(unsafe { Box::from_raw(shards) });
        index
    }

    /// Finds the code that `eq` accepts, or adds the one that `push` returns.
    fn add(
        index: &ShardedIndex<u32>,
        hash: u64,
        eq: impl FnMut(u32) -> bool,
        push: impl FnOnce() -> u32,
    ) -> u32 {
        let shard = index.lock(hash);
        if let Some(code) = shard.find(eq) {
            return code;
        }
        let code = push();
        shard.insert(code);
        code
    }

    /// Dictionary of an index, and the strings that its codes refer to.
    struct Dict {
        index: ShardedIndex<u32>,
        values: AppendOnlyVec<String>,
    }

    impl Dict {
        fn new(index: ShardedIndex<u32>, capacity: usize) -> Self {
            Self { index, values: AppendOnlyVec::with_capacity(capacity) }
        }

        fn add_cat(&self, value: &str) -> u32 {
            add(
                &self.index,
                self.index.hash_one(value),
                |code| self.values[code as usize] == value,
                || self.values.push(value.to_owned()).expect("the capacity is large enough") as u32,
            )
        }

        fn lookup(&self, value: &str) -> Option<u32> {
            let hash = self.index.hash_one(value);
            self.index.lock(hash).find(|code| self.values[code as usize] == value)
        }
    }

    /// Pseudo-random numbers, the same for every run.
    struct Xorshift(u32);

    impl Xorshift {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0
        }
    }

    /// Spreads a number over the bits of a hash above the shard's.
    fn spread(i: usize) -> u64 {
        (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) << 6
    }

    #[test]
    fn finds_and_adds_like_std() {
        let n = if cfg!(miri) { 400 } else { 200_000 };
        for index in [ShardedIndex::default(), without_shards()] {
            let dict = Dict::new(index, n as usize);
            let mut expected = HashMap::new();
            let mut random = Xorshift(1);
            for _ in 0..n {
                let i = random.next() % (n / 2);
                let value = match random.next() % 8 {
                    0 => format!("a longer string with a shared start, number {i}"),
                    1 => (i % 50).to_string(),
                    _ => format!("value {i}"),
                };
                assert_eq!(dict.lookup(&value), expected.get(&value).copied());
                let next = expected.len() as u32;
                let code = *expected.entry(value.clone()).or_insert(next);
                assert_eq!(dict.add_cat(&value), code);
            }
            for (value, code) in &expected {
                assert_eq!(dict.lookup(value), Some(*code));
            }
            assert_eq!(dict.values.count(), expected.len());
            assert_eq!(dict.lookup("absent"), None);
            assert_eq!(dict.lookup(""), None);
        }
    }

    // Codes stay the same while the strings move from the index to the shards.
    #[test]
    fn every_size_up_to_200_is_complete() {
        let n = if cfg!(miri) { 40 } else { 200 };
        for index in [ShardedIndex::default(), without_shards()] {
            let has_shards = index.shards().is_some();
            let dict = Dict::new(index, n);
            for i in 0..n {
                assert_eq!(dict.lookup(&i.to_string()), None);
                assert_eq!(dict.add_cat(&i.to_string()), i as u32);
                assert_eq!(dict.index.shards().is_some(), has_shards || i >= SMALL_STRINGS);
                for j in 0..=i {
                    assert_eq!(dict.lookup(&j.to_string()), Some(j as u32));
                }
            }
        }
    }

    #[test]
    fn threads_agree_on_every_code() {
        let (threads, each) = if cfg!(miri) { (3, 12) } else { (16, 2_000) };
        for index in [ShardedIndex::default(), without_shards()] {
            let dict = Dict::new(index, (threads + 1) * each);
            let start = Barrier::new(threads);
            let codes: Vec<Vec<u32>> = thread::scope(|scope| {
                let handles: Vec<_> = (0..threads)
                    .map(|t| {
                        let (dict, start) = (&dict, &start);
                        scope.spawn(move || {
                            start.wait();
                            (0..each)
                                .map(|i| {
                                    let own = format!("thread {t} value {i}");
                                    let code = dict.add_cat(&own);
                                    assert_eq!(dict.values[code as usize], own);
                                    assert_eq!(dict.lookup(&own), Some(code));
                                    dict.add_cat(&format!("value {i}"))
                                })
                                .collect()
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            assert!(codes.iter().all(|c| *c == codes[0]));
            assert_eq!(dict.values.count(), (threads + 1) * each);
            for (code, value) in dict.values.iter() {
                assert_eq!(dict.lookup(value), Some(code as u32));
            }
        }
    }

    // Threads compete to add the strings that move an index to the shards.
    #[test]
    fn threads_agree_while_the_shards_are_created() {
        let (rounds, threads, strings) = if cfg!(miri) { (2, 3, 20) } else { (2_000, 8, 40) };
        for _ in 0..rounds {
            let dict = Dict::new(without_shards(), strings);
            let start = Barrier::new(threads);
            thread::scope(|scope| {
                for t in 0..threads {
                    let (dict, start) = (&dict, &start);
                    scope.spawn(move || {
                        start.wait();
                        for i in 0..strings {
                            let value = ((i + t * 5) % strings).to_string();
                            let code = dict.add_cat(&value);
                            assert_eq!(dict.values[code as usize], value);
                            assert_eq!(dict.lookup(&value), Some(code));
                        }
                    });
                }
            });
            assert_eq!(dict.values.count(), strings);
        }
    }

    #[test]
    fn growing_only_needs_its_own_lock() {
        let index = ShardedIndex::<u32>::default();
        let _shard = index.lock(0);
        for code in 0..100 {
            add(&index, spread(code) | 1, |c| c as usize == code, || code as u32);
        }
        for code in 0..100 {
            let found = index.lock(spread(code) | 1).find(|c| c as usize == code);
            assert_eq!(found, Some(code as u32));
        }
    }

    #[test]
    fn a_panic_releases_the_lock_and_wakes_a_waiter() {
        for index in [ShardedIndex::default(), without_shards()] {
            let locked = Barrier::new(2);
            thread::scope(|scope| {
                let waiter = scope.spawn(|| {
                    locked.wait();
                    add(&index, 1, |c| c == 7, || 7)
                });
                let result = catch_unwind(AssertUnwindSafe(|| {
                    let _shard = index.lock(1);
                    locked.wait();
                    // Long enough for the waiter to fall asleep.
                    sleep(Duration::from_millis(50));
                    panic!("while the lock is held");
                }));
                assert!(result.is_err());
                assert_eq!(waiter.join().unwrap(), 7);
            });
            assert_eq!(index.lock(1).find(|c| c == 7), Some(7));
        }
    }

    // The first arrays are in the allocation of the shards, and stay there when the
    // index moves.
    #[test]
    fn moving_an_index_keeps_its_strings() {
        for index in [ShardedIndex::default(), without_shards()] {
            add(&index, 1, |_| false, || 7);
            let moved = Box::new(index);
            assert_eq!(moved.lock(1).find(|c| c == 7), Some(7));
            let returned = *moved;
            add(&returned, 1, |c| c == 8, || 8);
            assert_eq!(returned.lock(1).find(|c| c == 7), Some(7));
            assert_eq!(returned.lock(1).find(|c| c == 8), Some(8));
        }
    }

    // The shard uses the low bits of the hash. Slots use the bits above them, which
    // spreads the strings of one shard over the whole array.
    #[test]
    fn finds_check_few_slots() {
        let n = if cfg!(miri) { 500 } else { 100_000 };
        let index = ShardedIndex::<u32>::default();
        let hashes: Vec<u64> = (0..n).map(|i| index.hash_one(&format!("value {i}"))).collect();
        for (code, &hash) in hashes.iter().enumerate() {
            index.lock(hash).insert(code as u32);
        }
        let shards = index.shards().unwrap();
        let slots: usize = hashes
            .iter()
            .enumerate()
            .map(|(code, &hash)| {
                // SAFETY: the arrays are not freed while the index is in use.
                unsafe { shards.slots_checked(hash, code as u64) }
            })
            .sum();
        let average = slots as f64 / n as f64;
        assert!(average < 2.0, "{average} slots per find");
    }

    // Strings with one hash are told apart by their text, for every width of code.
    // The codes end at the largest value of the type.
    #[test]
    fn equal_hashes_are_told_apart() {
        fn check<T: Integer>() {
            let index = ShardedIndex::<T>::default();
            let hash = u64::MAX;
            let last = Integer::to_usize(T::max_value()) - 1;
            let codes: Vec<T> = (0..100)
                .map(T::from_usize)
                .chain((last - 100..=last).map(T::from_usize))
                .chain([T::max_value()])
                .collect();
            for &code in &codes {
                assert!(index.lock(hash).find(|c| c == code).is_none());
                index.lock(hash).insert(code);
            }
            for &code in &codes {
                assert!(index.lock(hash).find(|c| c == code) == Some(code));
                assert!(index.lock(0).find(|c| c == code).is_none());
            }
        }
        check::<u8>();
        check::<u16>();
        check::<u32>();
        check::<u64>();
    }

    // Codes above and below `u32::MAX` are found in one shard.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn u64_codes_exceed_u32() {
        let index = ShardedIndex::<u64>::default();
        let n = if cfg!(miri) { 60 } else { 200 };
        let code = |i: usize| i as u64 * (u32::MAX as u64 / 50);
        for i in 0..n {
            index.lock(spread(i)).insert(code(i));
            for i in 0..=i {
                assert_eq!(index.lock(spread(i)).find(|c| c == code(i)), Some(code(i)));
            }
        }
    }

    // Threads contend for one lock, with more threads than cores. A lost wake-up
    // would leave a thread asleep.
    #[test]
    fn every_waiter_is_woken() {
        let (threads, rounds) = if cfg!(miri) { (4, 10) } else { (64, 5_000) };
        for index in [ShardedIndex::<u32>::default(), without_shards()] {
            let running = AtomicU32::new(0);
            let total = AtomicUsize::new(0);
            thread::scope(|scope| {
                for _ in 0..threads {
                    scope.spawn(|| {
                        for round in 0..rounds {
                            let shard = index.lock(0);
                            assert_eq!(running.fetch_add(1, Ordering::Relaxed), 0);
                            if round % 64 == 0 {
                                thread::yield_now();
                            }
                            running.fetch_sub(1, Ordering::Relaxed);
                            drop(shard);
                            total.fetch_add(1, Ordering::Relaxed);
                        }
                    });
                }
            });
            assert_eq!(total.into_inner(), threads * rounds);
        }
    }

    // Waiting without an operating system call.
    #[test]
    fn fallback_waits_until_the_value_changes() {
        let value = AtomicU32::new(CONTENDED);
        futex::fallback::futex_wait(&value, LOCKED);
        thread::scope(|scope| {
            let waiter = scope.spawn(|| futex::fallback::futex_wait(&value, CONTENDED));
            sleep(Duration::from_millis(20));
            assert!(!waiter.is_finished());
            value.store(UNLOCKED, Ordering::Relaxed);
            futex::fallback::futex_wake(&value);
        });
    }
}
