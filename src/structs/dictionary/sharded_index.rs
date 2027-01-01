// Copyright 2025-2027 Peter G. Bower. All Rights Reserved.

//! # Sharded index
//!
//! Finds the code of a string in a shared dictionary, with a memory layout that
//! is the same in every program that uses it.
//!
//! ## Structure
//! - `sharded_index.rs`: the index, its 64 shards, and the guard that adds to them
//! - `slots.rs`: the hash tables that the index and the shards search
//! - `hash.rs`: the string hash and its seeds
//! - `mutex.rs`: the lock that is taken to add a string
//! - `futex.rs`: puts waiting threads to sleep, and wakes them
//!
//! ## Context
//! The dictionary stores its strings by code. The index stores the codes, and
//! reads a string through the dictionary to compare it. Finding a string does
//! not lock. Adding one locks its shard, which lets threads add strings to
//! different shards at the same time.
//!
//! ## Adding a value
//! ```ignore
//! let hash = index.hash_one(value);
//! let eq = |code| text(code) == value;
//! if let Some(code) = index.find(hash, eq) {
//!     return Ok(code);
//! }
//! let shard = index.lock(hash);
//! if let Some(code) = shard.find(eq) {
//!     return Ok(code);
//! }
//! let code = push(value)?;
//! shard.insert(code);
//! Ok(code)
//! ```
//!
//! The second lookup finds a string that another thread added before this one
//! took the lock. Threads that add the same string receive the same code.
//!
//! `push` makes the string readable before `insert` stores its code.
//!
//! ## Small dictionaries
//! The index itself has room for 16 strings, with one lock. The shards are
//! allocated when there are more, and receive the entries of the first 16. The
//! shards have room for 3 strings each before they allocate arrays of their own.
//!
//! ## Memory
//! The memory comes from the global allocator. Programs that share an index must
//! also share their allocator.

use std::array;
use std::cell::UnsafeCell;
use std::marker::PhantomData;
use std::mem::offset_of;
use std::ptr::{from_ref, null_mut};
use std::sync::atomic::Ordering::{Acquire, Release};
use std::sync::atomic::{AtomicPtr, AtomicU32};

use super::mutex::{self, UNLOCKED};
use super::slots::{AtomicWord, FIRST_LOG2, HAS_NARROW, SLOTS_ALIGN, Slots, find, insert};
use crate::structs::hash::RandomState;
use crate::traits::type_unions::Integer;

/// Number of low hash bits that select the shard.
pub(super) const SHARD_BITS: u32 = 6;

/// Number of shards in the reverse string-to-code index. 64 means
/// distinct novel strings spread cheaply across the index without
/// serialising on a single lock.
const N_INDEX_SHARDS: usize = 1 << SHARD_BITS;

/// Number of strings that the index stores without shards.
const SMALL_STRINGS: usize = 16;

/// Base 2 logarithm of the number of slots for those strings. At least half of
/// them are empty.
const SMALL_LOG2: usize = 5;

/// Position of a hash's shard.
#[inline(always)]
fn shard_of(hash: u64) -> usize {
    (hash as usize) & (N_INDEX_SHARDS - 1)
}

/// Slots of a small dictionary, with two words each.
#[repr(C, align(64))]
struct SmallSlots([AtomicWord; 2 << SMALL_LOG2]);

/// First array of a shard, with one word for each slot.
#[repr(C, align(32))]
struct FirstSlots([AtomicWord; 1 << FIRST_LOG2]);

const _: () = {
    assert!(align_of::<SmallSlots>() >= SLOTS_ALIGN);
    assert!(align_of::<FirstSlots>() >= SLOTS_ALIGN);
};

/// State that is used to add strings to one shard, and its first slots.
///
/// Each shard starts on its own cache line, which keeps threads that use
/// different shards from slowing each other down.
#[repr(C, align(64))]
struct Shard {
    /// State of the lock. See [`mutex`].
    lock: AtomicU32,
    /// Number of entries in the shard's current array of narrow slots.
    items: UnsafeCell<u32>,
    /// Number of entries in `wide`.
    wide_items: UnsafeCell<u32>,
    /// Current array of wide slots, as [`Slots`]. Null until it is needed.
    wide: AtomicPtr<AtomicWord>,
    first: FirstSlots,
}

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
    /// Current array of narrow slots for each shard, as [`Slots`]. Stored apart from the
    /// locks to keep adding strings from slowing down lookups.
    slots: [AtomicPtr<AtomicWord>; N_INDEX_SHARDS],
}

const _: () = {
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
    /// The shards must not be freed during the call.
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
                let code = find::<false>(&self.slots[shard], hash, eq);
                if code.is_some() || size_of::<T>() <= size_of::<u32>() {
                    return code;
                }
            }
            find::<true>(&self.shards[shard].wide, hash, eq)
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
    /// No other thread may add to the shard.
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

/// Reverse index, from a string's hash to its code.
#[repr(C, align(64))]
pub(crate) struct ShardedIndex<T: Integer> {
    hasher: RandomState,
    /// Allocated by `Box`. Null until there are more than `SMALL_STRINGS`.
    shards: AtomicPtr<Shards>,
    /// Lock for adding strings while `shards` is null. See [`mutex`].
    small_lock: AtomicU32,
    /// Number of entries in `small`.
    small_items: UnsafeCell<u32>,
    /// Slots of the first strings. They do not change once `shards` is set.
    small: SmallSlots,
    codes: PhantomData<T>,
}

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
        Self::with_hasher(RandomState::new())
    }
}

impl<T: Integer> ShardedIndex<T> {
    /// Creates an empty index that uses the seeds in `hasher`.
    fn with_hasher(hasher: RandomState) -> Self {
        Self {
            hasher,
            shards: AtomicPtr::new(null_mut()),
            small_lock: AtomicU32::new(UNLOCKED),
            small_items: UnsafeCell::new(0),
            small: SmallSlots(array::from_fn(|_| AtomicWord::new(0))),
            codes: PhantomData,
        }
    }

    /// The shards, once they have been allocated.
    #[inline(always)]
    fn shards(&self) -> Option<&Shards> {
        // SAFETY: shards are complete before they are stored, and are not freed
        // until the index is dropped.
        unsafe { self.shards.load(Acquire).as_ref() }
    }

    /// The array that is searched while there are no shards.
    #[inline(always)]
    fn small(&self) -> Slots<true> {
        Slots::from_start(from_ref(&self.small).cast_mut().cast(), SMALL_LOG2)
    }

    /// Calculates the hash of `s`, which selects both its shard and its place in
    /// the shard's slots.
    #[inline(always)]
    pub(crate) fn hash_one(&self, s: &str) -> u64 {
        self.hasher.hash_one(s)
    }

    /// Code for the string with this hash, if present. This does not lock.
    ///
    /// `eq` receives the code of each entry with a matching hash, and returns
    /// true if that code's string is the one being looked up.
    #[inline]
    pub(crate) fn find(&self, hash: u64, mut eq: impl FnMut(T) -> bool) -> Option<T> {
        let mut eq = |code: u64| eq(T::from_usize(code as usize));
        // SAFETY: the slots are not freed until the index is dropped.
        let code = unsafe {
            if let Some(shards) = self.shards() {
                shards.find::<T>(hash, &mut eq)
            } else if let Some(code) = self.small().find(hash, &mut eq) {
                Some(code)
            } else {
                // The shards may have been allocated during the search.
                self.shards().and_then(|shards| shards.find::<T>(hash, &mut eq))
            }
        };
        code.map(|code| T::from_usize(code as usize))
    }

    /// Locks the shard for `hash`, and returns a guard that adds to it. The lock
    /// is released when the guard is dropped, including after a panic.
    ///
    /// While another thread holds the lock, this spins briefly and then sleeps
    /// until the lock is released.
    #[inline]
    pub(crate) fn lock(&self, hash: u64) -> ShardGuard<'_, T> {
        let guard = |lock, shards| ShardGuard {
            index: self,
            hash,
            lock,
            shards,
            not_send: PhantomData,
        };
        let shards = if let Some(shards) = self.shards() {
            shards
        } else {
            mutex::lock(&self.small_lock);
            let Some(shards) = self.shards() else {
                return guard(&self.small_lock, None);
            };
            // The shards were allocated while this thread waited.
            // SAFETY: this thread holds the lock.
            unsafe { mutex::unlock(&self.small_lock) };
            shards
        };
        let lock = &shards.shards[shard_of(hash)].lock;
        mutex::lock(lock);
        guard(lock, Some(shards))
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

    /// Memory that the index has allocated, in bytes. This includes the arrays
    /// that have been replaced.
    #[cfg(test)]
    fn allocation_size(&self) -> usize {
        let Some(shards) = self.shards() else { return 0 };
        let arrays: usize = (0..N_INDEX_SHARDS)
            .map(|i| {
                // SAFETY: the arrays are not freed until the index is dropped.
                unsafe {
                    Slots::<false>::current(&shards.slots[i]).allocation_size()
                        + Slots::<true>::current(&shards.shards[i].wide).allocation_size()
                }
            })
            .sum();
        size_of::<Shards>() + arrays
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

/// Guard for adding a string to its locked shard. The lock is released on drop.
pub(crate) struct ShardGuard<'a, T: Integer> {
    index: &'a ShardedIndex<T>,
    hash: u64,
    lock: &'a AtomicU32,
    /// `None` if the index had no shards when the guard was created.
    shards: Option<&'a Shards>,
    /// Keeps the guard on the thread that took the lock.
    not_send: PhantomData<*mut ()>,
}

impl<T: Integer> ShardGuard<'_, T> {
    /// Code for the string with this guard's hash, if present. See
    /// [`ShardedIndex::find`].
    #[inline]
    pub(crate) fn find(&self, eq: impl FnMut(T) -> bool) -> Option<T> {
        self.index.find(self.hash, eq)
    }

    /// Records the code of the string, which is not in the shard yet, and
    /// releases the lock. The string must be readable by every thread that sees
    /// the code.
    #[inline]
    pub(crate) fn insert(self, code: T) {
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

impl<T: Integer> Drop for ShardGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: a guard is only created by the thread that took the lock, and
        // cannot be sent to another one.
        unsafe { mutex::unlock(self.lock) };
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
    use std::thread::{self, sleep};
    use std::time::Duration;

    use ::vec64::AppendOnlyVec;
    use super::super::futex;
    use crate::structs::hash::RandomState;
    use super::super::mutex::{CONTENDED, LOCKED, UNLOCKED};
    use super::{N_INDEX_SHARDS, SMALL_STRINGS, ShardedIndex, Shards};
    use crate::traits::type_unions::Integer;

    /// Returns the code of a string, adding it through `push` if it is new.
    fn add(
        index: &ShardedIndex<u32>,
        hash: u64,
        eq: impl Fn(u32) -> bool,
        push: impl FnOnce() -> u32,
    ) -> u32 {
        if let Some(code) = index.find(hash, &eq) {
            return code;
        }
        let shard = index.lock(hash);
        if let Some(code) = shard.find(&eq) {
            return code;
        }
        let code = push();
        shard.insert(code);
        code
    }

    /// An empty index, and one with shards. The second has strings with codes from
    /// `OTHER`, which are not used by the tests.
    fn indexes() -> [ShardedIndex<u32>; 2] {
        let with_shards = ShardedIndex::default();
        for i in 0..=SMALL_STRINGS as u32 {
            add(&with_shards, other_hash(i), |code| code == OTHER + i, || OTHER + i);
        }
        assert!(with_shards.shards().is_some());
        [ShardedIndex::default(), with_shards]
    }

    const OTHER: u32 = 1 << 30;

    /// Hashes in every fourth shard, starting at the third.
    fn other_hash(i: u32) -> u64 {
        (0xabc_def0 << 20) | (i as u64 * 4 + 2) % N_INDEX_SHARDS as u64
    }

    /// Dictionary of an index, and the strings that its codes refer to.
    struct Dict {
        index: ShardedIndex<u32>,
        values: AppendOnlyVec<String>,
    }

    impl Dict {
        fn new(index: ShardedIndex<u32>, capacity: usize) -> Self {
            Self {
                index,
                values: AppendOnlyVec::with_capacity(capacity),
            }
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
            self.index.find(hash, |code| self.values[code as usize] == value)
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
        // With these seeds, every 16-byte string that starts with "collide!" has
        // the same hash.
        let seeds = [11, 22, u64::from_ne_bytes(*b"collide!"), 44];
        let index = ShardedIndex::with_hasher(RandomState::with_seeds(seeds));
        assert_eq!(index.hash_one("collide!00000000"), index.hash_one("collide!00000299"));

        let n = if cfg!(miri) { 400 } else { 200_000 };
        let dict = Dict::new(index, n as usize);
        let mut expected = HashMap::new();
        let mut random = Xorshift(1);
        for _ in 0..n {
            let i = random.next() % (n / 2);
            let value = match random.next() % 16 {
                0 => format!("collide!{:08}", i % 300),
                1 => format!("a longer string with a shared start, number {i}"),
                2 => (i % 50).to_string(),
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

    // Every code stays the same while the strings move from the index to the shards.
    #[test]
    fn every_size_up_to_200_is_complete() {
        let dict = Dict::new(ShardedIndex::default(), 200);
        for n in 0..200 {
            assert_eq!(dict.lookup(&n.to_string()), None);
            assert_eq!(dict.add_cat(&n.to_string()), n);
            assert_eq!(dict.index.shards().is_some(), n as usize >= SMALL_STRINGS);
            for i in 0..=n {
                assert_eq!(dict.lookup(&i.to_string()), Some(i));
            }
        }
    }

    #[test]
    fn threads_agree_on_every_code() {
        let (threads, each) = if cfg!(miri) { (3, 12) } else { (16, 2_000) };
        let dict = Dict::new(ShardedIndex::default(), (threads + 1) * each);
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

    // Threads start with an empty index, and compete to add the strings that move it
    // to the shards.
    #[test]
    fn threads_agree_while_the_shards_are_created() {
        let (rounds, threads, strings) = if cfg!(miri) { (2, 3, 20) } else { (2_000, 8, 40) };
        for _ in 0..rounds {
            let dict = Dict::new(ShardedIndex::default(), strings);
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

    // Strings are found while another thread adds enough to create the shards, and
    // to grow one of them several times. Strings that are being added are either
    // missing or have the right code.
    #[test]
    fn finds_during_growth() {
        let (n, readers) = if cfg!(miri) { (80, 2) } else { (100_000, 4) };
        let index = ShardedIndex::default();
        let added = AtomicUsize::new(0);
        let values = AppendOnlyVec::with_capacity(n);
        thread::scope(|scope| {
            for r in 0..readers {
                let (index, added, values) = (&index, &added, &values);
                scope.spawn(move || {
                    let mut random = Xorshift(r + 1);
                    loop {
                        let ready = added.load(Ordering::Acquire);
                        for _ in 0..8 {
                            let i = random.next() as usize % n;
                            let code: Option<u32> =
                                index.find(spread(i), |c: u32| values[c as usize] == i.to_string());
                            assert!(code == Some(i as u32) || (code.is_none() && i >= ready));
                        }
                        if ready == n {
                            break;
                        }
                    }
                });
            }
            for i in 0..n {
                let push = || values.push(i.to_string()).unwrap() as u32;
                let code = add(&index, spread(i), |c| values[c as usize] == i.to_string(), push);
                assert_eq!(code, i as u32);
                added.store(i + 1, Ordering::Release);
            }
        });
    }

    #[test]
    fn finds_do_not_wait_for_the_lock() {
        for index in indexes() {
            add(&index, 1, |c| c == 7, || 7);
            let _shard = index.lock(1);
            assert_eq!(index.find(1, |c| c == 7), Some(7));
            assert_eq!(add(&index, 1, |c| c == 7, || 8), 7);
        }
    }

    #[test]
    fn growing_only_needs_its_own_lock() {
        let [_, index] = indexes();
        let _shard = index.lock(0);
        for code in 0..100 {
            add(&index, spread(code) | 1, |c| c as usize == code, || code as u32);
        }
        for code in 0..100 {
            let found = index.find(spread(code) | 1, |c| c as usize == code);
            assert_eq!(found, Some(code as u32));
        }
    }

    #[test]
    fn a_panic_releases_the_lock_and_wakes_a_waiter() {
        for index in indexes() {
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
            assert_eq!(index.find(1, |c| c == 7), Some(7));
        }
    }

    // The shards' first arrays are in the shards' own allocation, and stay there
    // when the index moves.
    #[test]
    fn first_arrays_are_inside_the_shards() {
        let check = |index: &ShardedIndex<u32>| {
            let shards = index.shards().unwrap();
            let start = std::ptr::from_ref::<Shards>(shards).addr();
            for slots in &shards.slots {
                let address = slots.load(Ordering::Relaxed).addr();
                assert!((start..start + size_of::<Shards>()).contains(&address));
            }
            for i in 0..=SMALL_STRINGS as u32 {
                assert_eq!(index.find(other_hash(i), |c| c == OTHER + i), Some(OTHER + i));
            }
            assert_eq!(index.find(1, |_| true), None);
        };
        let [_, index] = indexes();
        check(&index);
        let moved = Box::new(index);
        check(&moved);
        let returned = *moved;
        check(&returned);
    }

    // Up to 16 strings need no allocation. Replaced arrays are kept, and add up to
    // less than the current one, which has 16 slots or less for 4 strings, and up to
    // 4 slots for each string after that.
    #[test]
    fn allocations_follow_the_number_of_strings() {
        let n = if cfg!(miri) { 200 } else { 10_000 };
        let index = ShardedIndex::default();
        for i in 0..n {
            assert_eq!(index.allocation_size() > 0, i > SMALL_STRINGS);
            add(&index, spread(i), |c| c as usize == i, || i as u32);
            if i >= SMALL_STRINGS {
                let arrays = index.allocation_size() - size_of::<Shards>();
                assert!(arrays < 64 * (i + 1) + 8 * 16);
            }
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
                assert!(index.find(hash, |c| c == code).is_none());
                index.lock(hash).insert(code);
            }
            for &code in &codes {
                assert!(index.find(hash, |c| c == code) == Some(code));
                assert!(index.find(0, |c| c == code).is_none());
            }
        }
        check::<u8>();
        check::<u16>();
        check::<u32>();
        check::<u64>();
    }

    // Codes above and below `u32::MAX` are found in one shard.
    #[test]
    fn u64_codes_exceed_u32() {
        let index = ShardedIndex::<u64>::default();
        let code = |i: usize| i as u64 * (u32::MAX as u64 / 50);
        for i in 0..200 {
            index.lock(spread(i)).insert(code(i));
            for i in 0..=i {
                assert_eq!(index.find(spread(i), |c| c == code(i)), Some(code(i)));
            }
        }
    }

    // Every thread takes one lock many times, with more threads than cores. A lost
    // wake-up would leave a thread asleep.
    #[test]
    fn every_waiter_is_woken() {
        let (threads, rounds) = if cfg!(miri) { (4, 10) } else { (64, 5_000) };
        for index in indexes() {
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

    /// CPU time that the current thread has used.
    #[cfg(all(target_os = "linux", target_pointer_width = "64", not(miri)))]
    fn thread_cpu_time() -> Duration {
        use std::ffi::c_int;

        #[repr(C)]
        struct Timespec {
            seconds: i64,
            nanoseconds: i64,
        }
        unsafe extern "C" {
            fn clock_gettime(clock: c_int, time: *mut Timespec) -> c_int;
        }
        const CLOCK_THREAD_CPUTIME_ID: c_int = 3;
        let mut time = Timespec { seconds: 0, nanoseconds: 0 };
        // SAFETY: `time` is valid for writes, and has the layout of `timespec`.
        assert_eq!(unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut time) }, 0);
        Duration::new(time.seconds as u64, time.nanoseconds as u32)
    }

    /// Checks that `wait` uses almost no CPU time while `hold` runs in another
    /// thread. `hold` receives a function that sleeps.
    #[cfg(all(target_os = "linux", target_pointer_width = "64", not(miri)))]
    fn waits_without_using_a_core(hold: impl FnOnce(&dyn Fn()) + Send, wait: impl FnOnce() + Send) {
        let held = Barrier::new(2);
        thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                held.wait();
                let (start, cpu) = (std::time::Instant::now(), thread_cpu_time());
                wait();
                (start.elapsed(), thread_cpu_time() - cpu)
            });
            hold(&|| {
                held.wait();
                sleep(Duration::from_millis(500));
            });
            let (waited, cpu) = waiter.join().unwrap();
            assert!(waited >= Duration::from_millis(400), "waited {waited:?}");
            assert!(cpu < waited / 20, "used {cpu:?} of CPU time in {waited:?}");
        });
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64", not(miri)))]
    #[test]
    fn waiting_threads_sleep() {
        for index in indexes() {
            waits_without_using_a_core(
                |sleep| {
                    let _shard = index.lock(0);
                    sleep();
                },
                || drop(index.lock(0)),
            );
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

    #[cfg(all(target_os = "linux", target_pointer_width = "64", not(miri)))]
    #[test]
    fn fallback_waiting_threads_sleep() {
        let value = AtomicU32::new(CONTENDED);
        waits_without_using_a_core(
            |sleep| {
                sleep();
                value.store(UNLOCKED, Ordering::Relaxed);
            },
            || futex::fallback::futex_wait(&value, CONTENDED),
        );
    }
}
