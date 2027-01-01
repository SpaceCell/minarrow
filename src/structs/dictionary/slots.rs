// Copyright 2025-2027 Peter G. Bower. All Rights Reserved.

//! # Slot arrays
//!
//! Open-addressed hash tables that threads can search while another thread adds
//! to them. They use linear probing. A slot is written once, and a zero word
//! marks an empty one.
//!
//! | Slots | Contents | Use |
//! |---|---|---|
//! | Narrow | One word: 32 bits of hash, then the code | Codes up to `u32::MAX` |
//! | Wide | Two words: the hash, then the code | Larger codes, and small dictionaries |
//!
//! The top bit of the stored hash is always set, which means that a full slot is
//! never zero.
//!
//! ## Growing
//! Growing copies the entries to a larger array, which the shard then publishes.
//! Finds that are using the old array can finish with it, because it is kept
//! until the index is dropped. Each array is at least twice the size of the one
//! before, and the old arrays add up to less than the current one.

use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::cell::UnsafeCell;
use std::hint::cold_path;
use std::sync::atomic::AtomicPtr;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};

use super::sharded_index::SHARD_BITS;

/// Word of a slot. Processors without 64-bit atomics use 32-bit words, and store
/// every entry in wide slots.
#[cfg(target_has_atomic = "64")]
mod word {
    pub(in super::super) type AtomicWord = std::sync::atomic::AtomicU64;
    pub(super) type Word = u64;
}
#[cfg(not(target_has_atomic = "64"))]
mod word {
    pub(in super::super) type AtomicWord = std::sync::atomic::AtomicU32;
    pub(super) type Word = u32;
}
pub(super) use word::AtomicWord;
use word::Word;

/// Alignment of the slot arrays. The low bits of an array's address are zero,
/// and store its size.
pub(super) const SLOTS_ALIGN: usize = 32;

/// Base 2 logarithm of the number of slots in the array that each shard contains.
pub(super) const FIRST_LOG2: usize = 2;

/// Base 2 logarithm of the number of slots in the smallest allocated array.
const MIN_ALLOCATED_LOG2: usize = 4;

/// Alignment of allocated arrays, which start on a cache line.
const ALLOCATED_ALIGN: usize = 64;

/// True if codes up to `u32::MAX` are stored in narrow slots.
pub(super) const HAS_NARROW: bool = Word::BITS == 64;

const TOP_BIT: Word = 1 << (Word::BITS - 1);

/// Pointer to an array of slots, which also stores its size.
///
/// The number of slots is stored in the low bits of the address, as a base 2
/// logarithm, to read both in a single atomic load. Allocated arrays are followed by
/// the `Slots` that they replaced.
///
/// A null pointer is an array without any slots.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Slots<const WIDE: bool>(*mut AtomicWord);

impl<const WIDE: bool> Slots<WIDE> {
    const WORDS: usize = if WIDE { 2 } else { 1 };

    /// Refers to an array of `1 << log2` slots, which is not allocated by `grow`.
    ///
    /// `start` must be aligned to `SLOTS_ALIGN`.
    #[inline(always)]
    pub(super) fn from_start(start: *mut AtomicWord, log2: usize) -> Self {
        debug_assert!(start.addr().is_multiple_of(SLOTS_ALIGN) && log2 < SLOTS_ALIGN);
        Self(start.map_addr(|addr| addr | log2))
    }

    /// Reads the current array of a shard.
    #[inline(always)]
    pub(super) fn current(slots: &AtomicPtr<AtomicWord>) -> Self {
        // `Acquire` pairs with the store in `insert`, which follows the writes to
        // the new array.
        Self(slots.load(Acquire))
    }

    /// Pointer to store in a shard.
    pub(super) fn into_ptr(self) -> *mut AtomicWord {
        self.0
    }

    /// Part of the hash that a slot stores. The top bit is always set.
    #[inline(always)]
    fn stored_hash(hash: u64) -> Word {
        if WIDE {
            hash as Word | TOP_BIT
        } else {
            (hash >> SHARD_BITS) as u32 as Word | (1 << 31)
        }
    }

    /// First slot to check for a stored hash. This excludes the bits that select
    /// the shard, which are the same for every entry in an array.
    #[inline(always)]
    fn first_slot(stored: Word, mask: usize) -> usize {
        let hash = if WIDE { stored >> SHARD_BITS } else { stored };
        hash as usize & mask
    }

    #[inline(always)]
    fn log2(self) -> usize {
        self.0.addr() & (SLOTS_ALIGN - 1)
    }

    /// Number of slots minus one. The number of slots is a power of two.
    #[inline(always)]
    fn mask(self) -> usize {
        (1 << self.log2()) - 1
    }

    /// Number of entries that the array has room for. At least one slot stays
    /// empty, which ends every search.
    #[inline(always)]
    fn capacity(self) -> usize {
        if self.log2() == FIRST_LOG2 { 3 } else { (1 << self.log2()) / 2 }
    }

    /// True if the array was allocated by `grow`.
    #[inline(always)]
    fn is_allocated(self) -> bool {
        self.log2() >= MIN_ALLOCATED_LOG2
    }

    /// First word of the array.
    #[inline(always)]
    fn start(self) -> *mut AtomicWord {
        self.0.map_addr(|addr| addr & !(SLOTS_ALIGN - 1))
    }

    /// Word `i` of the array.
    ///
    /// # Safety
    /// The array must not be freed for the duration of `'a`, and must contain
    /// word `i`.
    #[inline(always)]
    unsafe fn word<'a>(self, i: usize) -> &'a AtomicWord {
        // SAFETY: the caller guarantees that the word is in the array.
        unsafe { &*self.start().add(i) }
    }

    /// Stored hash of slot `i`, and its code, or `None` if it is empty.
    ///
    /// # Safety
    /// The array must not have been freed, and `i` must not exceed `mask`.
    #[inline(always)]
    unsafe fn load(self, i: usize) -> Option<(Word, u64)> {
        // SAFETY: the caller guarantees that the slot is in the array. `Acquire`
        // pairs with the store in `write`, which follows the writes to the string
        // and to the second word.
        unsafe {
            let word = self.word(i * Self::WORDS).load(Acquire);
            if word == 0 {
                None
            } else if WIDE {
                #[allow(clippy::useless_conversion)]
                Some((word, u64::from(self.word(i * 2 + 1).load(Relaxed))))
            } else {
                Some(((word as u64 >> 32) as Word, word as u32 as u64))
            }
        }
    }

    /// Returns the code of the entry with this hash for which `eq` returns true.
    ///
    /// # Safety
    /// The array must not be freed during the call.
    #[inline(always)]
    pub(super) unsafe fn find(
        self,
        hash: u64,
        eq: &mut impl FnMut(u64) -> bool,
    ) -> Option<u64> {
        if WIDE && self.0.is_null() {
            return None;
        }
        let stored = Self::stored_hash(hash);
        let mask = self.mask();
        let mut i = Self::first_slot(stored, mask);
        // The loop ends because at least one slot is empty.
        loop {
            // SAFETY: the caller guarantees that the array is valid, and `i` is
            // masked.
            let (entry_hash, code) = unsafe { self.load(i) }?;
            if entry_hash == stored && eq(code) {
                return Some(code);
            }
            i = (i + 1) & mask;
        }
    }

    /// Stores an entry in the first empty slot for its hash.
    ///
    /// # Safety
    /// The array must have room for the entry, and no other thread may write to
    /// it.
    #[inline(always)]
    pub(super) unsafe fn write(self, hash: u64, code: u64) {
        // SAFETY: the caller guarantees the same.
        unsafe { self.write_stored(Self::stored_hash(hash), code) }
    }

    /// See `write`.
    #[inline(always)]
    unsafe fn write_stored(self, stored: Word, code: u64) {
        let mask = self.mask();
        let mut i = Self::first_slot(stored, mask);
        // SAFETY: the caller guarantees that the array is valid, and `i` is masked.
        unsafe {
            while self.word(i * Self::WORDS).load(Relaxed) != 0 {
                i = (i + 1) & mask;
            }
            if WIDE {
                self.word(i * 2 + 1).store(code as Word, Relaxed);
                self.word(i * 2).store(stored, Release);
            } else {
                self.word(i).store((((stored as u64) << 32) | code) as Word, Release);
            }
        }
    }

    /// Calls `f` with the stored hash and the code of every entry.
    ///
    /// # Safety
    /// The array must not have been freed.
    unsafe fn for_each(self, mut f: impl FnMut(Word, u64)) {
        if self.0.is_null() {
            return;
        }
        for i in 0..=self.mask() {
            // SAFETY: `i` does not exceed `mask`.
            if let Some((stored, code)) = unsafe { self.load(i) } {
                f(stored, code);
            }
        }
    }

    /// Layout of an allocated array, and the position in words of the `Slots`
    /// after it. Returns `None` if the size overflows.
    fn layout(log2: usize) -> Option<(Layout, usize)> {
        let words = 1usize.checked_shl(log2 as u32)?.checked_mul(Self::WORDS)?;
        let size =
            words.checked_mul(size_of::<AtomicWord>())?.checked_add(size_of::<Self>())?;
        Some((Layout::from_size_align(size, ALLOCATED_ALIGN).ok()?, words))
    }

    /// Allocates a larger array, and copies the entries to it.
    ///
    /// Panics if the size overflows, or exceeds `1 << 31` slots. Calls
    /// `handle_alloc_error` when the allocation fails.
    ///
    /// # Safety
    /// The array must not have been freed, and no other thread may write to it.
    #[cold]
    #[inline(never)]
    unsafe fn grow(self) -> Self {
        let log2 = (self.log2() + 1).max(MIN_ALLOCATED_LOG2);
        let Some((layout, words)) = Self::layout(log2).filter(|_| log2 < SLOTS_ALIGN) else {
            panic!("Hash table capacity overflow");
        };
        // SAFETY: the size is not zero.
        let start = unsafe { alloc_zeroed(layout) }.cast::<AtomicWord>();
        if start.is_null() {
            handle_alloc_error(layout);
        }
        // SAFETY: the allocation has room for this after the slots.
        unsafe { start.add(words).cast::<Self>().write(self) };

        let slots = Self::from_start(start, log2);
        // SAFETY: the new array has room for every entry, and is not shared with
        // other threads yet.
        unsafe { self.for_each(|stored, code| slots.write_stored(stored, code)) };
        slots
    }

    /// The array that this one replaced.
    ///
    /// # Safety
    /// The array must have been allocated by `grow`, and not have been freed.
    unsafe fn prev(self) -> Self {
        // SAFETY: `grow` writes the previous `Slots` after the last slot.
        unsafe { self.start().add(Self::WORDS << self.log2()).cast::<Self>().read() }
    }

    /// Number of slots that `find` checks to reach an entry in the array.
    ///
    /// # Safety
    /// The array must not have been freed, and must contain the entry.
    #[cfg(test)]
    pub(super) unsafe fn slots_checked(self, hash: u64, code: u64) -> usize {
        let stored = Self::stored_hash(hash);
        let mut i = Self::first_slot(stored, self.mask());
        let mut checked = 1;
        // SAFETY: `i` is masked.
        while unsafe { self.load(i) } != Some((stored, code)) {
            i = (i + 1) & self.mask();
            checked += 1;
        }
        checked
    }

    /// Size in bytes of the allocations of this array and the ones it replaced.
    ///
    /// # Safety
    /// The array must not have been freed.
    #[cfg(test)]
    pub(super) unsafe fn allocation_size(mut self) -> usize {
        let mut size = 0;
        while self.is_allocated() {
            size += Self::layout(self.log2()).map_or(0, |(layout, _)| layout.size());
            // SAFETY: the array is allocated.
            self = unsafe { self.prev() };
        }
        size
    }

    /// Frees this array and the ones that it replaced.
    ///
    /// # Safety
    /// The arrays must not be used again.
    pub(super) unsafe fn free(mut self) {
        while self.is_allocated() {
            // SAFETY: the array is allocated, and has the layout that `grow` used.
            unsafe {
                let prev = self.prev();
                if let Some((layout, _)) = Self::layout(self.log2()) {
                    dealloc(self.start().cast(), layout);
                }
                self = prev;
            }
        }
    }
}

impl Slots<true> {
    /// Calls `f` with the hash and the code of every entry. The top bit of the
    /// hash, which nothing else uses, is set.
    ///
    /// # Safety
    /// The array must not have been freed.
    pub(super) unsafe fn for_each_hash(self, mut f: impl FnMut(u64, u64)) {
        // SAFETY: the caller guarantees the same.
        #[allow(clippy::useless_conversion)]
        unsafe {
            self.for_each(|stored, code| f(u64::from(stored), code))
        };
    }
}

/// Finds a code in a shard's current array.
///
/// # Safety
/// The arrays must not be freed during the call.
#[inline(always)]
pub(super) unsafe fn find<const WIDE: bool>(
    current: &AtomicPtr<AtomicWord>,
    hash: u64,
    eq: &mut impl FnMut(u64) -> bool,
) -> Option<u64> {
    let mut slots = Slots::<WIDE>::current(current);
    loop {
        // SAFETY: the caller guarantees that the array is valid.
        if let Some(code) = unsafe { slots.find(hash, eq) } {
            return Some(code);
        }
        // New entries only go into the current array. If the array was replaced
        // during the search, the search is repeated in the new one.
        let latest = Slots::<WIDE>::current(current);
        if latest == slots {
            return None;
        }
        cold_path();
        slots = latest;
    }
}

/// Stores an entry in a shard's current array, growing it first if it is full.
///
/// # Safety
/// No other thread may add to the shard. `items` is the number of entries in the
/// array.
#[inline(always)]
pub(super) unsafe fn insert<const WIDE: bool>(
    current: &AtomicPtr<AtomicWord>,
    items: &UnsafeCell<u32>,
    hash: u64,
    code: u64,
) {
    // SAFETY: the caller guarantees that there are no other writes.
    unsafe {
        let mut slots = Slots::<WIDE>(current.load(Relaxed));
        let count = *items.get();
        if count as usize >= slots.capacity() {
            slots = slots.grow();
            current.store(slots.0, Release);
        }
        slots.write(hash, code);
        *items.get() = count + 1;
    }
}
