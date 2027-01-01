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

//! # **AppendOnlyVec** - *Contiguous concurrent append-only Vec*
//!
//! Storage is a single contiguous allocation sized at construction.
//! The buffer is never reallocated, so element addresses remain stable
//! for the vector's lifetime. `Dictionary` can therefore hand out `&str`
//! borrows tied to `&self` against the published prefix without any
//! reader-side lock or guard.
//!
//! Adapted from `AppendOnlyVec` in the `vec64` crate, with a C-ABI compatible layout.
//!
//! ## Concurrency model
//! - **Reads**: wait-free. `as_slice`, `get`, and `iter` observe the
//!   published prefix `[0, published)` using an `Acquire` load of the
//!   publish counter, then read from the contiguous buffer.
//!   Readers never inspect reserved-but-unpublished slots.
//!
//! - **Writes**: concurrent, with a lock-free reservation phase and an
//!   ordered, blocking publication phase. A writer first claims a slot
//!   using a cap-bounded `compare_exchange_weak` loop on `reserved`,
//!   then writes the value into that exclusively-owned slot. To preserve
//!   a contiguous readable prefix, writers publish in reservation order:
//!   each writer waits until all lower-indexed slots have been published,
//!   then advances `published` with a `Release` store.
//!
//! No mutex is taken on the read or write path. However, `push` as a
//! whole is not lock-free: if a writer is paused after reserving a slot
//! but before publishing it, later writers must wait for that predecessor
//! before they can publish.
//!
//! ## Capacity
//! Capacity is fixed at construction. `push` returns `None` once the
//! pre-allocated cap is reached. The cap check is inside the `reserved`
//! CAS loop, so the configured capacity is honoured exactly, including
//! under heavy multi-writer contention. A failed CAS never advances
//! `reserved`, so no slot is leaked.

use std::cell::UnsafeCell;
use std::hint::spin_loop;
use std::mem::{MaybeUninit, offset_of};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::yield_now;

use ::vec64::CVec;

use crate::structs::utf8::Utf8;

/// Number of checks before a waiting writer starts to yield its core.
const SPINS: usize = 100;

/// Value on a cache line of its own. Writers that change it do not slow down
/// access to the fields around it.
#[repr(C, align(64))]
struct CacheLine<T>(T);

/// Lock-free append-only vector with a fixed contiguous buffer. See
/// module documentation for the concurrency model.
#[repr(C)]
pub(super) struct AppendOnlyVec<T> {
    /// Pre-allocated slot buffer. Length is fixed at construction;
    /// never resized. Slots at indices `[0, published)` are fully
    /// initialised; later indices are `MaybeUninit`.
    slots: CVec<UnsafeCell<MaybeUninit<T>>>,
    /// Published prefix length. Writers commit by `Release`-storing
    /// `idx + 1` once their predecessors have committed; readers see
    /// only the published prefix via `Acquire` loads. The published
    /// prefix is contiguous - readers can return `&[T]`
    /// covering it.
    published: AtomicUsize,
    /// Slot claims. Writers advance via a cap-bounded
    /// `compare_exchange_weak` loop; a failed CAS leaves the counter
    /// untouched, so the cap is enforced exactly.
    reserved: CacheLine<AtomicUsize>,
    /// Reserved, and set to zero.
    _reserved: CacheLine<[AtomicUsize; 64]>,
}

// Compile-time checks for the C-ABI compatible layout.
const _: () = {
    let word = size_of::<usize>();
    assert!(size_of::<CVec<UnsafeCell<MaybeUninit<Utf8>>>>() == 3 * word);
    assert!(size_of::<AppendOnlyVec<Utf8>>() == 128 + 64 * word);
    assert!(align_of::<AppendOnlyVec<Utf8>>() == 64);
    assert!(offset_of!(AppendOnlyVec<Utf8>, slots) == 0);
    assert!(offset_of!(AppendOnlyVec<Utf8>, published) == 3 * word);
    assert!(offset_of!(AppendOnlyVec<Utf8>, reserved) == 64);
    assert!(offset_of!(AppendOnlyVec<Utf8>, _reserved) == 128);
};

impl<T> AppendOnlyVec<T> {
    /// Construct an empty vector with capacity for `cap` elements.
    /// The buffer is never reallocated after initialisation; `push`
    /// fails (returns `None`) once `cap` slots are filled.
    ///
    /// The backing pages remain uncommitted until first write. The
    /// allocator reserves `cap * size_of::<T>()` bytes of virtual
    /// address space, but physical pages are only touched when a
    /// writer initialises a slot via `MaybeUninit::write`. For wide
    /// dictionaries this avoids tens of megabytes of resident memory
    /// per instance.
    pub(super) fn with_capacity(cap: usize) -> Self {
        let mut v: Vec<UnsafeCell<MaybeUninit<T>>> = Vec::with_capacity(cap);
        // SAFETY: `UnsafeCell<MaybeUninit<T>>` is layout-equivalent to
        // `T` (both `UnsafeCell` and `MaybeUninit` are repr-transparent)
        // and accepts any bit pattern as a valid value: `MaybeUninit`
        // by definition imposes no requirement on its bytes,
        // and `UnsafeCell` adds none.
        //
        // The Vec's allocation is sized to `cap` by `with_capacity`.
        // `set_len(cap)` updates the length tag and never reads or writes the contents.
        // On Drop the Vec iterates these elements, but `UnsafeCell<MaybeUninit<_>>`
        // has no Drop impl that touches the inner, so uninitialised
        // slots are not read.
        //
        // Pages remain uncommitted until first write.
        unsafe { v.set_len(cap) };
        Self {
            slots: v.into(),
            published: AtomicUsize::new(0),
            reserved: CacheLine(AtomicUsize::new(0)),
            _reserved: CacheLine([const { AtomicUsize::new(0) }; 64]),
        }
    }

    /// Total slot capacity set at construction.
    #[inline]
    pub(super) fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Number of fully published entries visible to readers.
    #[inline]
    pub(super) fn count(&self) -> usize {
        self.published.load(Ordering::Acquire)
    }

    /// Append `value`. Returns the assigned index, or `None` if the
    /// pre-allocated capacity is exhausted.
    ///
    /// Concurrent-safe. Multiple writers can call this from different
    /// threads simultaneously - each claims a distinct slot via a
    /// cap-bounded `compare_exchange_weak` on `reserved`. The reservation
    /// phase is lock-free: a failed CAS never advances the counter, so
    /// the cap is enforced exactly and no slot is leaked.
    ///
    /// Writers commit their slot in claim order via the `published`
    /// counter: after writing the value, a writer spins on `published`
    /// until its predecessor has committed, then `Release`-stores its own
    /// commit. This commit phase is *not* lock-free in the formal sense -
    /// a successor depends on its predecessor's commit, so a writer
    /// preempted between reserving and publishing will stall every
    /// higher-index writer until it resumes. In practice this is bounded
    /// by the cost of the `MaybeUninit::write` between reservation and
    /// commit, which is short for the value types used here.
    ///
    /// The spin loop uses `std::hint::spin_loop` to hint hardware backoff
    /// (e.g. PAUSE on x86), and yields the core after `SPINS` checks.
    pub(super) fn push(&self, value: T) -> Option<usize> {
        // Step 1: claim a slot via cap-bounded CAS. A failed CAS
        // never advances `reserved`, so a cap overshoot can't leak.
        let idx = {
            let mut cur = self.reserved.0.load(Ordering::Relaxed);
            loop {
                if cur >= self.slots.len() {
                    return None;
                }
                match self.reserved.0.compare_exchange_weak(
                    cur,
                    cur + 1,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break cur,
                    Err(actual) => cur = actual,
                }
            }
        };

        // Step 2: write the value into our exclusively-claimed slot.
        // SAFETY: idx < cap by the CAS bound; no other thread can
        // claim this idx because `reserved` has already moved past it.
        unsafe {
            (*self.slots[idx].get()).write(value);
        }

        // Step 3: wait for predecessors to commit, then commit our
        // slot. Predecessors hold lower idx values; each commits by
        // bumping `published` from N to N+1 in claim order. Once
        // `published` reaches `idx`, our slot is the next to commit.
        // Spin-wait via `spin_loop` hints the hardware to back off
        // (e.g., issue PAUSE on x86). After that, yield to let the
        // predecessor run if it has lost its core.
        let mut spins = 0;
        while self.published.load(Ordering::Acquire) != idx {
            if spins < SPINS {
                spins += 1;
                spin_loop();
            } else {
                yield_now();
            }
        }
        // `Release` store synchronises with the `Acquire` load in
        // readers (`count`, `as_slice`, `get`) so the value written
        // above is visible to any reader that observes `idx + 1`.
        self.published.store(idx + 1, Ordering::Release);

        Some(idx)
    }

    /// Returns the published prefix as a contiguous slice. Lock-free.
    /// The slice covers all slots committed at the moment of the call;
    /// commits happening concurrently with this call may publish new
    /// slots, but those will only appear in subsequent `as_slice`
    /// invocations.
    pub(super) fn as_slice(&self) -> &[T] {
        let len = self.published.load(Ordering::Acquire);
        // SAFETY: slots [0, len) are fully initialised and published
        // - their writers `Release`-stored the published counter to
        // values >= len + 1 after writing the value. The `Acquire`
        // load above synchronises with those stores.
        // `UnsafeCell<MaybeUninit<T>>` has the same layout as `T`, so
        // casting the base pointer is sound.
        unsafe { std::slice::from_raw_parts(self.slots.as_ptr() as *const T, len) }
    }

    /// Returns `&T` at logical index `idx`, or `None` if the slot has
    /// not yet been published. Lock-free.
    #[inline]
    pub(super) fn get(&self, idx: usize) -> Option<&T> {
        let len = self.published.load(Ordering::Acquire);
        if idx >= len {
            return None;
        }
        // SAFETY: idx < published => slot is fully committed.
        Some(unsafe { (*self.slots[idx].get()).assume_init_ref() })
    }

    /// Returns an iterator over `(index, &T)` pairs covering the
    /// published prefix at the moment of the call.
    #[inline]
    pub(super) fn iter(&self) -> Iter<'_, T> {
        Iter {
            slice: self.as_slice(),
            idx: 0,
        }
    }

    /// Returns the published prefix as a mutable contiguous slice.
    ///
    /// Requires `&mut self`, so the borrow checker forbids any
    /// concurrent `&self` operation (no concurrent `push`, `as_slice`,
    /// `get`, `iter`) for the lifetime of the returned slice. The
    /// `reserved`/`published` atomics are not modified by this method;
    /// only the contents of already-published slots are exposed for
    /// mutation. After the borrow ends, future concurrent `&self`
    /// operations observe the same atomic state as before, with the
    /// updated slot contents.
    ///
    /// Pair with `Arc::get_mut` (or `Arc::make_mut`) when the vec lives
    /// behind an `Arc`: an `&mut AppendOnlyVec` is only reachable when
    /// the Arc has a single strong reference, so no other holder can
    /// be reading or pushing.
    pub(super) fn as_mut_slice(&mut self) -> &mut [T] {
        // `published.get_mut()` is sound: we have unique access.
        let len = *self.published.get_mut();
        // SAFETY: slots [0, len) are fully initialised. `&mut self`
        // ensures exclusive access; no concurrent reader or writer
        // can observe a partially-mutated state.
        // `UnsafeCell<MaybeUninit<T>>` has the same layout as `T`, so
        // casting the base pointer to `*mut T` is sound.
        unsafe { std::slice::from_raw_parts_mut(self.slots.as_ptr() as *mut T, len) }
    }

    /// Returns a mutable iterator over the published prefix.
    ///
    /// Same `&mut self` exclusivity guarantee as `as_mut_slice`: no
    /// concurrent `&self` operation can run for the lifetime of the
    /// iterator. Use to edit existing entries in place when exclusive
    /// access is held.
    #[inline]
    pub(super) fn iter_mut(&mut self) -> std::slice::IterMut<'_, T> {
        self.as_mut_slice().iter_mut()
    }
}

unsafe impl<T: Send> Send for AppendOnlyVec<T> {}
unsafe impl<T: Send + Sync> Sync for AppendOnlyVec<T> {}

impl<T> std::ops::Index<usize> for AppendOnlyVec<T> {
    type Output = T;

    /// Panicking indexed access. Use [`get`](Self::get) for a fallible
    /// version. Panics if `idx` is out of range or not yet published.
    fn index(&self, idx: usize) -> &T {
        self.get(idx).unwrap_or_else(|| {
            panic!(
                "AppendOnlyVec index out of range or slot not yet published: {idx}"
            )
        })
    }
}

impl<T> Drop for AppendOnlyVec<T> {
    fn drop(&mut self) {
        // `published.get_mut()` is sound: we have unique access.
        let len = *self.published.get_mut();
        for i in 0..len {
            // SAFETY: i < published => slot is initialised.
            unsafe {
                (*self.slots[i].get()).assume_init_drop();
            }
        }
        // `CVec<UnsafeCell<MaybeUninit<T>>>` drops the cells; their
        // contents are `MaybeUninit` (no Drop), so nothing more to do.
    }
}

/// Iterator returned by [`AppendOnlyVec::iter`].
pub(super) struct Iter<'a, T> {
    slice: &'a [T],
    idx: usize,
}

impl<'a, T> Iterator for Iter<'a, T> {
    type Item = (usize, &'a T);

    fn next(&mut self) -> Option<(usize, &'a T)> {
        if self.idx >= self.slice.len() {
            return None;
        }
        let i = self.idx;
        let v = &self.slice[i];
        self.idx += 1;
        Some((i, v))
    }
}

// -------- tests --------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn push_under_cap_succeeds() {
        let v = AppendOnlyVec::<u32>::with_capacity(4);
        assert_eq!(v.push(10), Some(0));
        assert_eq!(v.push(20), Some(1));
        assert_eq!(v.count(), 2);
        assert_eq!(v.as_slice(), &[10, 20]);
    }

    #[test]
    fn push_past_cap_returns_none_and_leaves_state_unchanged() {
        let v = AppendOnlyVec::<u32>::with_capacity(2);
        assert_eq!(v.push(1), Some(0));
        assert_eq!(v.push(2), Some(1));
        // Cap reached; subsequent pushes return None without reserving
        // a slot. Count is unchanged.
        assert_eq!(v.push(3), None);
        assert_eq!(v.count(), 2);
        assert_eq!(v.as_slice(), &[1, 2]);
    }

    #[test]
    fn index_get_slice_agree() {
        let v = AppendOnlyVec::<String>::with_capacity(8);
        v.push("a".into());
        v.push("b".into());
        v.push("c".into());
        assert_eq!(&v[0], "a");
        assert_eq!(&v[1], "b");
        assert_eq!(v.get(2).map(String::as_str), Some("c"));
        assert!(v.get(3).is_none());
        let slice: &[String] = v.as_slice();
        assert_eq!(slice, &["a".to_string(), "b".into(), "c".into()]);
    }

    #[test]
    fn iter_yields_index_and_ref() {
        let v = AppendOnlyVec::<u32>::with_capacity(4);
        v.push(100);
        v.push(200);
        let pairs: Vec<(usize, u32)> = v.iter().map(|(i, x)| (i, *x)).collect();
        assert_eq!(pairs, vec![(0, 100), (1, 200)]);
    }

    #[test]
    fn iter_mut_edits_published_prefix() {
        let mut v = AppendOnlyVec::<String>::with_capacity(4);
        v.push("alpha".to_string());
        v.push("beta".to_string());
        v.push("gamma".to_string());

        for s in v.iter_mut() {
            s.make_ascii_uppercase();
        }

        assert_eq!(v.count(), 3);
        let snap: Vec<String> = v.iter().map(|(_, s)| s.clone()).collect();
        assert_eq!(snap, vec!["ALPHA", "BETA", "GAMMA"]);
    }

    #[test]
    fn as_mut_slice_covers_published_only() {
        let mut v = AppendOnlyVec::<u32>::with_capacity(8);
        v.push(1);
        v.push(2);
        v.push(3);
        let slice = v.as_mut_slice();
        assert_eq!(slice.len(), 3);
        for x in slice.iter_mut() {
            *x *= 10;
        }
        assert_eq!(v.as_slice(), &[10, 20, 30]);
    }

    #[test]
    fn iter_mut_empty_is_empty() {
        let mut v = AppendOnlyVec::<u32>::with_capacity(4);
        assert_eq!(v.iter_mut().count(), 0);
    }

    #[test]
    fn drop_releases_initialised_prefix() {
        // Arc<()> as a drop tracer: each clone bumps strong_count, drop
        // releases it. Push three clones, drop the vec, assert the count
        // returns to the original 1.
        let canary = Arc::new(());
        {
            let v = AppendOnlyVec::<Arc<()>>::with_capacity(8);
            v.push(canary.clone());
            v.push(canary.clone());
            v.push(canary.clone());
            assert_eq!(Arc::strong_count(&canary), 4);
        }
        assert_eq!(Arc::strong_count(&canary), 1);
    }

    /// Stress test: 16 threads each pushing 32 values against a cap of
    /// 256. Exactly 256 pushes succeed, 256 hit the cap. Count is
    /// exact; the published slice contains all 256 distinct accepted
    /// values with no leaks or torn writes.
    #[test]
    fn concurrent_push_honours_cap() {
        let v: Arc<AppendOnlyVec<u32>> = Arc::new(AppendOnlyVec::with_capacity(256));
        let mut handles = Vec::new();
        for t in 0..16u32 {
            let v = Arc::clone(&v);
            handles.push(thread::spawn(move || {
                let mut accepted = 0usize;
                for i in 0..32 {
                    if v.push(t * 32 + i).is_some() {
                        accepted += 1;
                    }
                }
                accepted
            }));
        }
        let total_accepted: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
        assert_eq!(total_accepted, 256);
        assert_eq!(v.count(), 256);
        let slice = v.as_slice();
        assert_eq!(slice.len(), 256);
        // All 512 distinct candidate values were either accepted or
        // rejected at the cap; no value is duplicated or lost.
        let mut seen = std::collections::HashSet::new();
        for &x in slice {
            assert!(seen.insert(x), "duplicate value in slice: {x}");
        }
    }

    /// Concurrent push interleaved with concurrent reads. Readers
    /// observe a strictly-growing prefix; every readable slot is
    /// fully published (no torn writes).
    #[test]
    fn concurrent_push_and_read() {
        let each = if cfg!(miri) { 10 } else { 1_000 };
        let v: Arc<AppendOnlyVec<u64>> = Arc::new(AppendOnlyVec::with_capacity(10_000));
        let writers: Vec<_> = (0..8u64)
            .map(|t| {
                let v = Arc::clone(&v);
                thread::spawn(move || {
                    for i in 0..each {
                        let _ = v.push(t * 1_000 + i);
                    }
                })
            })
            .collect();
        let readers: Vec<_> = (0..4)
            .map(|_| {
                let v = Arc::clone(&v);
                thread::spawn(move || {
                    let mut last_len = 0;
                    for _ in 0..each {
                        let s = v.as_slice();
                        assert!(s.len() >= last_len, "published prefix shrank");
                        last_len = s.len();
                        // Touch every element so a torn write would show
                        // up as a SEGV or assertion in MIRI.
                        let _sum: u64 = s.iter().sum();
                    }
                })
            })
            .collect();
        for w in writers {
            w.join().unwrap();
        }
        for r in readers {
            r.join().unwrap();
        }
        assert_eq!(v.count(), 8 * each as usize);
    }
}
