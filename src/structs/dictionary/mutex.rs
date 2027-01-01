// Copyright 2025-2027 Peter G. Bower. All Rights Reserved.

//! # Shard lock
//!
//! Mutex that is stored in one `AtomicU32`.
//!
//! Adapted from the Rust standard library, `std/src/sys/sync/mutex/futex.rs` in
//! `nightly-2026-10-04`. Copyright (c) The Rust Project Contributors, used under the
//! Apache License, Version 2.0.
//!
//! Threads spin briefly when the lock is held, and then sleep until it is
//! released. See [`futex`](super::futex) for how they sleep and wake.

use std::hint::spin_loop;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};

use super::futex::{futex_wait, futex_wake};

pub(super) const UNLOCKED: u32 = 0;
pub(super) const LOCKED: u32 = 1; // locked, no other threads waiting
pub(super) const CONTENDED: u32 = 2; // locked, and other threads waiting (contended)

/// Takes the lock, waiting while another thread holds it.
#[inline]
pub(super) fn lock(futex: &AtomicU32) {
    if futex.compare_exchange(UNLOCKED, LOCKED, Acquire, Relaxed).is_err() {
        lock_contended(futex);
    }
}

#[cold]
fn lock_contended(futex: &AtomicU32) {
    // Spin first to speed things up if the lock is released quickly.
    let mut state = spin(futex);

    // If it's unlocked now, attempt to take the lock
    // without marking it as contended.
    if state == UNLOCKED {
        match futex.compare_exchange(UNLOCKED, LOCKED, Acquire, Relaxed) {
            Ok(_) => return, // Locked!
            Err(s) => state = s,
        }
    }

    loop {
        // Put the lock in contended state.
        // We avoid an unnecessary write if it as already set to CONTENDED,
        // to be friendlier for the caches.
        if state != CONTENDED && futex.swap(CONTENDED, Acquire) == UNLOCKED {
            // We changed it from UNLOCKED to CONTENDED, so we just successfully locked it.
            return;
        }

        // Wait for the futex to change state, assuming it is still CONTENDED.
        futex_wait(futex, CONTENDED);

        // Spin again after waking up.
        state = spin(futex);
    }
}

fn spin(futex: &AtomicU32) -> u32 {
    let mut spin = 100;
    loop {
        // We only use `load` (and not `swap` or `compare_exchange`)
        // while spinning, to be easier on the caches.
        let state = futex.load(Relaxed);

        // We stop spinning when the mutex is UNLOCKED,
        // but also when it's CONTENDED.
        if state != LOCKED || spin == 0 {
            return state;
        }

        spin_loop();
        spin -= 1;
    }
}

/// Releases the lock.
///
/// # Safety
/// The current thread must hold the lock.
#[inline]
pub(super) unsafe fn unlock(futex: &AtomicU32) {
    if futex.swap(UNLOCKED, Release) == CONTENDED {
        // We only wake up one thread. When that thread locks the mutex, it
        // will mark the mutex as CONTENDED (see lock_contended above),
        // which makes sure that any other waiting threads will also be
        // woken up eventually.
        wake(futex);
    }
}

#[cold]
fn wake(futex: &AtomicU32) {
    futex_wake(futex);
}
