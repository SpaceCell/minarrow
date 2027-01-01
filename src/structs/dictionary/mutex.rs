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

//! # Shard lock
//!
//! Mutex that is stored in one `AtomicU32`.
//!
//! Threads spin briefly when the lock is held, and then sleep until it is
//! released. See [`futex`](super::futex) for how they sleep and wake.
//!
//! ## Changes
//! - `lock` is a function that receives the `AtomicU32`, and returns the guard.
//! - `try_lock` and poisoning are left out.
//!
//! Adapted from the Rust standard library, `std/src/sys/sync/mutex/futex.rs` in
//! `nightly-2026-10-04`. Copyright (c) The Rust Project Contributors, used under the
//! Apache License, Version 2.0.

use std::hint::spin_loop;
use std::marker::PhantomData;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};

use super::futex::{futex_wait, futex_wake};

pub(super) const UNLOCKED: u32 = 0;
pub(super) const LOCKED: u32 = 1; // locked, no other threads waiting
pub(super) const CONTENDED: u32 = 2; // locked, and other threads waiting (contended)

/// Holds the lock until it is dropped, including after a panic.
pub(super) struct MutexGuard<'a> {
    futex: &'a AtomicU32,
    /// Keeps the guard on the thread that acquired the lock.
    not_send: PhantomData<*mut ()>,
}

/// Acquires the lock, waiting while another thread holds it.
#[inline]
pub(super) fn lock(futex: &AtomicU32) -> MutexGuard<'_> {
    if futex.compare_exchange(UNLOCKED, LOCKED, Acquire, Relaxed).is_err() {
        lock_contended(futex);
    }
    MutexGuard { futex, not_send: PhantomData }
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

impl Drop for MutexGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if self.futex.swap(UNLOCKED, Release) == CONTENDED {
            // We only wake up one thread. When that thread locks the mutex, it
            // will mark the mutex as CONTENDED (see lock_contended above),
            // which makes sure that any other waiting threads will also be
            // woken up eventually.
            wake(self.futex);
        }
    }
}

#[cold]
fn wake(futex: &AtomicU32) {
    futex_wake(futex);
}
