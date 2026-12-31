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

//! # Replacement by value
//!
//! Replaces the value behind a `&mut` reference through a closure that consumes it.
//!
//! Lifted from the Rust standard library, `alloc/src/collections/btree/mem.rs` in
//! `nightly-2026-10-04`. Copyright (c) The Rust Project Contributors, used under the
//! MIT licence, which is reproduced in `NOTICE`. The changes are listed in
//! [`ctext_map`](super).

use std::{mem, process, ptr};

/// This replaces the value behind the `v` unique reference by calling the
/// relevant function.
///
/// If a panic occurs in the `change` closure, the entire process will be aborted.
#[inline]
pub(super) fn take_mut<T>(v: &mut T, change: impl FnOnce(T) -> T) {
    replace(v, |value| (change(value), ()))
}

/// This replaces the value behind the `v` unique reference by calling the
/// relevant function, and returns a result obtained along the way.
///
/// If a panic occurs in the `change` closure, the entire process will be aborted.
#[inline]
pub(super) fn replace<T, R>(v: &mut T, change: impl FnOnce(T) -> (T, R)) -> R {
    struct PanicGuard;
    impl Drop for PanicGuard {
        fn drop(&mut self) {
            process::abort()
        }
    }
    let guard = PanicGuard;
    // SAFETY: v is valid for reads and we write a new value before returning.
    let value = unsafe { ptr::read(v) };
    let (new_value, ret) = change(value);
    // SAFETY: new_value is T and v is valid for writes.
    unsafe {
        ptr::write(v, new_value);
    }
    mem::forget(guard);
    ret
}
