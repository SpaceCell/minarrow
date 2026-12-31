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

//! # **Internal module**
//!
//! Vtable implementations for SharedBuffer memory management backends.
//!
//! Defines static function tables for different buffer ownership models:
//! - `STATIC_VT`: Read-only static data (no reference counting)
//! - `PROMO_*_VT`: Lazy heap promotion variants for Vec<u8> and Vec64<u8>

use std::mem::offset_of;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::{ptr, slice};

use crate::Vec64;
use crate::structs::shared_buffer::SharedBuffer;
use crate::structs::shared_buffer::internal::pvec::{
    PromotableVec, promo_clone, promo_drop, promo_is_unique, promo64_clone, promo64_drop,
};

/// Function table for `SharedBuffer` backend-specific memory operations.
///
/// Static vtable enabling `SharedBuffer` to handle heterogeneous buffer sources
/// (Vec, Vec64, MMAP, static) through dynamic dispatch whilst remaining a small value type.
///
/// Enables zero-copy reference counting and safe deallocation. Clones and slices always
/// share the allocation. Extracting an owned `Vec` or `Vec64` reuses the original vector
/// when there are no other references and the buffer has not been sliced. The bytes are
/// copied in all other cases, as vectors have to own their whole allocation.
///
/// ### Fields
/// - `clone`: Increments reference count, returns new `SharedBuffer` sharing data
/// - `drop`: Decrements reference count, destroys storage if unique
/// - `is_unique`: Returns `true` if exclusively owned (refcount=1)
/// - `to_vec`: Extracts `Vec<u8>` as a `VecBin`, reusing the allocation where possible
/// - `to_vec64`: Like `to_vec` but produces SIMD-aligned `Vec64<u8>`
/// - `memfd_fd`: Returns the memfd file descriptor, or -1 if the buffer is not memfd-backed
///
/// `to_vec` and `to_vec64` set the header pointer to null when they reuse the allocation.
/// In all other cases the reference stays with the `SharedBuffer`, and is released when
/// it drops.
///
/// Each backend defines static `Vtable` instances (e.g., `OWNED_VT`, `STATIC_VT`)
/// assigned at buffer creation.
///
/// The table has a fixed layout, which allows code built with another compiler to copy
/// and free the buffer.
#[repr(C)]
pub(crate) struct Vtable {
    pub(crate) clone:
        unsafe extern "C-unwind" fn(&AtomicPtr<()>, *const u8, usize) -> SharedBuffer,
    pub(crate) drop: unsafe extern "C-unwind" fn(&mut AtomicPtr<()>, *const u8, usize),
    pub(crate) is_unique: unsafe extern "C-unwind" fn(&AtomicPtr<()>) -> bool,
    pub(crate) to_vec: unsafe extern "C-unwind" fn(&AtomicPtr<()>, *const u8, usize) -> VecBin,
    pub(crate) to_vec64:
        unsafe extern "C-unwind" fn(&AtomicPtr<()>, *const u8, usize) -> Vec64<u8>,
    /// Returns the memfd file descriptor if this buffer is backed by a memfd.
    /// Returns -1 for non-memfd backends.
    #[cfg_attr(not(all(target_os = "linux", feature = "memfd")), allow(dead_code))]
    pub(crate) memfd_fd: unsafe extern "C-unwind" fn(&AtomicPtr<()>) -> i32,
}

// Compile-time checks for the size and field positions that C programs rely on.
const _: () = {
    const WORD: usize = size_of::<usize>();
    assert!(size_of::<Vtable>() == 6 * WORD);
    assert!(align_of::<Vtable>() == align_of::<usize>());
    assert!(offset_of!(Vtable, clone) == 0);
    assert!(offset_of!(Vtable, drop) == WORD);
    assert!(offset_of!(Vtable, is_unique) == 2 * WORD);
    assert!(offset_of!(Vtable, to_vec) == 3 * WORD);
    assert!(offset_of!(Vtable, to_vec64) == 4 * WORD);
    assert!(offset_of!(Vtable, memfd_fd) == 5 * WORD);

    assert!(size_of::<VecBin>() == 3 * WORD);
    assert!(align_of::<VecBin>() == align_of::<usize>());
    assert!(offset_of!(VecBin, ptr) == 0);
    assert!(offset_of!(VecBin, len) == WORD);
    assert!(offset_of!(VecBin, cap) == 2 * WORD);
};

/// A `Vec<u8>` in fixed-layout form.
///
/// Converts to and from `Vec<u8>` without copying. The memory is only freed once it is
/// converted back.
#[repr(C)]
pub(crate) struct VecBin {
    ptr: *mut u8,
    len: usize,
    cap: usize,
}

impl From<Vec<u8>> for VecBin {
    #[inline]
    fn from(v: Vec<u8>) -> Self {
        let (ptr, len, cap) = v.into_raw_parts();
        Self { ptr, len, cap }
    }
}

impl From<VecBin> for Vec<u8> {
    #[inline]
    fn from(v: VecBin) -> Self {
        // SAFETY: the fields are private, and always come from a `Vec<u8>`.
        unsafe { Vec::from_raw_parts(v.ptr, v.len, v.cap) }
    }
}

/// Copies the bytes into a new `Vec<u8>`.
pub(crate) unsafe extern "C-unwind" fn copy_to_vec(
    _: &AtomicPtr<()>,
    p: *const u8,
    l: usize,
) -> VecBin {
    unsafe { slice::from_raw_parts(p, l) }.to_vec().into()
}

/// Copies the bytes into a new `Vec64<u8>`.
pub(crate) unsafe extern "C-unwind" fn copy_to_vec64(
    _: &AtomicPtr<()>,
    p: *const u8,
    l: usize,
) -> Vec64<u8> {
    let mut v = Vec64::with_capacity(l);
    unsafe {
        v.extend_from_slice(slice::from_raw_parts(p, l));
    }
    v
}

/// Returns -1, as the buffer is not backed by a memfd.
pub(crate) extern "C-unwind" fn no_memfd_fd(_: &AtomicPtr<()>) -> i32 {
    -1
}

extern "C-unwind" fn static_clone(_: &AtomicPtr<()>, p: *const u8, l: usize) -> SharedBuffer {
    SharedBuffer {
        ptr: p,
        len: l,
        data: AtomicPtr::new(ptr::null_mut()),
        vtable: &STATIC_VT,
    }
}

extern "C-unwind" fn static_drop(_: &mut AtomicPtr<()>, _: *const u8, _: usize) {}

extern "C-unwind" fn static_is_unique(_: &AtomicPtr<()>) -> bool {
    true
}

/// Vtable for static/const data requiring no reference counting.
pub(crate) static STATIC_VT: Vtable = Vtable {
    clone: static_clone,
    drop: static_drop,
    is_unique: static_is_unique,
    to_vec: copy_to_vec,
    to_vec64: copy_to_vec64,
    memfd_fd: no_memfd_fd,
};

/// Returns the original vector when there are no other references and the buffer has not
/// been sliced. The bytes are copied otherwise.
unsafe extern "C-unwind" fn promo_to_vec(h: &AtomicPtr<()>, p: *const u8, l: usize) -> VecBin {
    let raw = h.load(Ordering::Acquire) as *mut PromotableVec<Vec<u8>>;
    if !raw.is_null() && promo_is_unique::<Vec<u8>>(h) {
        let inner = unsafe { &(*raw).inner };
        // Slices are copied, as the original vector covers more than their bytes.
        if ptr::eq(inner.as_ptr(), p) && inner.len() == l {
            h.store(ptr::null_mut(), Ordering::Release);
            return unsafe { Box::from_raw(raw) }.inner.into();
        }
    }
    unsafe { copy_to_vec(h, p, l) }
}

/// Vtable for Vec<u8> with lazy heap promotion (even variant).
pub(crate) static PROMO_EVEN_VT: Vtable = Vtable {
    clone: promo_clone,
    drop: promo_drop,
    is_unique: promo_is_unique::<Vec<u8>>,
    to_vec: promo_to_vec,
    to_vec64: copy_to_vec64,
    memfd_fd: no_memfd_fd,
};

/// Vtable for Vec<u8> with lazy heap promotion (odd variant).
pub(crate) static PROMO_ODD_VT: Vtable = Vtable {
    memfd_fd: no_memfd_fd,
    ..PROMO_EVEN_VT
};

/// Returns the original vector when there are no other references and the buffer has not
/// been sliced. The bytes are copied otherwise.
unsafe extern "C-unwind" fn promo64_to_vec64(
    h: &AtomicPtr<()>,
    p: *const u8,
    l: usize,
) -> Vec64<u8> {
    let raw = h.load(Ordering::Acquire) as *mut PromotableVec<Vec64<u8>>;
    if !raw.is_null() && promo_is_unique::<Vec64<u8>>(h) {
        let inner = unsafe { &(*raw).inner };
        // Slices are copied, as the original vector covers more than their bytes.
        if ptr::eq(inner.as_ptr(), p) && inner.len() == l {
            h.store(ptr::null_mut(), Ordering::Release);
            return unsafe { Box::from_raw(raw) }.inner;
        }
    }
    unsafe { copy_to_vec64(h, p, l) }
}

/// Vtable for Vec64<u8> with lazy heap promotion (even variant).
pub(crate) static PROMO64_EVEN_VT: Vtable = Vtable {
    clone: promo64_clone,
    drop: promo64_drop,
    is_unique: promo_is_unique::<Vec64<u8>>,
    to_vec: copy_to_vec,
    to_vec64: promo64_to_vec64,
    memfd_fd: no_memfd_fd,
};

/// Vtable for Vec64<u8> with lazy heap promotion (odd variant).
pub(crate) static PROMO64_ODD_VT: Vtable = Vtable {
    memfd_fd: no_memfd_fd,
    ..PROMO64_EVEN_VT
};
