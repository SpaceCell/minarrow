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

//! # **Buffer** - *Unified owned/shared data storage*
//!
//! Buffer backs most inner Array types in *Minarrow* (`IntegerArray`, `FloatArray`, `CategoricalArray`, `StringArray`, `DatetimeArray`).
//!
//! # Design
//! `Buffer<T>` abstracts over two storage backends:
//! - **Owned**: [`Vec64<T>`] - an internally aligned, 64-byte, heap-allocated vector optimised
//!   for SIMD kernels.
//! - **Shared**: [`SharedBuffer`] - a zero-copy, read-only window into externally owned memory
//!   (e.g. memory-mapped files, network streams).
//! - Whilst it would be simpler to avoid an extra abstraction *(putting `Vec64` directly in the above types)*,
//! that would mean data would be copied from those external sources breaking zero-copy guarantees.
//! Hence, we make it invisible for all common use cases through the implementation of deref, indexing,
//! and other common traits + fns.
//!
//! ## Purpose
//! - Provide `Vec`-like ergonomics and performance for owned data.
//! - Allow *in-place* processing of externally sourced buffers without copy overhead,
//!   subject to alignment constraints.
//! - Enforce copy-on-write for any mutation of shared data for safety-first.
//! - It's primarily for internal use, but advanced users may want to use it directly.
//!
//! ## Behaviour
//! - **Read-only ops** (`&[T]` slicing, iteration, parallel reads) operate directly on the
//!   backing memory regardless of ownership.
//! - **Mutating ops** (push, splice, clear, etc.) transparently convert shared buffers into
//!   owned `Vec64<T>` before modifying.
//! - All owned buffers are guaranteed 64-byte aligned for predictable SIMD performance.
//! - Shared buffers *may* be 64-byte aligned - if not, they are cloned into an aligned `Vec64<T>`
//!   on ingestion.
//!
//! ## Alignment rules
//! - `Vec64<T>` is always 64-byte aligned.
//! - Shared buffers must be validated by the caller for both type and SIMD alignment. The
//!   `from_shared` and `from_shared_raw` constructors enforce alignment checks and perform
//!   cloning if needed.
//! - The Arrow spec allows both 8-byte and 64-byte alignment; Minarrow prefers 64-byte for
//!   optimal SIMD kernels.
//!
//! ## Safety notes
//! - When using `from_shared_raw`, the pointer must be valid, correctly aligned for `T`,
//!   and must lie entirely within the lifetime of the provided `Arc<[u8]>`.
//! - For externally supplied memory, alignment should be ensured at source - *Minarrow*’s
//!   IO paths (e.g. via *Lightstream-IO*) guarantee it.
//!
//! ## Typical use
//! ```rust
//! use minarrow::{Buffer, vec64};
//!
//! // Owned buffer
//! let mut b = Buffer::from(vec64![1u32, 2, 3]);
//! b.push(4);
//! assert_eq!(b.as_slice(), &[1, 2, 3, 4]);
//!
//! // Shared buffer (read-only until mutation)
//! use std::sync::Arc;
//! let raw = vec64![10u8, 20, 30];
//! let arc: Arc<[u8]> = Arc::from(&raw[..]);
//! let shared = unsafe { Buffer::from_shared_raw(arc.clone(), arc.as_ptr(), arc.len()) };
//! assert_eq!(shared[1], 20);
//! ```
//!
//! This type is Send + Sync (subject to `T`) and implements most of the `Vec` and slice
//! interfaces for smooth interoperability.

use std::fmt::{Display, Formatter};
use std::hint::unreachable_unchecked;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut, RangeBounds};
use std::ptr::NonNull;
use std::{fmt, mem};

use crate::log::warn;

use crate::Vec64;
use crate::structs::shared_buffer::SharedBuffer;
use crate::traits::print::{MAX_PREVIEW, preview_len};
#[cfg(all(target_os = "linux", feature = "memfd"))]
use crate::traits::type_unions::Numeric;

/// # Buffer
///
/// Data buffer abstraction that blends the standard 64-byte aligned Vec data buffer,
/// with an externally backed and borrowed source such as memory-mapped files
/// or network streams.
///
/// This includes external:
/// 1. **Filesystem IO** (e.g., memory-mapped IPC files, datasets on disk)
/// 2. **Network IO** (e.g., `WebTransport`, `Websockets`, `gRPC` *(without Protobuf)*, etc.)
///
/// ## Purpose
/// At the cost of a layer of abstraction, it enables working with external data
/// in-place and without additional copy overhead, directly at the source.
///
/// We eliminate as much indirection as possible for the owned case (`Vec64<T>`),
/// so typical workloads remain clean and fast.
///
/// ### Behaviour:
/// - **Semantically equivalent to `Vec64<T>`** in most contexts, but may be backed by shared memory.
/// - **Read-only operations** (e.g., `&[T]` slices, SIMD kernels, iteration) work directly on the buffer
///   zero-copy, regardless of ownership.
/// - **Mutation operations** always copy the shared buffer into an owned `Vec64<T>` on first write (**even
/// in cases where there is Arc uniqueness**), for safety, as we cannot guarantee control of the source.
/// - For **owned buffers**, `Deref` and method forwarding make this behave exactly like `Vec64<T>`.
/// - The only divergence is in struct initialisers, where `.into()` is required when populating fields
///   like `IntegerArray<T>`, `FloatArray<T>`, etc. This is the unfortunate trade-off.
///
/// ### Safety:
/// - The caller is responsible for ensuring that the `Shared` buffer is also 64-byte aligned in any context
/// where it matters, such as any SIMD kernels that rely on it.
/// - In `Minarrow`, through the standard library paths that construct `Shared` buffers, for e.g., `TableStreamReader`,
/// we check for this alignment upfront and the path is faster if it is pre-aligned. `TableStreamWriter` writes it
/// aligned by default, but IPC writers from other crates *(e.g., `Arrow-Rs`, `Arrow2` etc., at the time of writing)*
/// use 8-byte alignment, and may for e.g., check at kernel run-time.
/// - The Arrow specification confirms both are valid, with 64-byte being the optimal format for SIMD.
///
/// ### Layout
/// The layout is C-ABI compatible, and pointer and length are in the same position for
/// owned and shared buffers.
#[repr(C)]
pub struct Buffer<T> {
    storage: Storage<T>,
}

/// Internal memory ownership tracking store
/// for `Buffer`
///
/// The layout is C-ABI compatible, with the pointer and length in the same position for every
/// variant below. The variant numbers are part of the layout.
///
/// Buffers of references cannot be converted to a shorter lifetime, as this would allow
/// short-lived references to be written to memory that outlives them:
///
/// ```compile_fail
/// use minarrow::Buffer;
///
/// fn shorten<'a>(buffer: Buffer<&'static str>) -> Buffer<&'a str> {
///     buffer
/// }
/// ```
#[repr(C, u8)]
enum Storage<T> {
    Owned(Vec64<T>) = 0,
    Shared {
        ptr: NonNull<T>, // first element of the window
        len: usize,      // element count
        owner: SharedBuffer,
    } = 1,
    // The number 2 is reserved.
    /// Non-owning in-place mutable view over an externally owned window.
    ///
    /// Reads and writes go straight through the raw pointer with no
    /// copy-on-write. The window neither frees nor reallocates its memory, so
    /// growth operations are rejected. The caller owns the backing allocation
    /// and guarantees it outlives the view and that no other reference aliases
    /// the same elements.
    UnsafeMut {
        ptr: NonNull<T>,
        len: usize, // element count
        // Prevents conversion to a buffer of shorter-lived references.
        _invariant: PhantomData<*mut T>,
    } = 3,
}

// Compile-time checks for the C-ABI compatible layout.
const _: () = {
    const WORD: usize = size_of::<usize>();
    assert!(size_of::<Buffer<i64>>() == 7 * WORD);
    assert!(align_of::<Buffer<i64>>() == align_of::<usize>());

    /// Checks the storage number, pointer and length by reading them from their fixed positions.
    const fn check(storage: Storage<()>, number: u8, ptr: NonNull<()>, len: usize) {
        let buffer = Buffer { storage };
        let start = std::ptr::from_ref(&buffer).cast::<u8>();
        // SAFETY: every read is within `buffer`. `ptr` is dangling, and can therefore be
        // read as an integer at compile time.
        unsafe {
            assert!(start.read() == number);
            let expected = std::ptr::from_ref(&ptr).cast::<usize>().read();
            assert!(start.add(WORD).cast::<usize>().read() == expected);
            assert!(start.add(2 * WORD).cast::<usize>().read() == len);
        }
        mem::forget(buffer);
    }

    let ptr = NonNull::dangling();
    check(Storage::Owned(Vec64::new()), 0, ptr, 0);
    check(Storage::Shared { ptr, len: 7, owner: SharedBuffer::new() }, 1, ptr, 7);
    check(Storage::UnsafeMut { ptr, len: 7, _invariant: PhantomData }, 3, ptr, 7);
};

impl<T: Clone> Buffer<T> {
    /// Construct an owned buffer from a slice, copying the data into an aligned Vec64.
    #[inline]
    pub fn from_slice(slice: &[T]) -> Self {
        let mut v = Vec64::with_capacity(slice.len());
        v.extend_from_slice(slice);
        Buffer::from_vec64(v)
    }
}

impl<T> Buffer<T> {
    /// Construct from an owned Vec64<T>.
    #[inline]
    pub fn from_vec64(v: Vec64<T>) -> Self {
        Self {
            storage: Storage::Owned(v),
        }
    }

    /// Construct a non-owning, in-place mutable view over a borrowed window.
    ///
    /// Reads and writes act directly on `[ptr, ptr + len)` with no
    /// copy-on-write. The view never frees or reallocates, so growth operations
    /// (`push`, `resize`, `reserve`, ...) raise a panic.
    ///
    /// This generally should not be used. It exists for the one case where
    /// several threads each mutate a disjoint window of a single allocation that
    /// is known to be the sole instance, and presenting each window as an
    /// ordinary `Buffer<T>` avoids per-window allocation.
    ///
    /// # Safety
    /// The caller guarantees that:
    /// - `ptr` is valid and writable for `len` elements of `T` for the whole
    ///   life of the returned buffer.
    /// - The backing allocation outlives the returned buffer.
    /// - No other reference reads or writes the same `[ptr, ptr + len)` elements
    ///   while this buffer is live.
    /// - `ptr` is aligned for `T`.
    #[inline]
    pub unsafe fn from_unsafe_mut(ptr: *mut T, len: usize) -> Self {
        Self {
            storage: Storage::UnsafeMut {
                // SAFETY: the caller guarantees that `ptr` is valid, therefore it is not null.
                ptr: unsafe { NonNull::new_unchecked(ptr) },
                len,
                _invariant: PhantomData,
            },
        }
    }

    /// Construct a buffer as a view over a SharedBuffer (zero-copy, read-only).
    /// Caller must ensure [u8] slice is valid and aligned for T.
    ///
    /// # Behaviour
    /// - non-aligned copies into a fresh vec64
    /// - This is true even for memory mapped files, and is a notable trade-off, which can be avoided by
    /// using *Minarrow*s IPC writer from the sibling *Lightstream-IO* crate.
    #[inline]
    pub fn from_shared(owner: SharedBuffer) -> Self {
        let bytes = owner.as_slice();
        // Empty byte slices have no meaningful alignment - their
        // pointer is allocator-determined (often the type's
        // align_of() dangling sentinel) and there is nothing to read.
        // Skip the alignment assertions and return an empty owned
        // buffer; round-trips through SharedBuffer for zero-row
        // columns work without panicking.
        if bytes.is_empty() {
            return Self {
                storage: Storage::Owned(Vec64::new()),
            };
        }
        let size_of_t = std::mem::size_of::<T>();
        let ptr_usize = bytes.as_ptr() as usize;
        let align = std::mem::align_of::<T>();
        let needs_alignment = ptr_usize % 64 != 0;
        let correct_type_align = ptr_usize % align == 0;

        if needs_alignment {
            warn!(
                "Buffer::from_shared: underlying SharedBuffer {:p} not 64-byte aligned, cloning to owned Vec64<T>.",
                bytes.as_ptr()
            );
            assert_eq!(
                ptr_usize % align,
                0,
                "Underlying SharedBuffer is not properly aligned for T"
            );
            assert_eq!(
                bytes.len() % size_of_t,
                0,
                "Underlying SharedBuffer is not a valid T slice"
            );
            let len = bytes.len() / size_of_t;
            let mut v = Vec64::with_capacity(len);
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr() as *const T, v.as_mut_ptr(), len);
                v.set_len(len);
            }
            return Buffer::from_vec64(v);
        }

        assert!(
            correct_type_align,
            "Underlying SharedBuffer is not properly aligned for T"
        );
        assert_eq!(
            bytes.len() % size_of_t,
            0,
            "Underlying SharedBuffer is not a valid T slice"
        );
        let len = bytes.len() / size_of_t;
        Self {
            storage: Storage::Shared {
                ptr: NonNull::from(bytes).cast(),
                len,
                owner,
            },
        }
    }

    /// Construct a zero-copy buffer as a window into a SharedBuffer.
    ///
    /// The buffer views elements `[offset .. offset + len]` of type T within
    /// the shared allocation. The SharedBuffer is cloned (via a refcount bump)
    /// so the underlying memory stays alive.
    ///
    /// This is used by Matrix::to_table to create per-column FloatArray
    /// buffers that all share the same contiguous allocation.
    ///
    /// # Panics
    /// Panics if the window extends past the end of the SharedBuffer, or if a non-empty
    /// window is not aligned for T.
    #[inline]
    pub fn from_shared_column(owner: SharedBuffer, offset: usize, len: usize) -> Self {
        let byte_len = owner.len();
        let elem_size = std::mem::size_of::<T>();
        assert!(
            elem_size > 0
                && offset
                    .checked_add(len)
                    .and_then(|end| end.checked_mul(elem_size))
                    .map_or(false, |byte_end| byte_end <= byte_len),
            "from_shared_column: offset {} + len {} (x{}B) exceeds allocation of {} bytes",
            offset, len, elem_size, byte_len
        );
        // SAFETY: the window is within the shared allocation, as checked above.
        let ptr = unsafe { NonNull::from(owner.as_slice()).cast::<T>().add(offset) };
        assert!(
            len == 0 || ptr.is_aligned(),
            "from_shared_column: pointer {:p} is not aligned to {} bytes",
            ptr, std::mem::align_of::<T>()
        );
        // Replace the pointer when an empty window is unaligned, as Rust requires an aligned
        // pointer even for empty slices.
        if len == 0 && !ptr.is_aligned() {
            let owner = SharedBuffer::new();
            let ptr = NonNull::from(owner.as_slice()).cast();
            return Self {
                storage: Storage::Shared { ptr, len, owner },
            };
        }
        Self {
            storage: Storage::Shared { ptr, len, owner },
        }
    }

    /// Construct a zero-copy buffer from an Arc-backed foreign allocation.
    ///
    /// Because all `Minarrow` types work off 64-byte alignment at the outset
    /// for SIMD compatibility *(streamlining downstream management and kernel
    /// usage)*, we establish whether there is alignment during the creation
    /// process here. If an external buffer *(including network bytes, etc.)* is
    /// 64-byte aligned, it becomes a `SharedBuffer` here, where zero-copy
    /// slicing is available. However, if the data is not aligned, it raises
    /// a message and copies the data into a Vec64 aligned buffer.
    ///
    /// We provide network ready data transfer and IO that guarantees this
    /// through the *Lightstream-IO* crate, if you don't want to manage this yourself.
    ///
    /// # Safety
    /// - ptr must be valid, readable for len T elements
    /// - Must point *within* the Arc (owner) buffer
    /// - Alignment is caller's responsibility
    #[inline]
    pub unsafe fn from_shared_raw(arc: std::sync::Arc<[u8]>, ptr: *const T, len: usize) -> Self {
        assert!(!ptr.is_null());
        let align = std::mem::align_of::<T>();
        let ptr_usize = ptr as usize;

        // 64-byte alignment check for SIMD
        let needs_alignment = ptr_usize % 64 != 0;
        let correct_type_align = ptr_usize % align == 0;

        if !correct_type_align {
            panic!(
                "Buffer::from_shared_raw: pointer {ptr:p} is not aligned to {} bytes",
                align
            );
        }

        if needs_alignment {
            warn!(
                "Buffer::from_shared_raw: pointer {ptr:p} is not 64-byte aligned, cloning to owned Vec64<T>."
            );
            // Defensive fallback: copy to a properly aligned Vec64<T>
            let mut v = Vec64::with_capacity(len);
            unsafe { std::ptr::copy_nonoverlapping(ptr, v.as_mut_ptr(), len) };
            unsafe { v.set_len(len) };
            return Buffer::from_vec64(v);
        }

        // Wrap the Arc<[u8]> in a SharedBuffer
        let shared = SharedBuffer::from_owner(arc);

        // Compute the byte‑offset into that shared slice
        let base = shared.as_slice().as_ptr() as usize;
        let p = ptr_usize;
        let byte_offset = p
            .checked_sub(base)
            .expect("Buffer::from_shared_raw: pointer not in Arc<[u8]> region");

        // Now slice out exactly `len` T‑elements
        let byte_len = len * std::mem::size_of::<T>();
        let owner_slice = shared.slice(byte_offset..byte_offset + byte_len);

        Self {
            storage: Storage::Shared {
                ptr: NonNull::from(owner_slice.as_slice()).cast(),
                len,
                owner: owner_slice,
            },
        }
    }

    /// Create a buffer backed by memfd for zero-copy cross-process sharing.
    ///
    /// The buffer is allocated in a memfd (anonymous file-backed memory) that can
    /// be shared with other processes by passing the file descriptor. Other processes can
    /// read the buffer, but not write to it.
    ///
    /// # Arguments
    /// * `name` - Name for the memfd (visible in `/proc/pid/fd/`)
    /// * `len` - Number of T elements to allocate
    ///
    /// # Returns
    /// A Buffer backed by memfd, or IO error
    ///
    /// # Example
    /// ```rust,ignore
    /// // Parent process
    /// let buffer: Buffer<i64> = Buffer::from_memfd("my_data", 1000)?;
    /// let fd = buffer.memfd_fd().unwrap();  // Pass this to child
    ///
    /// // Child process
    /// let buffer: Buffer<i64> = Buffer::from_memfd_remote(parent_pid, fd, 1000)?;
    /// // Same physical memory!
    /// ```
    ///
    /// # Platform
    /// Linux only - `memfd_create` is a Linux-specific syscall
    ///
    /// # Element types
    /// Limited to numbers through [`Numeric`], as they are valid for any bytes that
    /// the memory contains.
    ///
    /// ```rust,compile_fail,E0277
    /// use minarrow::Buffer;
    ///
    /// let buffer = Buffer::<&'static str>::from_memfd("my_data", 8);
    /// ```
    #[cfg(all(target_os = "linux", feature = "memfd"))]
    pub fn from_memfd(name: &str, len: usize) -> std::io::Result<Self>
    where
        T: Numeric,
    {
        use std::io::{Error, ErrorKind};

        use crate::structs::shared_buffer::MemfdBuffer;

        let byte_size = len.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
            Error::new(ErrorKind::InvalidInput, "len * size_of::<T>() overflows")
        })?;
        let memfd = MemfdBuffer::new(name, byte_size, false)?;
        // Use from_memfd_owner to preserve fd extraction capability
        let shared = SharedBuffer::from_memfd_owner(memfd);

        Ok(Self {
            storage: Storage::Shared {
                ptr: NonNull::from(shared.as_slice()).cast(),
                len,
                owner: shared,
            },
        })
    }

    /// Open a memfd-backed buffer from another process.
    ///
    /// Uses `/proc/{pid}/fd/{fd}` to access the memfd from the creator process.
    /// The result shares the same physical memory as the original buffer, and is
    /// read-only. Operations that modify it copy the data first.
    ///
    /// # Arguments
    /// * `creator_pid` - PID of the process that created the memfd
    /// * `fd` - File descriptor number in the creator's process
    /// * `len` - Number of T elements in the buffer
    ///
    /// # Returns
    /// A Buffer backed by the same memfd memory, or IO error
    ///
    /// # Security
    /// Requires either:
    /// - Same user as the creator process, or
    /// - CAP_SYS_PTRACE capability
    ///
    /// # Platform
    /// Linux only
    ///
    /// # Element types
    /// Limited to numbers through [`Numeric`], as they are valid for any bytes that
    /// the memory contains.
    ///
    /// ```rust,compile_fail,E0277
    /// use minarrow::Buffer;
    ///
    /// let buffer = Buffer::<bool>::from_memfd_remote(1, 3, 8);
    /// ```
    #[cfg(all(target_os = "linux", feature = "memfd"))]
    pub fn from_memfd_remote(
        creator_pid: u32,
        fd: std::os::unix::io::RawFd,
        len: usize,
    ) -> std::io::Result<Self>
    where
        T: Numeric,
    {
        use std::io::{Error, ErrorKind};

        use crate::structs::shared_buffer::MemfdBuffer;

        let byte_size = len.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
            Error::new(ErrorKind::InvalidInput, "len * size_of::<T>() overflows")
        })?;
        let memfd = MemfdBuffer::open(creator_pid, fd, byte_size)?;
        // Use from_memfd_owner to preserve fd extraction capability
        let shared = SharedBuffer::from_memfd_owner(memfd);

        Ok(Self {
            storage: Storage::Shared {
                ptr: NonNull::from(shared.as_slice()).cast(),
                len,
                owner: shared,
            },
        })
    }

    /// Returns the memfd file descriptor if this buffer is backed by a memfd.
    ///
    /// Use this to pass the fd to other processes for zero-copy sharing.
    ///
    /// # Returns
    /// - `Some(fd)` if the buffer is memfd-backed
    /// - `None` if the buffer is owned or backed by other shared memory types
    ///
    /// # Example
    /// ```rust,ignore
    /// let buffer: Buffer<i64> = Buffer::from_memfd("data", 1000)?;
    /// if let Some(fd) = buffer.memfd_fd() {
    ///     // Pass fd to child process
    /// }
    /// ```
    #[cfg(all(target_os = "linux", feature = "memfd"))]
    pub fn memfd_fd(&self) -> Option<i32> {
        match &self.storage {
            Storage::Shared { owner, .. } => owner.memfd_fd(),
            Storage::Owned(_) => None,
            Storage::UnsafeMut { .. } => None,
        }
    }

    /// Returns the buffer as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        match &self.storage {
            Storage::Owned(vec) => vec.as_slice(),
            Storage::Shared { ptr, len, .. } => unsafe {
                std::slice::from_raw_parts(ptr.as_ptr(), *len)
            },
            Storage::UnsafeMut { ptr, len, .. } => unsafe {
                std::slice::from_raw_parts(ptr.as_ptr(), *len)
            },
        }
    }

    /// Returns a mutable slice; will copy on write if buffer is shared.
    ///
    /// An `UnsafeMut` view returns its borrowed window in place with no copy.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if let Storage::UnsafeMut { ptr, len, .. } = self.storage {
            return unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr(), len) };
        }
        self.make_owned_mut().as_mut_slice()
    }

    /// Returns the number of elements in the buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Returns true if the buffer is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn push(&mut self, v: T) {
        self.make_owned_mut().push(v);
    }

    /// Appends an element without checking the storage type or the capacity.
    ///
    /// # Safety
    /// The buffer must be owned, with capacity for at least one more element.
    #[inline(always)]
    pub(crate) unsafe fn push_unchecked(&mut self, v: T) {
        match &mut self.storage {
            Storage::Owned(vec) => {
                let len = vec.len();
                debug_assert!(len < vec.capacity());
                // SAFETY: the caller ensures that there is capacity for one more element.
                unsafe {
                    vec.as_mut_ptr().add(len).write(v);
                    vec.set_len(len + 1);
                }
            }
            // SAFETY: the caller ensures that the buffer is owned.
            _ => unsafe { unreachable_unchecked() },
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.make_owned_mut().clear();
    }

    #[inline]
    pub fn reserve(&mut self, addl: usize) {
        self.make_owned_mut().reserve(addl);
    }

    /// Returns the capacity in elements.
    #[inline]
    pub fn capacity(&self) -> usize {
        match &self.storage {
            Storage::Owned(vec) => vec.capacity(),
            Storage::Shared { len, .. } => {
                // Only the viewed slice is available, no reserve
                *len
            }
            // The borrowed window is fixed-size, so its capacity is its length.
            Storage::UnsafeMut { len, .. } => *len,
        }
    }
    /// Ensure owned and return &mut Vec64<T>.
    #[inline]
    fn make_owned_mut(&mut self) -> &mut Vec64<T> {
        // Already owned
        if let Storage::Owned(ref mut vec) = self.storage {
            return vec;
        }
        self.copy_to_owned()
    }

    /// Copies a shared buffer into an owned `Vec64<T>` and returns it.
    ///
    /// This is kept out of line to allow the compiler to inline `make_owned_mut`, which
    /// `push` calls for every element.
    ///
    /// # Panics
    /// Panics if the buffer is an `UnsafeMut` window.
    #[cold]
    #[inline(never)]
    fn copy_to_owned(&mut self) -> &mut Vec64<T> {
        // A borrowed window cannot become owned without detaching its writes
        // from the backing allocation, so any path that needs to grow or
        // re-own it is a contract violation.
        if let Storage::UnsafeMut { .. } = self.storage {
            panic!("Cannot grow or re-own an UnsafeMut buffer window");
        }

        // Take the non-owned variant out by replacing with a dummy Owned.
        // This doesn't borrow `self.storage` across the replacement.
        let new_vec = match mem::replace(&mut self.storage, Storage::Owned(Vec64::with_capacity(0)))
        {
            Storage::Shared { ptr, len, owner } => {
                // Build a new Vec64<T> from the shared slice
                let mut v = Vec64::with_capacity(len);
                unsafe {
                    std::ptr::copy_nonoverlapping(ptr.as_ptr(), v.as_mut_ptr(), len);
                    v.set_len(len);
                }
                drop(owner);
                v
            }
            _ => unreachable!(),
        };

        // Store it back as Owned
        self.storage = Storage::Owned(new_vec);

        // Now that storage is Owned, we can safely get a mutable reference
        if let Storage::Owned(ref mut vec) = self.storage {
            vec
        } else {
            unreachable!()
        }
    }

    /// Identical semantics to `Vec::splice`.
    ///
    /// If the buffer is a shared view we copy to a `Vec64<T>`
    /// and then delegate to `Vec64::splice`.
    #[inline]
    pub fn splice<'a, R, I>(&'a mut self, range: R, replace_with: I) -> impl Iterator<Item = T> + 'a
    where
        R: RangeBounds<usize>,
        I: IntoIterator<Item = T> + 'a,
        I::IntoIter: 'a,
    {
        let vec = self.make_owned_mut();
        vec.splice(range, replace_with)
    }

    /// Removes the elements in `[start, end)`, shifting later elements left.
    ///
    /// A shared view is first materialised to an owned `Vec64<T>` i.e.
    /// copy-on-write, then the delete applies in place. See
    /// `Vec64::delete_range` for the page-remapping fast path taken on Linux
    /// with the `vmap64` feature when the deleted byte span is a whole
    /// multiple of the system page size.
    ///
    /// # Panics
    /// Panics if `start > end` or `end > len`.
    #[inline]
    pub fn delete_range(&mut self, start: usize, end: usize) {
        self.make_owned_mut().delete_range(start, end);
    }

    /// Returns true if the buffer is a shared (zero-copy, externally owned) region.
    #[inline]
    pub fn is_shared(&self) -> bool {
        matches!(self.storage, Storage::Shared { .. })
    }

    /// Returns true if the buffer owns its allocation as a `Vec64`.
    /// Owned and shared storage hold a stable base pointer for the
    /// allocation's lifetime, which FFI export relies on.
    #[inline]
    pub fn is_owned(&self) -> bool {
        matches!(self.storage, Storage::Owned(_))
    }

    /// Creates an owned copy of the buffer data.
    /// If the buffer is already owned, this clones the data.
    /// If the buffer is shared, this copies the data into a new owned Vec64.
    #[inline]
    pub fn to_owned_copy(&self) -> Self
    where
        T: Clone,
    {
        // Always create a fresh owned copy
        let vec: Vec64<T> = self.as_ref().iter().cloned().collect();
        Buffer::from_vec64(vec)
    }

    /// Convert the buffer into a SharedBuffer view with element-level offset and length.
    ///
    /// - `Owned(Vec64<T>)` is frozen in place via `SharedBuffer::from_vec64_typed`,
    ///   yielding `(shared, 0, len)`.
    /// - `Shared { ptr, len, owner }` returns the owner unchanged, with the offset of the
    ///   window from the start of the owner.
    ///
    /// Returned offset and length are in elements of `T`. Used by containers that
    /// need to split a backing buffer into per-column shared views (e.g. `Matrix::to_table`).
    ///
    /// # Safety
    /// `T` must have no drop logic or interior invariants - the Owned branch calls
    /// `SharedBuffer::from_vec64_typed`, which is `unsafe` for that reason.
    pub unsafe fn into_shared_parts(self) -> (SharedBuffer, usize, usize) {
        match self.storage {
            Storage::Owned(vec) => {
                let len = vec.len();
                let shared = unsafe { SharedBuffer::from_vec64_typed(vec) };
                (shared, 0, len)
            }
            Storage::Shared { ptr, len, owner } => {
                let offset = Self::shared_offset(&owner, ptr);
                (owner, offset, len)
            }
            Storage::UnsafeMut { ptr, len, .. } => {
                // Snapshot the borrowed window into a fresh Vec64 and freeze it.
                let mut v = Vec64::with_capacity(len);
                unsafe {
                    std::ptr::copy_nonoverlapping(ptr.as_ptr(), v.as_mut_ptr(), len);
                    v.set_len(len);
                }
                let shared = unsafe { SharedBuffer::from_vec64_typed(v) };
                (shared, 0, len)
            }
        }
    }

    /// Borrow the underlying shared allocation if this buffer is a `Shared` view.
    /// Returns `None` for owned buffers - use `into_shared_parts` to freeze them.
    ///
    /// Offset and length are in elements of `T`. Handy when you want to probe
    /// whether multiple buffers share the same allocation without consuming them.
    #[inline]
    pub fn shared_parts(&self) -> Option<(&SharedBuffer, usize, usize)> {
        match &self.storage {
            Storage::Shared { ptr, len, owner } => {
                Some((owner, Self::shared_offset(owner, *ptr), *len))
            }
            Storage::Owned(_) => None,
            Storage::UnsafeMut { .. } => None,
        }
    }

    /// Returns the element offset of a shared window from the start of `owner`.
    #[inline]
    fn shared_offset(owner: &SharedBuffer, ptr: NonNull<T>) -> usize {
        let size_of_t = std::mem::size_of::<T>();
        if size_of_t == 0 {
            return 0;
        }
        (ptr.as_ptr() as usize - owner.as_slice().as_ptr() as usize) / size_of_t
    }

    /// Returns one window spanning `self` followed by `next`, when both are
    /// shared windows over the same allocation and `next` starts where `self`
    /// ends.
    ///
    /// Consolidating consecutive windows avoids incurring a memory copy.
    /// Consecutive windows taken from one allocation, consolidate back into a single view.
    /// Returns `None` for owned buffers, for windows over different
    /// allocations, and for windows that are not consecutive.
    pub fn adjacent_window(&self, next: &Self) -> Option<Self> {
        let (
            Storage::Shared {
                ptr: a_ptr,
                len: a_len,
                owner: a,
            },
            Storage::Shared {
                ptr: b_ptr,
                len: b_len,
                owner: b,
            },
        ) = (&self.storage, &next.storage)
        else {
            return None;
        };
        let a_offset = Self::shared_offset(a, *a_ptr);
        let b_offset = Self::shared_offset(b, *b_ptr);
        // Owners with the same base address share one allocation, and
        // offsets count from that base.
        if a.as_slice().as_ptr() != b.as_slice().as_ptr() || a_offset + a_len != b_offset {
            return None;
        }
        // Either owner keeps the allocation alive, and the longer one covers
        // both windows.
        let owner = if b.len() >= a.len() { b.clone() } else { a.clone() };
        Some(Buffer {
            storage: Storage::Shared {
                ptr: *a_ptr,
                len: a_len + b_len,
                owner,
            },
        })
    }

    /// Returns elements `[offset, offset + len)` as a zero-copy window when
    /// the buffer is shared.
    ///
    /// The result is a view of the same allocation and joins 
    /// with consecutive windows through [`Buffer::adjacent_window`].
    ///
    /// Returns `None` for owned and other non-shared storage.
    ///
    /// # Panics
    /// Panics if `offset + len` exceeds the buffer length.
    pub(crate) fn shared_window(&self, offset: usize, len: usize) -> Option<Self> {
        let Storage::Shared {
            ptr: base,
            len: base_len,
            owner,
        } = &self.storage
        else {
            return None;
        };
        assert!(
            offset + len <= *base_len,
            "Buffer::shared_window: offset {} + len {} exceeds length {}",
            offset, len, base_len
        );
        Some(Buffer {
            storage: Storage::Shared {
                // SAFETY: `offset` is within the window, as checked above.
                ptr: unsafe { base.add(offset) },
                len,
                owner: owner.clone(),
            },
        })
    }
}

impl<T: Clone> Buffer<T> {
    #[inline]
    pub fn resize(&mut self, new_len: usize, value: T) {
        self.make_owned_mut().resize(new_len, value);
    }

    #[inline]
    pub fn extend_from_slice(&mut self, s: &[T]) {
        self.make_owned_mut().extend_from_slice(s);
    }

    /// Splits the buffer at the given index, returning a new Buffer containing elements [at, len).
    ///
    /// After calling this, self will contain elements [0, at) and the returned buffer contains [at, len).
    ///
    /// Owned buffers copy the elements of the second half into a new `Vec64`. Shared
    /// buffers split into two windows over the same allocation, and borrowed mutable
    /// windows split into two that do not overlap, both without a copy. The second
    /// window may not start on a 64-byte boundary.
    ///
    /// # Panics
    /// Panics if `at > len`.
    #[inline]
    pub fn split_off(&mut self, at: usize) -> Self {
        assert!(
            at <= self.len(),
            "Buffer::split_off: index {} exceeds length {}",
            at, self.len()
        );
        match &mut self.storage {
            Storage::Owned(vec) => Self {
                storage: Storage::Owned(vec.split_off(at)),
            },
            Storage::Shared { ptr, len, owner } => {
                let after = Storage::Shared {
                    // SAFETY: `at` is within the window, as checked above.
                    ptr: unsafe { ptr.add(at) },
                    len: *len - at,
                    owner: owner.clone(),
                };
                *len = at;
                Self { storage: after }
            }
            Storage::UnsafeMut { ptr, len, .. } => {
                // SAFETY: `at` is within the window, therefore the second half stays inside
                // the memory that the caller of `from_unsafe_mut` guarantees. The first half
                // ends at `at`, which keeps the two windows from overlapping.
                let after = unsafe { Self::from_unsafe_mut(ptr.as_ptr().add(at), *len - at) };
                *len = at;
                after
            }
        }
    }
}

#[inline]
pub fn split_at_first_align64(ptr: *const u8, len_bytes: usize) -> Option<(usize, usize)> {
    // returns (head_len, tail_len) *in bytes*, or None if already aligned
    let addr = ptr as usize;
    let misalign = addr & 63;
    if misalign == 0 {
        return None;
    }
    let head = 64 - misalign;
    if head >= len_bytes {
        // whole slice fits before next boundary -> cannot split
        return None;
    }
    Some((head, len_bytes - head))
}

impl<T: Copy> Buffer<T> {
    /// Converts an owned `Vec64` to a shared buffer without copying its elements.
    ///
    /// The shared buffer spans the original element range. Use
    /// [`Buffer::shared_window`] to share a subrange of the same allocation.
    /// Existing shared and borrowed buffers are returned unchanged.
    pub(crate) fn into_shared(self) -> Self {
        if !self.is_owned() {
            return self;
        }
        // SAFETY: `Copy` types have no drop logic.
        let (owner, offset, len) = unsafe { self.into_shared_parts() };
        Self::from_shared_column(owner, offset, len)
    }

    /// Shorten this buffer to at most `new_len` elements.
    ///
    /// - `Owned`: in-place `Vec64::truncate`.
    /// - `Shared`: zero-copy adjustment of the captured length.
    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        if new_len >= self.len() {
            return;
        }
        match &mut self.storage {
            Storage::Owned(vec) => vec.truncate(new_len),
            Storage::Shared { len, .. } => {
                *len = new_len;
            }
            // Narrow the window in place; the backing allocation is untouched.
            Storage::UnsafeMut { len, .. } => {
                *len = new_len;
            }
        }
    }
}

impl<T: Clone> Clone for Buffer<T> {
    fn clone(&self) -> Self {
        match &self.storage {
            Storage::Owned(vec) => Buffer::from_vec64(vec.clone()),
            Storage::Shared { ptr, len, owner } => Buffer {
                storage: Storage::Shared {
                    ptr: *ptr,
                    len: *len,
                    owner: owner.clone(),
                },
            },
            // A clone owns its data so it never aliases the borrowed window.
            Storage::UnsafeMut { ptr, len, .. } => {
                let v: Vec64<T> = unsafe { std::slice::from_raw_parts(ptr.as_ptr(), *len) }
                    .iter()
                    .cloned()
                    .collect();
                Buffer::from_vec64(v)
            }
        }
    }
}

impl<T: PartialEq> PartialEq for Buffer<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.deref() == other.deref()
    }
}

impl<T: PartialEq> PartialEq<Vec64<T>> for Buffer<T> {
    #[inline]
    fn eq(&self, other: &Vec64<T>) -> bool {
        self.deref() == other.deref()
    }
}

impl<T: fmt::Debug> fmt::Debug for Buffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Buffer").field(&self.as_slice()).finish()
    }
}

impl<T> Default for Buffer<T> {
    #[inline]
    fn default() -> Self {
        Buffer::from_vec64(Vec64::default())
    }
}

impl<T> Deref for Buffer<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> DerefMut for Buffer<T> {
    // #[inline]
    // fn deref_mut(&mut self) -> &mut [T] { self.make_owned_mut() }

    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        match &mut self.storage {
            Storage::Owned(vec) => vec.as_mut_slice(),
            Storage::UnsafeMut { ptr, len, .. } => unsafe {
                std::slice::from_raw_parts_mut(ptr.as_ptr(), *len)
            },
            Storage::Shared { .. } => {
                // indexing via `&mut buf[0]` still panics
                panic!("Cannot mutably deref a shared buffer")
            }
        }
    }
}

impl<T> From<Vec64<T>> for Buffer<T> {
    #[inline]
    fn from(v: Vec64<T>) -> Self {
        Buffer::from_vec64(v)
    }
}

// Shared immutable case:
impl<'a, T> IntoIterator for &'a Buffer<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.deref().iter()
    }
}

// Mutable data
impl<'a, T> IntoIterator for &'a mut Buffer<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        // Ensure we own it, then hand back its slice iterator:
        let vec64 = self.make_owned_mut();
        vec64.iter_mut()
    }
}

impl<T> FromIterator<T> for Buffer<T> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        Self::from(Vec64::from_iter(iter))
    }
}

/// Consuming iterator – needed for `a.iter().zip(b)`, `collect()`, etc.
///
/// The `T: Copy` bound reflects the actual contract of `Buffer<T>`: the
/// `Shared` variant stores `T` as a bit-pattern inside a byte buffer, so
/// materialising an owned `Vec64<T>` from it requires `T` to have no drop
/// glue to avoid double-drop on `T: Drop` types.
impl<T: Copy> IntoIterator for Buffer<T> {
    type Item = T;
    type IntoIter = <Vec64<T> as IntoIterator>::IntoIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        // Pattern-match by value so the SharedBuffer in `owner` drops at the
        // end of the match arm and releases its refcount.
        match self.storage {
            Storage::Owned(vec) => vec.into_iter(),
            Storage::Shared { ptr, len, owner } => {
                let v: Vec64<T> = unsafe {
                    let mut v: Vec64<T> = Vec64::with_capacity(len);
                    std::ptr::copy_nonoverlapping(ptr.as_ptr(), v.as_mut_ptr(), len);
                    v.set_len(len);
                    v
                };
                drop(owner);
                v.into_iter()
            }
            Storage::UnsafeMut { ptr, len, .. } => {
                let mut v: Vec64<T> = Vec64::with_capacity(len);
                unsafe {
                    std::ptr::copy_nonoverlapping(ptr.as_ptr(), v.as_mut_ptr(), len);
                    v.set_len(len);
                }
                v.into_iter()
            }
        }
    }
}

impl<T> AsRef<[T]> for Buffer<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.deref()
    }
}

impl<T> AsMut<[T]> for Buffer<T> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        self.deref_mut()
    }
}

#[cfg(feature = "parallel_proc")]
impl<T: Send + Sync> Buffer<T> {
    #[inline]
    pub fn par_iter(&self) -> rayon::slice::Iter<'_, T> {
        use rayon::iter::IntoParallelRefIterator;
        self.as_slice().par_iter()
    }

    #[inline]
    pub fn par_iter_mut(&mut self) -> rayon::slice::IterMut<'_, T> {
        use rayon::iter::IntoParallelRefMutIterator;
        self.make_owned_mut().par_iter_mut()
    }
}

impl<T: Display> Display for Buffer<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let kind = if self.is_shared() { "shared" } else { "owned" };
        let len = self.len();

        writeln!(f, "Buffer [{} elements] ({})", len, kind)?;

        write!(f, "[")?;

        let shown = preview_len(f, len, MAX_PREVIEW);
        for i in 0..shown {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{}", self[i])?;
        }

        if shown < len {
            write!(f, ", … ({} total)", len)?;
        }

        write!(f, "]")
    }
}

// SAFETY: Shared buffers are read-only and `Arc` ensures memory is valid.
// `Owned` is already `Send + Sync` via `Vec64<T>`.
unsafe impl<T: Sync> Sync for Buffer<T> {}
unsafe impl<T: Send> Send for Buffer<T> {}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::vec64;

    #[test]
    fn test_owned_buffer() {
        let mut buf = Buffer::from(Vec64::from(vec![1, 2, 3]));
        assert_eq!(buf.len(), 3);
        assert_eq!(&buf[..], &[1, 2, 3]);
        buf.push(4);
        assert_eq!(&buf[..], &[1, 2, 3, 4]);
    }

    #[test]
    fn test_shared_buffer_read() {
        let data = vec64![1u8, 2, 3, 4];
        let arc: Arc<[u8]> = Arc::from(&data[..]);
        let arc_ptr = arc.as_ptr();
        let buf = unsafe { Buffer::from_shared_raw(arc.clone(), arc_ptr, arc.len()) };
        assert_eq!(buf.len(), 4);
        assert_eq!(&buf[..], &[1, 2, 3, 4]);
    }

    #[test]
    fn test_shared_buffer_cow() {
        let data = vec64![1u8, 2, 3];
        let arc: Arc<[u8]> = Arc::from(&data[..]);
        let arc_ptr = arc.as_ptr();
        let mut buf = unsafe { Buffer::from_shared_raw(arc.clone(), arc_ptr, arc.len()) };
        buf.push(4);
        assert_eq!(&buf[..], &[1, 2, 3, 4]);
    }

    #[test]
    fn test_clone_owned() {
        let buf1 = Buffer::from(vec64![1, 2, 3, 4]);
        let buf2 = buf1.clone();
        assert_eq!(buf1, buf2);
        assert_eq!(buf1.len(), buf2.len());
        assert_eq!(&buf1[..], &buf2[..]);
    }

    #[test]
    fn test_clone_shared() {
        let data = vec64![5u8, 6, 7, 8];
        let arc: Arc<[u8]> = Arc::from(&data[..]);
        let arc_ptr = arc.as_ptr();
        let buf1 = unsafe { Buffer::from_shared_raw(arc.clone(), arc_ptr, arc.len()) };
        let buf2 = buf1.clone();
        assert_eq!(buf1, buf2);
        assert_eq!(&buf1[..], &[5, 6, 7, 8]);
        assert_eq!(&buf2[..], &[5, 6, 7, 8]);
    }

    #[test]
    fn test_truncate_owned() {
        let mut buf = Buffer::from(vec64![1, 2, 3, 4, 5]);
        buf.truncate(3);
        assert_eq!(buf.len(), 3);
        assert_eq!(&buf[..], &[1, 2, 3]);
        buf.truncate(10);
        assert_eq!(buf.len(), 3);
    }

    #[test]
    fn test_truncate_shared() {
        let data = vec64![1u8, 2, 3, 4, 5];
        let arc: Arc<[u8]> = Arc::from(&data[..]);
        let arc_ptr = arc.as_ptr();
        let mut buf = unsafe { Buffer::from_shared_raw(arc.clone(), arc_ptr, arc.len()) };
        buf.truncate(3);
        assert_eq!(buf.len(), 3);
        assert_eq!(&buf[..], &[1, 2, 3]);
    }

    #[test]
    fn test_split_off_shared() {
        let shared = Buffer::from(vec64![1, 2, 3, 4, 5]).into_shared();
        let mut left = shared.clone();
        let mut middle = left.split_off(1);
        // `middle` starts part way through the allocation
        let right = middle.split_off(3);

        assert_eq!(left, vec64![1]);
        assert_eq!(middle, vec64![2, 3, 4]);
        assert_eq!(right, vec64![5]);
        assert_eq!(left.as_ptr(), shared.as_ptr());
        assert!(std::ptr::eq(&middle[0], &shared[1]));
        assert!(std::ptr::eq(&right[0], &shared[4]));
        assert_eq!(shared, vec64![1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_shared_window_offsets() {
        let shared = Buffer::from(vec64![1, 2, 3, 4, 5, 6]).into_shared();
        let first = shared.shared_window(1, 2).unwrap();
        let second = shared.shared_window(3, 2).unwrap();
        let (owner, offset, len) = second.shared_parts().unwrap();
        assert_eq!((offset, len), (3, 2));
        assert_eq!(owner.as_slice().as_ptr(), shared.as_ptr().cast());

        // Offsets of nested windows are relative to the start of the allocation
        let nested = second.shared_window(1, 1).unwrap();
        assert_eq!(nested, vec64![5]);
        assert_eq!(nested.shared_parts().unwrap().1, 4);

        let joined = first.adjacent_window(&second).unwrap();
        assert_eq!(joined, vec64![2, 3, 4, 5]);
        assert_eq!(joined.shared_parts().unwrap().1, 1);
        assert!(second.adjacent_window(&first).is_none());
        assert!(first.adjacent_window(&nested).is_none());
        assert!(first.adjacent_window(&Buffer::from(vec64![4, 5]).into_shared()).is_none());

        // SAFETY: `i32` has no drop logic.
        let (owner, offset, len) = unsafe { joined.into_shared_parts() };
        assert_eq!((offset, len), (1, 4));
        let rebuilt: Buffer<i32> = Buffer::from_shared_column(owner, offset, len);
        assert_eq!(rebuilt.as_ptr(), first.as_ptr());
        assert_eq!(rebuilt, vec64![2, 3, 4, 5]);
    }

    #[test]
    fn test_shared_window_over_unaligned_bytes() {
        // SAFETY: `i32` has no drop logic.
        let owner = unsafe { SharedBuffer::from_vec64_typed(vec64![1i32, 2, 3, 4, 5]) }.slice(4..);
        let mut buf: Buffer<i32> = Buffer::from_shared_column(owner.clone(), 1, 3);
        assert_eq!(buf, vec64![3, 4, 5]);
        assert_eq!(buf.clone().into_iter().sum::<i32>(), 12);
        // The offset is relative to the sliced owner
        let (parts_owner, offset, len) = buf.shared_parts().unwrap();
        assert_eq!((offset, len), (1, 3));
        assert!(SharedBuffer::ptr_eq(parts_owner, &owner));

        // `from_shared` copies bytes that are not 64-byte aligned
        assert!(Buffer::<i32>::from_shared(owner).is_owned());

        buf.push(6);
        assert!(buf.is_owned());
        assert_eq!(buf, vec64![3, 4, 5, 6]);
    }

    #[test]
    #[should_panic(expected = "is not aligned to 4 bytes")]
    fn test_from_shared_column_rejects_misaligned_elements() {
        let owner = SharedBuffer::from_vec64(vec64![0u8; 64]).slice(1..);
        let _: Buffer<i32> = Buffer::from_shared_column(owner, 0, 3);
    }

    #[test]
    fn test_empty_shared_buffers() {
        let empty = Buffer::from(Vec64::<i64>::new()).into_shared();
        assert!(empty.is_shared() && empty.is_empty());
        assert_eq!(empty.shared_parts().unwrap().1, 0);
        assert!(empty.adjacent_window(&empty).unwrap().is_empty());

        // Splitting at the end returns an empty window at that position in the allocation
        let mut buf = Buffer::from(vec64![1i64, 2, 3]).into_shared();
        let end = buf.split_off(3);
        assert!(end.is_empty());
        assert_eq!(end.shared_parts().unwrap().1, 3);
        assert_eq!(buf.adjacent_window(&end).unwrap(), vec64![1, 2, 3]);

    }

    #[test]
    fn test_empty_shared_buffers_are_aligned() {
        fn check<T: Copy + PartialEq + fmt::Debug>() {
            let arc: Arc<[u8]> = Arc::from(&vec64![0u8; 128][..]);
            // `from_shared_raw` shares memory that starts on a 64-byte boundary
            let start = arc.as_ptr().align_offset(64);
            // SAFETY: the boundary is within `arc`.
            let ptr = unsafe { arc.as_ptr().add(start) }.cast::<T>();
            // SAFETY: `ptr` is valid for a length of zero.
            let raw = unsafe { Buffer::from_shared_raw(arc, ptr, 0) };

            let bytes = SharedBuffer::from_vec64(vec64![0u8; 64]);
            for buf in [
                raw,
                Buffer::from_shared_column(SharedBuffer::new(), 0, 0),
                Buffer::from_shared_column(SharedBuffer::from_static(&[]), 0, 0),
                Buffer::from_shared_column(SharedBuffer::from(vec![]), 0, 0),
                Buffer::from_shared_column(SharedBuffer::from_vec64(Vec64::new()), 0, 0),
                Buffer::from_shared_column(bytes.slice(1..1), 0, 0),
                Buffer::from_shared_column(bytes.slice(1..), 0, 0),
            ] {
                let empty: &[T] = &[];
                assert!(buf.is_shared());
                assert_eq!(buf.as_slice(), empty);
                assert!(buf.as_ptr().is_aligned());
                assert_eq!(buf.clone(), buf);
                let (_, offset, len) = buf.shared_parts().unwrap();
                assert_eq!((offset, len), (0, 0));
                assert_eq!(buf.into_iter().count(), 0);
            }
            assert_eq!(Buffer::<T>::from_shared(SharedBuffer::from_static(&[])).len(), 0);
        }
        check::<i32>();
        check::<i64>();
        check::<i128>();
    }

    #[test]
    fn test_split_off_unsafe_mut() {
        let mut data = vec64![1, 2, 3, 4, 5];
        // SAFETY: `data` outlives both windows, and is next read after their last use.
        let mut left = unsafe { Buffer::from_unsafe_mut(data.as_mut_ptr(), 5) };
        let mut right = left.split_off(2);
        assert_eq!(right, vec64![3, 4, 5]);

        left.as_mut_slice().fill(0);
        right.as_mut_slice().fill(9);
        assert_eq!(data, vec64![0, 0, 9, 9, 9]);
    }

    #[test]
    fn test_split_off_checks_the_index() {
        let mut data = vec64![1, 2, 3];
        let owned = Buffer::from(data.clone());
        // SAFETY: `data` outlives the window, and nothing else uses it.
        let borrowed = unsafe { Buffer::from_unsafe_mut(data.as_mut_ptr(), 3) };
        for mut buf in [owned.clone(), owned.into_shared(), borrowed] {
            assert!(buf.split_off(3).is_empty());
            assert_eq!(buf, vec64![1, 2, 3]);
            let split = std::panic::AssertUnwindSafe(|| buf.split_off(4));
            assert!(std::panic::catch_unwind(split).is_err());
        }
    }

    #[test]
    fn test_clear() {
        let mut buf = Buffer::from(vec64![1, 2, 3]);
        buf.clear();
        assert_eq!(buf.len(), 0);
        assert!(buf.is_empty());
    }

    #[test]
    fn test_clear_shared_makes_owned() {
        let data = vec64![1u8, 2, 3];
        let arc: Arc<[u8]> = Arc::from(&data[..]);
        let arc_ptr = arc.as_ptr();
        let mut buf = unsafe { Buffer::from_shared_raw(arc.clone(), arc_ptr, arc.len()) };
        buf.clear();
        assert_eq!(buf.len(), 0);
        assert!(buf.is_empty());
        buf.push(10);
        assert_eq!(&buf[..], &[10]);
    }

    #[test]
    fn test_reserve() {
        let mut buf = Buffer::from(vec64![1, 2, 3]);
        let initial_cap = buf.capacity();
        buf.reserve(100);
        assert!(buf.capacity() >= initial_cap + 100);
    }

    #[test]
    fn test_capacity_shared() {
        let data = vec64![1u8, 2, 3, 4];
        let arc: Arc<[u8]> = Arc::from(&data[..]);
        let arc_ptr = arc.as_ptr();
        let buf = unsafe { Buffer::from_shared_raw(arc.clone(), arc_ptr, arc.len()) };
        assert_eq!(buf.capacity(), 4);
    }

    #[test]
    fn test_resize() {
        let mut buf = Buffer::from(vec64![1, 2, 3]);
        buf.resize(5, 99);
        assert_eq!(&buf[..], &[1, 2, 3, 99, 99]);
        buf.resize(2, 0);
        assert_eq!(&buf[..], &[1, 2]);
    }

    #[test]
    fn test_extend_from_slice() {
        let mut buf = Buffer::from(vec64![1, 2]);
        buf.extend_from_slice(&[3, 4, 5]);
        assert_eq!(&buf[..], &[1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_splice() {
        let mut buf = Buffer::from(vec64![1, 2, 3, 4, 5]);
        let removed: Vec<_> = buf.splice(1..4, vec![10, 20]).collect();
        assert_eq!(removed, vec![2, 3, 4]);
        assert_eq!(&buf[..], &[1, 10, 20, 5]);
    }

    #[test]
    fn test_splice_shared_makes_owned() {
        let data = vec64![1u8, 2, 3, 4, 5];
        let arc: Arc<[u8]> = Arc::from(&data[..]);
        let arc_ptr = arc.as_ptr();
        let mut buf = unsafe { Buffer::from_shared_raw(arc.clone(), arc_ptr, arc.len()) };
        let removed: Vec<_> = buf.splice(2..4, vec![10]).collect();
        assert_eq!(removed, vec![3, 4]);
        assert_eq!(&buf[..], &[1, 2, 10, 5]);
    }

    #[test]
    fn test_as_slice_and_as_mut_slice() {
        let mut buf = Buffer::from(vec64![1, 2, 3]);
        assert_eq!(buf.as_slice(), &[1, 2, 3]);
        buf.as_mut_slice()[1] = 20;
        assert_eq!(buf.as_slice(), &[1, 20, 3]);
    }

    #[test]
    fn test_as_mut_slice_shared_makes_owned() {
        let data = vec64![1u8, 2, 3];
        let arc: Arc<[u8]> = Arc::from(&data[..]);
        let arc_ptr = arc.as_ptr();
        let mut buf = unsafe { Buffer::from_shared_raw(arc.clone(), arc_ptr, arc.len()) };
        let slice = buf.as_mut_slice();
        slice[0] = 10;
        assert_eq!(&buf[..], &[10, 2, 3]);
    }

    #[test]
    fn test_equality() {
        let buf1 = Buffer::from(vec64![1, 2, 3]);
        let buf2 = Buffer::from(vec64![1, 2, 3]);
        let buf3 = Buffer::from(vec64![1, 2, 4]);
        assert_eq!(buf1, buf2);
        assert_ne!(buf1, buf3);
    }

    #[test]
    fn test_equality_with_vec64() {
        let buf = Buffer::from(vec64![1, 2, 3]);
        let vec = vec64![1, 2, 3];
        assert_eq!(buf, vec);
    }

    #[test]
    fn test_default() {
        let buf: Buffer<i32> = Buffer::default();
        assert_eq!(buf.len(), 0);
        assert!(buf.is_empty());
    }

    #[test]
    fn test_from_iter() {
        let buf: Buffer<i32> = (1..=5).collect();
        assert_eq!(&buf[..], &[1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_into_iter_owned() {
        let buf = Buffer::from(vec64![1, 2, 3, 4]);
        let vec: Vec<_> = buf.into_iter().collect();
        assert_eq!(vec, vec![1, 2, 3, 4]);
    }

    #[test]
    fn test_into_iter_shared() {
        let data = vec64![1u8, 2, 3, 4];
        let arc: Arc<[u8]> = Arc::from(&data[..]);
        let arc_ptr = arc.as_ptr();
        let buf = unsafe { Buffer::from_shared_raw(arc.clone(), arc_ptr, arc.len()) };
        let vec: Vec<_> = buf.into_iter().collect();
        assert_eq!(vec, vec![1, 2, 3, 4]);
    }

    #[test]
    fn test_ref_iter() {
        let buf = Buffer::from(vec64![1, 2, 3]);
        let sum: i32 = buf.iter().sum();
        assert_eq!(sum, 6);
    }

    #[test]
    fn test_mut_iter() {
        let mut buf = Buffer::from(vec64![1, 2, 3]);
        for x in &mut buf {
            *x *= 2;
        }
        assert_eq!(&buf[..], &[2, 4, 6]);
    }

    #[test]
    fn test_mut_iter_shared_makes_owned() {
        let data = vec64![1u8, 2, 3];
        let arc: Arc<[u8]> = Arc::from(&data[..]);
        let arc_ptr = arc.as_ptr();
        let mut buf = unsafe { Buffer::from_shared_raw(arc.clone(), arc_ptr, arc.len()) };
        for x in &mut buf {
            *x *= 2;
        }
        assert_eq!(&buf[..], &[2, 4, 6]);
    }

    #[test]
    fn test_as_ref_as_mut() {
        let mut buf = Buffer::from(vec64![1, 2, 3]);
        let slice_ref: &[i32] = buf.as_ref();
        assert_eq!(slice_ref, &[1, 2, 3]);
        let slice_mut: &mut [i32] = buf.as_mut();
        slice_mut[0] = 10;
        assert_eq!(&buf[..], &[10, 2, 3]);
    }

    // #[test]
    // #[should_panic(expected = "Cannot mutably deref a shared buffer")]
    // fn test_deref_mut_shared_panics() {
    //     let data = vec64![1u8, 2, 3];
    //     let arc: Arc<[u8]> = Arc::from(&data[..]);
    //     let arc_ptr = arc.as_ptr();
    //     let buffer = SharedBuffer::from_vec64(data);
    //     let mut buf = unsafe { Buffer::from_shared(buffer) };
    //     // This should panic
    //     let _ = &mut buf[0];
    // }

    #[test]
    fn test_empty_buffer() {
        let buf: Buffer<i32> = Buffer::from(vec64![]);
        assert!(buf.is_empty());
        assert_eq!(buf.len(), 0);
    }

    #[test]
    fn test_multiple_shared_views() {
        let mut data = vec64![0u8; 128];
        for i in 0..128 {
            data[i] = i as u8;
        }
        let arc: Arc<[u8]> = Arc::from(&data[..]);
        let ptr1 = arc.as_ptr(); // offset 0
        let ptr2 = unsafe { arc.as_ptr().add(64) }; // offset 64
        let buf1 = unsafe { Buffer::from_shared_raw(arc.clone(), ptr1, 64) };
        let buf2 = unsafe { Buffer::from_shared_raw(arc.clone(), ptr2, 64) };
        assert_eq!(&buf1[0..4], &[0, 1, 2, 3]);
        assert_eq!(&buf2[0..4], &[64, 65, 66, 67]);
        assert_eq!(buf1.len(), 64);
        assert_eq!(buf2.len(), 64);
        assert_eq!(buf1[63], 63);
        assert_eq!(buf2[63], 127);
    }

    #[test]
    fn test_debug_format() {
        let owned = Buffer::from(vec64![1, 2, 3]);
        assert!(format!("{:?}", owned).contains("Buffer"));
        let data = vec64![1u8, 2, 3];
        let arc: Arc<[u8]> = Arc::from(&data[..]);
        let arc_ptr = arc.as_ptr();
        let shared = unsafe { Buffer::from_shared_raw(arc.clone(), arc_ptr, arc.len()) };
        assert!(format!("{:?}", shared).contains("Buffer"));
    }

    #[cfg(feature = "parallel_proc")]
    #[test]
    fn test_par_iter() {
        use rayon::prelude::*;
        let buf = Buffer::from(vec64![1, 2, 3, 4, 5]);
        let sum: i32 = buf.par_iter().sum();
        assert_eq!(sum, 15);
    }

    #[cfg(feature = "parallel_proc")]
    #[test]
    fn test_par_iter_mut() {
        use rayon::prelude::*;
        let mut buf = Buffer::from(vec64![1, 2, 3, 4, 5]);
        buf.par_iter_mut().for_each(|x| *x *= 2);
        assert_eq!(&buf[..], &[2, 4, 6, 8, 10]);
    }

    #[cfg(feature = "parallel_proc")]
    #[test]
    fn test_par_iter_mut_shared_makes_owned() {
        use rayon::prelude::*;
        let data = vec64![1u8, 2, 3, 4, 5];
        let arc: Arc<[u8]> = Arc::from(&data[..]);
        let arc_ptr = arc.as_ptr();
        let mut buf = unsafe { Buffer::from_shared_raw(arc.clone(), arc_ptr, arc.len()) };
        buf.par_iter_mut().for_each(|x| *x *= 2);
        assert_eq!(&buf[..], &[2, 4, 6, 8, 10]);
    }
}
