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

//! # **MemfdBuffer** - *Zero-copy cross-process buffer sharing via memfd*
//!
//! Linux-only buffer backed by `memfd_create()` for sharing memory between processes.
//!
//! ## Purpose
//! When you need to share Arrow data between processes without copying:
//! 1. Parent creates Table with memfd-backed buffers
//! 2. Parent passes file descriptors to child processes
//! 3. Children mmap the same fds - same physical memory, zero copy
//!
//! ## Usage
//! ```rust,ignore
//! // Parent process
//! let memfd = MemfdBuffer::new("my_buffer", 1024, false)?;
//! let fd = memfd.fd();  // Pass this to child process
//!
//! // Use with SharedBuffer
//! let shared = SharedBuffer::from_owner(memfd);
//!
//! // Child process (after receiving fd)
//! let memfd = MemfdBuffer::open(parent_pid, fd, 1024)?;
//! let shared = SharedBuffer::from_owner(memfd);
//! // Same physical memory, zero copy!
//! ```
//!
//! For child processes that write to the buffer, create it with `writable` set to `true`,
//! and consider [`MemfdBuffer::open_mut`] in the child process.
//!
//! ## Alignment
//! Buffers are guaranteed 64-byte aligned for SIMD operations.
//! Extra space is allocated and an offset computed to achieve alignment.
//!
//! ## Platform
//! Linux only - `memfd_create()` is a Linux-specific syscall.

use std::io;
use std::os::unix::io::{AsRawFd, RawFd};

/// Buffer backed by a memfd for zero-copy cross-process sharing.
///
/// The underlying memory is created via `memfd_create()` and memory-mapped.
/// The file descriptor can be shared with other processes, which can then
/// mmap the same physical memory for true zero-copy access.
///
/// # Alignment
/// The buffer is guaranteed to be 64-byte aligned for SIMD operations.
/// This is achieved by allocating extra space and computing an offset.
///
/// # Lifecycle
/// - The memfd is created when `new()` is called
/// - The fd remains open as long as the MemfdBuffer exists
/// - When dropped, the mmap is unmapped and fd is closed
/// - If other processes have mmap'd the fd, their mappings remain valid
///   (kernel keeps the memfd alive until all references are gone)
///
/// # Mutability
/// The process that creates a buffer can always write to it, and decides through
/// `writable` whether other processes can. Linux enforces this for every process.
///
/// Writes are visible to every process that maps the memory, and callers need to
/// coordinate them with reads and writes in the other processes.
pub struct MemfdBuffer {
    /// Raw pointer to the aligned data region
    ptr: *mut u8,
    /// Original (page-aligned) pointer returned by `mmap`. Required for
    /// `munmap` because `ptr` is offset to a 64-byte boundary.
    mmap_ptr: *mut u8,
    /// Usable length in bytes
    len: usize,
    /// Total mmap'd size (includes alignment padding)
    mmap_len: usize,
    /// File descriptor for the memfd (for sharing with other processes)
    fd: RawFd,
    /// True for buffers from `open()`, which are mapped without write access
    read_only: bool,
}

// SAFETY: The memfd memory is anonymous and can be safely shared between threads.
// The ptr is valid for the lifetime of the MemfdBuffer.
unsafe impl Send for MemfdBuffer {}
unsafe impl Sync for MemfdBuffer {}

impl MemfdBuffer {
    /// Create a new memfd-backed buffer with the specified size.
    ///
    /// The buffer is guaranteed to be 64-byte aligned for SIMD operations.
    ///
    /// # Arguments
    /// * `name` - Name for the memfd - visible in `/proc/pid/fd/`
    /// * `size` - Requested size in bytes
    /// * `writable` - Whether other processes can write to the buffer, through
    ///   [`open_mut`](Self::open_mut). This cannot be changed later.
    ///
    /// # Returns
    /// A new MemfdBuffer or IO error
    ///
    /// # Platform
    /// Linux only. Requires Linux 5.1 or later when `writable` is `false`.
    #[cfg(target_os = "linux")]
    pub fn new(name: &str, size: usize, writable: bool) -> io::Result<Self> {
        use std::ffi::CString;

        if size == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Size must be greater than 0",
            ));
        }

        // Allocate extra space for alignment (worst case: 63 bytes of padding)
        let total_size = size
            .checked_add(64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "size + 64 overflows"))?;

        let c_name = CString::new(name).map_err(|e| {
            io::Error::new(io::ErrorKind::InvalidInput, format!("Invalid name: {}", e))
        })?;

        // Create memfd with sealing enabled so we can lock the size below.
        let fd = unsafe { libc::memfd_create(c_name.as_ptr(), libc::MFD_ALLOW_SEALING) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }

        // Set size
        if unsafe { libc::ftruncate(fd, total_size as libc::off_t) } < 0 {
            let err = io::Error::last_os_error();
            unsafe { libc::close(fd) };
            return Err(err);
        }

        // Seal the fd against grow/shrink. Consumers (including ourselves)
        // can still read and write the contents but can no longer change the
        // backing length, so any mapping we hand out remains valid for the
        // life of the buffer.
        let seals = libc::F_SEAL_SHRINK | libc::F_SEAL_GROW;
        if unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, seals) } < 0 {
            let err = io::Error::last_os_error();
            unsafe { libc::close(fd) };
            return Err(err);
        }

        // mmap the memfd
        let mmap_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };

        if mmap_ptr == libc::MAP_FAILED {
            let err = io::Error::last_os_error();
            unsafe { libc::close(fd) };
            return Err(err);
        }

        // Refuse writable mappings from now on. The mapping above stays writable.
        if !writable
            && unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, libc::F_SEAL_FUTURE_WRITE) } < 0
        {
            let err = io::Error::last_os_error();
            unsafe {
                libc::munmap(mmap_ptr, total_size);
                libc::close(fd);
            }
            return Err(err);
        }

        // Calculate alignment offset to achieve 64-byte alignment
        let base_addr = mmap_ptr as usize;
        let alignment_offset = (64 - (base_addr % 64)) % 64;
        let aligned_ptr = unsafe { (mmap_ptr as *mut u8).add(alignment_offset) };

        Ok(Self {
            ptr: aligned_ptr,
            mmap_ptr: mmap_ptr as *mut u8,
            len: size,
            mmap_len: total_size,
            fd,
            read_only: false,
        })
    }

    /// Open a memfd from another process as a read-only buffer.
    ///
    /// Uses `/proc/{pid}/fd/{fd}` to access the memfd from the creator process.
    /// For a writable buffer, consider [`open_mut`](Self::open_mut).
    ///
    /// # Arguments
    /// * `creator_pid` - PID of the process that created the memfd
    /// * `fd` - File descriptor number in the creator's process
    /// * `size` - Expected size of the usable buffer region
    ///
    /// # Returns
    /// A read-only MemfdBuffer backed by the same memory, or IO error
    ///
    /// # Security
    /// Requires either:
    /// - Same user as the creator process, or
    /// - CAP_SYS_PTRACE capability
    ///
    /// # Platform
    /// Linux only
    #[cfg(target_os = "linux")]
    pub fn open(creator_pid: u32, fd: RawFd, size: usize) -> io::Result<Self> {
        Self::map_from_process(creator_pid, fd, size, true)
    }

    /// Open a memfd from another process as a writable buffer.
    ///
    /// Writes are visible to every process that maps the memory. The processes need to
    /// coordinate access, as a region must not be read or written by one process while
    /// another writes to it.
    ///
    /// Otherwise this is the same as [`open`](Self::open), including its security
    /// requirements.
    ///
    /// # Errors
    /// Returns `PermissionDenied` if the buffer was created with `writable` set to `false`.
    ///
    /// # Arguments
    /// * `creator_pid` - PID of the process that created the memfd
    /// * `fd` - File descriptor number in the creator's process
    /// * `size` - Expected size of the usable buffer region
    ///
    /// # Returns
    /// A writable MemfdBuffer backed by the same memory, or IO error
    ///
    /// # Platform
    /// Linux only
    #[cfg(target_os = "linux")]
    pub fn open_mut(creator_pid: u32, fd: RawFd, size: usize) -> io::Result<Self> {
        Self::map_from_process(creator_pid, fd, size, false)
    }

    /// Maps the memfd of another process, for `open` and `open_mut`.
    #[cfg(target_os = "linux")]
    fn map_from_process(
        creator_pid: u32,
        fd: RawFd,
        size: usize,
        read_only: bool,
    ) -> io::Result<Self> {
        use std::fs::OpenOptions;

        let path = format!("/proc/{}/fd/{}", creator_pid, fd);

        let file = OpenOptions::new().read(true).write(!read_only).open(&path)?;

        // Match what `new()` allocates: caller's requested size plus the
        // 64-byte alignment padding window. The producer-declared length is
        // verified to be at least this much, but we never map more than the
        // alignment-padded window we asked for - a peer's outsized memfd
        // can't be used to balloon our address space.
        let needed = size
            .checked_add(64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "size + 64 overflows"))?;
        let actual_size = file.metadata()?.len() as usize;

        if actual_size < needed {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Memfd too small: expected at least {} bytes, got {}",
                    needed, actual_size
                ),
            ));
        }
        let total_size = needed;

        // mmap the file
        let our_fd = file.as_raw_fd();
        let prot = if read_only { libc::PROT_READ } else { libc::PROT_READ | libc::PROT_WRITE };
        let mmap_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total_size,
                prot,
                libc::MAP_SHARED,
                our_fd,
                0,
            )
        };

        if mmap_ptr == libc::MAP_FAILED {
            let err = io::Error::last_os_error();
            if !read_only && err.kind() == io::ErrorKind::PermissionDenied {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "MemfdBuffer: the buffer is not writable by other processes",
                ));
            }
            return Err(err);
        }

        // Keep the fd open (don't let File drop close it)
        let owned_fd = unsafe {
            // Duplicate the fd so we own it
            let dup_fd = libc::dup(our_fd);
            if dup_fd < 0 {
                libc::munmap(mmap_ptr, total_size);
                return Err(io::Error::last_os_error());
            }
            dup_fd
        };

        // Calculate alignment offset (must match what new() computed)
        let base_addr = mmap_ptr as usize;
        let alignment_offset = (64 - (base_addr % 64)) % 64;
        let aligned_ptr = unsafe { (mmap_ptr as *mut u8).add(alignment_offset) };

        Ok(Self {
            ptr: aligned_ptr,
            mmap_ptr: mmap_ptr as *mut u8,
            len: size,
            mmap_len: total_size,
            fd: owned_fd,
            read_only,
        })
    }

    /// Get the raw file descriptor for sharing with other processes.
    ///
    /// The fd can be passed to child processes which can then call
    /// `MemfdBuffer::open()` or `MemfdBuffer::open_mut()` to access the same memory.
    #[inline]
    pub fn fd(&self) -> RawFd {
        self.fd
    }

    /// Get the usable length in bytes.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Check if the buffer is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Get the data as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Get the data as a mutable slice.
    ///
    /// # Panics
    /// Panics for buffers from `open()`, which are read-only.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        assert!(!self.read_only, "MemfdBuffer: buffers from `open` are read-only. Consider `open_mut`");
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl AsRef<[u8]> for MemfdBuffer {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsMut<[u8]> for MemfdBuffer {
    #[inline]
    fn as_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl Drop for MemfdBuffer {
    fn drop(&mut self) {
        // Unmap from the original mmap base. `self.ptr` is offset to a 64-byte
        // boundary inside this allocation, so deriving the base from it would
        // be lossy if `mmap` ever returns a non-64-aligned address.
        unsafe {
            libc::munmap(self.mmap_ptr as *mut libc::c_void, self.mmap_len);
        }

        // Close the fd
        unsafe {
            libc::close(self.fd);
        }
    }
}

//
// Memfd-specific vtable for SharedBuffer
//

use crate::structs::shared_buffer::SharedBuffer;
use crate::structs::shared_buffer::internal::vtable::{Vtable, copy_to_vec, copy_to_vec64};
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

/// Reference-counted wrapper for MemfdBuffer.
/// This is identical to Owned<T> but we know the concrete type.
#[repr(C)]
pub(crate) struct OwnedMemfd {
    pub(crate) ref_cnt: AtomicUsize,
    pub(crate) owner: MemfdBuffer,
}

/// Clones memfd buffer by incrementing reference count.
unsafe extern "C-unwind" fn memfd_clone(
    h: &AtomicPtr<()>,
    p: *const u8,
    l: usize,
) -> SharedBuffer {
    let raw = h.load(Ordering::Acquire);
    assert!(!raw.is_null());
    let ref_cnt = unsafe { &*(raw as *const AtomicUsize) };
    ref_cnt.fetch_add(1, Ordering::Relaxed);
    SharedBuffer {
        ptr: p,
        len: l,
        data: AtomicPtr::new(raw),
        vtable: &MEMFD_VT,
    }
}

/// Decrements reference count, deallocating if last reference.
unsafe extern "C-unwind" fn memfd_drop(h: &mut AtomicPtr<()>, _p: *const u8, _l: usize) {
    let raw = h.load(Ordering::Acquire);
    if raw.is_null() {
        return;
    }
    let ref_cnt = unsafe { &*(raw as *const AtomicUsize) };
    if ref_cnt.fetch_sub(1, Ordering::AcqRel) == 1 {
        drop(unsafe { Box::from_raw(raw as *mut OwnedMemfd) });
    }
}

/// Checks if this is the only reference.
unsafe extern "C-unwind" fn memfd_is_unique(h: &AtomicPtr<()>) -> bool {
    let raw = h.load(Ordering::Acquire);
    if raw.is_null() {
        return false;
    }
    let ref_cnt = unsafe { &*(raw as *const AtomicUsize) };
    ref_cnt.load(Ordering::Acquire) == 1
}

/// Extracts the memfd file descriptor from the owned buffer.
unsafe extern "C-unwind" fn memfd_get_fd(h: &AtomicPtr<()>) -> i32 {
    let raw = h.load(Ordering::Acquire);
    if raw.is_null() {
        return -1;
    }
    let owned = unsafe { &*(raw as *const OwnedMemfd) };
    owned.owner.fd
}

/// Vtable for memfd-backed buffers with fd extraction support.
pub(crate) static MEMFD_VT: Vtable = Vtable {
    clone: memfd_clone,
    drop: memfd_drop,
    is_unique: memfd_is_unique,
    to_vec: copy_to_vec,
    to_vec64: copy_to_vec64,
    memfd_fd: memfd_get_fd,
};

impl SharedBuffer {
    /// Constructs a `SharedBuffer` from a `MemfdBuffer` with fd extraction support.
    ///
    /// Unlike `from_owner()`, this preserves the ability to extract the memfd
    /// file descriptor via `memfd_fd()`.
    pub fn from_memfd_owner(memfd: MemfdBuffer) -> Self {
        let raw: *mut OwnedMemfd = Box::into_raw(Box::new(OwnedMemfd {
            ref_cnt: AtomicUsize::new(1),
            owner: memfd,
        }));
        let buf = unsafe { (*raw).owner.as_ref() };
        Self {
            ptr: buf.as_ptr(),
            len: buf.len(),
            data: AtomicPtr::new(raw.cast()),
            vtable: &MEMFD_VT,
        }
    }

    /// Returns the memfd file descriptor if this buffer is backed by a memfd.
    ///
    /// Returns `None` if the buffer is not memfd-backed.
    #[inline]
    pub fn memfd_fd(&self) -> Option<i32> {
        let fd = unsafe { (self.vtable.memfd_fd)(&self.data) };
        (fd != -1).then_some(fd)
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::env;
    use std::fs::read_link;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::process::{self, Command};
    use std::ptr;

    use super::*;
    use crate::Buffer;

    #[test]
    fn test_create_memfd() {
        let memfd = MemfdBuffer::new("test_buffer", 1024, false).expect("Failed to create memfd");
        assert_eq!(memfd.len(), 1024);
        assert!(!memfd.is_empty());
        assert!(memfd.fd() >= 0);
    }

    #[test]
    fn test_alignment() {
        let memfd = MemfdBuffer::new("align_test", 1024, false).expect("Failed to create memfd");
        let ptr_addr = memfd.as_slice().as_ptr() as usize;
        assert_eq!(ptr_addr % 64, 0, "Buffer should be 64-byte aligned");
    }

    #[test]
    fn test_read_write() {
        let mut memfd = MemfdBuffer::new("rw_test", 256, false).expect("Failed to create memfd");

        // Write some data
        let data = b"Hello, memfd!";
        memfd.as_mut_slice()[..data.len()].copy_from_slice(data);

        // Read it back
        assert_eq!(&memfd.as_slice()[..data.len()], data);
    }

    #[test]
    fn test_open_same_process() {
        let memfd = MemfdBuffer::new("open_test", 512, false).expect("Failed to create memfd");
        let fd = memfd.fd();
        let pid = std::process::id();

        // Write some data
        let data = b"Test data for open";
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), memfd.ptr, data.len());
        }

        // Reopen from the same process (simulates child process access)
        let opened = MemfdBuffer::open(pid, fd, 512).expect("Failed to open memfd");

        // Verify we see the same data
        assert_eq!(&opened.as_slice()[..data.len()], data);
    }

    #[test]
    #[should_panic(expected = "buffers from `open` are read-only")]
    fn test_open_rejects_mutable_access() {
        let memfd = MemfdBuffer::new("reject_mut", 8, false).expect("Failed to create memfd");
        let mut opened = MemfdBuffer::open(process::id(), memfd.fd(), 8).unwrap();
        opened.as_mut_slice();
    }

    /// Environment variable with the creator's process ID and file descriptor.
    const CREATOR_ENV: &str = "MINARROW_MEMFD_TEST_CREATOR";

    #[test]
    fn test_second_process_reads_and_writes() {
        // The second process runs this same test with `CREATOR_ENV` set.
        if let Ok(creator) = env::var(CREATOR_ENV) {
            let ids: Vec<i32> = creator.split(':').map(|id| id.parse().unwrap()).collect();
            check_from_second_process(ids[0] as u32, ids[1]);
            check_not_writable_from_second_process(ids[0] as u32, ids[2]);
            return;
        }

        let mut memfd = MemfdBuffer::new("two_process", 16, true).expect("Failed to create memfd");
        memfd.as_mut_slice().copy_from_slice(&[7; 16]);
        let mut fixed = MemfdBuffer::new("fixed", 16, false).expect("Failed to create memfd");
        fixed.as_mut_slice().copy_from_slice(&[5; 16]);

        // Test names leave out the crate name that `module_path!` starts with.
        let (_, module) = module_path!().split_once("::").unwrap();
        let test = format!("{module}::test_second_process_reads_and_writes");
        let output = Command::new(env::current_exe().unwrap())
            .args([test.as_str(), "--exact"])
            .env(CREATOR_ENV, format!("{}:{}:{}", process::id(), memfd.fd(), fixed.fd()))
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stdout}{stderr}");
        assert!(stdout.contains("1 passed"), "{stdout}{stderr}");
        // The second half was written by the second process.
        assert_eq!(memfd.as_slice()[..8], [7; 8]);
        assert_eq!(memfd.as_slice()[8..], [9; 8]);

        // The creator can write to both.
        assert_eq!(fixed.as_slice(), &[5; 16]);
        fixed.as_mut_slice()[0] = 6;
        assert_eq!(fixed.as_slice()[0], 6);
    }

    fn check_not_writable_from_second_process(pid: u32, fd: RawFd) {
        let opened = MemfdBuffer::open(pid, fd, 16).expect("Failed to open memfd");
        assert_eq!(opened.as_slice(), &[5; 16]);
        let err = MemfdBuffer::open_mut(pid, fd, 16).err().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert!(err.to_string().contains("not writable by other processes"), "{err}");
    }

    fn check_from_second_process(pid: u32, fd: RawFd) {
        let mut opened = MemfdBuffer::open(pid, fd, 16).expect("Failed to open memfd");
        assert_eq!(opened.as_slice(), &[7; 16]);
        assert!(catch_unwind(AssertUnwindSafe(|| opened.as_mut_slice()[0] = 1)).is_err());

        // The kernel refuses write access to the existing mapping, as the file
        // descriptor is read-only.
        let result = unsafe {
            libc::mprotect(
                opened.mmap_ptr.cast(),
                opened.mmap_len,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        };
        assert_eq!(result, -1);
        assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EACCES));

        // New writable mappings of the file descriptor are refused as well.
        let mapping = unsafe {
            libc::mmap(
                ptr::null_mut(),
                16,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                opened.fd(),
                0,
            )
        };
        assert_eq!(mapping, libc::MAP_FAILED);
        assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EACCES));

        // Typed buffers copy on write.
        let mut buffer = Buffer::<u32>::from_memfd_remote(pid, fd, 4).unwrap();
        buffer.push(1);
        assert_eq!(buffer.len(), 5);
        assert_eq!(opened.as_slice(), &[7; 16]);

        // Writes through `open_mut` are visible in the other mapping.
        let mut writable = MemfdBuffer::open_mut(pid, fd, 16).expect("Failed to open memfd");
        writable.as_mut_slice()[8..].fill(9);
        assert_eq!(opened.as_slice()[8..], [9; 8]);
    }

    #[test]
    fn test_zero_size_rejected() {
        let result = MemfdBuffer::new("zero_test", 0, false);
        assert!(result.is_err());
    }

    #[test]
    fn test_with_shared_buffer() {
        let memfd = MemfdBuffer::new("shared_test", 256, false).expect("Failed to create memfd");

        // This should work because MemfdBuffer implements AsRef<[u8]>
        let shared = SharedBuffer::from_owner(memfd);
        assert_eq!(shared.len(), 256);
    }

    #[test]
    fn test_memfd_fd_extraction() {
        let memfd = MemfdBuffer::new("fd_test", 256, false).expect("Failed to create memfd");
        let expected_fd = memfd.fd();

        // Use from_memfd_owner to preserve fd extraction
        let shared = SharedBuffer::from_memfd_owner(memfd);
        assert_eq!(shared.len(), 256);

        // Should be able to extract the fd
        let extracted_fd = shared.memfd_fd();
        assert_eq!(extracted_fd, Some(expected_fd));
    }

    #[test]
    fn test_memfd_fd_extraction_from_buffer() {
        use crate::structs::buffer::Buffer;

        let buffer: Buffer<i64> =
            Buffer::from_memfd("buffer_fd_test", 100).expect("Failed to create memfd buffer");

        // Should be able to extract the fd
        let fd = buffer.memfd_fd();
        assert!(fd.is_some());
        assert!(fd.unwrap() >= 0);
    }

    #[test]
    fn test_cloned_buffer_preserves_fd() {
        let memfd = MemfdBuffer::new("clone_test", 256, false).expect("Failed to create memfd");
        let expected_fd = memfd.fd();

        let shared = SharedBuffer::from_memfd_owner(memfd);
        let cloned = shared.clone();

        // Both should have the same fd
        assert_eq!(shared.memfd_fd(), Some(expected_fd));
        assert_eq!(cloned.memfd_fd(), Some(expected_fd));
    }

    #[test]
    fn test_sizes_that_overflow_return_an_error() {
        // The size in bytes wraps to 8.
        let len = usize::MAX / 8 + 2;
        let err = Buffer::<i64>::from_memfd("test_overflow", len).err().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

        let memfd = MemfdBuffer::new("test_overflow", 1024, false).unwrap();
        let err =
            Buffer::<i64>::from_memfd_remote(std::process::id(), memfd.fd(), len).err().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

        let err = MemfdBuffer::new("test_overflow", usize::MAX - 10, false).err().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn test_non_memfd_buffer_returns_none() {
        // Regular SharedBuffer (not memfd-backed) should return None
        let shared = SharedBuffer::from_vec(vec![1, 2, 3, 4]);
        assert_eq!(shared.memfd_fd(), None);
    }

    #[test]
    fn test_conversions_copy_the_slice_and_drop_the_memfd() {
        // Checks the name behind the descriptor, as closed numbers are reused.
        fn is_open(fd: RawFd, name: &str) -> bool {
            read_link(format!("/proc/self/fd/{fd}"))
                .is_ok_and(|target| target.to_string_lossy().contains(name))
        }

        let conversions: [(&str, fn(SharedBuffer) -> Vec<u8>); 2] = [
            ("convert_vec", |b| b.into_vec()),
            ("convert_vec64", |b| b.into_vec64().as_slice().to_vec()),
        ];
        for (name, convert) in conversions {
            let mut memfd = MemfdBuffer::new(name, 5, false).expect("Failed to create memfd");
            memfd.as_mut_slice().copy_from_slice(&[1, 2, 3, 4, 5]);
            let fd = memfd.fd();

            let shared = SharedBuffer::from_memfd_owner(memfd);
            assert_eq!(convert(shared.clone()), [1, 2, 3, 4, 5]);
            assert!(shared.is_unique());

            let slice = shared.slice(1..3);
            assert_eq!(convert(shared), [1, 2, 3, 4, 5]);
            assert!(slice.is_unique());
            assert!(is_open(fd, name));
            assert_eq!(convert(slice), [2, 3]);
            assert!(!is_open(fd, name));
        }
    }
}
