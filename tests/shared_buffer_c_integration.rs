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

//! End-to-end tests for copying and freeing a Rust `SharedBuffer` from C
//! Run with:
//!     cargo test --test shared_buffer_c_integration --features c_ffi_tests
#[cfg(all(feature = "c_ffi_tests", test))]
mod shared_buffer_c_integration {
    use std::ffi::c_void;
    use std::mem::ManuallyDrop;
    use std::os::raw::c_int;
    use std::ptr;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;

    use minarrow::{SharedBuffer, Vec64};

    const BYTES: [u8; 5] = [1, 2, 3, 4, 5];

    #[link(name = "cinspect_shared_buffer", kind = "static")]
    unsafe extern "C-unwind" {
        fn c_copy_and_free_copy(
            buffer: *const c_void,
            expected: *const u8,
            expected_len: usize,
        ) -> c_int;
        fn c_free(buffer: *mut c_void);
        fn c_is_unique(buffer: *const c_void) -> c_int;
        fn c_memfd_fd(buffer: *const c_void) -> i32;
    }

    fn c_copies(buffer: &SharedBuffer, expected: &[u8]) -> bool {
        // SAFETY: Both pointers are valid for the duration of the call, and C frees
        // only its own copy.
        let ok = unsafe {
            c_copy_and_free_copy(
                ptr::from_ref(buffer).cast(),
                expected.as_ptr(),
                expected.len(),
            )
        };
        ok == 1
    }

    fn free_from_c(buffer: SharedBuffer) {
        let mut buffer = ManuallyDrop::new(buffer);
        // SAFETY: `buffer` is not used again, and `ManuallyDrop` leaves C to free it.
        unsafe { c_free(ptr::from_mut(&mut buffer).cast()) };
    }

    fn unique_from_c(buffer: &SharedBuffer) -> bool {
        // SAFETY: the pointer is valid for the duration of the call.
        unsafe { c_is_unique(ptr::from_ref(buffer).cast()) == 1 }
    }

    fn fd_from_c(buffer: &SharedBuffer) -> i32 {
        // SAFETY: the pointer is valid for the duration of the call.
        unsafe { c_memfd_fd(ptr::from_ref(buffer).cast()) }
    }

    /// Owner that sets a flag when it is dropped.
    struct TrackedOwner(Arc<AtomicBool>);

    impl AsRef<[u8]> for TrackedOwner {
        fn as_ref(&self) -> &[u8] {
            &BYTES
        }
    }

    impl Drop for TrackedOwner {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn c_copies_and_frees_every_type_of_buffer() {
        for buffer in [
            SharedBuffer::from_vec(BYTES.to_vec()),
            SharedBuffer::from_vec64(Vec64::from_slice(&BYTES)),
            SharedBuffer::from_owner(BYTES),
            SharedBuffer::from_static(&BYTES),
        ] {
            assert!(c_copies(&buffer, &BYTES));
            assert!(c_copies(&buffer.slice(1..3), &[2, 3]));
            assert!(!c_copies(&buffer, &[1, 2, 3, 4, 6]));
            assert!(buffer.is_unique() && unique_from_c(&buffer));
            assert_eq!(fd_from_c(&buffer), -1);

            free_from_c(buffer.clone());
            assert!(buffer.is_unique());
            assert_eq!(buffer.as_slice(), BYTES);
            free_from_c(buffer);
        }
    }

    #[test]
    fn c_frees_the_last_reference() {
        let dropped = Arc::new(AtomicBool::new(false));
        let buffer = SharedBuffer::from_owner(TrackedOwner(dropped.clone()));
        let clone = buffer.clone();
        assert!(!unique_from_c(&buffer));

        free_from_c(buffer);
        assert!(!dropped.load(Ordering::SeqCst));
        assert_eq!(clone.as_slice(), BYTES);

        free_from_c(clone);
        assert!(dropped.load(Ordering::SeqCst));
    }

    #[test]
    fn c_copies_while_rust_copies() {
        let buffer = SharedBuffer::from_vec(BYTES.to_vec());
        thread::scope(|s| {
            s.spawn(|| {
                for _ in 0..10_000 {
                    assert!(c_copies(&buffer, &BYTES));
                }
            });
            for _ in 0..10_000 {
                assert_eq!(buffer.clone().as_slice(), BYTES);
            }
        });
        assert!(buffer.is_unique());
    }

    #[cfg(all(target_os = "linux", feature = "memfd"))]
    #[test]
    fn c_copies_and_frees_a_memfd_buffer() {
        use minarrow::structs::shared_buffer::MemfdBuffer;

        let mut memfd = MemfdBuffer::new("c_shared_buffer", 5, false).unwrap();
        memfd.as_mut_slice().copy_from_slice(&BYTES);
        let fd = memfd.fd();
        let buffer = SharedBuffer::from_memfd_owner(memfd);

        assert!(c_copies(&buffer, &BYTES));
        assert!(buffer.is_unique() && unique_from_c(&buffer));
        assert_eq!(fd_from_c(&buffer), fd);
        assert_eq!(buffer.memfd_fd(), Some(fd));
        free_from_c(buffer);
    }
}
