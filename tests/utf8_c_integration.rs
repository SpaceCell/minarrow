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

//! End-to-end tests for reading a Rust `Utf8` from C
//! Run with:
//!     cargo test --test utf8_c_integration --features c_ffi_tests
#[cfg(all(feature = "c_ffi_tests", test))]
mod utf8_c_integration {
    use std::os::raw::c_int;
    use std::sync::Barrier;
    use std::thread;

    use minarrow::Utf8;

    // Includes multi-byte characters and a zero byte.
    const MIXED: &str = "naïve 東京 🦀\0end";

    #[link(name = "cinspect_utf8", kind = "static")]
    unsafe extern "C" {
        fn c_utf8_check(
            text: *const Utf8,
            rust_size: usize,
            expected: *const u8,
            expected_len: usize,
            expected_cap: usize,
        ) -> c_int;
    }

    fn c_reads(text: &Utf8, expected: &str, expected_cap: usize) -> bool {
        // SAFETY: Both pointers are valid for the duration of the call, and C only
        // reads through them.
        let ok = unsafe {
            c_utf8_check(
                text,
                size_of::<Utf8>(),
                expected.as_ptr(),
                expected.len(),
                expected_cap,
            )
        };
        ok == 1
    }

    #[test]
    fn c_reads_text_length_and_capacity() {
        let mut text = String::with_capacity(64);
        text.push_str(MIXED);
        let cap = text.capacity();
        let utf8 = Utf8::from(text);

        // The borrow from Rust stays in use across the C call.
        let borrowed: &str = &utf8;
        assert!(c_reads(&utf8, MIXED, cap));
        assert_eq!(borrowed, MIXED);

        // Different text of the same length
        let other = "x".repeat(MIXED.len());
        assert!(!c_reads(&utf8, &other, cap));
    }

    #[test]
    fn c_reads_empty_text() {
        assert!(c_reads(&Utf8::default(), "", 0));
    }

    #[test]
    fn c_reads_while_rust_reads() {
        let text = String::from(MIXED);
        let cap = text.capacity();
        let utf8 = Utf8::from(text);
        let start = Barrier::new(2);

        thread::scope(|s| {
            s.spawn(|| {
                start.wait();
                for _ in 0..10_000 {
                    assert!(c_reads(&utf8, MIXED, cap));
                }
            });
            start.wait();
            for _ in 0..10_000 {
                assert_eq!(utf8, MIXED);
            }
        });
    }
}
