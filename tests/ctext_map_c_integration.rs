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

//! End-to-end tests for reading a Rust `CTextMap` from C
//! Run with:
//!     cargo test --test ctext_map_c_integration --features c_ffi_tests
#[cfg(all(feature = "c_ffi_tests", test))]
mod ctext_map_c_integration {
    use std::os::raw::c_int;
    use std::sync::Barrier;
    use std::thread;

    use minarrow::CTextMap;

    #[repr(C)]
    struct Text {
        ptr: *const u8,
        len: usize,
    }

    impl From<&str> for Text {
        fn from(text: &str) -> Self {
            Text { ptr: text.as_ptr(), len: text.len() }
        }
    }

    #[link(name = "cinspect_ctext_map", kind = "static")]
    unsafe extern "C" {
        fn c_ctext_map_check(
            map: *const CTextMap,
            rust_size: usize,
            keys: *const Text,
            vals: *const Text,
            n_expected: usize,
        ) -> c_int;
    }

    fn c_reads(map: &CTextMap, expected: &[(String, String)]) -> bool {
        let keys: Vec<Text> = expected.iter().map(|(k, _)| k.as_str().into()).collect();
        let vals: Vec<Text> = expected.iter().map(|(_, v)| v.as_str().into()).collect();
        // SAFETY: Every pointer is valid for the duration of the call, and C only
        // reads through them.
        let ok = unsafe {
            c_ctext_map_check(
                map,
                size_of::<CTextMap>(),
                keys.as_ptr(),
                vals.as_ptr(),
                expected.len(),
            )
        };
        ok == 1
    }

    /// Creates a map, along with the entries that C should read from it.
    fn sample(n: usize) -> (CTextMap, Vec<(String, String)>) {
        let expected: Vec<(String, String)> =
            (0..n).map(|i| (format!("key_{i:05}"), format!("東京 {i}"))).collect();
        let mut map = CTextMap::new();
        for (key, value) in expected.iter().rev() {
            map.insert(key.as_str(), value.as_str());
        }
        (map, expected)
    }

    #[test]
    fn c_reads_entries_in_key_order() {
        // Cover an empty map, a single node and deeper trees
        for n in [0, 1, 11, 12, 100, 2_000] {
            let (map, mut expected) = sample(n);

            // Keep a Rust borrow in use across the C call.
            let borrowed = map.iter();
            assert!(c_reads(&map, &expected), "{n} entries");
            assert_eq!(borrowed.count(), n);

            // Check that C detects a difference
            if let Some(last) = expected.last_mut() {
                last.1.push('x');
                assert!(!c_reads(&map, &expected), "{n} entries");
            }
        }
    }

    #[test]
    fn c_reads_after_each_removal() {
        let (mut map, mut expected) = sample(300);
        let mut i = 0;
        while !expected.is_empty() {
            i = (i + 97) % expected.len();
            let (key, value) = expected.remove(i);
            assert_eq!(map.remove(&key), Some(value));
            assert!(c_reads(&map, &expected));
        }
    }

    #[test]
    fn c_reads_while_rust_reads() {
        let (map, expected) = sample(200);
        let start = Barrier::new(2);

        thread::scope(|s| {
            s.spawn(|| {
                start.wait();
                for _ in 0..1_000 {
                    assert!(c_reads(&map, &expected));
                }
            });
            start.wait();
            for _ in 0..1_000 {
                assert_eq!(map.get("key_00150"), Some("東京 150"));
                assert_eq!(map.iter().count(), 200);
            }
        });
    }
}
