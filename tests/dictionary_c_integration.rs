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

//! End-to-end tests for reading the dictionary of a Rust `CategoricalArray` from C
//! Run with:
//!     cargo test --test dictionary_c_integration --features c_ffi_tests
#[cfg(all(feature = "c_ffi_tests", test))]
mod dictionary_c_integration {
    use std::ffi::c_void;
    use std::ptr;
    use std::slice::from_raw_parts;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;

    use minarrow::{CategoricalArray, Dictionary, MaskedArray, arr_cat32, arr_cat32_opt, vec64};

    #[repr(C)]
    struct Text {
        ptr: *const u8,
        len: usize,
    }

    #[link(name = "cinspect_dictionary", kind = "static")]
    unsafe extern "C" {
        fn c_dictionary_len(array: *const c_void) -> usize;

        fn c_dictionary_get(array: *const c_void, code: usize) -> Text;

        fn c_categorical_code(array: *const c_void, row: usize) -> u32;
    }

    /// Reads the string of a code through C.
    fn c_string(array: &CategoricalArray<u32>, code: usize) -> Option<String> {
        // SAFETY: C only reads the array, and returns strings that have been written.
        unsafe {
            let text = c_dictionary_get(ptr::from_ref(array).cast(), code);
            let bytes = (!text.ptr.is_null()).then(|| from_raw_parts(text.ptr, text.len))?;
            Some(String::from_utf8(bytes.to_vec()).unwrap())
        }
    }

    /// Reads the strings of the dictionary through C.
    fn c_strings(array: &CategoricalArray<u32>) -> Vec<String> {
        // SAFETY: C only reads the array.
        let len = unsafe { c_dictionary_len(ptr::from_ref(array).cast()) };
        (0..len).map(|code| c_string(array, code).unwrap()).collect()
    }

    #[test]
    fn c_reads_codes_and_strings() {
        let array = arr_cat32!("apple", "naïve 東京 🦀", "", "apple").str().cat32();
        assert_eq!(c_strings(&array), ["apple", "naïve 東京 🦀", ""]);
        assert_eq!(array.unique_values(), &c_strings(&array));
        for row in 0..array.len() {
            // SAFETY: The row is in bounds.
            assert_eq!(unsafe { c_categorical_code(ptr::from_ref(&*array).cast(), row) }, array.indices()[row]);
        }

        let array = arr_cat32_opt!(vec64![None::<&str>, Some("b")]).str().cat32();
        assert_eq!(c_strings(&array), ["b"]);
        assert!(c_strings(&CategoricalArray::default()).is_empty());
        assert_eq!(c_string(&array, 1), None);
    }

    #[test]
    fn c_reads_strings_that_were_added_and_edited() {
        let mut array = CategoricalArray::<u32>::default();
        for i in 0..1_000 {
            array.push_str(&format!("value {i}"));
        }
        assert_eq!(array.unique_values(), &c_strings(&array));
        for mut value in array.values_iter_mut() {
            value.make_ascii_uppercase();
        }
        assert_eq!(array.get_str(999), Some("VALUE 999"));
        assert_eq!(array.unique_values(), &c_strings(&array));
    }

    #[test]
    fn c_reads_while_rust_reads() {
        let array = arr_cat32!("apple", "banana", "apple", "cherry").str().cat32();
        thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    for _ in 0..2_000 {
                        assert_eq!(c_strings(&array), ["apple", "banana", "cherry"]);
                        assert_eq!(array.get_str(3), Some("cherry"));
                    }
                });
            }
        });
    }

    // The dictionary doubles its capacity many times while C reads it.
    #[test]
    fn c_reads_while_rust_adds() {
        let dictionary = Arc::new(Dictionary::with_capacity(1));
        let array = CategoricalArray::<u32>::new_existing_dict(vec64![], dictionary, None);
        let done = AtomicBool::new(false);
        let writers: Vec<_> = thread::scope(|scope| {
            scope.spawn(|| {
                while !done.load(Ordering::Acquire) {
                    for string in c_strings(&array) {
                        assert!(string.starts_with("value "), "{string}");
                    }
                }
            });
            let writers: Vec<_> = (0..4)
                .map(|t| {
                    let array = &array;
                    scope.spawn(move || {
                        for i in 0..5_000 {
                            let value = format!("value {t} {i}");
                            let code = array.dictionary.add_cat(&value).unwrap();
                            assert_eq!(c_string(array, code as usize), Some(value));
                        }
                    })
                })
                .collect();
            let writers = writers.into_iter().map(|writer| writer.join()).collect();
            // The reader also stops when a writer fails.
            done.store(true, Ordering::Release);
            writers
        });
        assert!(writers.iter().all(|writer| writer.is_ok()));
        assert_eq!(array.dictionary.len(), 20_000);
        assert_eq!(array.unique_values(), &c_strings(&array));
    }
}
