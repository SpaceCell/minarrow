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

//! End-to-end tests for reading the values of Rust arrays from C
//! Run with:
//!     cargo test --test buffer_c_integration --features c_ffi_tests
#[cfg(all(feature = "c_ffi_tests", test))]
mod buffer_c_integration {
    use std::ffi::c_void;
    use std::os::raw::c_int;
    use std::ptr;
    use std::sync::Barrier;
    use std::thread;

    use minarrow::{
        Array, Buffer, IntegerArray, StringArray, arr_bool, arr_bool_opt, arr_f64, arr_f64_opt,
        arr_i64, arr_i64_opt, arr_str32, arr_str32_opt, vec64,
    };
    #[cfg(feature = "decimal")]
    use minarrow::{Bitmask, arr_dec64};
    #[cfg(feature = "datetime")]
    use minarrow::{Dt, arr_dt64, arr_dt64_opt};

    // Storage variant numbers of `Buffer`.
    const OWNED: u8 = 0;
    const SHARED: u8 = 1;
    const UNSAFE_MUT: u8 = 3;

    type NullMaskCheck = unsafe extern "C" fn(*const c_void, *const bool, usize) -> c_int;

    #[link(name = "cinspect_buffer", kind = "static")]
    unsafe extern "C" {
        fn c_integer_check(
            array: *const c_void,
            rust_size: usize,
            storage: u8,
            expected: *const i64,
            expected_len: usize,
        ) -> c_int;

        fn c_integer_null_mask(array: *const c_void, expected: *const bool, len: usize) -> c_int;
        #[cfg(feature = "decimal")]
        fn c_decimal_null_mask(array: *const c_void, expected: *const bool, len: usize) -> c_int;
        fn c_string_null_mask(array: *const c_void, expected: *const bool, len: usize) -> c_int;
        #[cfg(feature = "datetime")]
        fn c_datetime_null_mask(array: *const c_void, expected: *const bool, len: usize) -> c_int;
        fn c_boolean_null_mask(array: *const c_void, expected: *const bool, len: usize) -> c_int;

        fn c_string_check(
            array: *const c_void,
            rust_size: usize,
            storage: u8,
            row: usize,
            expected: *const u8,
            expected_len: usize,
        ) -> c_int;
    }

    fn c_reads_integers(array: &IntegerArray<i64>, storage: u8, expected: &[i64]) -> bool {
        // SAFETY: Both pointers are valid for the duration of the call, and C only
        // reads through them.
        let ok = unsafe {
            c_integer_check(
                ptr::from_ref(array).cast(),
                size_of::<IntegerArray<i64>>(),
                storage,
                expected.as_ptr(),
                expected.len(),
            )
        };
        ok == 1
    }

    fn c_reads_null_mask<A>(read: NullMaskCheck, array: &A, expected: &[bool]) -> bool {
        // SAFETY: Both pointers are valid for the duration of the call, and C only
        // reads through them. The callers pass the function for the type of `array`.
        unsafe { read(ptr::from_ref(array).cast(), expected.as_ptr(), expected.len()) == 1 }
    }

    fn c_reads_text(array: &StringArray<u32>, storage: u8, expected: &[&str]) -> bool {
        array.offsets.len() == expected.len() + 1
            && expected.iter().enumerate().all(|(row, text)| {
                // SAFETY: Both pointers are valid for the duration of the call, `row` is
                // within the array, and C only reads through the pointers.
                let ok = unsafe {
                    c_string_check(
                        ptr::from_ref(array).cast(),
                        size_of::<StringArray<u32>>(),
                        storage,
                        row,
                        text.as_ptr(),
                        text.len(),
                    )
                };
                ok == 1
            })
    }

    #[test]
    fn c_reads_owned_and_shared_integers() {
        let array = arr_i64![10, -20, 30, i64::MAX, 50];
        let values = [10, -20, 30, i64::MAX, 50];
        assert!(c_reads_integers(&array.clone().num().i64(), OWNED, &values));

        let shared = array.into_shared().num().i64();
        assert!(c_reads_integers(&shared, SHARED, &values));
        assert!(!c_reads_integers(&shared, SHARED, &[10, -20, 30, i64::MAX, 51]));
    }

    #[test]
    fn c_reads_null_masks() {
        let valid = [true, false, true];

        let array = arr_i64![1, 2, 3].num().i64();
        assert!(c_reads_null_mask(c_integer_null_mask, &*array, &[]));
        let array = arr_i64_opt![Some(1), None::<i64>, Some(3)];
        assert!(c_reads_null_mask(c_integer_null_mask, &*array.clone().num().i64(), &valid));
        assert!(c_reads_null_mask(c_integer_null_mask, &*array.into_shared().num().i64(), &valid));

        let array = arr_f64![1.0, 2.0, 3.0].num().f64();
        assert!(c_reads_null_mask(c_integer_null_mask, &*array, &[]));
        let array = arr_f64_opt![Some(1.0), None::<f64>, Some(3.0)].num().f64();
        assert!(c_reads_null_mask(c_integer_null_mask, &*array, &valid));

        #[cfg(feature = "decimal")]
        {
            let array = arr_dec64!(&[1, 2, 3], 18, 2).num().dec64();
            assert!(c_reads_null_mask(c_decimal_null_mask, &*array, &[]));
            let array = arr_dec64!(&[1, 0, 3], 18, 2; Bitmask::from_bools(&valid)).num().dec64();
            assert!(c_reads_null_mask(c_decimal_null_mask, &*array, &valid));
        }

        let array = arr_str32!["a", "b", "c"].str().str32();
        assert!(c_reads_null_mask(c_string_null_mask, &*array, &[]));
        let array = arr_str32_opt![Some("a"), None::<&str>, Some("c")].str().str32();
        assert!(c_reads_null_mask(c_string_null_mask, &*array, &valid));

        #[cfg(feature = "datetime")]
        {
            let array = arr_dt64![Dt::Date64; 1, 2, 3].dt().dt64();
            assert!(c_reads_null_mask(c_datetime_null_mask, &*array, &[]));
            let array = arr_dt64_opt![Dt::Date64; Some(1), None::<i64>, Some(3)].dt().dt64();
            assert!(c_reads_null_mask(c_datetime_null_mask, &*array, &valid));
        }

        let array = arr_bool![true, false, true].bool();
        assert!(c_reads_null_mask(c_boolean_null_mask, &*array, &[]));
        let array = arr_bool_opt![Some(true), None::<bool>, Some(true)].bool();
        assert!(c_reads_null_mask(c_boolean_null_mask, &*array, &valid));
    }

    #[test]
    fn c_reads_part_of_a_shared_allocation() {
        let shared = arr_i64![1, 2, 3, 4, 5].into_shared().num().i64();
        let mut data = shared.data.clone();
        let mut middle = data.split_off(1);
        let empty = middle.split_off(3).split_off(1);

        assert!(c_reads_integers(&IntegerArray::new(middle, None), SHARED, &[2, 3, 4]));
        assert!(c_reads_integers(&IntegerArray::new(empty, None), SHARED, &[]));
    }

    #[test]
    fn c_reads_empty_and_borrowed_buffers() {
        let empty = IntegerArray::new(Buffer::default(), None);
        assert!(c_reads_integers(&empty, OWNED, &[]));

        let mut data = vec64![7i64, 8, 9];
        // SAFETY: `data` outlives the window, and is not accessed while the window is in use.
        let window = unsafe { Buffer::from_unsafe_mut(data.as_mut_ptr(), 3) };
        assert!(c_reads_integers(&IntegerArray::new(window, None), UNSAFE_MUT, &[7, 8, 9]));
    }

    #[test]
    fn c_reads_owned_and_shared_text() {
        let array = arr_str32!["naïve", "", "東京"];
        let text = ["naïve", "", "東京"];
        assert!(c_reads_text(&array.clone().str().str32(), OWNED, &text));
        assert!(c_reads_text(&array.into_shared().str().str32(), SHARED, &text));
    }

    #[test]
    fn c_reads_while_rust_reads() {
        let values: Vec<i64> = (0..100).collect();
        let owned: Array = arr_i64![values.as_slice()];
        let shared = owned.clone().into_shared();

        for (array, storage) in [(owned, OWNED), (shared, SHARED)] {
            let array = array.num().i64();
            let start = Barrier::new(2);
            thread::scope(|s| {
                s.spawn(|| {
                    start.wait();
                    for _ in 0..10_000 {
                        assert!(c_reads_integers(&array, storage, &values));
                        assert!(c_reads_null_mask(c_integer_null_mask, &*array, &[]));
                    }
                });
                start.wait();
                for _ in 0..10_000 {
                    assert_eq!(array.data.clone().as_slice(), values);
                }
            });
        }
    }
}
