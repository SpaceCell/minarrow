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

//! End-to-end tests for reading the variant numbers of a Rust `Array` from C
//! Run with:
//!     cargo test --test array_c_integration --features c_ffi_tests
#[cfg(all(feature = "c_ffi_tests", test))]
mod array_c_integration {
    #[cfg(feature = "datetime")]
    use minarrow::Dt;
    use minarrow::{
        Array, NumericArray, TextArray, arr_bool, arr_cat32, arr_f32, arr_f64, arr_i32, arr_i64,
        arr_str32, arr_u32, arr_u64,
    };
    #[cfg(feature = "default_categorical_8")]
    use minarrow::arr_cat8;
    #[cfg(feature = "large_string")]
    use minarrow::arr_str64;
    #[cfg(feature = "extended_categorical")]
    use minarrow::{arr_cat16, arr_cat64};
    #[cfg(feature = "decimal")]
    use minarrow::{arr_dec32, arr_dec64, arr_dec128};
    #[cfg(feature = "datetime")]
    use minarrow::{TemporalArray, arr_dt32, arr_dt64};
    #[cfg(feature = "extended_numeric_types")]
    use minarrow::{arr_i8, arr_i16, arr_u8, arr_u16, vec64};

    // Rust warns that C cannot read the arrays inside. We can ignore this, because these
    // tests only read the variant numbers.
    #[allow(improper_ctypes)]
    #[link(name = "cinspect_array", kind = "static")]
    unsafe extern "C" {
        fn c_array_number(array: *const Array) -> u8;
        fn c_inner_array_number(array: *const Array) -> u8;
    }

    fn number(array: &Array) -> u8 {
        // SAFETY: The pointer is valid for the duration of the call, and C only
        // reads through it.
        unsafe { c_array_number(array) }
    }

    /// Returns the variant numbers that C sees for an `Array` and the typed array inside it.
    fn numbers(array: &Array) -> (u8, u8) {
        // SAFETY: As for `number`. The tests only call this for variants that contain
        // a typed array.
        (number(array), unsafe { c_inner_array_number(array) })
    }

    #[test]
    fn c_reads_numeric_arrays() {
        #[cfg(feature = "extended_numeric_types")]
        {
            assert_eq!(numbers(&arr_i8![1, 2]), (1, 1));
            assert_eq!(numbers(&arr_i16![1, 2]), (1, 2));
            assert_eq!(numbers(&arr_u8![1, 2]), (1, 5));
            assert_eq!(numbers(&arr_u16![1, 2]), (1, 6));
        }
        assert_eq!(numbers(&arr_i32![1, 2]), (1, 3));
        assert_eq!(numbers(&arr_i64![1, 2]), (1, 4));
        assert_eq!(numbers(&arr_u32![1, 2]), (1, 7));
        assert_eq!(numbers(&arr_u64![1, 2]), (1, 8));
        assert_eq!(numbers(&arr_f32![1.0, 2.0]), (1, 9));
        assert_eq!(numbers(&arr_f64![1.0, 2.0]), (1, 10));
        #[cfg(feature = "decimal")]
        {
            assert_eq!(numbers(&arr_dec32!(&[1, 2], 9, 2)), (1, 11));
            assert_eq!(numbers(&arr_dec64!(&[1, 2], 18, 2)), (1, 12));
            assert_eq!(numbers(&arr_dec128!(&[1, 2], 38, 2)), (1, 13));
        }
        assert_eq!(numbers(&Array::NumericArray(NumericArray::Null)), (1, 0));
    }

    #[test]
    fn c_reads_text_arrays() {
        assert_eq!(numbers(&arr_str32!["a", "b"]), (2, 1));
        #[cfg(feature = "large_string")]
        assert_eq!(numbers(&arr_str64!["a", "b"]), (2, 2));
        #[cfg(feature = "default_categorical_8")]
        assert_eq!(numbers(&arr_cat8!["a", "b"]), (2, 3));
        #[cfg(feature = "extended_categorical")]
        {
            assert_eq!(numbers(&arr_cat16!["a", "b"]), (2, 4));
            assert_eq!(numbers(&arr_cat64!["a", "b"]), (2, 6));
        }
        assert_eq!(numbers(&arr_cat32!["a", "b"]), (2, 5));
        assert_eq!(numbers(&Array::TextArray(TextArray::Null)), (2, 0));
    }

    #[cfg(feature = "datetime")]
    #[test]
    fn c_reads_temporal_arrays() {
        assert_eq!(numbers(&arr_dt32![Dt::Date32; 1, 2]), (3, 1));
        assert_eq!(numbers(&arr_dt64![Dt::Date64; 1, 2]), (3, 2));
        assert_eq!(numbers(&Array::TemporalArray(TemporalArray::Null)), (3, 0));
    }

    #[test]
    fn c_reads_boolean_and_null_arrays() {
        assert_eq!(number(&arr_bool![true, false]), 4);
        assert_eq!(number(&Array::Null), 0);
    }
}
