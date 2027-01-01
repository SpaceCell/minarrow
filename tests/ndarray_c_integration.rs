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

//! End-to-end tests for reading a Rust `Matrix` and `NdArray` from C
//! Run with:
//!     cargo test --test ndarray_c_integration --features c_ffi_tests,matrix,ndarray
#[cfg(all(feature = "c_ffi_tests", feature = "matrix", feature = "ndarray", test))]
mod ndarray_c_integration {
    use std::ffi::c_void;
    use std::os::raw::c_int;
    use std::ptr;
    use std::sync::Barrier;
    use std::thread;

    use minarrow::{Matrix, NdArray, mat};

    #[link(name = "cinspect_ndarray", kind = "static")]
    unsafe extern "C" {
        fn c_matrix_check(
            matrix: *const c_void,
            rust_size: usize,
            n_rows: usize,
            n_cols: usize,
            stride: usize,
            name: *const u8,
            name_len: usize,
            expected: *const f64,
        ) -> c_int;

        fn c_ndarray_check(
            array: *const c_void,
            rust_size: usize,
            rank: usize,
            expected_shape: *const usize,
            expected_strides: *const usize,
            name: *const u8,
            name_len: usize,
            expected: *const f64,
            expected_len: usize,
        ) -> c_int;
    }

    fn c_reads_matrix(
        matrix: &Matrix,
        (n_rows, n_cols, stride): (usize, usize, usize),
        name: Option<&str>,
        expected: &[f64],
    ) -> bool {
        assert_eq!(expected.len(), n_rows * n_cols);
        // SAFETY: Every pointer is valid for the duration of the call, `expected` has
        // one value for each element, and C only reads through the pointers.
        let ok = unsafe {
            c_matrix_check(
                ptr::from_ref(matrix).cast(),
                size_of::<Matrix>(),
                n_rows,
                n_cols,
                stride,
                name.map_or(ptr::null(), str::as_ptr),
                name.map_or(0, str::len),
                expected.as_ptr(),
            )
        };
        ok == 1
    }

    fn c_reads_ndarray(
        array: &NdArray<f64>,
        shape: &[usize],
        strides: &[usize],
        name: Option<&str>,
        expected: &[f64],
    ) -> bool {
        assert_eq!(shape.len(), strides.len());
        // SAFETY: Every pointer is valid for the duration of the call, the shape and
        // strides have the same length, and C only reads through the pointers.
        let ok = unsafe {
            c_ndarray_check(
                ptr::from_ref(array).cast(),
                size_of::<NdArray<f64>>(),
                shape.len(),
                shape.as_ptr(),
                strides.as_ptr(),
                name.map_or(ptr::null(), str::as_ptr),
                name.map_or(0, str::len),
                expected.as_ptr(),
                expected.len(),
            )
        };
        ok == 1
    }

    #[test]
    fn c_reads_matrix_with_and_without_a_name() {
        let mut matrix = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert!(c_reads_matrix(&matrix, (3, 2, 8), None, &values));
        assert!(!c_reads_matrix(&matrix, (3, 2, 8), Some("prices"), &values));
        assert!(!c_reads_matrix(&matrix, (3, 2, 8), None, &[1.0, 2.0, 3.0, 4.0, 5.0, 7.0]));

        matrix.set_name("prices");
        assert!(c_reads_matrix(&matrix, (3, 2, 8), Some("prices"), &values));
        assert!(!c_reads_matrix(&matrix, (3, 2, 8), None, &values));
    }

    #[test]
    fn c_reads_ndarray_of_every_rank() {
        let values: Vec<f64> = (0..64).map(f64::from).collect();
        for (shape, strides) in [
            (&[][..], &[][..]),
            (&[4], &[1]),
            (&[2, 3], &[1, 2]),
            (&[2, 3, 2], &[1, 2, 6]),
            (&[2, 3, 2, 2], &[1, 2, 6, 12]),
            (&[2, 3, 1, 2, 2], &[1, 2, 6, 6, 12]),
            (&[2, 2, 2, 2, 2, 2], &[1, 2, 4, 8, 16, 32]),
        ] {
            let len = shape.iter().product();
            let mut array = NdArray::from_slice(&values[..len], shape);
            assert!(c_reads_ndarray(&array, shape, strides, None, &values[..len]));

            array.set_name("cube");
            assert!(c_reads_ndarray(&array, shape, strides, Some("cube"), &values[..len]));
            assert!(!c_reads_ndarray(&array, shape, strides, Some("cube"), &vec![-1.0; len]));
        }
    }

    #[test]
    fn c_reads_ndarray_with_padded_columns() {
        let mut matrix = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        matrix.set_name("prices");
        let array = NdArray::from(matrix);
        let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert!(c_reads_ndarray(&array, &[3, 2], &[1, 8], Some("prices"), &values));
    }

    #[test]
    fn c_reads_while_rust_reads() {
        let values: Vec<f64> = (0..96).map(f64::from).collect();
        let mut matrix = Matrix::from_f64_unaligned(&values, 12, 8, None);
        matrix.set_name("prices");
        let array = NdArray::from_slice(&values, &[4, 3, 8]);

        let start = Barrier::new(2);
        thread::scope(|s| {
            s.spawn(|| {
                start.wait();
                for _ in 0..10_000 {
                    assert!(c_reads_matrix(&matrix, (12, 8, 16), Some("prices"), &values));
                    assert!(c_reads_ndarray(&array, &[4, 3, 8], &[1, 4, 12], None, &values));
                }
            });
            start.wait();
            for _ in 0..10_000 {
                assert_eq!(matrix.clone().col(7), &values[84..]);
                assert_eq!(array.clone().as_slice(), values);
            }
        });
    }
}
