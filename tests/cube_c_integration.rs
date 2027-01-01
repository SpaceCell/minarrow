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

//! End-to-end tests for reading a Rust `Cube` from C
//! Run with:
//!     cargo test --test cube_c_integration --features c_ffi_tests,cube
#[cfg(all(feature = "c_ffi_tests", feature = "cube", test))]
mod cube_c_integration {
    use std::os::raw::c_int;
    use std::sync::Barrier;
    use std::thread;

    use minarrow::{Cube, Table, fa_i64, fa_str32, tbl};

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

    // Rust warns that the layout of `Arc` is not specified. It is a pointer to two reference
    // counts that are followed by the value.
    #[allow(improper_ctypes)]
    #[link(name = "cinspect_cube", kind = "static")]
    unsafe extern "C" {
        fn c_cube_check(
            cube: *const Cube,
            rust_size: usize,
            name: *const Text,
            table_names: *const Text,
            n_rows: *const usize,
            n_tables: usize,
        ) -> c_int;
        fn c_cube_third_dim_index_check(
            cube: *const Cube,
            cols: *const Text,
            n_cols: usize,
        ) -> c_int;
        fn c_cube_has_no_third_dim_index(cube: *const Cube) -> c_int;
        fn c_cube_index_check(cube: *const Cube) -> c_int;
        fn c_cube_table(cube: *const Cube, i: usize) -> *const Table;
    }

    #[allow(improper_ctypes)]
    #[link(name = "cinspect_table", kind = "static")]
    unsafe extern "C" {
        fn c_int64_column_check(table: *const Table, col: usize, expected: *const i64) -> c_int;
        fn c_string_column_check(table: *const Table, col: usize, expected: *const Text) -> c_int;
    }

    fn texts(values: &[&str]) -> Vec<Text> {
        values.iter().map(|text| (*text).into()).collect()
    }

    fn c_reads_tables(cube: &Cube, name: &str, table_names: &[&str], n_rows: &[usize]) -> bool {
        assert_eq!(table_names.len(), n_rows.len());
        let names = texts(table_names);
        // SAFETY: Every pointer is valid for the duration of the call, and C only
        // reads through them. This also applies to the other calls in this file.
        let ok = unsafe {
            c_cube_check(
                cube,
                size_of::<Cube>(),
                &name.into(),
                names.as_ptr(),
                n_rows.as_ptr(),
                names.len(),
            )
        };
        ok == 1 && unsafe { c_cube_index_check(cube) == 1 }
    }

    fn c_reads_third_dim_index(cube: &Cube, cols: &[&str]) -> bool {
        let cols = texts(cols);
        unsafe { c_cube_third_dim_index_check(cube, cols.as_ptr(), cols.len()) == 1 }
    }

    fn c_reads_int64(cube: &Cube, table: usize, col: usize, expected: &[i64]) -> bool {
        assert_eq!(expected.len(), cube.tables[table].n_rows);
        unsafe { c_int64_column_check(c_cube_table(cube, table), col, expected.as_ptr()) == 1 }
    }

    fn c_reads_strings(cube: &Cube, table: usize, col: usize, expected: &[&str]) -> bool {
        assert_eq!(expected.len(), cube.tables[table].n_rows);
        let expected = texts(expected);
        unsafe { c_string_column_check(c_cube_table(cube, table), col, expected.as_ptr()) == 1 }
    }

    fn prices() -> Cube {
        let tables = vec![
            tbl!("2026", fa_i64!("price", 100, 200), fa_str32!("city", "Sydney", "Zürich")),
            tbl!("2027", fa_i64!("price", 300), fa_str32!("city", "")),
        ];
        let mut cube = Cube::new("prices", tables, None);
        cube.set_third_dim_index(vec!["year", "région"]);
        cube
    }

    fn c_reads_prices(cube: &Cube) -> bool {
        c_reads_tables(cube, "prices", &["2026", "2027"], &[2, 1])
            && c_reads_third_dim_index(cube, &["year", "région"])
            && c_reads_int64(cube, 0, 0, &[100, 200])
            && c_reads_int64(cube, 1, 0, &[300])
            && c_reads_strings(cube, 0, 1, &["Sydney", "Zürich"])
            && c_reads_strings(cube, 1, 1, &[""])
    }

    #[test]
    fn c_reads_names_index_and_values() {
        let cube = prices();
        assert!(c_reads_prices(&cube));

        // Check that C detects a difference
        assert!(!c_reads_tables(&cube, "price", &["2026", "2027"], &[2, 1]));
        assert!(!c_reads_tables(&cube, "prices", &["2026", "2028"], &[2, 1]));
        assert!(!c_reads_tables(&cube, "prices", &["2026", "2027"], &[2, 2]));
        assert!(!c_reads_third_dim_index(&cube, &["year"]));
        assert!(!c_reads_int64(&cube, 1, 0, &[301]));
    }

    #[test]
    fn c_reads_after_changes() {
        let mut cube = prices();
        cube.set_name("renamed");
        cube.add_table(tbl!("2028", fa_i64!("price", 400), fa_str32!("city", "Perth")));
        cube.remove_table("2026");
        cube.set_third_dim_index(vec!["city"]);
        assert!(c_reads_tables(&cube, "renamed", &["2027", "2028"], &[1, 1]));
        assert!(c_reads_third_dim_index(&cube, &["city"]));
        assert!(c_reads_int64(&cube, 1, 0, &[400]));
    }

    #[test]
    fn c_reads_empty_cubes() {
        for cube in [Cube::default(), Cube::new("empty", vec![], None)] {
            assert!(c_reads_tables(&cube, cube.name(), &[], &[]));
            assert!(unsafe { c_cube_has_no_third_dim_index(&cube) == 1 });
        }
        assert!(unsafe { c_cube_has_no_third_dim_index(&prices()) == 0 });
    }

    #[test]
    fn c_reads_while_rust_reads() {
        let cube = prices();
        let start = Barrier::new(2);

        thread::scope(|s| {
            s.spawn(|| {
                start.wait();
                for _ in 0..1_000 {
                    assert!(c_reads_prices(&cube));
                }
            });
            start.wait();
            for _ in 0..1_000 {
                assert_eq!(cube.name(), "prices");
                assert_eq!(cube.resolve("2027"), Some(1));
                assert_eq!(cube.clone(), cube);
            }
        });
    }
}
