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

//! End-to-end tests for reading a Rust `Table` from C
//! Run with:
//!     cargo test --test table_c_integration --features c_ffi_tests
#[cfg(all(feature = "c_ffi_tests", test))]
mod table_c_integration {
    use std::os::raw::c_int;
    use std::sync::Barrier;
    use std::thread;

    use minarrow::ffi::arrow_dtype::ArrowType;
    use minarrow::{
        CTMap, Field, FieldArray, Table, arr_i64, fa_i64, fa_i64_opt, fa_str32, tbl,
    };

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

    // Rust warns that C cannot read the arrays inside, as their null masks do not have a
    // C layout. We can ignore this, because C does not read the null masks here.
    #[allow(improper_ctypes)]
    #[link(name = "cinspect_table", kind = "static")]
    unsafe extern "C" {
        fn c_table_check(
            table: *const Table,
            rust_table_size: usize,
            rust_field_size: usize,
            name: *const Text,
            col_names: *const Text,
            n_cols: usize,
            n_rows: usize,
        ) -> c_int;
        fn c_column_check(
            table: *const Table,
            col: usize,
            dtype_number: u8,
            nullable: bool,
            null_count: usize,
        ) -> c_int;
        fn c_int64_column_check(table: *const Table, col: usize, expected: *const i64) -> c_int;
        fn c_string_column_check(table: *const Table, col: usize, expected: *const Text) -> c_int;
        fn c_field_metadata(table: *const Table, col: usize) -> *const CTMap;
        #[cfg(feature = "table_metadata")]
        fn c_table_metadata(table: *const Table) -> *const CTMap;
    }

    #[link(name = "cinspect_ctmap", kind = "static")]
    unsafe extern "C" {
        fn c_ctmap_check(
            map: *const CTMap,
            rust_size: usize,
            keys: *const Text,
            vals: *const Text,
            n_expected: usize,
        ) -> c_int;
    }

    const INT64: u8 = 5;
    const STRING: u8 = 13;

    fn texts(values: &[&str]) -> Vec<Text> {
        values.iter().map(|text| (*text).into()).collect()
    }

    fn metadata(entries: &[(&str, &str)]) -> CTMap {
        let mut map = CTMap::new();
        for (key, value) in entries {
            map.insert(*key, *value);
        }
        map
    }

    fn c_reads_names(table: &Table, name: &str, col_names: &[&str], n_rows: usize) -> bool {
        let cols = texts(col_names);
        // SAFETY: Every pointer is valid for the duration of the call, and C only
        // reads through them. This also applies to the other calls in this file.
        let ok = unsafe {
            c_table_check(
                table,
                size_of::<Table>(),
                size_of::<Field>(),
                &name.into(),
                cols.as_ptr(),
                cols.len(),
                n_rows,
            )
        };
        ok == 1
    }

    fn c_reads_column(table: &Table, col: usize, dtype: u8, nullable: bool, nulls: usize) -> bool {
        unsafe { c_column_check(table, col, dtype, nullable, nulls) == 1 }
    }

    fn c_reads_int64(table: &Table, col: usize, expected: &[i64]) -> bool {
        assert_eq!(expected.len(), table.n_rows);
        unsafe { c_int64_column_check(table, col, expected.as_ptr()) == 1 }
    }

    fn c_reads_strings(table: &Table, col: usize, expected: &[&str]) -> bool {
        assert_eq!(expected.len(), table.n_rows);
        let expected = texts(expected);
        unsafe { c_string_column_check(table, col, expected.as_ptr()) == 1 }
    }

    fn c_reads_metadata(map: *const CTMap, expected: &[(&str, &str)]) -> bool {
        let keys: Vec<Text> = expected.iter().map(|(k, _)| (*k).into()).collect();
        let vals: Vec<Text> = expected.iter().map(|(_, v)| (*v).into()).collect();
        let ok = unsafe {
            c_ctmap_check(
                map,
                size_of::<CTMap>(),
                keys.as_ptr(),
                vals.as_ptr(),
                expected.len(),
            )
        };
        ok == 1
    }

    fn prices() -> Table {
        let price = FieldArray::new(
            Field::new(
                "price",
                ArrowType::Int64,
                false,
                Some(metadata(&[("unit", "USD"), ("source", "東京")])),
            ),
            arr_i64![100, 200, 300],
        );
        tbl!(
            "prices",
            price,
            fa_str32!("city", "Sydney", "東京", ""),
            fa_i64_opt!("volume", Some(7), None::<i64>, Some(9)),
        )
    }

    fn c_reads_prices(table: &Table) -> bool {
        c_reads_names(table, "prices", &["price", "city", "volume"], 3)
            && c_reads_column(table, 0, INT64, false, 0)
            && c_reads_column(table, 1, STRING, false, 0)
            && c_reads_column(table, 2, INT64, true, 1)
            && c_reads_int64(table, 0, &[100, 200, 300])
            && c_reads_strings(table, 1, &["Sydney", "東京", ""])
            && c_reads_metadata(
                unsafe { c_field_metadata(table, 0) },
                &[("source", "東京"), ("unit", "USD")],
            )
            && c_reads_metadata(unsafe { c_field_metadata(table, 1) }, &[])
    }

    #[test]
    fn c_reads_names_values_and_metadata() {
        let table = prices();
        assert!(c_reads_prices(&table));

        // Check that C detects a difference
        assert!(!c_reads_names(&table, "price", &["price", "city", "volume"], 3));
        assert!(!c_reads_names(&table, "prices", &["price", "town", "volume"], 3));
        assert!(!c_reads_column(&table, 2, INT64, true, 0));
        assert!(!c_reads_int64(&table, 0, &[100, 200, 301]));
        assert!(!c_reads_strings(&table, 1, &["Sydney", "東京", "x"]));
    }

    #[test]
    fn c_reads_after_changes() {
        let mut table = prices();
        table.set_name("renamed");
        table.rename_columns(&[("price", "cost")]).unwrap();
        table.remove_col("city");
        table.add_col(fa_i64!("id", 1, 2, 3));
        assert!(c_reads_names(&table, "renamed", &["cost", "volume", "id"], 3));
        assert!(c_reads_int64(&table, 2, &[1, 2, 3]));
        assert!(c_reads_metadata(
            unsafe { c_field_metadata(&table, 0) },
            &[("source", "東京"), ("unit", "USD")],
        ));
    }

    #[test]
    fn c_reads_empty_tables() {
        assert!(c_reads_names(&Table::default(), "", &[], 0));
        assert!(c_reads_names(&tbl!("empty"), "empty", &[], 0));
    }

    #[cfg(feature = "table_metadata")]
    #[test]
    fn c_reads_table_metadata() {
        let entries = [("creator", "test"), ("pandas", "{}")];
        let mut table = Table::new_with_metadata(
            "prices".to_string(),
            Some(vec![fa_i64!("price", 1, 2)]),
            metadata(&entries),
        );
        assert!(c_reads_metadata(unsafe { c_table_metadata(&table) }, &entries));

        table.metadata_mut().remove("creator");
        assert!(c_reads_metadata(unsafe { c_table_metadata(&table) }, &entries[1..]));
    }

    #[test]
    fn c_reads_while_rust_reads() {
        let table = prices();
        let start = Barrier::new(2);

        thread::scope(|s| {
            s.spawn(|| {
                start.wait();
                for _ in 0..1_000 {
                    assert!(c_reads_prices(&table));
                }
            });
            start.wait();
            for _ in 0..1_000 {
                assert_eq!(table.name(), "prices");
                assert_eq!(table.col_names(), ["price", "city", "volume"]);
                assert_eq!(table.clone(), table);
            }
        });
    }
}
