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

//! Tests for the memory that `Table` allocates.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use minarrow::{FieldArray, Table, fa_i64};

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

/// Allocator that counts allocations per thread, as tests run in parallel.
struct Counting;

// SAFETY: Every call is passed on to `System` unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.set(ALLOCATIONS.get() + 1);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn columns(n: usize) -> Vec<FieldArray> {
    (0..n).map(|i| fa_i64!(format!("column_{i}"), 1, 2, 3)).collect()
}

#[test]
fn new_reuses_columns_and_name() {
    // Include spare capacity, which must be kept with the allocation.
    for spare in [0, 3] {
        for n in [1, 5, 20, 100] {
            let mut cols = columns(n);
            cols.reserve_exact(spare);
            let name = String::from("prices");
            let (cols_ptr, name_ptr) = (cols.as_ptr(), name.as_ptr());

            let before = ALLOCATIONS.get();
            let table = Table::new(name, Some(cols));
            assert_eq!(ALLOCATIONS.get(), before);
            assert_eq!(table.cols.as_ptr(), cols_ptr);
            assert_eq!(table.name().as_ptr(), name_ptr);
            assert_eq!(table.n_cols(), n);
        }
    }
}

#[test]
fn reading_does_not_allocate() {
    let table = Table::new("prices", Some(columns(5)));
    let before = ALLOCATIONS.get();
    assert_eq!(table.name(), "prices");
    assert_eq!(table.col_name_index("column_4"), Some(4));
    assert_eq!(table.cols.iter().map(|col| col.field.name().len()).sum::<usize>(), 40);
    assert_eq!(ALLOCATIONS.get(), before);
}
