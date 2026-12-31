// Copyright 2025 Peter Garfield Bower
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

//! Tests that `MetaMap` frees every allocation, and that empty maps and conversions
//! do not allocate for the text.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;

use minarrow::MetaMap;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static LIVE_BYTES: Cell<isize> = const { Cell::new(0) };
}

/// Counts the allocations and live bytes of each thread.
struct Counting;

// SAFETY: Every call is passed on to `System` unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.set(ALLOCATIONS.get() + 1);
        LIVE_BYTES.set(LIVE_BYTES.get() + layout.size() as isize);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.set(LIVE_BYTES.get() - layout.size() as isize);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Checks that everything `f` allocates is freed with the layout it was allocated with.
fn assert_frees_all(f: impl FnOnce()) {
    let before = LIVE_BYTES.get();
    f();
    assert_eq!(LIVE_BYTES.get(), before);
}

fn ascending(n: usize) -> MetaMap {
    let mut map = MetaMap::new();
    for i in 0..n {
        map.insert(format!("key_{i:05}"), format!("value_{i}"));
    }
    map
}

#[test]
fn empty_map_does_not_allocate() {
    let before = ALLOCATIONS.get();
    let map = MetaMap::new();
    assert!(map.is_empty());
    assert!(map.get("unit").is_none());
    assert!(map.iter().next().is_none());
    assert!(map.clone() == map);
    drop(MetaMap::from(BTreeMap::new()));
    drop(BTreeMap::from(map));
    assert_eq!(ALLOCATIONS.get(), before);
}

#[test]
fn drop_and_clone_free_all() {
    for n in [1, 11, 12, 100, 2_000] {
        assert_frees_all(|| drop(ascending(n)));
        assert_frees_all(|| drop(ascending(n).clone()));
    }
}

#[test]
fn clear_frees_all() {
    for n in [1, 12, 100, 2_000] {
        let mut map = MetaMap::new();
        let before = LIVE_BYTES.get();
        for _ in 0..2 {
            for i in 0..n {
                map.insert(format!("key_{i:05}"), format!("value_{i}"));
            }
            assert!(LIVE_BYTES.get() > before);

            // Everything is freed by `clear`, before the map itself is dropped.
            map.clear();
            assert_eq!(LIVE_BYTES.get(), before);
        }
        assert!(map.is_empty());
    }
}

#[test]
fn removal_and_replacement_free_all() {
    for step in [1, 7, 997] {
        assert_frees_all(|| {
            let mut map = ascending(1_000);
            // `step` and 1,000 share no factors, therefore every key is visited once.
            for i in 0..1_000 {
                let key = format!("key_{:05}", i * step % 1_000);
                assert!(map.insert(key.as_str(), "replaced").is_some());
                assert!(map.remove(&key).is_some());
            }
            assert!(map.is_empty());
        });
    }
}

#[test]
fn conversion_does_not_copy_text() {
    assert_frees_all(|| {
        let source: BTreeMap<String, String> =
            (0..1_000).map(|i| (format!("key_{i:05}"), format!("value_{i}"))).collect();

        // Copying the text would need 2,000 allocations.
        let before = ALLOCATIONS.get();
        let map = MetaMap::from(source);
        let back = BTreeMap::from(map);
        assert!(ALLOCATIONS.get() - before < 500);
        assert_eq!(back.len(), 1_000);
    });
}
