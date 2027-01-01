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

//! Checks that arrays with up to five dimensions do not allocate for their shape
//! Run with:
//!     cargo test --test ndarray_allocations --features ndarray
#[cfg(all(feature = "ndarray", test))]
mod ndarray_allocations {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    use minarrow::NdArray;

    thread_local! {
        static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    }

    /// The system allocator with a count of the allocations on each thread.
    struct Counting;

    // SAFETY: Every call is passed on to `System` unchanged.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            ALLOCATIONS.set(ALLOCATIONS.get() + 1);
            // SAFETY: upheld by the caller.
            unsafe { System.alloc(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: upheld by the caller.
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    #[global_allocator]
    static COUNTING: Counting = Counting;

    #[test]
    fn shapes_up_to_five_dimensions_do_not_allocate() {
        let values = [1.0; 64];
        for (shape, for_shape) in [
            (&[][..], 0),
            (&[64], 0),
            (&[2, 32], 0),
            (&[2, 2, 16], 0),
            (&[2, 2, 2, 8], 0),
            (&[2, 2, 2, 2, 4], 0),
            // One allocation each for the shape and the strides
            (&[2, 2, 2, 2, 2, 2], 2),
        ] {
            let len = shape.iter().product();
            let before = ALLOCATIONS.get();
            let array = NdArray::from_slice(&values[..len], shape);
            let allocations = ALLOCATIONS.get() - before;

            // The values and their `Arc` are allocated for every array.
            assert_eq!(allocations, 2 + for_shape, "shape {shape:?}");
            assert_eq!(array.shape(), shape);
        }
    }
}
