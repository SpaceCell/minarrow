// Copyright 2025-2027 Peter G. Bower. All Rights Reserved.
//! Tests that view windows past the end of the array panic, including windows
//! where `offset + len` overflows `usize`.
//!
//! Overflow checks are off in release builds. Run with:
//! `cargo test --release --test view_bounds --all-features`.
#![cfg(feature = "views")]

use std::fmt::Debug;
use std::panic::{AssertUnwindSafe, catch_unwind};

use minarrow::{
    ArrayV, Bitmask, BitmaskV, BooleanArrayV, NumericArrayV, TextArrayV, arr_bool, arr_i32,
    arr_str32,
};
#[cfg(feature = "datetime")]
use minarrow::{Dt, TemporalArrayV, arr_dt64};

/// Windows over 5 rows that are out of bounds.
const OUT_OF_BOUNDS: [(usize, usize); 4] = [(4, 2), (6, 0), (usize::MAX, 2), (2, usize::MAX)];

/// Asserts that `window` panics with `message` for each out-of-bounds window.
fn assert_out_of_bounds<R: Debug>(message: &str, window: impl Fn(usize, usize) -> R) {
    for (offset, len) in OUT_OF_BOUNDS {
        let panic = catch_unwind(AssertUnwindSafe(|| window(offset, len)))
            .expect_err(&format!("offset {offset}, len {len} was accepted"));
        let text = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap();
        assert!(text.starts_with(message), "offset {offset}, len {len}: {text}");
    }
}

#[test]
fn array_view() {
    let array = arr_i32!(1, 2, 3, 4, 5);
    let view = ArrayV::new(array.clone(), 0, 5);
    assert_eq!(view.slice(3, 2).len(), 2);
    assert_out_of_bounds("ArrayView: window out of bounds", |offset, len| {
        ArrayV::new(array.clone(), offset, len).len()
    });
    assert_out_of_bounds("ArrayView: window out of bounds", |offset, len| {
        ArrayV::new_nc(array.clone(), offset, len, 0).len()
    });
    assert_out_of_bounds("ArrayView::slice: out of bounds", |offset, len| {
        view.slice(offset, len).len()
    });
}

#[test]
fn bitmask_view() {
    let mask = Bitmask::new_set_all(5, true);
    let view = BitmaskV::new(&mask, 0, 5);
    assert_eq!(view.slice(3, 2).len(), 2);
    assert_out_of_bounds("BitmaskView: out of bounds", |offset, len| {
        BitmaskV::new(&mask, offset, len).len()
    });
    assert_out_of_bounds("BitmaskView", |offset, len| view.slice(offset, len).len());
}

/// Tests the window checks of one typed view over an array of 5 rows.
macro_rules! typed_view_test {
    ($name:ident, $view:ident, $label:literal, $array:expr) => {
        #[test]
        fn $name() {
            let array = $array;
            let window = concat!($label, ": window out of bounds (offset + len = ");
            let view = $view::new(array.clone(), 0, 5);
            assert_eq!(view.slice(3, 2).len(), 2);
            assert_out_of_bounds(window, |offset, len| {
                $view::new(array.clone(), offset, len).len()
            });
            assert_out_of_bounds(window, |offset, len| {
                $view::new_nc(array.clone(), offset, len, 0).len()
            });
            assert_out_of_bounds(concat!($label, "::slice: out of bounds"), |offset, len| {
                view.slice(offset, len).len()
            });
        }
    };
}

typed_view_test!(numeric_view, NumericArrayV, "NumericArrayView", arr_i32!(1, 2, 3, 4, 5).num());
typed_view_test!(
    text_view,
    TextArrayV,
    "TextArrayView",
    arr_str32!("a", "b", "c", "d", "e").str()
);
typed_view_test!(
    boolean_view,
    BooleanArrayV,
    "BooleanArrayView",
    arr_bool!(true, false, true, false, true).bool()
);
#[cfg(feature = "datetime")]
typed_view_test!(
    temporal_view,
    TemporalArrayV,
    "TemporalArrayView",
    arr_dt64!(Dt::Date64; 1, 2, 3, 4, 5).dt()
);
