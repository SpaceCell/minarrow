// Copyright 2025-2027 Peter G. Bower. All Rights Reserved.
//! Tests for null masks in `extend_from_slice` and `extend_from_iter_with_capacity`
//! on the integer, float, datetime and decimal arrays.
//!
//! Run with: `cargo test --test extend_null_mask --all-features`.

use std::fmt::Debug;

use minarrow::{Bitmask, FloatArray, IntegerArray, MaskedArray};
use minarrow::{arr_f64, arr_f64_opt, arr_i64, arr_i64_opt};
#[cfg(feature = "datetime")]
use minarrow::{DatetimeArray, Dt, arr_dt64, arr_dt64_opt};
#[cfg(feature = "decimal")]
use minarrow::{DecimalArray, arr_dec64};

/// Extends `array` through both methods, and compares the result with `push` on the same rows.
#[track_caller]
fn check_extend<A>(array: A, values: &[A::LogicalType], nulls: usize, mask_len: Option<usize>)
where
    A: MaskedArray + Clone + Debug + PartialEq,
    A::LogicalType: Copy,
{
    let mut expected = array.clone();
    values.iter().for_each(|&value| expected.push(value));
    let mut from_slice = array.clone();
    from_slice.extend_from_slice(values);
    let mut from_iter = array;
    from_iter.extend_from_iter_with_capacity(values.iter().copied(), values.len());

    for extended in [from_slice, from_iter] {
        assert_eq!(extended.null_mask().map(Bitmask::len), mask_len);
        assert_eq!(extended.null_count(), nulls);
        assert_eq!(extended, expected);
    }
}

#[test]
fn integer() {
    let with_null = arr_i64_opt!(Some(1), None::<i64>).num().i64();
    check_extend(with_null.clone(), &[3], 1, Some(3));
    check_extend(with_null, &[3, 4, 5, 6, 7, 8, 9, 10], 1, Some(10));
    check_extend(arr_i64!(1, 2).num().i64(), &[3, 4], 0, None);
    check_extend(IntegerArray::<i64>::with_capacity(2, true), &[1, 2, 3], 0, Some(3));
    check_extend(IntegerArray::<i64>::with_capacity(10, true), &[1, 2, 3], 0, Some(10));
}

#[test]
fn float() {
    let with_null = arr_f64_opt!(Some(1.0), None::<f64>).num().f64();
    check_extend(with_null.clone(), &[3.0], 1, Some(3));
    check_extend(with_null, &[3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], 1, Some(10));
    check_extend(arr_f64!(1.0, 2.0).num().f64(), &[3.0, 4.0], 0, None);
    check_extend(FloatArray::<f64>::with_capacity(2, true), &[1.0, 2.0, 3.0], 0, Some(3));
    check_extend(FloatArray::<f64>::with_capacity(10, true), &[1.0, 2.0, 3.0], 0, Some(10));
}

#[cfg(feature = "datetime")]
#[test]
fn datetime() {
    let with_null = arr_dt64_opt!(Dt::Date64; Some(1), None::<i64>).dt().dt64();
    let with_capacity = |rows| DatetimeArray::<i64>::with_capacity(rows, true, Dt::Date64);
    check_extend(with_null.clone(), &[3], 1, Some(3));
    check_extend(with_null, &[3, 4, 5, 6, 7, 8, 9, 10], 1, Some(10));
    check_extend(arr_dt64!(Dt::Date64; &[1, 2]).dt().dt64(), &[3, 4], 0, None);
    check_extend(with_capacity(2), &[1, 2, 3], 0, Some(3));
    check_extend(with_capacity(10), &[1, 2, 3], 0, Some(10));
}

#[cfg(feature = "decimal")]
#[test]
fn decimal() {
    let mask = Bitmask::from_bools(&[true, false]);
    let with_null = arr_dec64!(&[1, 0], 18, 2; mask).num().dec64();
    let with_capacity = |rows| DecimalArray::<i64>::with_capacity(rows, true, 18, 2);
    check_extend(with_null.clone(), &[3], 1, Some(3));
    check_extend(with_null, &[3, 4, 5, 6, 7, 8, 9, 10], 1, Some(10));
    check_extend(arr_dec64!(&[1, 2], 18, 2).num().dec64(), &[3, 4], 0, None);
    check_extend(with_capacity(2), &[1, 2, 3], 0, Some(3));
    check_extend(with_capacity(10), &[1, 2, 3], 0, Some(10));
}

/// Mask space reserved by `with_capacity` remains available to `push_unchecked`.
#[test]
fn integer_push_unchecked_after_extend() {
    let mut array = IntegerArray::<i64>::with_capacity(10, true);
    array.extend_from_slice(&[1, 2, 3]);
    for value in 4..=10 {
        // SAFETY: the array has capacity for 10 rows in the data and the null mask.
        unsafe { array.push_unchecked(value) };
    }
    let mask = Bitmask::new_set_all(10, true);
    let expected = arr_i64!(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]; mask).num().i64();
    assert_eq!(array, *expected);
}

#[cfg(feature = "decimal")]
#[test]
fn decimal_push_unchecked_after_extend() {
    let mut array = DecimalArray::<i64>::with_capacity(10, true, 18, 2);
    array.extend_from_slice(&[1, 2, 3]);
    for value in 4..=10 {
        // SAFETY: the array has capacity for 10 rows in the data and the null mask.
        unsafe { array.push_unchecked(value) };
    }
    let mask = Bitmask::new_set_all(10, true);
    let expected = arr_dec64!(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 18, 2; mask).num().dec64();
    assert_eq!(array, *expected);
}
