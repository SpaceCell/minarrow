// Copyright 2025-2027 Peter G. Bower. All Rights Reserved.
//! Tests that `resize` resizes the values and the null mask together.

use std::fmt::Debug;

use minarrow::{
    Bitmask, BooleanArray, IntegerArray, MaskedArray, arr_bool_opt, arr_cat32_opt, arr_f64_opt, arr_i64, arr_i64_opt,
    arr_str32_opt,
};
#[cfg(feature = "decimal")]
use minarrow::arr_dec64;
#[cfg(feature = "datetime")]
use minarrow::{Dt, arr_dt64_opt};

/// Resizes an array to more rows and then to fewer. The second row is null.
#[track_caller]
fn check_resize<A>(array: A, value: A::LogicalType)
where
    A: MaskedArray + Clone + Debug + PartialEq,
    A::LogicalType: Clone,
{
    let mut expected = array.clone();
    let mut resized = array.clone();
    for _ in array.len()..20 {
        expected.push(value.clone());
    }
    resized.resize(20, value.clone());
    assert_eq!(resized, expected);
    assert_eq!(resized.len(), 20);
    assert_eq!(resized.null_mask().map(Bitmask::len), Some(20));
    assert_eq!(resized.null_count(), 1);
    assert!(resized.get(1).is_none());
    assert!(resized.get(19).is_some());

    resized.resize(1, value);
    assert_eq!(resized.len(), 1);
    assert_eq!(resized.null_mask().map(Bitmask::len), Some(1));
    assert_eq!(resized.null_count(), 0);
}

#[test]
fn every_array_type() {
    check_resize(arr_i64_opt!(Some(1), None::<i64>, Some(3)).num().i64(), 7);
    check_resize(arr_f64_opt!(Some(1.0), None::<f64>, Some(3.0)).num().f64(), 7.0);
    check_resize(arr_bool_opt!(Some(true), None::<bool>, Some(false)).bool(), true);
    check_resize(arr_str32_opt!(Some("a"), None::<&str>, Some("c")).str().str32(), "z".to_string());
    check_resize(arr_cat32_opt!(Some("a"), None::<&str>, Some("c")).str().cat32(), "z".to_string());
    #[cfg(feature = "decimal")]
    {
        let mask = Bitmask::from_bools(&[true, false, true]);
        check_resize(arr_dec64!(&[1, 0, 3], 18, 2; mask).num().dec64(), 7);
    }
    #[cfg(feature = "datetime")]
    check_resize(arr_dt64_opt!(Dt::Date64; Some(1), None::<i64>, Some(3)).dt().dt64(), 7);
}

#[test]
fn reserved_array_with_a_null() {
    let mut array = IntegerArray::<i64>::with_capacity(20, true);
    array.push_null();
    array.resize(20, 7);
    assert_eq!(array.get(0), None);
    assert_eq!(array.get(15), Some(7));

    let mut array = IntegerArray::<i64>::with_capacity(20, true);
    array.push_null();
    array.resize(10, 7);
    assert_eq!(array.null_mask().map(Bitmask::len), Some(20));
    for value in 10..20 {
        // SAFETY: 20 rows are reserved in the data and the null mask.
        unsafe { array.push_unchecked(value) };
    }
    assert_eq!(array.null_count(), 1);
    assert_eq!(array.get(19), Some(19));

    let mut array = BooleanArray::with_capacity(20, true);
    array.push_null();
    array.resize(10, true);
    assert_eq!(array.len(), 10);
    assert_eq!(array.get(0), None);
    assert_eq!(array.get(9), Some(true));
}

#[test]
fn array_without_nulls_has_no_null_mask() {
    let mut array = arr_i64!(1, 2, 3).num().i64();
    array.resize(20, 7);
    assert!(array.null_mask().is_none());
}
