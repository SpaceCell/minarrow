// Copyright 2025-2027 Peter G. Bower. All Rights Reserved.
//! Tests for `push_unchecked` and `push_null_unchecked` across the array types.
//!
//! Each unchecked push is compared with `push` or `push_null` on the same rows.
//!
//! Run with: `cargo test --test unchecked_push --all-features`.

use std::fmt::Debug;
use std::sync::Arc;

#[cfg(feature = "decimal")]
use minarrow::DecimalArray;
use minarrow::{
    BooleanArray, CategoricalArray, FloatArray, IntegerArray, MaskedArray, StringArray,
};
#[cfg(feature = "datetime")]
use minarrow::{DatetimeArray, Dt};

/// Row count that crosses a byte boundary in the null mask.
const ROWS: usize = 10;

fn check_push<A>(mut array: A, value: A::LogicalType)
where
    A: MaskedArray + Clone + Debug + PartialEq,
    A::LogicalType: Clone,
{
    let mut expected = array.clone();
    for row in 0..ROWS {
        expected.push(value.clone());
        // SAFETY: the callers reserve `ROWS` rows in the data and the null mask.
        unsafe { array.push_unchecked(value.clone()) };
        assert_eq!(array.len(), row + 1);
        assert!(!array.is_null(row));
        assert_eq!(array.null_count(), 0);
        assert_eq!(array, expected);
    }
}

fn check_push_null<A>(mut array: A, value: A::LogicalType)
where
    A: MaskedArray + Clone + Debug + PartialEq,
    A::LogicalType: Clone,
{
    let mut expected = array.clone();
    for row in 0..ROWS {
        if row % 2 == 0 {
            expected.push_null();
            // SAFETY: the callers reserve `ROWS` rows in the data and the null mask.
            unsafe { array.push_null_unchecked() };
        } else {
            expected.push(value.clone());
            array.push(value.clone());
        }
        assert_eq!(array.len(), row + 1);
        assert_eq!(array.is_null(row), row % 2 == 0);
        assert_eq!(array.null_count(), row / 2 + 1);
        assert_eq!(array, expected);
    }
}

/// The first null adds a null mask that covers the rows already in the array.
fn check_push_null_adds_mask<A>(new: impl Fn() -> A, value: A::LogicalType)
where
    A: MaskedArray + Clone + Debug + PartialEq,
    A::LogicalType: Clone,
{
    for rows in 0..ROWS {
        let mut array = new();
        for _ in 0..rows {
            array.push(value.clone());
        }
        let mut expected = array.clone();
        expected.push_null();
        // SAFETY: the callers reserve `ROWS` rows in the data, and there is no null mask.
        unsafe { array.push_null_unchecked() };
        assert_eq!(array.len(), rows + 1);
        assert_eq!(array.null_mask().unwrap().len(), rows + 1);
        assert!(array.is_null(rows));
        assert_eq!(array.null_count(), 1);
        assert_eq!(array, expected);
    }
}

/// Tests one array type, where `$new` builds an empty array with `ROWS` rows of
/// capacity, with or without a null mask.
macro_rules! unchecked_push_tests {
    ($name:ident, $new:expr, $value:expr) => {
        mod $name {
            use super::*;

            #[test]
            fn push_unchecked() {
                check_push($new(false), $value);
                check_push($new(true), $value);
                check_push(Arc::new($new(true)), $value);
            }

            #[test]
            fn push_null_unchecked() {
                check_push_null($new(true), $value);
                check_push_null_adds_mask(|| $new(false), $value);
            }

            #[test]
            fn push_null_unchecked_through_arc() {
                check_push_null(Arc::new($new(true)), $value);
                check_push_null_adds_mask(|| Arc::new($new(false)), $value);
            }
        }
    };
}

unchecked_push_tests!(integer, |mask| IntegerArray::<i64>::with_capacity(ROWS, mask), 7);
unchecked_push_tests!(float, |mask| FloatArray::<f64>::with_capacity(ROWS, mask), 1.5);
#[cfg(feature = "decimal")]
unchecked_push_tests!(
    decimal,
    |mask| DecimalArray::<i64>::with_capacity(ROWS, mask, 18, 2),
    125
);
#[cfg(feature = "datetime")]
unchecked_push_tests!(
    datetime,
    |mask| DatetimeArray::<i64>::with_capacity(ROWS, mask, Dt::Date64),
    86_400_000
);
unchecked_push_tests!(boolean, |mask| BooleanArray::<()>::with_capacity(ROWS, mask), true);
unchecked_push_tests!(
    string,
    |mask| StringArray::<u32>::with_capacity(ROWS, 64, mask),
    "abc".to_string()
);
unchecked_push_tests!(
    categorical,
    |mask| CategoricalArray::<u32>::with_capacity(ROWS, None, mask),
    "abc".to_string()
);

#[test]
fn categorical_push_str_unchecked() {
    for mask in [false, true] {
        let mut array = CategoricalArray::<u32>::with_capacity(ROWS, None, mask);
        let mut expected = array.clone();
        for value in ["a", "b", "a"] {
            expected.push_str(value);
            // SAFETY: the array has capacity for `ROWS` rows in the data and the null mask.
            unsafe { array.push_str_unchecked(value) };
        }
        assert_eq!(array, expected);
        assert_eq!(array.iter_str().collect::<Vec<_>>(), ["a", "b", "a"]);
    }
}
