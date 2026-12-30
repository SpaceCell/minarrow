// Copyright 2025-2027 Peter G. Bower. All Rights Reserved.
//! Tests that the empty form of each `arr_*!` and `fa_*!` macro compiles when the
//! caller does not import `vec64`.
//!
//! Run with: `cargo test --test empty_array_macros --all-features`.

use minarrow::ffi::arrow_dtype::{ArrowType, CategoricalIndexType};
#[cfg(feature = "datetime")]
use minarrow::Dt;

/// Asserts that each `arr_*!` and `fa_*!` macro builds an empty array of the given type.
/// Datetime macros receive their `Dt` in square brackets.
macro_rules! assert_empty {
    ($($arr:ident, $fa:ident $([$dt:expr])?, $dtype:expr);+ $(;)?) => {
        $(
            let array = minarrow::$arr!($($dt;)?);
            assert_eq!(array.len(), 0, stringify!($arr));
            assert_eq!(array.null_count(), 0, stringify!($arr));
            assert_eq!(array.arrow_type(), $dtype, stringify!($arr));
            let field = minarrow::$fa!("a" $(, $dt;)?);
            assert_eq!(field.array, array, stringify!($fa));
        )+
    };
}

#[test]
fn default_types() {
    assert_empty!(
        arr_i32, fa_i32, ArrowType::Int32;
        arr_i64, fa_i64, ArrowType::Int64;
        arr_u32, fa_u32, ArrowType::UInt32;
        arr_u64, fa_u64, ArrowType::UInt64;
        arr_f32, fa_f32, ArrowType::Float32;
        arr_f64, fa_f64, ArrowType::Float64;
        arr_bool, fa_bool, ArrowType::Boolean;
        arr_str32, fa_str32, ArrowType::String;
        arr_cat32, fa_cat32, ArrowType::Dictionary(CategoricalIndexType::UInt32);
        arr_i32_opt, fa_i32_opt, ArrowType::Int32;
        arr_i64_opt, fa_i64_opt, ArrowType::Int64;
        arr_u32_opt, fa_u32_opt, ArrowType::UInt32;
        arr_u64_opt, fa_u64_opt, ArrowType::UInt64;
        arr_f32_opt, fa_f32_opt, ArrowType::Float32;
        arr_f64_opt, fa_f64_opt, ArrowType::Float64;
        arr_bool_opt, fa_bool_opt, ArrowType::Boolean;
        arr_str32_opt, fa_str32_opt, ArrowType::String;
        arr_cat32_opt, fa_cat32_opt, ArrowType::Dictionary(CategoricalIndexType::UInt32);
    );
}

#[cfg(feature = "large_string")]
#[test]
fn large_string() {
    assert_empty!(
        arr_str64, fa_str64, ArrowType::LargeString;
        arr_str64_opt, fa_str64_opt, ArrowType::LargeString;
    );
}

#[cfg(feature = "extended_numeric_types")]
#[test]
fn extended_numeric_types() {
    assert_empty!(
        arr_i8, fa_i8, ArrowType::Int8;
        arr_i16, fa_i16, ArrowType::Int16;
        arr_u8, fa_u8, ArrowType::UInt8;
        arr_u16, fa_u16, ArrowType::UInt16;
        arr_i8_opt, fa_i8_opt, ArrowType::Int8;
        arr_i16_opt, fa_i16_opt, ArrowType::Int16;
        arr_u8_opt, fa_u8_opt, ArrowType::UInt8;
        arr_u16_opt, fa_u16_opt, ArrowType::UInt16;
    );
}

#[cfg(feature = "default_categorical_8")]
#[test]
fn categorical_8() {
    assert_empty!(
        arr_cat8, fa_cat8, ArrowType::Dictionary(CategoricalIndexType::UInt8);
        arr_cat8_opt, fa_cat8_opt, ArrowType::Dictionary(CategoricalIndexType::UInt8);
    );
}

#[cfg(feature = "extended_categorical")]
#[test]
fn extended_categorical() {
    assert_empty!(
        arr_cat16, fa_cat16, ArrowType::Dictionary(CategoricalIndexType::UInt16);
        arr_cat64, fa_cat64, ArrowType::Dictionary(CategoricalIndexType::UInt64);
        arr_cat16_opt, fa_cat16_opt, ArrowType::Dictionary(CategoricalIndexType::UInt16);
        arr_cat64_opt, fa_cat64_opt, ArrowType::Dictionary(CategoricalIndexType::UInt64);
    );
}

#[cfg(feature = "datetime")]
#[test]
fn datetime() {
    assert_empty!(
        arr_dt32, fa_dt32[Dt::Date32], ArrowType::DateTime(Dt::Date32);
        arr_dt64, fa_dt64[Dt::Date64], ArrowType::DateTime(Dt::Date64);
        arr_dt32_opt, fa_dt32_opt[Dt::Date32], ArrowType::DateTime(Dt::Date32);
        arr_dt64_opt, fa_dt64_opt[Dt::Date64], ArrowType::DateTime(Dt::Date64);
    );
}
