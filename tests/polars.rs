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

//! Central test suite for external polars library conversion

#![cfg(feature = "cast_polars")]

use std::sync::Arc;

use minarrow::{
    Array, ArrowType, Field, FieldArray, MaskedArray, NumericArray, Table, TextArray, fa_i32,
    fa_str32, fa_u32,
};
#[cfg(feature = "datetime")]
use minarrow::{Dt, TemporalArray, TimeUnit, arr_dt64_opt};
use polars_core::prelude::*;

// ----- helpers -----

/// Round-trip a bare `Array` through polars at the bare-Array level.
#[track_caller]
fn round_trip_array_polars(a: Array, name: &str) {
    let s = a.to_polars(name);
    let back = Array::from_polars(&s);
    assert_eq!(a, back, "Array round-trip mismatch for '{}'", name);
}

/// Round-trip a `FieldArray` through polars and assert STRICT fidelity:
/// name, dtype, and data all survive unchanged.
///
/// Use this helper only for dtypes that polars passes through identically.
/// For dtypes where polars remaps the logical type (e.g. Date64 -> Timestamp
/// (Milliseconds, None)) write the test inline and assert the expected
/// promoted dtype + data equality explicitly so the remap is documented.
#[track_caller]
fn round_trip_field_array_polars(fa: FieldArray) {
    let name = fa.field.name().to_string();
    let dtype = fa.field.dtype.clone();
    let s = fa.to_polars();
    let back = FieldArray::from_polars(&s);
    assert_eq!(back.field.name(), name, "name lost");
    assert_eq!(back.field.dtype, dtype, "dtype lost");
    assert_eq!(back.array, fa.array, "data mismatch for '{}'", name);
}

#[test]
fn test_array_to_polars_numeric() {
    let arr = Arc::new(minarrow::IntegerArray::<i32>::from_slice(&[1, 2, 3]));
    let a = Array::NumericArray(NumericArray::Int32(arr));
    let s = a.to_polars("x");
    assert_eq!(s.name(), "x");
    assert_eq!(s.len(), 3);
    assert_eq!(s.dtype(), &DataType::Int32);
    assert_eq!(
        s.i32().unwrap().iter().map(|v| v.unwrap()).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
}

#[test]
fn test_array_to_polars_string() {
    let arr = Arc::new(minarrow::StringArray::<u32>::from_slice(&["a", "b", ""]));
    let a = Array::TextArray(TextArray::String32(arr));
    let s = a.to_polars("s");
    assert_eq!(s.dtype(), &DataType::String);
    assert_eq!(
        s.str()
            .unwrap()
            .iter()
            .map(|v| v.unwrap().to_string())
            .collect::<Vec<_>>(),
        vec!["a".to_string(), "b".to_string(), "".to_string()]
    );
}

#[cfg(feature = "datetime")]
#[test]
fn test_array_to_polars_datetime_date32() {
    let a = Array::TemporalArray(TemporalArray::Datetime32(Arc::new(
        minarrow::DatetimeArray::<i32> {
            data: minarrow::Buffer::from_slice(&[1_600_000_000 / 86_400; 3]),
            null_mask: None,
            dtype: Dt::Date32,
        },
    )));
    let s = a.to_polars("d32");
    // Polars maps Arrow Date32 -> DataType::Date
    assert_eq!(s.dtype(), &DataType::Date);
    assert_eq!(s.len(), 3);
}

#[cfg(feature = "datetime")]
#[test]
fn test_array_to_polars_datetime_time32s() {
    let a = Array::TemporalArray(TemporalArray::Datetime32(Arc::new(
        minarrow::DatetimeArray::<i32> {
            data: minarrow::Buffer::from_slice(&[1, 2, 3]),
            null_mask: None,
            dtype: Dt::Time32(TimeUnit::Seconds),
        },
    )));
    let s = a.to_polars("t32s");
    // Polars maps Arrow Time32(s) to Int32 logical time; exact dtype may vary, presence is sufficient
    assert_eq!(s.len(), 3);
}

#[cfg(feature = "datetime")]
#[test]
fn test_array_to_polars_datetime_date64_or_ts() {
    let a_ms = Array::TemporalArray(TemporalArray::Datetime64(Arc::new(
        minarrow::DatetimeArray::<i64> {
            data: minarrow::Buffer::from_slice(&[1_600_000_000_000, 1_600_000_000_001]),
            null_mask: None,
            dtype: Dt::Date64,
        },
    )));
    let s_ms = a_ms.to_polars("d64");
    // In practice Polars treats Arrow Date64 as Datetime(Milliseconds)
    assert_eq!(s_ms.len(), 2);

    let a_ns = Array::TemporalArray(TemporalArray::Datetime64(Arc::new(
        minarrow::DatetimeArray::<i64> {
            data: minarrow::Buffer::from_slice(&[1, 2, 3]),
            null_mask: None,
            dtype: Dt::Timestamp(TimeUnit::Nanoseconds, None),
        },
    )));
    let s_ns = a_ns.to_polars("ts_ns");
    // Arrow Timestamp(ns) -> Polars Datetime(ns)
    assert_eq!(s_ns.len(), 3);
}

#[test]
fn test_array_to_polars_with_field_via_field_array() {
    use minarrow::FieldArray;
    let arr = Arc::new(minarrow::IntegerArray::<i64>::from_slice(&[10, 20]));
    let a = Array::NumericArray(NumericArray::Int64(arr));
    let f = Field::new("y", ArrowType::Int64, false, None);
    let s = FieldArray::new(f, a).to_polars();
    assert_eq!(s.dtype(), &DataType::Int64);
    assert_eq!(
        s.i64().unwrap().iter().map(|v| v.unwrap()).collect::<Vec<_>>(),
        vec![10, 20]
    );
}

#[test]
fn test_fieldarray_to_polars() {
    let fa = fa_u32!("u", 5, 6, 7);
    let s = fa.to_polars();
    assert_eq!(s.name(), "u");
    assert_eq!(s.dtype(), &DataType::UInt32);
}

#[test]
fn test_table_to_polars() {
    // Tiny table: 2 cols
    let c1 = fa_i32!("a", 1, 2);
    let c2 = fa_str32!("b", "x", "y");
    let t = Table::new("t", Some(vec![c1, c2]));
    let df = t.to_polars();
    assert_eq!(df.height(), 2);
    assert_eq!(df.width(), 2);
    assert_eq!(df.get_column_names(), &["a", "b"]);
}

// =============================================================
// Round-trip tests: polars -> Minarrow (from_*) -> polars
// =============================================================

#[test]
fn test_array_from_polars_round_trip_numeric() {
    let arr = Arc::new(minarrow::IntegerArray::<i32>::from_slice(&[1, 2, 3, 4]));
    let original = Array::NumericArray(NumericArray::Int32(arr));

    let s = original.to_polars("x");
    let back = Array::from_polars(&s);
    assert_eq!(original, back);
}

#[test]
fn test_array_from_polars_round_trip_string() {
    let arr = Arc::new(minarrow::StringArray::<u32>::from_slice(&[
        "foo", "bar", "baz",
    ]));
    let original = Array::TextArray(TextArray::String32(arr));
    let s = original.to_polars("s");
    let back = Array::from_polars(&s);

    // Polars may upcast Utf8 -> LargeUtf8 (string offset width changes).
    // Compare element-wise to be width-agnostic.
    let back_str: Vec<String> = match &back {
        Array::TextArray(TextArray::String32(b)) => (0..b.len())
            .map(|i| b.get_str(i).unwrap_or("").to_string())
            .collect(),
        Array::TextArray(TextArray::String64(b)) => (0..b.len())
            .map(|i| b.get_str(i).unwrap_or("").to_string())
            .collect(),
        _ => panic!("expected string array, got {:?}", back),
    };
    assert_eq!(
        back_str,
        vec!["foo".to_string(), "bar".to_string(), "baz".to_string()]
    );
}

#[test]
fn test_field_array_from_polars_round_trip_preserves_name() {
    use minarrow::FieldArray;
    let fa = minarrow::fa_i32!("score", 10, 20, 30);
    let s = fa.to_polars();
    let back = FieldArray::from_polars(&s);

    assert_eq!(back.field.name(), "score");
    assert_eq!(back.field.dtype, ArrowType::Int32);
    assert_eq!(back.len(), 3);
    assert_eq!(back.array, fa.array);
}

#[test]
fn test_field_array_from_polars_via_into() {
    use minarrow::FieldArray;
    let fa = minarrow::fa_u32!("u", 5, 6, 7);
    let s = fa.to_polars();
    let back: FieldArray = (&s).into();
    assert_eq!(back.field.name(), "u");
    assert_eq!(back.len(), 3);
}

#[test]
fn test_table_from_polars_round_trip() {
    let c1 = fa_i32!("a", 1, 2, 3);
    let c2 = fa_str32!("b", "x", "y", "z");
    let original = Table::new("t", Some(vec![c1, c2]));

    let df = original.to_polars();
    let back = Table::from_polars(&df);

    assert_eq!(back.n_rows(), 3);
    assert_eq!(back.n_cols(), 2);
    assert_eq!(back.col_names(), &["a", "b"]);
    assert_eq!(back.cols[0].field.dtype, ArrowType::Int32);
}

#[test]
fn test_table_from_polars_via_into() {
    let c1 = fa_i32!("a", 1, 2);
    let original = Table::new("t", Some(vec![c1]));
    let df = original.to_polars();
    let back: Table = (&df).into();
    assert_eq!(back.n_rows(), 2);
    assert_eq!(back.cols[0].field.name(), "a");
}

#[test]
fn test_try_from_polars_returns_ok() {
    let fa = fa_u32!("u", 5, 6, 7);
    let s = fa.to_polars();
    let back = minarrow::Array::try_from_polars(&s).unwrap();
    assert_eq!(back.len(), 3);
}

#[cfg(feature = "chunked")]
#[test]
fn test_super_array_from_polars_chunked() {
    use minarrow::SuperArray;
    let fa1 = fa_i32!("a", 1, 2, 3);
    let fa2 = fa_i32!("a", 4, 5);
    let sa_original = SuperArray::from_field_array_chunks(vec![fa1, fa2]);

    let s = sa_original.to_polars();
    // Polars Series should carry 2 chunks
    assert_eq!(s.name().as_str(), "a");

    let back = SuperArray::from_polars(&s);
    assert_eq!(back.len(), 5);
    assert_eq!(back.field_ref().name(), "a");
}

#[cfg(feature = "chunked")]
#[test]
fn test_super_table_from_polars_round_trip() {
    use minarrow::SuperTable;
    use std::sync::Arc;
    let c1 = fa_i32!("a", 1, 2);
    let c2 = fa_str32!("b", "x", "y");
    let table1 = Table::new("", Some(vec![c1.clone(), c2.clone()]));
    let table2 = Table::new("", Some(vec![c1, c2]));
    let st = SuperTable::from_batches(vec![Arc::new(table1), Arc::new(table2)], None);

    let df = st.to_polars();
    let back = SuperTable::from_polars(&df);

    assert_eq!(back.n_rows(), 4);
    assert_eq!(back.n_cols(), 2);
}

// =============================================================
// Exhaustive type coverage round-trip (polars side)
// =============================================================
//
// Polars upcasts some types on round-trip (e.g. String32 -> LargeUtf8 / String64).
// Where the data layout survives but the offset width may flip, we compare
// element-wise to be width-agnostic.

fn arr_strings_back(back: &Array) -> Vec<String> {
    match back {
        Array::TextArray(TextArray::String32(b)) => (0..b.len())
            .map(|i| b.get_str(i).unwrap_or("").to_string())
            .collect(),
        Array::TextArray(TextArray::String64(b)) => (0..b.len())
            .map(|i| b.get_str(i).unwrap_or("").to_string())
            .collect(),
        _ => panic!("expected string array, got {:?}", back),
    }
}

#[test]
fn rt_polars_i32() {
    let mut a = minarrow::IntegerArray::<i32>::default();
    for v in &[1i32, -2, 3, i32::MAX, i32::MIN] {
        a.push(*v);
    }
    round_trip_array_polars(Array::from_int32(a), "i32");
}

#[test]
fn rt_polars_i64() {
    let mut a = minarrow::IntegerArray::<i64>::default();
    for v in &[1i64, -2, 3, i64::MAX, i64::MIN] {
        a.push(*v);
    }
    round_trip_array_polars(Array::from_int64(a), "i64");
}

#[test]
fn rt_polars_u32() {
    let mut a = minarrow::IntegerArray::<u32>::default();
    for v in &[0u32, 1, u32::MAX] {
        a.push(*v);
    }
    round_trip_array_polars(Array::from_uint32(a), "u32");
}

#[test]
fn rt_polars_u64() {
    let mut a = minarrow::IntegerArray::<u64>::default();
    for v in &[0u64, 1, u64::MAX] {
        a.push(*v);
    }
    round_trip_array_polars(Array::from_uint64(a), "u64");
}

#[test]
fn rt_polars_f32() {
    let mut a = minarrow::FloatArray::<f32>::default();
    for v in &[0.0_f32, -1.5, 3.14, f32::MIN, f32::MAX] {
        a.push(*v);
    }
    round_trip_array_polars(Array::from_float32(a), "f32");
}

#[test]
fn rt_polars_f64() {
    let mut a = minarrow::FloatArray::<f64>::default();
    for v in &[0.0_f64, -1.5, 3.14, f64::MIN, f64::MAX] {
        a.push(*v);
    }
    round_trip_array_polars(Array::from_float64(a), "f64");
}

#[test]
fn rt_polars_bool() {
    let mut a = minarrow::BooleanArray::<()>::default();
    for v in &[true, false, true, true, false] {
        a.push(*v);
    }
    round_trip_array_polars(Array::BooleanArray(Arc::new(a)), "bool");
}

#[test]
fn rt_polars_string32_element_equal() {
    // Polars may upcast Utf8 -> LargeUtf8; check element-wise.
    let arr = Arc::new(minarrow::StringArray::<u32>::from_slice(&[
        "alpha", "beta", "gamma",
    ]));
    let original = Array::TextArray(TextArray::String32(arr));
    let s = original.to_polars("s");
    let back = Array::from_polars(&s);
    assert_eq!(
        arr_strings_back(&back),
        vec!["alpha".to_string(), "beta".to_string(), "gamma".to_string()]
    );
}

#[cfg(feature = "large_string")]
#[test]
fn rt_polars_string64_element_equal() {
    let arr = Arc::new(minarrow::StringArray::<u64>::from_slice(&[
        "one", "two", "three",
    ]));
    let original = Array::TextArray(TextArray::String64(arr));
    let s = original.to_polars("s");
    let back = Array::from_polars(&s);
    assert_eq!(
        arr_strings_back(&back),
        vec!["one".to_string(), "two".to_string(), "three".to_string()]
    );
}

#[test]
// macOS: polars_arrow chunked export leaves sch.dictionary null while populating
// arr.dictionary, which Minarrow surfaces as a BridgeError. Skip the round-trip
// assertion on macOS until the upstream/bridge edge case is resolved.
#[cfg_attr(target_os = "macos", ignore)]
fn rt_polars_categorical32_element_equal() {
    let arr = Arc::new(minarrow::CategoricalArray::<u32>::from_slices(
        &[0u32, 1, 2, 0, 1],
        &["red".to_string(), "green".to_string(), "blue".to_string()],
    ));
    let original = Array::TextArray(TextArray::Categorical32(arr));
    let s = original.to_polars("cat");
    let back = Array::from_polars(&s);
    // Polars Categorical may come back as either Categorical or as a string
    // type depending on CompatLevel and version; compare values either way.
    let back_strings: Vec<String> = match &back {
        Array::TextArray(TextArray::Categorical32(c)) => (0..c.data.len())
            .map(|i| c.unique_values()[c.data[i] as usize].clone())
            .collect(),
        Array::TextArray(_) => arr_strings_back(&back),
        _ => panic!("unexpected back type: {:?}", back),
    };
    assert_eq!(
        back_strings,
        vec!["red", "green", "blue", "red", "green"]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>()
    );
}

// ----- Datetime logical types (via FieldArray) -----

/// Every temporal type with a valid Arrow representation.
#[cfg(feature = "datetime")]
fn temporal_types() -> Vec<Dt> {
    vec![
        Dt::Date32,
        Dt::Date64,
        Dt::Time32(TimeUnit::Seconds),
        Dt::Time32(TimeUnit::Milliseconds),
        Dt::Time64(TimeUnit::Microseconds),
        Dt::Time64(TimeUnit::Nanoseconds),
        Dt::Duration64(TimeUnit::Seconds),
        Dt::Duration64(TimeUnit::Milliseconds),
        Dt::Duration64(TimeUnit::Microseconds),
        Dt::Duration64(TimeUnit::Nanoseconds),
        Dt::Timestamp(TimeUnit::Seconds, None),
        Dt::Timestamp(TimeUnit::Milliseconds, None),
        Dt::Timestamp(TimeUnit::Microseconds, None),
        Dt::Timestamp(TimeUnit::Nanoseconds, None),
        Dt::Timestamp(TimeUnit::Milliseconds, Some("UTC".into())),
        Dt::Timestamp(TimeUnit::Nanoseconds, Some("America/New_York".into())),
    ]
}

/// Builds a three-row temporal array of the given type.
#[cfg(feature = "datetime")]
fn test_array_dt(dtype: &Dt) -> Array {
    match dtype {
        Dt::Date32 | Dt::Time32(_) => {
            Array::from_datetime_i32(minarrow::DatetimeArray::<i32>::from_slice(
                &[1, 2, 3],
                dtype.clone(),
            ))
        }
        _ => Array::from_datetime_i64(minarrow::DatetimeArray::<i64>::from_slice(
            &[1, 2, 3],
            dtype.clone(),
        )),
    }
}

/// The type Polars returns for a temporal type. Polars normalises `Date64` to
/// millisecond timestamps, times of day to nanoseconds, and second-unit
/// durations and timestamps to milliseconds.
#[cfg(feature = "datetime")]
fn polars_returned_type(dtype: &Dt) -> Dt {
    match dtype {
        Dt::Date64 => Dt::Timestamp(TimeUnit::Milliseconds, None),
        Dt::Time32(_) | Dt::Time64(_) => {
            Dt::Time64(TimeUnit::Nanoseconds)
        }
        Dt::Duration64(TimeUnit::Seconds) => {
            Dt::Duration64(TimeUnit::Milliseconds)
        }
        Dt::Timestamp(TimeUnit::Seconds, tz) => {
            Dt::Timestamp(TimeUnit::Milliseconds, tz.clone())
        }
        other => other.clone(),
    }
}

#[cfg(feature = "datetime")]
#[test]
fn rt_polars_every_temporal_type_keeps_its_type() {
    for dtype in temporal_types() {
        let returned = ArrowType::DateTime(polars_returned_type(&dtype));
        let array = test_array_dt(&dtype);

        // Through a FieldArray built from the array.
        let fa = FieldArray::from_arr("t", array.clone());
        assert_eq!(fa.field.dtype, ArrowType::DateTime(dtype.clone()));
        let back = FieldArray::from_polars(&fa.to_polars());
        assert_eq!(back.field.dtype, returned, "field type of {dtype}");
        assert_eq!(back.array.arrow_type(), returned, "array type of {dtype}");

        // Through the array without a Field.
        let back = Array::from_polars(&array.to_polars("t"));
        assert_eq!(back.arrow_type(), returned, "field-less export of {dtype}");
    }
}


#[cfg(feature = "datetime")]
#[test]
fn rt_polars_date32() {
    let a = Array::TemporalArray(TemporalArray::Datetime32(Arc::new(
        minarrow::DatetimeArray::<i32> {
            data: minarrow::Buffer::from_slice(&[18000_i32, 18500, 19000]),
            null_mask: None,
            dtype: Dt::Date32,
        },
    )));
    let fa = FieldArray::new(
        Field::new("d32", ArrowType::DateTime(Dt::Date32), false, None),
        a,
    );
    round_trip_field_array_polars(fa);
}

#[cfg(feature = "datetime")]
#[test]
fn rt_polars_date64_promotes_to_timestamp_ms() {
    // Polars remaps Date64 (ms-since-epoch i64) to Timestamp(Milliseconds, None)
    // internally. This is not lossy: the i64 ms-since-epoch payload is byte-identical;
    // only the logical type label changes. We assert both halves explicitly so a
    // future polars behaviour change (or one of our own bugs) surfaces immediately.
    let original_data = [1_600_000_000_000_i64, 1_700_000_000_000];
    let a = Array::TemporalArray(TemporalArray::Datetime64(Arc::new(
        minarrow::DatetimeArray::<i64> {
            data: minarrow::Buffer::from_slice(&original_data),
            null_mask: None,
            dtype: Dt::Date64,
        },
    )));
    let fa = FieldArray::new(
        Field::new("d64", ArrowType::DateTime(Dt::Date64), false, None),
        a.clone(),
    );
    let s = fa.to_polars();
    let back = FieldArray::from_polars(&s);

    assert_eq!(back.field.name(), "d64", "name lost");
    assert_eq!(
        back.field.dtype,
        ArrowType::DateTime(Dt::Timestamp(TimeUnit::Milliseconds, None)),
        "polars is expected to promote Date64 -> Timestamp(Milliseconds, None); if this changes, the remap layer needs updating"
    );

    // The physical i64 ms-since-epoch payload must be identical (lossless promotion).
    match (&a, &back.array) {
        (
            Array::TemporalArray(TemporalArray::Datetime64(lhs)),
            Array::TemporalArray(TemporalArray::Datetime64(rhs)),
        ) => {
            assert_eq!(rhs.time_unit(), TimeUnit::Milliseconds, "time_unit drifted");
            assert_eq!(&rhs.data[..], &original_data[..], "i64 ms payload changed");
            assert_eq!(lhs.null_mask, rhs.null_mask, "null mask changed");
        }
        other => panic!("expected Datetime64 on both sides, got {:?}", other),
    }
}

#[cfg(feature = "datetime")]
#[test]
fn rt_polars_timestamp_ns() {
    let a = Array::TemporalArray(TemporalArray::Datetime64(Arc::new(
        minarrow::DatetimeArray::<i64> {
            data: minarrow::Buffer::from_slice(&[1_600_000_000_000_000_000_i64]),
            null_mask: None,
            dtype: Dt::Timestamp(TimeUnit::Nanoseconds, None),
        },
    )));
    let fa = FieldArray::new(
        Field::new(
            "ts_ns",
            ArrowType::DateTime(Dt::Timestamp(TimeUnit::Nanoseconds, None)),
            false,
            None,
        ),
        a,
    );
    round_trip_field_array_polars(fa);
}

#[cfg(feature = "datetime")]
#[test]
fn rt_polars_timestamp_us() {
    let a = Array::TemporalArray(TemporalArray::Datetime64(Arc::new(
        minarrow::DatetimeArray::<i64> {
            data: minarrow::Buffer::from_slice(&[1_600_000_000_000_000_i64]),
            null_mask: None,
            dtype: Dt::Timestamp(TimeUnit::Microseconds, None),
        },
    )));
    let fa = FieldArray::new(
        Field::new(
            "ts_us",
            ArrowType::DateTime(Dt::Timestamp(TimeUnit::Microseconds, None)),
            false,
            None,
        ),
        a,
    );
    round_trip_field_array_polars(fa);
}

#[cfg(feature = "datetime")]
#[test]
fn rt_polars_duration_ns() {
    let a = Array::TemporalArray(TemporalArray::Datetime64(Arc::new(
        minarrow::DatetimeArray::<i64> {
            data: minarrow::Buffer::from_slice(&[1_000_000_i64, 2_000_000]),
            null_mask: None,
            dtype: Dt::Duration64(TimeUnit::Nanoseconds),
        },
    )));
    let fa = FieldArray::new(
        Field::new(
            "dur_ns",
            ArrowType::DateTime(Dt::Duration64(TimeUnit::Nanoseconds)),
            false,
            None,
        ),
        a,
    );
    round_trip_field_array_polars(fa);
}

/// Polars has no second unit for durations. Seconds arrive in Polars as
/// milliseconds, and every other unit is unchanged.
#[cfg(feature = "datetime")]
#[test]
fn rt_polars_duration64_every_unit() {
    let values = [Some(5_000_000_000), None, Some(-7_000_000_000), Some(1), Some(0)];
    for (unit, polars_unit, returned, scale) in [
        (
            TimeUnit::Seconds,
            polars_core::prelude::TimeUnit::Milliseconds,
            TimeUnit::Milliseconds,
            1_000,
        ),
        (
            TimeUnit::Milliseconds,
            polars_core::prelude::TimeUnit::Milliseconds,
            TimeUnit::Milliseconds,
            1,
        ),
        (
            TimeUnit::Microseconds,
            polars_core::prelude::TimeUnit::Microseconds,
            TimeUnit::Microseconds,
            1,
        ),
        (
            TimeUnit::Nanoseconds,
            polars_core::prelude::TimeUnit::Nanoseconds,
            TimeUnit::Nanoseconds,
            1,
        ),
    ] {
        let array = arr_dt64_opt!(Dt::Duration64(unit); minarrow::Vec64::from_slice(&values));
        let expected: Vec<Option<i64>> = values.iter().map(|v| v.map(|v| v * scale)).collect();

        // The values and dtype in Polars.
        let series = FieldArray::from_arr("d", array).to_polars();
        assert_eq!(series.dtype(), &DataType::Duration(polars_unit));
        assert_eq!(series.null_count(), 1);
        let physical = series.to_physical_repr();
        let polars_values: Vec<Option<i64>> = physical.i64().unwrap().iter().collect();
        assert_eq!(polars_values, expected, "values in Polars for {unit}");

        // The values and dtype on return.
        let back = FieldArray::from_polars(&series);
        assert_eq!(back.field.dtype, ArrowType::DateTime(Dt::Duration64(returned)));
        assert_eq!(back.array.null_count(), 1);
        assert_eq!(
            back.array,
            arr_dt64_opt!(Dt::Duration64(returned); minarrow::Vec64::from_slice(&expected))
        );
    }
}

// ----- Nullability -----

#[test]
fn rt_polars_i32_with_nulls() {
    let mut a = minarrow::IntegerArray::<i32>::default();
    a.push(1);
    a.push_null();
    a.push(3);
    a.push_null();
    a.push(5);
    round_trip_array_polars(Array::from_int32(a), "i32_nulls");
}

#[test]
fn rt_polars_f64_with_nulls() {
    let mut a = minarrow::FloatArray::<f64>::default();
    a.push(1.5);
    a.push_null();
    a.push(2.5);
    round_trip_array_polars(Array::from_float64(a), "f64_nulls");
}

#[test]
fn rt_polars_bool_with_nulls() {
    let mut a = minarrow::BooleanArray::<()>::default();
    a.push(true);
    a.push_null();
    a.push(false);
    a.push_null();
    a.push(true);
    round_trip_array_polars(Array::BooleanArray(Arc::new(a)), "bool_nulls");
}

#[test]
fn rt_polars_i32_all_null() {
    let mut a = minarrow::IntegerArray::<i32>::default();
    for _ in 0..5 {
        a.push_null();
    }
    round_trip_array_polars(Array::from_int32(a), "i32_all_null");
}

// ----- Empty arrays -----

#[test]
fn rt_polars_empty_i32() {
    round_trip_array_polars(
        Array::from_int32(minarrow::IntegerArray::<i32>::default()),
        "empty_i32",
    );
}

#[test]
fn rt_polars_empty_f64() {
    round_trip_array_polars(
        Array::from_float64(minarrow::FloatArray::<f64>::default()),
        "empty_f64",
    );
}

#[test]
fn rt_polars_empty_bool() {
    round_trip_array_polars(
        Array::BooleanArray(Arc::new(minarrow::BooleanArray::<()>::default())),
        "empty_bool",
    );
}

// ----- Single-element -----

#[test]
fn rt_polars_single_element_i32() {
    let mut a = minarrow::IntegerArray::<i32>::default();
    a.push(42);
    round_trip_array_polars(Array::from_int32(a), "single_i32");
}

// ----- Empty chunked containers -----

#[cfg(feature = "chunked")]
#[test]
fn rt_polars_empty_super_table() {
    let st = minarrow::SuperTable::new("".into());
    let df = st.to_polars();
    assert_eq!(df.height(), 0);
    assert_eq!(df.width(), 0);
    let back = minarrow::SuperTable::from_polars(&df);
    assert_eq!(back.n_batches(), 0);
}

// ----- Time32 / Time64 polars round-trip (real round-trip, not just export) -----

// ----- Regression: multi-chunk Series must materialise fully -----
//
// Reported by kpiwonski: a 150-row iris CSV loaded via polars CsvReader
// produced a multi-chunked Series. `FieldArray::from_polars` and
// `Table::from_polars` previously read only chunk 0 (the first 2 rows)
// because they called `s.to_arrow(0, ...)` once. The fix routes them
// through `SuperArray::from_polars` / `SuperTable::from_polars` followed
// by `consolidate`, so every chunk's data survives.

#[test]
fn rt_polars_field_array_from_multi_chunk_series() {
    use minarrow::FieldArray;

    // Build a Series with 3 explicit chunks of different sizes.
    let mut s = Series::new("col".into(), &[1_i32, 2, 3]);
    let s_b = Series::new("col".into(), &[4_i32, 5]);
    let s_c = Series::new("col".into(), &[6_i32, 7, 8, 9, 10]);
    s.append(&s_b).unwrap();
    s.append(&s_c).unwrap();
    assert!(s.n_chunks() > 1, "test precondition: multi-chunk Series");
    assert_eq!(s.len(), 10);

    let fa = FieldArray::from_polars(&s);
    assert_eq!(fa.field.name(), "col");
    assert_eq!(fa.field.dtype, ArrowType::Int32);
    assert_eq!(fa.len(), 10, "all chunks must survive the import");

    // Verify the actual values
    match &fa.array {
        Array::NumericArray(NumericArray::Int32(arr)) => {
            assert_eq!(&arr.data[..], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        }
        other => panic!("expected Int32 array, got {:?}", other),
    }
}

#[test]
fn rt_polars_array_from_multi_chunk_series() {
    // Same test for bare-Array path
    let mut s = Series::new("x".into(), &[10_i64, 20]);
    let s_b = Series::new("x".into(), &[30_i64, 40, 50]);
    s.append(&s_b).unwrap();
    assert!(s.n_chunks() > 1);
    assert_eq!(s.len(), 5);

    let a = Array::from_polars(&s);
    assert_eq!(a.len(), 5);
    match &a {
        Array::NumericArray(NumericArray::Int64(arr)) => {
            assert_eq!(&arr.data[..], &[10, 20, 30, 40, 50]);
        }
        other => panic!("expected Int64 array, got {:?}", other),
    }
}

#[test]
fn rt_polars_table_from_multi_chunk_dataframe() {
    // Two columns, each with 2 chunks of different sizes, aligned to the
    // same chunk boundaries (3+2 rows). DataFrame::from_polars should
    // consolidate the columns to a single contiguous Table.
    let mut a = Series::new("a".into(), &[1_i32, 2, 3]);
    let a_b = Series::new("a".into(), &[4_i32, 5]);
    a.append(&a_b).unwrap();
    let mut b = Series::new("b".into(), &["x", "y", "z"]);
    let b_b = Series::new("b".into(), &["w", "v"]);
    b.append(&b_b).unwrap();
    assert!(a.n_chunks() > 1);
    assert!(b.n_chunks() > 1);

    let df = DataFrame::new(5, vec![a.into_column(), b.into_column()]).unwrap();
    assert_eq!(df.height(), 5);

    let t = Table::from_polars(&df);
    assert_eq!(t.n_rows(), 5, "all rows across chunks must survive");
    assert_eq!(t.n_cols(), 2);
    assert_eq!(t.col_names(), &["a", "b"]);

    // Verify each column's values to ensure consolidation merged the
    // chunks in order rather than dropping any.
    match &t.cols[0].array {
        Array::NumericArray(NumericArray::Int32(arr)) => {
            assert_eq!(&arr.data[..], &[1, 2, 3, 4, 5]);
        }
        other => panic!("col 'a': expected Int32, got {:?}", other),
    }
    match &t.cols[1].array {
        Array::TextArray(TextArray::String32(arr)) => {
            let vals: Vec<&str> = (0..arr.len()).map(|i| arr.get_str(i).unwrap()).collect();
            assert_eq!(vals, vec!["x", "y", "z", "w", "v"]);
        }
        Array::TextArray(TextArray::String64(arr)) => {
            let vals: Vec<&str> = (0..arr.len()).map(|i| arr.get_str(i).unwrap()).collect();
            assert_eq!(vals, vec!["x", "y", "z", "w", "v"]);
        }
        other => panic!("col 'b': expected String, got {:?}", other),
    }
}

// ----- Time32 / Time64 polars round-trip -----
//
// Polars normalises ALL Time* logical types to `Time64(Nanoseconds)` internally
// and rescales the underlying integer payload accordingly. The promotion is
// lossless (same time-of-day, larger physical type with finer resolution) but
// the byte representation changes:
//   Time32(Sec)   [n]  -> Time64(Ns)  [n * 1_000_000_000]
//   Time32(Ms)    [n]  -> Time64(Ns)  [n * 1_000_000]
//   Time64(Us)    [n]  -> Time64(Ns)  [n * 1_000]
//   Time64(Ns)    [n]  -> Time64(Ns)  [n]            (pass-through)
//
// Tests assert both the dtype promotion and the rescaled payload explicitly.

#[cfg(feature = "datetime")]
fn assert_time_promotes_to_ns_i64(fa: FieldArray, name: &str, expected_ns: &[i64]) {
    let s = fa.to_polars();
    let back = FieldArray::from_polars(&s);
    assert_eq!(back.field.name(), name, "name lost");
    assert_eq!(
        back.field.dtype,
        ArrowType::DateTime(Dt::Time64(TimeUnit::Nanoseconds)),
        "polars is expected to promote all Time* to Time64(Nanoseconds)"
    );
    match &back.array {
        Array::TemporalArray(TemporalArray::Datetime64(d)) => {
            assert_eq!(d.time_unit(), TimeUnit::Nanoseconds, "time_unit drifted");
            assert_eq!(&d.data[..], expected_ns, "rescaled ns payload mismatch");
            assert!(d.null_mask.is_none(), "no nulls expected");
        }
        other => panic!("expected Datetime64, got {:?}", other),
    }
}

#[cfg(feature = "datetime")]
#[test]
fn rt_polars_time32_sec_promotes_to_time64_ns() {
    let fa = FieldArray::new(
        Field::new(
            "t32s",
            ArrowType::DateTime(Dt::Time32(TimeUnit::Seconds)),
            false,
            None,
        ),
        Array::TemporalArray(TemporalArray::Datetime32(Arc::new(
            minarrow::DatetimeArray::<i32> {
                data: minarrow::Buffer::from_slice(&[0_i32, 3600, 86399]),
                null_mask: None,
                dtype: Dt::Time32(TimeUnit::Seconds),
            },
        ))),
    );
    assert_time_promotes_to_ns_i64(fa, "t32s", &[0, 3_600_000_000_000, 86_399_000_000_000]);
}

#[cfg(feature = "datetime")]
#[test]
fn rt_polars_time32_ms_promotes_to_time64_ns() {
    let fa = FieldArray::new(
        Field::new(
            "t32m",
            ArrowType::DateTime(Dt::Time32(TimeUnit::Milliseconds)),
            false,
            None,
        ),
        Array::TemporalArray(TemporalArray::Datetime32(Arc::new(
            minarrow::DatetimeArray::<i32> {
                data: minarrow::Buffer::from_slice(&[0_i32, 1000, 86_399_000]),
                null_mask: None,
                dtype: Dt::Time32(TimeUnit::Milliseconds),
            },
        ))),
    );
    assert_time_promotes_to_ns_i64(fa, "t32m", &[0, 1_000_000_000, 86_399_000_000_000]);
}

#[cfg(feature = "datetime")]
#[test]
fn rt_polars_time64_us_promotes_to_time64_ns() {
    let fa = FieldArray::new(
        Field::new(
            "t64u",
            ArrowType::DateTime(Dt::Time64(TimeUnit::Microseconds)),
            false,
            None,
        ),
        Array::TemporalArray(TemporalArray::Datetime64(Arc::new(
            minarrow::DatetimeArray::<i64> {
                data: minarrow::Buffer::from_slice(&[0_i64, 1_000_000, 86_399_000_000]),
                null_mask: None,
                dtype: Dt::Time64(TimeUnit::Microseconds),
            },
        ))),
    );
    assert_time_promotes_to_ns_i64(fa, "t64u", &[0, 1_000_000_000, 86_399_000_000_000]);
}

#[cfg(feature = "datetime")]
#[test]
fn rt_polars_time64_ns() {
    // Time64(Ns) is the polars-native representation; passes through unchanged.
    let fa = FieldArray::new(
        Field::new(
            "t64n",
            ArrowType::DateTime(Dt::Time64(TimeUnit::Nanoseconds)),
            false,
            None,
        ),
        Array::TemporalArray(TemporalArray::Datetime64(Arc::new(
            minarrow::DatetimeArray::<i64> {
                data: minarrow::Buffer::from_slice(&[0_i64, 1_000_000_000, 86_399_000_000_000]),
                null_mask: None,
                dtype: Dt::Time64(TimeUnit::Nanoseconds),
            },
        ))),
    );
    round_trip_field_array_polars(fa);
}

// ----- Null-mask preservation under polars logical-type promotion -----

#[cfg(feature = "datetime")]
#[test]
fn rt_polars_date64_preserves_null_mask_through_timestamp_promotion() {
    // Build a Date64 with a null in the middle, send through polars (which
    // promotes to Timestamp(Ms, None)), and assert the null position survives.
    let mut data = minarrow::DatetimeArray::<i64> {
        data: minarrow::Buffer::from_slice(&[1_600_000_000_000_i64, 0, 1_700_000_000_000]),
        null_mask: None,
        dtype: Dt::Date64,
    };
    // Mark index 1 as null
    let mut mask = minarrow::Bitmask::new_set_all(3, true);
    unsafe { mask.set_unchecked(1, false) };
    data.null_mask = Some(mask);

    let a = Array::TemporalArray(TemporalArray::Datetime64(Arc::new(data)));
    let fa = FieldArray::new(
        Field::new("d64n", ArrowType::DateTime(Dt::Date64), true, None),
        a,
    );
    let s = fa.to_polars();
    let back = FieldArray::from_polars(&s);

    assert_eq!(
        back.field.dtype,
        ArrowType::DateTime(Dt::Timestamp(TimeUnit::Milliseconds, None))
    );
    match &back.array {
        Array::TemporalArray(TemporalArray::Datetime64(d)) => {
            let mask = d
                .null_mask
                .as_ref()
                .expect("null mask must survive promotion");
            assert!(unsafe { mask.get_unchecked(0) }, "idx 0 should be valid");
            assert!(!unsafe { mask.get_unchecked(1) }, "idx 1 should be null");
            assert!(unsafe { mask.get_unchecked(2) }, "idx 2 should be valid");
        }
        other => panic!("expected Datetime64, got {:?}", other),
    }
}

#[cfg(feature = "datetime")]
#[test]
fn rt_polars_time32_sec_preserves_null_mask_through_promotion() {
    // Time32(Sec) with a null, promoted to Time64(Ns) by polars.
    let mut data = minarrow::DatetimeArray::<i32> {
        data: minarrow::Buffer::from_slice(&[0_i32, 0, 3600]),
        null_mask: None,
        dtype: Dt::Time32(TimeUnit::Seconds),
    };
    let mut mask = minarrow::Bitmask::new_set_all(3, true);
    unsafe { mask.set_unchecked(1, false) };
    data.null_mask = Some(mask);

    let a = Array::TemporalArray(TemporalArray::Datetime32(Arc::new(data)));
    let fa = FieldArray::new(
        Field::new(
            "t32sn",
            ArrowType::DateTime(Dt::Time32(TimeUnit::Seconds)),
            true,
            None,
        ),
        a,
    );
    let s = fa.to_polars();
    let back = FieldArray::from_polars(&s);

    assert_eq!(back.field.dtype, ArrowType::DateTime(Dt::Time64(TimeUnit::Nanoseconds)));
    match &back.array {
        Array::TemporalArray(TemporalArray::Datetime64(d)) => {
            let mask = d
                .null_mask
                .as_ref()
                .expect("null mask must survive promotion");
            assert!(unsafe { mask.get_unchecked(0) }, "idx 0 should be valid");
            assert!(!unsafe { mask.get_unchecked(1) }, "idx 1 should be null");
            assert!(unsafe { mask.get_unchecked(2) }, "idx 2 should be valid");
            // Valid positions rescaled: 0 sec -> 0 ns, 3600 sec -> 3.6e12 ns.
            assert_eq!(d.data[0], 0);
            assert_eq!(d.data[2], 3_600_000_000_000);
        }
        other => panic!("expected Datetime64, got {:?}", other),
    }
}

#[cfg(feature = "datetime")]
#[test]
fn rt_polars_time64_us_preserves_null_mask_through_promotion() {
    let mut data = minarrow::DatetimeArray::<i64> {
        data: minarrow::Buffer::from_slice(&[0_i64, 0, 1_000_000]),
        null_mask: None,
        dtype: Dt::Time64(TimeUnit::Microseconds),
    };
    let mut mask = minarrow::Bitmask::new_set_all(3, true);
    unsafe { mask.set_unchecked(1, false) };
    data.null_mask = Some(mask);

    let a = Array::TemporalArray(TemporalArray::Datetime64(Arc::new(data)));
    let fa = FieldArray::new(
        Field::new(
            "t64un",
            ArrowType::DateTime(Dt::Time64(TimeUnit::Microseconds)),
            true,
            None,
        ),
        a,
    );
    let s = fa.to_polars();
    let back = FieldArray::from_polars(&s);

    assert_eq!(back.field.dtype, ArrowType::DateTime(Dt::Time64(TimeUnit::Nanoseconds)));
    match &back.array {
        Array::TemporalArray(TemporalArray::Datetime64(d)) => {
            let mask = d
                .null_mask
                .as_ref()
                .expect("null mask must survive promotion");
            assert!(unsafe { mask.get_unchecked(0) });
            assert!(!unsafe { mask.get_unchecked(1) });
            assert!(unsafe { mask.get_unchecked(2) });
            assert_eq!(d.data[2], 1_000_000_000); // 1_000_000 us -> 1e9 ns
        }
        other => panic!("expected Datetime64, got {:?}", other),
    }
}

// ----- Cross-batch shared categorical dictionary roundtrip -----

/// Build a SuperTable with two batches sharing a categorical column.
/// Round-trip through polars `DataFrame` and verify decoded strings match
/// pre/post and the rebuilt structure preserves the append-only invariant
/// (later batch's dictionary is a superset of earlier).
///
/// Excluded on Windows, where the Polars round-trip fails intermittently.
#[cfg(all(
    feature = "shared_dict",
    not(windows)
))]
#[test]
fn rt_polars_super_table_shared_categorical32() {
    use minarrow::{CategoricalArray, SuperTable};

    let cat_a = Arc::new(CategoricalArray::<u32>::from_slices(
        &[0u32, 1, 0],
        &["a".to_string(), "b".to_string()],
    ));
    let cat_b = Arc::new(CategoricalArray::<u32>::from_slices(
        &[1u32, 2, 0],
        &["a".to_string(), "b".to_string(), "c".to_string()],
    ));

    let mk_fa = |arc: Arc<CategoricalArray<u32>>| {
        FieldArray::new(
            Field::new(
                "cat",
                ArrowType::Dictionary(minarrow::ffi::arrow_dtype::CategoricalIndexType::UInt32),
                false,
                None,
            ),
            Array::TextArray(TextArray::Categorical32(arc)),
        )
    };
    let tbl_a = Table::new("t", Some(vec![mk_fa(cat_a)]));
    let tbl_b = Table::new("t", Some(vec![mk_fa(cat_b)]));

    let mut st = SuperTable::new("st".into());
    st.push(Arc::new(tbl_a));
    st.push(Arc::new(tbl_b));

    let strings_before: Vec<Vec<String>> = st
        .batches
        .iter()
        .map(|b| match &b.cols[0].array {
            Array::TextArray(TextArray::Categorical32(c)) => (0..c.data.len())
                .map(|i| c.unique_values()[c.data[i] as usize].clone())
                .collect(),
            _ => panic!("expected Categorical32"),
        })
        .collect();

    let df = st.to_polars();
    let back = SuperTable::from_polars(&df);

    // Decoded strings must survive verbatim across the round-trip.
    // Polars may return categorical or string-backed columns; in either
    // case the decoded value sequence must match.
    let strings_after: Vec<Vec<String>> = back
        .batches
        .iter()
        .map(|b| match &b.cols[0].array {
            Array::TextArray(TextArray::Categorical32(c)) => (0..c.data.len())
                .map(|i| c.unique_values()[c.data[i] as usize].clone())
                .collect(),
            Array::TextArray(TextArray::String32(s)) => (0..s.len())
                .map(|i| {
                    let bytes = s.offsets[i] as usize;
                    let end = s.offsets[i + 1] as usize;
                    std::str::from_utf8(&s.data.as_slice()[bytes..end])
                        .unwrap()
                        .to_string()
                })
                .collect(),
            _ => panic!("unexpected back type: {:?}", b.cols[0].array),
        })
        .collect();
    assert_eq!(strings_before, strings_after);

    // If polars produced Categorical32 batches, confirm the chunks
    // share the same dictionary handle (Arc bumped at push time) and
    // both see the union of all added strings.
    if let (
        Array::TextArray(TextArray::Categorical32(_)),
        Array::TextArray(TextArray::Categorical32(_)),
    ) = (
        &back.batches[0].cols[0].array,
        &back.batches[1].cols[0].array,
    ) {
        let d0 = match &back.batches[0].cols[0].array {
            Array::TextArray(TextArray::Categorical32(c)) => c.dictionary.clone(),
            _ => unreachable!(),
        };
        let d1 = match &back.batches[1].cols[0].array {
            Array::TextArray(TextArray::Categorical32(c)) => c.dictionary.clone(),
            _ => unreachable!(),
        };
        assert!(d0.shares_with(&d1));
        assert_eq!(d0.values(), d1.values());
    }
}

// ── Decimal round-trips ─────────────────────────────────────────────────

#[cfg(feature = "decimal")]
#[test]
fn rt_polars_decimal128() {
    use minarrow::DecimalArray;

    let arr = DecimalArray::<i128>::from_slice(&[12345, -67890, 0], 10, 2);
    let a = Array::from_decimal128(arr.clone());
    let f = Field::new("dec128", ArrowType::Decimal128(10, 2), false, None);
    let fa = FieldArray::new(f, a);
    let s = fa.to_polars();
    let back = FieldArray::from_polars(&s);

    // Polars maps decimal to its Decimal dtype, which round-trips as Decimal128
    // with the same precision and scale.
    assert_eq!(back.field.name(), "dec128");
    assert_eq!(back.field.dtype, ArrowType::Decimal128(10, 2));
    assert_eq!(back.array, Array::from_decimal128(arr));
}

#[cfg(feature = "decimal")]
#[test]
fn rt_polars_decimal128_with_nulls() {
    use minarrow::{DecimalArray, MaskedArray as _};

    let mut arr = DecimalArray::<i128>::with_capacity(4, true, 10, 2);
    arr.push(12345);
    arr.push_null();
    arr.push(67890);
    arr.push_null();
    let a = Array::from_decimal128(arr.clone());
    let f = Field::new("dec128_n", ArrowType::Decimal128(10, 2), false, None);
    let fa = FieldArray::new(f, a);
    let s = fa.to_polars();
    let back = FieldArray::from_polars(&s);

    assert_eq!(back.field.name(), "dec128_n");
    assert_eq!(back.field.dtype, ArrowType::Decimal128(10, 2));
    assert_eq!(back.array, Array::from_decimal128(arr));
}

#[cfg(feature = "decimal")]
#[test]
fn rt_polars_decimal128_bare_array() {
    use minarrow::DecimalArray;

    let arr = DecimalArray::<i128>::from_slice(&[100, 200, 300], 5, 1);
    let a = Array::from_decimal128(arr.clone());
    let s = a.to_polars("prices");
    let back = Array::from_polars(&s);
    assert_eq!(back, Array::from_decimal128(arr));
}

#[cfg(feature = "decimal")]
#[test]
fn rt_polars_decimal128_empty() {
    use minarrow::DecimalArray;

    let arr = DecimalArray::<i128>::from_slice(&[], 10, 2);
    let a = Array::from_decimal128(arr.clone());
    let f = Field::new("dec128_empty", ArrowType::Decimal128(10, 2), false, None);
    let fa = FieldArray::new(f, a);
    let s = fa.to_polars();
    let back = FieldArray::from_polars(&s);
    assert_eq!(back.field.dtype, ArrowType::Decimal128(10, 2));
    assert_eq!(back.array, Array::from_decimal128(arr));
}
