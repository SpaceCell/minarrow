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

//! Central test suite for Apache Arrow conversion

#![cfg(feature = "cast_arrow")]

use std::sync::Arc;

use arrow::array::{
    Array, ArrayData, ArrayRef, Date32Array, Date64Array, DictionaryArray, DurationMicrosecondArray,
    DurationMillisecondArray, DurationNanosecondArray, DurationSecondArray, Int32Array, Int64Array,
    LargeStringArray, StringArray, StringViewArray, Time32SecondArray, TimestampNanosecondArray, UInt32Array,
};
use arrow::buffer::Buffer;
use arrow::datatypes::{DataType as ADataType, TimeUnit as ATimeUnit, UInt32Type};
use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema, to_ffi};
use arrow::record_batch::RecordBatch;

use minarrow::ffi::arrow_c_ffi::{
    ArrowArray, ArrowSchema, export_to_c, import_from_c, import_from_c_owned,
};
use minarrow::ffi::arrow_dtype::CategoricalIndexType;
use minarrow::ffi::schema::Schema;
use minarrow::{
    Array as MArray, ArrowType, Field, FieldArray, MaskedArray, NumericArray, Table, TextArray,
    arr_cat32, arr_i32, arr_str32, arr_str32_opt, fa_i32, fa_str32, fa_u32,
};

#[cfg(feature = "datetime")]
use minarrow::{Dt, TemporalArray, TimeUnit, Vec64, arr_dt64_opt, fa_dt64};

// ----- helpers -----

/// Round-trip an `Array` through arrow-rs at the bare-Array level and assert
/// data equality. Discards Field metadata.
#[track_caller]
fn round_trip_array(a: MArray, name: &str) {
    let ar = a.to_apache_arrow(name);
    let back = MArray::from_apache_arrow(&ar);
    assert_eq!(a, back, "Array round-trip mismatch for '{}'", name);
}

/// Round-trip a `FieldArray` through arrow-rs preserving Field metadata.
#[track_caller]
fn round_trip_field_array(fa: FieldArray) {
    let name = fa.field.name.clone();
    let dtype = fa.field.dtype.clone();
    let ar = fa.to_apache_arrow();
    let back = FieldArray::from_apache_arrow(&name, &ar);
    assert_eq!(back.field.name, name, "name lost");
    assert_eq!(back.field.dtype, dtype, "dtype lost");
    assert_eq!(back.array, fa.array, "data mismatch for '{}'", name);
}

// -------------------------------
// Array -> Arrow (numeric)
// -------------------------------
#[test]
fn test_array_to_arrow_numeric() {
    let arr = Arc::new(minarrow::IntegerArray::<i32>::from_slice(&[1, 2, 3]));
    let a = MArray::NumericArray(NumericArray::Int32(arr));
    let ar: ArrayRef = a.to_apache_arrow("x");

    assert_eq!(ar.data_type(), &ADataType::Int32);

    let col = ar.as_any().downcast_ref::<Int32Array>().unwrap();
    assert_eq!(col.len(), 3);
    assert_eq!(col.value(0), 1);
    assert_eq!(col.value(1), 2);
    assert_eq!(col.value(2), 3);
}

// -------------------------------
// Array -> Arrow (utf8)
// -------------------------------
#[test]
fn test_array_to_arrow_string() {
    let arr = Arc::new(minarrow::StringArray::<u32>::from_slice(&["a", "b", ""]));
    let a = MArray::TextArray(TextArray::String32(arr));
    let ar = a.to_apache_arrow("s");

    assert_eq!(ar.data_type(), &ADataType::Utf8);

    let col = ar.as_any().downcast_ref::<StringArray>().unwrap();
    assert_eq!(col.len(), 3);
    assert_eq!(col.value(0), "a");
    assert_eq!(col.value(1), "b");
    assert_eq!(col.value(2), "");
}

#[cfg(feature = "datetime")]
#[test]
fn test_array_to_arrow_datetime_date32() {
    // Date32 = days since epoch
    let a = MArray::TemporalArray(TemporalArray::Datetime32(Arc::new(
        minarrow::DatetimeArray::<i32> {
            data: minarrow::Buffer::from_slice(&[1_600_000_000 / 86_400; 3]),
            null_mask: None,
            dtype: Dt::Date32,
        },
    )));
    let ar = a.to_apache_arrow("d32");

    assert_eq!(ar.data_type(), &ADataType::Date32);
    let col = ar.as_any().downcast_ref::<Date32Array>().unwrap();
    assert_eq!(col.len(), 3);
}

#[cfg(feature = "datetime")]
#[test]
fn test_array_to_arrow_datetime_time32s() {
    // Time32(Second) through a Field of the same type
    let a = MArray::TemporalArray(TemporalArray::Datetime32(Arc::new(
        minarrow::DatetimeArray::<i32> {
            data: minarrow::Buffer::from_slice(&[1, 2, 3]),
            null_mask: None,
            dtype: Dt::Time32(TimeUnit::Seconds),
        },
    )));
    let f = Field::new(
        "t32s",
        ArrowType::DateTime(Dt::Time32(TimeUnit::Seconds)),
        false,
        None,
    );
    let ar = FieldArray::new(f, a).to_apache_arrow();

    assert_eq!(ar.data_type(), &ADataType::Time32(ATimeUnit::Second));
    let col = ar.as_any().downcast_ref::<Time32SecondArray>().unwrap();
    assert_eq!(col.len(), 3);
    assert_eq!(col.value(0), 1);
    assert_eq!(col.value(1), 2);
    assert_eq!(col.value(2), 3);
}

#[cfg(feature = "datetime")]
#[test]
fn test_array_to_arrow_datetime_date64_and_ts_ns() {
    // Date64 = ms since epoch
    let a_ms = MArray::TemporalArray(TemporalArray::Datetime64(Arc::new(
        minarrow::DatetimeArray::<i64> {
            data: minarrow::Buffer::from_slice(&[1_600_000_000_000, 1_600_000_000_001]),
            null_mask: None,
            dtype: Dt::Date64,
        },
    )));
    let ar_ms = a_ms.to_apache_arrow("d64");
    assert_eq!(ar_ms.data_type(), &ADataType::Date64);
    let c_ms = ar_ms.as_any().downcast_ref::<Date64Array>().unwrap();
    assert_eq!(c_ms.len(), 2);
    assert_eq!(c_ms.value(0), 1_600_000_000_000);
    assert_eq!(c_ms.value(1), 1_600_000_000_001);

    // Timestamp(ns) - explicit Field
    let a_ns = MArray::TemporalArray(TemporalArray::Datetime64(Arc::new(
        minarrow::DatetimeArray::<i64> {
            data: minarrow::Buffer::from_slice(&[1, 2, 3]),
            null_mask: None,
            dtype: Dt::Timestamp(TimeUnit::Nanoseconds, None),
        },
    )));
    let f_tsns = Field::new(
        "ts_ns",
        ArrowType::DateTime(Dt::Timestamp(TimeUnit::Nanoseconds, None)),
        false,
        None,
    );
    let ar_ns = FieldArray::new(f_tsns, a_ns).to_apache_arrow();
    assert_eq!(
        ar_ns.data_type(),
        &ADataType::Timestamp(ATimeUnit::Nanosecond, None)
    );
    let c_ns = ar_ns
        .as_any()
        .downcast_ref::<TimestampNanosecondArray>()
        .unwrap();
    assert_eq!(c_ns.len(), 3);
    assert_eq!(c_ns.value(0), 1);
    assert_eq!(c_ns.value(1), 2);
    assert_eq!(c_ns.value(2), 3);
}

#[test]
fn test_array_to_arrow_with_field_via_field_array() {
    let arr = Arc::new(minarrow::IntegerArray::<i64>::from_slice(&[10, 20]));
    let a = MArray::NumericArray(NumericArray::Int64(arr));
    let f = Field::new("y", ArrowType::Int64, false, None);
    let ar = FieldArray::new(f, a).to_apache_arrow();

    assert_eq!(ar.data_type(), &ADataType::Int64);
    let col = ar.as_any().downcast_ref::<Int64Array>().unwrap();
    assert_eq!(col.len(), 2);
    assert_eq!(col.value(0), 10);
    assert_eq!(col.value(1), 20);
}

#[test]
fn test_fieldarray_to_arrow() {
    let fa = fa_u32!("u", 5, 6, 7);

    let ar = fa.to_apache_arrow();
    assert_eq!(ar.data_type(), &ADataType::UInt32);

    let col = ar.as_any().downcast_ref::<UInt32Array>().unwrap();
    assert_eq!(col.len(), 3);
    assert_eq!(col.value(0), 5);
    assert_eq!(col.value(1), 6);
    assert_eq!(col.value(2), 7);
}

// =============================================================
// Round-trip tests: arrow-rs -> Minarrow (from_*) -> arrow-rs
// =============================================================

#[test]
fn test_array_from_arrow_round_trip_numeric() {
    let arr = Arc::new(minarrow::IntegerArray::<i32>::from_slice(&[1, 2, 3, 4]));
    let original = MArray::NumericArray(NumericArray::Int32(arr));

    // Export to arrow-rs, then re-import as bare Array (field metadata dropped)
    let arrow_ref = original.to_apache_arrow("x");
    let back = MArray::from_apache_arrow(&arrow_ref);

    assert_eq!(original, back);
}

#[test]
fn test_array_from_arrow_round_trip_string() {
    let arr = Arc::new(minarrow::StringArray::<u32>::from_slice(&[
        "foo", "bar", "",
    ]));
    let original = MArray::TextArray(TextArray::String32(arr));
    let arrow_ref = original.to_apache_arrow("s");
    let back = MArray::from_apache_arrow(&arrow_ref);
    assert_eq!(original, back);
}

#[test]
fn test_field_array_from_arrow_round_trip_preserves_field() {
    let fa = fa_i32!("x", 10, 20, 30);
    let arrow_ref = fa.to_apache_arrow();
    let back = FieldArray::from_apache_arrow("x", &arrow_ref);

    assert_eq!(back.field.name, "x");
    assert_eq!(back.field.dtype, ArrowType::Int32);
    assert_eq!(back.len(), 3);
    assert_eq!(back.array, fa.array);
}

#[cfg(feature = "datetime")]
#[test]
fn test_field_array_from_arrow_round_trip_timestamp() {
    let dt = MArray::TemporalArray(TemporalArray::Datetime64(Arc::new(
        minarrow::DatetimeArray::<i64> {
            data: minarrow::Buffer::from_slice(&[1, 2, 3]),
            null_mask: None,
            dtype: Dt::Timestamp(TimeUnit::Nanoseconds, None),
        },
    )));
    let field = Field::new(
        "ts_ns",
        ArrowType::DateTime(Dt::Timestamp(TimeUnit::Nanoseconds, None)),
        false,
        None,
    );
    let fa = FieldArray::new(field.clone(), dt);

    let arrow_ref = fa.to_apache_arrow();
    let back = FieldArray::from_apache_arrow("ts_ns", &arrow_ref);

    assert_eq!(back.field.name, "ts_ns");
    assert_eq!(
        back.field.dtype,
        ArrowType::DateTime(Dt::Timestamp(TimeUnit::Nanoseconds, None))
    );
}

#[test]
fn test_table_from_arrow_round_trip() {
    let c1 = fa_i32!("a", 1, 2, 3);
    let c2 = fa_str32!("b", "x", "y", "z");
    let original = Table::new("t", Some(vec![c1, c2]));

    let rb: RecordBatch = original.to_apache_arrow();
    let back = Table::from_apache_arrow(&rb);

    assert_eq!(back.n_rows(), 3);
    assert_eq!(back.n_cols(), 2);
    assert_eq!(back.col_names(), &["a", "b"]);
    for (lhs, rhs) in original.cols.iter().zip(back.cols.iter()) {
        assert_eq!(lhs.field.dtype, rhs.field.dtype);
        assert_eq!(lhs.array, rhs.array);
    }
}

#[test]
fn test_table_from_arrow_via_into() {
    let c1 = fa_i32!("a", 1, 2);
    let original = Table::new("t", Some(vec![c1]));
    let rb: RecordBatch = original.to_apache_arrow();
    let back: Table = (&rb).into();
    assert_eq!(back.n_rows(), 2);
    assert_eq!(back.cols[0].field.name, "a");
}

#[test]
fn test_try_from_arrow_returns_ok() {
    let fa = fa_u32!("u", 5, 6, 7);
    let arrow_ref = fa.to_apache_arrow();
    let back = MArray::try_from_apache_arrow(&arrow_ref).unwrap();
    assert_eq!(back.len(), 3);
}

// =============================================================
// SuperArray / SuperTable round-trip tests
// =============================================================

#[cfg(feature = "chunked")]
#[test]
fn test_super_array_apache_arrow_round_trip() {
    use minarrow::SuperArray;
    let fa1 = fa_i32!("a", 1, 2, 3);
    let fa2 = fa_i32!("a", 4, 5);
    let sa = SuperArray::from_field_array_chunks(vec![fa1, fa2]);

    let chunks: Vec<ArrayRef> = sa.to_apache_arrow();
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].len(), 3);
    assert_eq!(chunks[1].len(), 2);

    let back = SuperArray::from_apache_arrow("a", &chunks);
    assert_eq!(back.n_chunks(), 2);
    assert_eq!(back.len(), 5);
    assert_eq!(back.field_ref().name, "a");
    assert_eq!(back.field_ref().dtype, ArrowType::Int32);
}

#[cfg(feature = "chunked")]
#[test]
fn test_super_table_apache_arrow_round_trip() {
    use minarrow::SuperTable;
    use std::sync::Arc;

    let c1a = fa_i32!("a", 1, 2);
    let c2a = fa_str32!("b", "x", "y");
    let batch1 = Table::new("", Some(vec![c1a, c2a]));

    let c1b = fa_i32!("a", 3, 4, 5);
    let c2b = fa_str32!("b", "z", "w", "v");
    let batch2 = Table::new("", Some(vec![c1b, c2b]));

    let st = SuperTable::from_batches(vec![Arc::new(batch1), Arc::new(batch2)], None);

    let rbs: Vec<RecordBatch> = st.to_apache_arrow();
    assert_eq!(rbs.len(), 2);
    assert_eq!(rbs[0].num_rows(), 2);
    assert_eq!(rbs[1].num_rows(), 3);

    let back = SuperTable::from_apache_arrow(&rbs);
    assert_eq!(back.n_batches(), 2);
    assert_eq!(back.n_rows(), 5);
    assert_eq!(back.n_cols(), 2);
    assert_eq!(back.batches()[0].n_rows(), 2);
    assert_eq!(back.batches()[1].n_rows(), 3);
}

#[cfg(feature = "chunked")]
#[test]
fn test_super_table_apache_arrow_via_into() {
    use minarrow::SuperTable;
    use std::sync::Arc;
    let c1 = fa_i32!("a", 1, 2);
    let batch = Table::new("", Some(vec![c1]));
    let st = SuperTable::from_batches(vec![Arc::new(batch)], None);
    let rbs: Vec<RecordBatch> = st.to_apache_arrow();
    let back: SuperTable = rbs.as_slice().into();
    assert_eq!(back.n_batches(), 1);
    assert_eq!(back.n_rows(), 2);
}

#[test]
fn test_table_to_arrow_record_batch() {
    // 2 columns
    let c1 = fa_i32!("a", 1, 2);
    let c2 = fa_str32!("b", "x", "y");
    let t = Table::new("t", Some(vec![c1, c2]));

    let rb: RecordBatch = t.to_apache_arrow();
    assert_eq!(rb.num_rows(), 2);
    assert_eq!(rb.num_columns(), 2);

    let a = rb.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    let b = rb.column(1).as_any().downcast_ref::<StringArray>().unwrap();

    assert_eq!(a.value(0), 1);
    assert_eq!(a.value(1), 2);
    assert_eq!(b.value(0), "x");
    assert_eq!(b.value(1), "y");
}

// =============================================================
// Exhaustive type coverage round-trip
// =============================================================

#[test]
fn rt_arrow_i32() {
    round_trip_array(arr_i32_like(&[1, -2, 3, i32::MAX, i32::MIN]), "i32");
}

#[test]
fn rt_arrow_i64() {
    let mut a = minarrow::IntegerArray::<i64>::default();
    for v in &[1i64, -2, 3, i64::MAX, i64::MIN] {
        a.push(*v);
    }
    round_trip_array(MArray::from_int64(a), "i64");
}

#[test]
fn rt_arrow_u32() {
    let mut a = minarrow::IntegerArray::<u32>::default();
    for v in &[0u32, 1, u32::MAX] {
        a.push(*v);
    }
    round_trip_array(MArray::from_uint32(a), "u32");
}

#[test]
fn rt_arrow_u64() {
    let mut a = minarrow::IntegerArray::<u64>::default();
    for v in &[0u64, 1, u64::MAX] {
        a.push(*v);
    }
    round_trip_array(MArray::from_uint64(a), "u64");
}

#[test]
fn rt_arrow_f32() {
    let mut a = minarrow::FloatArray::<f32>::default();
    for v in &[0.0_f32, -1.5, 3.14, f32::INFINITY, f32::MIN, f32::MAX] {
        a.push(*v);
    }
    round_trip_array(MArray::from_float32(a), "f32");
}

#[test]
fn rt_arrow_f64() {
    let mut a = minarrow::FloatArray::<f64>::default();
    for v in &[0.0_f64, -1.5, 3.14, f64::INFINITY, f64::MIN, f64::MAX] {
        a.push(*v);
    }
    round_trip_array(MArray::from_float64(a), "f64");
}

#[test]
fn rt_arrow_bool() {
    let mut a = minarrow::BooleanArray::<()>::default();
    for v in &[true, false, true, true, false] {
        a.push(*v);
    }
    round_trip_array(MArray::BooleanArray(std::sync::Arc::new(a)), "bool");
}

#[test]
fn rt_arrow_string32() {
    let arr = std::sync::Arc::new(minarrow::StringArray::<u32>::from_slice(&[
        "alpha", "beta", "gamma", "",
    ]));
    round_trip_array(MArray::TextArray(TextArray::String32(arr)), "string32");
}

#[cfg(feature = "large_string")]
#[test]
fn rt_arrow_string64() {
    let arr = std::sync::Arc::new(minarrow::StringArray::<u64>::from_slice(&[
        "one", "two", "three",
    ]));
    round_trip_array(MArray::TextArray(TextArray::String64(arr)), "string64");
}

#[test]
fn rt_arrow_categorical32() {
    let arr = std::sync::Arc::new(minarrow::CategoricalArray::<u32>::from_slices(
        &[0u32, 1, 2, 0, 1],
        &["red".to_string(), "green".to_string(), "blue".to_string()],
    ));
    round_trip_array(MArray::TextArray(TextArray::Categorical32(arr)), "cat32");
}

#[test]
fn categorical_import_with_null_and_repeated_dictionary_values() {
    let dictionaries = [
        vec![Some("a"), None, Some("b"), Some("c")],
        vec![Some("a"), None, Some(""), Some("b")],
        vec![None, Some("a"), None, Some("b")],
        vec![Some("a"), Some("a"), Some("b"), Some("")],
        vec![Some("a"), None, Some("a"), Some("b")],
        vec![None, None, None, None],
        vec![Some("a"), Some("b"), Some("c"), Some("")],
    ];
    let codes = [
        vec![Some(0), Some(1), Some(2), Some(3), Some(3), Some(2), Some(1), Some(0), Some(3), Some(1)],
        vec![Some(3), None, Some(1), Some(2), None, Some(0), Some(1), None, Some(2), Some(3)],
    ];
    for dictionary in &dictionaries {
        for codes in &codes {
            let values = Arc::new(StringArray::from(dictionary.clone()));
            let source = DictionaryArray::<UInt32Type>::new(UInt32Array::from(codes.clone()), values);
            for (offset, len) in [(0, 10), (3, 6), (9, 1), (4, 0)] {
                let sliced: ArrayRef = Arc::new(source.slice(offset, len));
                let imported = MArray::from_apache_arrow(&sliced);
                assert_eq!(imported.len(), len);
                for row in 0..len {
                    let expected = codes[offset + row].and_then(|code: u32| dictionary[code as usize]);
                    assert_eq!(imported.get_str(row), expected, "{dictionary:?} {codes:?} row {row} of {offset}");
                }
                // The source is unchanged
                assert_eq!(source.keys(), &UInt32Array::from(codes.clone()));
            }
        }
    }
}

#[cfg(feature = "large_string")]
#[test]
fn categorical_import_with_null_large_string_dictionary_values() {
    let values = LargeStringArray::from(vec![Some("a"), None, Some("b")]);
    let source: ArrayRef = Arc::new(DictionaryArray::<UInt32Type>::new(
        UInt32Array::from(vec![0, 1, 2, 1]),
        Arc::new(values),
    ));
    let imported = MArray::from_apache_arrow(&source);
    let rows: Vec<_> = (0..4).map(|row| imported.get_str(row)).collect();
    assert_eq!(rows, [Some("a"), None, Some("b"), None]);
    assert_eq!(imported.null_count(), 2);
}

#[test]
fn categorical_import_ignores_codes_under_null_rows() {
    // Code 9 is out of range for the dictionary, and its row is null
    let codes = UInt32Array::new(vec![0, 9, 1, 2].into(), Some(vec![true, false, true, true].into()));
    let values = Arc::new(StringArray::from(vec![Some("a"), None, Some("a")]));
    let source: ArrayRef = Arc::new(DictionaryArray::<UInt32Type>::new(codes, values));
    let imported = MArray::from_apache_arrow(&source);
    let rows: Vec<_> = (0..4).map(|row| imported.get_str(row)).collect();
    assert_eq!(rows, [Some("a"), None, None, Some("a")]);
}

#[test]
fn categorical_import_shares_the_codes() {
    // One null among distinct values does not move any value, with or without `shared_dict`
    // `from_slice_ref` allocates on a 64-byte boundary, which Minarrow requires to share memory
    let codes = UInt32Array::new(Buffer::from_slice_ref([0u32, 1, 2, 1]).into(), None);
    let values = Arc::new(StringArray::from(vec![Some("a"), None, Some("b")]));
    let source: ArrayRef = Arc::new(DictionaryArray::<UInt32Type>::new(codes.clone(), values));
    let imported = MArray::from_apache_arrow(&source);
    let MArray::TextArray(TextArray::Categorical32(imported)) = &imported else {
        panic!("expected a Categorical32 array");
    };
    assert_eq!(imported.data.as_ptr(), codes.values().as_ptr());
    assert_eq!(imported.data.as_slice(), [0, 1, 2, 1]);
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
        Dt::Timestamp(TimeUnit::Milliseconds, Some("UTC".to_string())),
        Dt::Timestamp(TimeUnit::Nanoseconds, Some("America/New_York".to_string())),
    ]
}

/// Builds a three-row temporal array of the given type.
#[cfg(feature = "datetime")]
fn test_array_dt(dtype: &Dt) -> MArray {
    match dtype {
        Dt::Date32 | Dt::Time32(_) => {
            MArray::from_datetime_i32(minarrow::DatetimeArray::<i32>::from_slice(
                &[1, 2, 3],
                dtype.clone(),
            ))
        }
        _ => MArray::from_datetime_i64(minarrow::DatetimeArray::<i64>::from_slice(
            &[1, 2, 3],
            dtype.clone(),
        )),
    }
}

#[cfg(feature = "datetime")]
#[test]
fn rt_arrow_every_temporal_type_keeps_its_type() {
    for dtype in temporal_types() {
        let arrow_type = ArrowType::DateTime(dtype.clone());
        let array = test_array_dt(&dtype);

        // Through a FieldArray built from the array.
        let fa = FieldArray::from_arr("t", array.clone());
        assert_eq!(fa.field.dtype, arrow_type);
        let back = FieldArray::from_apache_arrow("t", &fa.to_apache_arrow());
        assert_eq!(back.field.dtype, arrow_type, "field type of {dtype}");
        assert_eq!(back.array.arrow_type(), arrow_type, "array type of {dtype}");
        assert_eq!(back.array, array);

        // Through the array without a Field.
        let back = MArray::from_apache_arrow(&array.to_apache_arrow("t"));
        assert_eq!(back.arrow_type(), arrow_type, "field-less export of {dtype}");
    }
}


#[cfg(feature = "datetime")]
#[test]
fn rt_arrow_date32() {
    let a = MArray::TemporalArray(TemporalArray::Datetime32(std::sync::Arc::new(
        minarrow::DatetimeArray::<i32> {
            data: minarrow::Buffer::from_slice(&[18000, 18500, 19000]),
            null_mask: None,
            dtype: Dt::Date32,
        },
    )));
    let fa = FieldArray::new(
        Field::new("d32", ArrowType::DateTime(Dt::Date32), false, None),
        a,
    );
    round_trip_field_array(fa);
}

#[cfg(feature = "datetime")]
#[test]
fn rt_arrow_date64() {
    let a = MArray::TemporalArray(TemporalArray::Datetime64(std::sync::Arc::new(
        minarrow::DatetimeArray::<i64> {
            data: minarrow::Buffer::from_slice(&[1_600_000_000_000_i64, 1_700_000_000_000]),
            null_mask: None,
            dtype: Dt::Date64,
        },
    )));
    let fa = FieldArray::new(
        Field::new("d64", ArrowType::DateTime(Dt::Date64), false, None),
        a,
    );
    round_trip_field_array(fa);
}

#[cfg(feature = "datetime")]
#[test]
fn rt_arrow_time32_sec() {
    let a = MArray::TemporalArray(TemporalArray::Datetime32(std::sync::Arc::new(
        minarrow::DatetimeArray::<i32> {
            data: minarrow::Buffer::from_slice(&[0_i32, 3600, 86399]),
            null_mask: None,
            dtype: Dt::Time32(TimeUnit::Seconds),
        },
    )));
    let fa = FieldArray::new(
        Field::new(
            "t32s",
            ArrowType::DateTime(Dt::Time32(TimeUnit::Seconds)),
            false,
            None,
        ),
        a,
    );
    round_trip_field_array(fa);
}

#[cfg(feature = "datetime")]
#[test]
fn rt_arrow_time32_ms() {
    let a = MArray::TemporalArray(TemporalArray::Datetime32(std::sync::Arc::new(
        minarrow::DatetimeArray::<i32> {
            data: minarrow::Buffer::from_slice(&[0_i32, 1000, 86_399_000]),
            null_mask: None,
            dtype: Dt::Time32(TimeUnit::Milliseconds),
        },
    )));
    let fa = FieldArray::new(
        Field::new(
            "t32m",
            ArrowType::DateTime(Dt::Time32(TimeUnit::Milliseconds)),
            false,
            None,
        ),
        a,
    );
    round_trip_field_array(fa);
}

#[cfg(feature = "datetime")]
#[test]
fn rt_arrow_time64_us() {
    let a = MArray::TemporalArray(TemporalArray::Datetime64(std::sync::Arc::new(
        minarrow::DatetimeArray::<i64> {
            data: minarrow::Buffer::from_slice(&[0_i64, 1_000_000, 86_399_000_000]),
            null_mask: None,
            dtype: Dt::Time64(TimeUnit::Microseconds),
        },
    )));
    let fa = FieldArray::new(
        Field::new(
            "t64u",
            ArrowType::DateTime(Dt::Time64(TimeUnit::Microseconds)),
            false,
            None,
        ),
        a,
    );
    round_trip_field_array(fa);
}

#[cfg(feature = "datetime")]
#[test]
fn rt_arrow_time64_ns() {
    let a = MArray::TemporalArray(TemporalArray::Datetime64(std::sync::Arc::new(
        minarrow::DatetimeArray::<i64> {
            data: minarrow::Buffer::from_slice(&[0_i64, 1_000_000_000, 86_399_000_000_000]),
            null_mask: None,
            dtype: Dt::Time64(TimeUnit::Nanoseconds),
        },
    )));
    let fa = FieldArray::new(
        Field::new(
            "t64n",
            ArrowType::DateTime(Dt::Time64(TimeUnit::Nanoseconds)),
            false,
            None,
        ),
        a,
    );
    round_trip_field_array(fa);
}

#[cfg(feature = "datetime")]
#[test]
fn rt_arrow_timestamp_s() {
    let a = MArray::TemporalArray(TemporalArray::Datetime64(std::sync::Arc::new(
        minarrow::DatetimeArray::<i64> {
            data: minarrow::Buffer::from_slice(&[1_600_000_000_i64, 1_700_000_000]),
            null_mask: None,
            dtype: Dt::Timestamp(TimeUnit::Seconds, None),
        },
    )));
    let fa = FieldArray::new(
        Field::new(
            "ts_s",
            ArrowType::DateTime(Dt::Timestamp(TimeUnit::Seconds, None)),
            false,
            None,
        ),
        a,
    );
    round_trip_field_array(fa);
}

#[cfg(feature = "datetime")]
#[test]
fn rt_arrow_timestamp_ms() {
    let a = MArray::TemporalArray(TemporalArray::Datetime64(std::sync::Arc::new(
        minarrow::DatetimeArray::<i64> {
            data: minarrow::Buffer::from_slice(&[1_600_000_000_000_i64]),
            null_mask: None,
            dtype: Dt::Timestamp(TimeUnit::Milliseconds, None),
        },
    )));
    let fa = FieldArray::new(
        Field::new(
            "ts_ms",
            ArrowType::DateTime(Dt::Timestamp(TimeUnit::Milliseconds, None)),
            false,
            None,
        ),
        a,
    );
    round_trip_field_array(fa);
}

#[cfg(feature = "datetime")]
#[test]
fn rt_arrow_timestamp_us() {
    let a = MArray::TemporalArray(TemporalArray::Datetime64(std::sync::Arc::new(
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
    round_trip_field_array(fa);
}

#[cfg(feature = "datetime")]
#[test]
fn rt_arrow_timestamp_ns_with_tz() {
    let a = MArray::TemporalArray(TemporalArray::Datetime64(std::sync::Arc::new(
        minarrow::DatetimeArray::<i64> {
            data: minarrow::Buffer::from_slice(&[1_600_000_000_000_000_000_i64]),
            null_mask: None,
            dtype: Dt::Timestamp(TimeUnit::Nanoseconds, Some("UTC".to_string())),
        },
    )));
    let fa = FieldArray::new(
        Field::new(
            "ts_ns_utc",
            ArrowType::DateTime(
                Dt::Timestamp(TimeUnit::Nanoseconds, Some("UTC".to_string())),
            ),
            false,
            None,
        ),
        a,
    );
    round_trip_field_array(fa);
}

#[cfg(feature = "datetime")]
#[test]
fn rt_arrow_duration64_sec() {
    let fa = fa_dt64!("dur64s", Dt::Duration64(TimeUnit::Seconds); 10, 20, 30);
    round_trip_field_array(fa);
}

#[cfg(feature = "datetime")]
#[test]
fn rt_arrow_duration64_ns() {
    let a = MArray::TemporalArray(TemporalArray::Datetime64(std::sync::Arc::new(
        minarrow::DatetimeArray::<i64> {
            data: minarrow::Buffer::from_slice(&[1_000_000_i64, 2_000_000]),
            null_mask: None,
            dtype: Dt::Duration64(TimeUnit::Nanoseconds),
        },
    )));
    let fa = FieldArray::new(
        Field::new(
            "dur64n",
            ArrowType::DateTime(Dt::Duration64(TimeUnit::Nanoseconds)),
            false,
            None,
        ),
        a,
    );
    round_trip_field_array(fa);
}

/// Duration values with one null, and values beyond 32 bits.
#[cfg(feature = "datetime")]
const DURATION_VALUES: [Option<i64>; 5] =
    [Some(5_000_000_000), None, Some(-7_000_000_000), Some(1), Some(i64::MAX)];

/// Every duration unit, paired with the arrow-rs unit.
#[cfg(feature = "datetime")]
const DURATION_UNITS: [(TimeUnit, ATimeUnit); 4] = [
    (TimeUnit::Seconds, ATimeUnit::Second),
    (TimeUnit::Milliseconds, ATimeUnit::Millisecond),
    (TimeUnit::Microseconds, ATimeUnit::Microsecond),
    (TimeUnit::Nanoseconds, ATimeUnit::Nanosecond),
];

/// Reads the values of an arrow-rs duration array through its typed array.
#[cfg(feature = "datetime")]
fn arrow_duration_values(array: &ArrayRef) -> Vec<Option<i64>> {
    let any = array.as_any();
    match array.data_type() {
        ADataType::Duration(ATimeUnit::Second) => {
            any.downcast_ref::<DurationSecondArray>().unwrap().iter().collect()
        }
        ADataType::Duration(ATimeUnit::Millisecond) => {
            any.downcast_ref::<DurationMillisecondArray>().unwrap().iter().collect()
        }
        ADataType::Duration(ATimeUnit::Microsecond) => {
            any.downcast_ref::<DurationMicrosecondArray>().unwrap().iter().collect()
        }
        ADataType::Duration(ATimeUnit::Nanosecond) => {
            any.downcast_ref::<DurationNanosecondArray>().unwrap().iter().collect()
        }
        other => panic!("expected a duration, got {other:?}"),
    }
}

#[cfg(feature = "datetime")]
#[test]
fn duration64_values_are_correct_in_arrow_rs() {
    for (unit, arrow_unit) in DURATION_UNITS {
        let array = arr_dt64_opt!(Dt::Duration64(unit); Vec64::from_slice(&DURATION_VALUES));
        let exported = array.to_apache_arrow("d");
        assert_eq!(exported.data_type(), &ADataType::Duration(arrow_unit));
        assert_eq!(exported.null_count(), 1);
        assert_eq!(arrow_duration_values(&exported), DURATION_VALUES);
        // arrow-rs validates buffer sizes against the dtype and length.
        exported.to_data().validate_full().unwrap();
    }
}

#[cfg(feature = "datetime")]
#[test]
fn rt_arrow_duration64_every_unit() {
    for (unit, _) in DURATION_UNITS {
        let array = arr_dt64_opt!(Dt::Duration64(unit); Vec64::from_slice(&DURATION_VALUES));
        let fa = FieldArray::from_arr("d", array);
        let back = FieldArray::from_apache_arrow("d", &fa.to_apache_arrow());
        assert_eq!(back.field.dtype, ArrowType::DateTime(Dt::Duration64(unit)));
        assert_eq!(back.array.null_count(), 1);
        assert_eq!(back.array, fa.array);
    }
}

#[cfg(feature = "datetime")]
#[test]
fn durations_built_in_arrow_rs_import_as_duration64() {
    let values = DURATION_VALUES.to_vec();
    let arrays: [(TimeUnit, ArrayRef); 4] = [
        (TimeUnit::Seconds, Arc::new(DurationSecondArray::from(values.clone()))),
        (TimeUnit::Milliseconds, Arc::new(DurationMillisecondArray::from(values.clone()))),
        (TimeUnit::Microseconds, Arc::new(DurationMicrosecondArray::from(values.clone()))),
        (TimeUnit::Nanoseconds, Arc::new(DurationNanosecondArray::from(values))),
    ];
    for (unit, array) in arrays {
        let imported = MArray::from_apache_arrow(&array);
        assert_eq!(
            imported,
            arr_dt64_opt!(Dt::Duration64(unit); Vec64::from_slice(&DURATION_VALUES))
        );
        assert_eq!(imported.arrow_type(), ArrowType::DateTime(Dt::Duration64(unit)));
    }
}

// ----- Nullability -----

#[test]
fn rt_arrow_i32_with_nulls() {
    let mut a = minarrow::IntegerArray::<i32>::default();
    a.push(1);
    a.push_null();
    a.push(3);
    a.push_null();
    a.push(5);
    round_trip_array(MArray::from_int32(a), "i32_nulls");
}

#[test]
fn rt_arrow_f64_with_nulls() {
    let mut a = minarrow::FloatArray::<f64>::default();
    a.push(1.5);
    a.push_null();
    a.push(2.5);
    round_trip_array(MArray::from_float64(a), "f64_nulls");
}

#[test]
fn rt_arrow_bool_with_nulls() {
    let mut a = minarrow::BooleanArray::<()>::default();
    a.push(true);
    a.push_null();
    a.push(false);
    a.push_null();
    a.push(true);
    round_trip_array(MArray::BooleanArray(std::sync::Arc::new(a)), "bool_nulls");
}

#[test]
fn rt_arrow_string_with_nulls() {
    let mut a = minarrow::StringArray::<u32>::default();
    a.push_str("foo");
    a.push_null();
    a.push_str("bar");
    a.push_null();
    a.push_str("");
    round_trip_array(MArray::from_string32(a), "string_nulls");
}

#[test]
fn rt_arrow_i32_all_null() {
    let mut a = minarrow::IntegerArray::<i32>::default();
    for _ in 0..5 {
        a.push_null();
    }
    round_trip_array(MArray::from_int32(a), "i32_all_null");
}

#[test]
fn rt_arrow_string_all_null() {
    let mut a = minarrow::StringArray::<u32>::default();
    for _ in 0..3 {
        a.push_null();
    }
    round_trip_array(MArray::from_string32(a), "string_all_null");
}

// ----- Empty arrays -----

#[test]
fn rt_arrow_empty_i32() {
    round_trip_array(
        MArray::from_int32(minarrow::IntegerArray::<i32>::default()),
        "empty_i32",
    );
}

#[test]
fn rt_arrow_empty_f64() {
    round_trip_array(
        MArray::from_float64(minarrow::FloatArray::<f64>::default()),
        "empty_f64",
    );
}

#[test]
fn rt_arrow_empty_bool() {
    round_trip_array(
        MArray::BooleanArray(std::sync::Arc::new(minarrow::BooleanArray::<()>::default())),
        "empty_bool",
    );
}

#[test]
fn rt_arrow_empty_string() {
    round_trip_array(
        MArray::from_string32(minarrow::StringArray::<u32>::default()),
        "empty_string",
    );
}

// ----- Single-element -----

#[test]
fn rt_arrow_single_element_i32() {
    let mut a = minarrow::IntegerArray::<i32>::default();
    a.push(42);
    round_trip_array(MArray::from_int32(a), "single_i32");
}

#[test]
fn rt_arrow_single_element_string() {
    let arr = std::sync::Arc::new(minarrow::StringArray::<u32>::from_slice(&["solo"]));
    round_trip_array(MArray::TextArray(TextArray::String32(arr)), "single_str");
}

// ----- Empty chunked containers -----

#[cfg(feature = "chunked")]
#[test]
fn rt_arrow_empty_super_array() {
    let sa = minarrow::SuperArray::new();
    let chunks = sa.to_apache_arrow();
    assert_eq!(chunks.len(), 0);
}

#[cfg(feature = "chunked")]
#[test]
fn rt_arrow_empty_super_table() {
    let st = minarrow::SuperTable::new("".into());
    let rbs = st.to_apache_arrow();
    assert_eq!(rbs.len(), 0);
    let back = minarrow::SuperTable::from_apache_arrow(&rbs);
    assert_eq!(back.n_batches(), 0);
}

// ----- helpers -----

fn arr_i32_like(vals: &[i32]) -> MArray {
    let mut a = minarrow::IntegerArray::<i32>::default();
    for v in vals {
        a.push(*v);
    }
    MArray::from_int32(a)
}

// ----- Cross-batch shared categorical dictionary roundtrip -----

/// Build a SuperTable with two batches that share a categorical column.
/// Round-trip through arrow-rs `RecordBatch` and verify decoded strings are
/// identical pre/post, that the rebuilt SuperTable's chunks point at a
/// coherent shared dictionary (later snapshot is a superset of earlier),
/// and that codes assigned in the first batch still decode the same in
/// the rebuilt structure.
#[cfg(all(
    feature = "shared_dict"
))]
#[test]
fn rt_arrow_super_table_shared_categorical32() {
    use minarrow::{CategoricalArray, SuperTable};

    // Two batches, each Categorical32. The second batch introduces a value
    // ("c") not present in the first, exercising the manager's grow path.
    let cat_a = Arc::new(CategoricalArray::<u32>::from_slices(
        &[0u32, 1, 0],
        &["a".to_string(), "b".to_string()],
    ));
    let cat_b = Arc::new(CategoricalArray::<u32>::from_slices(
        &[1u32, 2, 0],
        &["a".to_string(), "b".to_string(), "c".to_string()],
    ));

    let fa_a = FieldArray::new(
        Field::new(
            "cat",
            ArrowType::Dictionary(minarrow::ffi::arrow_dtype::CategoricalIndexType::UInt32),
            false,
            None,
        ),
        MArray::TextArray(TextArray::Categorical32(cat_a)),
    );
    let fa_b = FieldArray::new(
        Field::new(
            "cat",
            ArrowType::Dictionary(minarrow::ffi::arrow_dtype::CategoricalIndexType::UInt32),
            false,
            None,
        ),
        MArray::TextArray(TextArray::Categorical32(cat_b)),
    );

    let tbl_a = Table::new("t", Some(vec![fa_a]));
    let tbl_b = Table::new("t", Some(vec![fa_b]));

    let mut st = SuperTable::new("st".into());
    st.push(Arc::new(tbl_a));
    st.push(Arc::new(tbl_b));

    // Capture the decoded strings pre-export for later comparison.
    let strings_before: Vec<Vec<String>> = st
        .batches
        .iter()
        .map(|b| match &b.cols[0].array {
            MArray::TextArray(TextArray::Categorical32(c)) => (0..c.data.len())
                .map(|i| c.dictionary.values()[c.data[i] as usize].clone())
                .collect(),
            _ => panic!("expected Categorical32"),
        })
        .collect();
    assert_eq!(strings_before[0], vec!["a", "b", "a"]);
    assert_eq!(strings_before[1], vec!["b", "c", "a"]);

    // Round-trip.
    let rbs = st.to_apache_arrow();
    assert_eq!(rbs.len(), 2);
    let back = SuperTable::from_apache_arrow(&rbs);
    assert_eq!(back.n_batches(), 2);

    // Verify decoded strings match per row, per batch.
    let strings_after: Vec<Vec<String>> = back
        .batches
        .iter()
        .map(|b| match &b.cols[0].array {
            MArray::TextArray(TextArray::Categorical32(c)) => (0..c.data.len())
                .map(|i| c.dictionary.values()[c.data[i] as usize].clone())
                .collect(),
            _ => panic!("expected Categorical32"),
        })
        .collect();
    assert_eq!(strings_before, strings_after);

    // Both rebuilt chunks are Shared, and the first batch's dictionary is a
    // Rebuilt batches share the same dictionary handle (Arc bumped at
    // push time); both observe the union of all added strings.
    let d0 = match &back.batches[0].cols[0].array {
        MArray::TextArray(TextArray::Categorical32(c)) => c.dictionary.clone(),
        _ => unreachable!(),
    };
    let d1 = match &back.batches[1].cols[0].array {
        MArray::TextArray(TextArray::Categorical32(c)) => c.dictionary.clone(),
        _ => unreachable!(),
    };
    assert!(d0.shares_with(&d1));
    assert_eq!(d0.values(), &["a", "b", "c"]);
    assert_eq!(d1.values(), &["a", "b", "c"]);
}

// ── Decimal round-trips ─────────────────────────────────────────────────

#[cfg(feature = "decimal")]
#[test]
fn rt_arrow_decimal32() {
    use minarrow::DecimalArray;

    let arr = DecimalArray::<i32>::from_slice(&[12345, -6789, 0], 9, 2);
    let a = MArray::from_decimal32(arr);
    let f = Field::new("dec32", ArrowType::Decimal32(9, 2), false, None);
    let fa = FieldArray::new(f, a);
    round_trip_field_array(fa);
}

#[cfg(feature = "decimal")]
#[test]
fn rt_arrow_decimal64() {
    use minarrow::DecimalArray;

    let arr = DecimalArray::<i64>::from_slice(&[12345, -67890, 0], 18, 4);
    let a = MArray::from_decimal64(arr);
    let f = Field::new("dec64", ArrowType::Decimal64(18, 4), false, None);
    let fa = FieldArray::new(f, a);
    round_trip_field_array(fa);
}

#[cfg(feature = "decimal")]
#[test]
fn rt_arrow_decimal128() {
    use minarrow::DecimalArray;

    let arr = DecimalArray::<i128>::from_slice(&[12345, -67890, 0], 10, 2);
    let a = MArray::from_decimal128(arr);
    let f = Field::new("dec128", ArrowType::Decimal128(10, 2), false, None);
    let fa = FieldArray::new(f, a);
    round_trip_field_array(fa);
}

#[cfg(feature = "decimal")]
#[test]
fn rt_arrow_decimal128_with_nulls() {
    use minarrow::{DecimalArray, MaskedArray as _};

    let mut arr = DecimalArray::<i128>::with_capacity(4, true, 10, 2);
    arr.push(12345);
    arr.push_null();
    arr.push(67890);
    arr.push_null();
    let a = MArray::from_decimal128(arr);
    let f = Field::new("dec128_n", ArrowType::Decimal128(10, 2), false, None);
    let fa = FieldArray::new(f, a);
    round_trip_field_array(fa);
}

#[cfg(feature = "decimal")]
#[test]
fn rt_arrow_decimal128_empty() {
    use minarrow::DecimalArray;

    let arr = DecimalArray::<i128>::from_slice(&[], 10, 2);
    let a = MArray::from_decimal128(arr);
    let f = Field::new("dec128_empty", ArrowType::Decimal128(10, 2), false, None);
    let fa = FieldArray::new(f, a);
    round_trip_field_array(fa);
}

#[cfg(feature = "decimal")]
#[test]
fn rt_arrow_decimal128_negative_scale() {
    use minarrow::DecimalArray;

    let arr = DecimalArray::<i128>::from_slice(&[1000, 2000], 10, -3);
    let a = MArray::from_decimal128(arr);
    let f = Field::new("dec128_neg", ArrowType::Decimal128(10, -3), false, None);
    let fa = FieldArray::new(f, a);
    round_trip_field_array(fa);
}

// ----- C data interface offsets and flags -----

/// Imports 9-row windows of a string view array, with the window position in
/// `ArrowArray.offset`, and compares them to the same rows of `source`.
#[track_caller]
fn check_utf8_view_windows(source: MArray) {
    let strings = source.clone().str().str32();
    let data = StringViewArray::from_iter((0..strings.len()).map(|i| strings.get_str(i))).to_data();

    for offset in [0, 1, 7, 8, 9] {
        let window = ArrayData::builder(data.data_type().clone())
            .len(9)
            .offset(offset)
            .buffers(data.buffers().to_vec())
            .null_bit_buffer(data.nulls().map(|n| n.buffer().clone()))
            .build()
            .unwrap();
        let expected = source.slice_clone(offset, 9);

        let (arr, sch) = to_ffi(&window).unwrap();
        // SAFETY: both pointers refer to valid C data interface structs that
        // outlive the call, and the import copies the data.
        let copied = unsafe {
            import_from_c(
                &arr as *const FFI_ArrowArray as *const ArrowArray,
                &sch as *const FFI_ArrowSchema as *const ArrowSchema,
            )
        };
        assert_eq!(*copied, expected, "copying import at offset {offset}");

        // SAFETY: the arrow-rs and Minarrow structs have the same C layout, and
        // ownership of both boxes moves to the import.
        let (owned, _) = unsafe {
            import_from_c_owned(
                Box::from_raw(Box::into_raw(Box::new(arr)) as *mut ArrowArray),
                Box::from_raw(Box::into_raw(Box::new(sch)) as *mut ArrowSchema),
            )
        };
        assert_eq!(*owned, expected, "owned import at offset {offset}");
    }
}

#[test]
fn utf8_view_import_reads_from_offset() {
    check_utf8_view_windows(arr_str32!(
        "a", "a long string in row 1", "c", "d", "a long string in row 4", "f", "g", "h",
        "a long string in row 8", "j", "a long string in row 10", "l", "m", "n",
        "a long string in row 14", "p", "q", "a long string in row 17"
    ));
}

#[test]
fn utf8_view_import_reads_nulls_from_offset() {
    let null = None::<&str>;
    check_utf8_view_windows(arr_str32_opt!(
        null, Some("a long string in row 1"), Some("c"), Some("d"),
        Some("a long string in row 4"), null, Some("g"), Some("h"), null, Some("j"),
        Some("a long string in row 10"), null, null, Some("n"),
        Some("a long string in row 14"), Some("p"), null, Some("a long string in row 17")
    ));
}

/// Exports `array` and returns the nullable and dictionary ordered flags that
/// arrow-rs reads from the schema.
fn exported_flags(array: MArray, dtype: ArrowType, nullable: bool) -> (bool, bool) {
    let schema = Schema::from(vec![Field::new("x", dtype, nullable, None)]);
    let (arr, sch) = export_to_c(Arc::new(array), schema);
    // SAFETY: the arrow-rs and Minarrow structs have the same C layout, and
    // both pointers are owned boxes from the export.
    let (_arr, sch) = unsafe {
        (
            Box::from_raw(arr as *mut FFI_ArrowArray),
            Box::from_raw(sch as *mut FFI_ArrowSchema),
        )
    };
    (sch.nullable(), sch.dictionary_ordered())
}

#[test]
fn single_array_export_sets_nullable_flag() {
    for nullable in [true, false] {
        let flags = exported_flags(arr_i32!(1, 2), ArrowType::Int32, nullable);
        assert_eq!(flags, (nullable, false));
    }
}

#[test]
fn single_categorical_export_sets_nullable_flag() {
    for nullable in [true, false] {
        let dtype = ArrowType::Dictionary(CategoricalIndexType::UInt32);
        let flags = exported_flags(arr_cat32!("a", "b"), dtype, nullable);
        assert_eq!(flags, (nullable, false));
    }
}

#[test]
fn single_string_export_sets_nullable_flag() {
    for nullable in [true, false] {
        let flags = exported_flags(arr_str32!("a", "b"), ArrowType::String, nullable);
        assert_eq!(flags, (nullable, false));
    }
}

#[cfg(feature = "views")]
#[test]
fn table_view_export_sets_nullable_flag_on_columns() {
    use minarrow::ffi::arrow_c_ffi::export_table_view_to_c;
    use minarrow::{TableV, fa_i32_opt, fa_str32_opt, tbl};

    let table = tbl!(
        "t",
        fa_i32_opt!("a", Some(1), None::<i32>, Some(3)),
        fa_i32!("b", 1, 2, 3),
        fa_str32_opt!("c", Some("x"), None::<&str>, Some("z")),
        fa_str32!("d", "x", "y", "z"),
    );
    let (arr, sch) = export_table_view_to_c(&TableV::from_table(table, 1, 2), None);
    // SAFETY: the arrow-rs and Minarrow structs have the same C layout, and
    // both pointers are owned boxes from the export.
    let (_arr, sch) = unsafe {
        (
            Box::from_raw(arr as *mut FFI_ArrowArray),
            Box::from_raw(sch as *mut FFI_ArrowSchema),
        )
    };
    let flags: Vec<_> = sch.children().map(|c| (c.nullable(), c.dictionary_ordered())).collect();
    assert_eq!(flags, [(true, false), (false, false), (true, false), (false, false)]);
}

// ----- splitting shared arrays -----

#[cfg(feature = "chunked")]
mod split_shared {
    use super::*;
    use minarrow::{
        RechunkStrategy, SuperArray, SuperTable, Vec64, arr_bool_opt, arr_cat32_opt, arr_f64_opt,
        arr_i32_opt, tbl,
    };

    /// Sixteen rows of each type, first without nulls and then with a null every third row.
    fn sixteen_rows() -> Vec<MArray> {
        let mut arrays = vec![];
        for nulls in [false, true] {
            let rows = (0..16usize).map(|i| (!nulls || i % 3 != 0).then_some(i));
            let words = rows.clone().map(|row| row.map(|i| ["a", "bcd", "", "ef"][i % 4]));
            arrays.extend([
                arr_i32_opt!(rows.clone().map(|row| row.map(|i| i as i32)).collect::<Vec64<_>>()),
                arr_f64_opt!(rows.clone().map(|row| row.map(|i| i as f64)).collect::<Vec64<_>>()),
                arr_bool_opt!(rows.clone().map(|row| row.map(|i| i % 4 < 2)).collect::<Vec64<_>>()),
                arr_str32_opt!(words.clone().collect::<Vec64<_>>()),
                arr_cat32_opt!(words.collect::<Vec64<_>>()),
                #[cfg(feature = "datetime")]
                arr_dt64_opt!(
                    Dt::Date64;
                    rows.map(|row| row.map(|i| i as i64)).collect::<Vec64<_>>()
                ),
            ]);
        }
        arrays
    }

    /// Splits every array from Arrow, and after `into_shared`, at a byte boundary of the
    /// null mask and part way through a byte. The chunks must have the rows of the array
    /// in order, over the memory of the array, which must not change.
    fn check_split(split: impl Fn(MArray, usize) -> Vec<MArray>) {
        for array in sixteen_rows() {
            let expected = array.slice_clone(0, 16);
            let from_arrow = MArray::from_apache_arrow(&array.to_apache_arrow("x"));
            for shared in [from_arrow, array.into_shared()] {
                for at in [8, 5] {
                    let (mut ptr, mut row) = (shared.data_ptr_and_byte_len().0, 0);
                    for chunk in split(shared.clone(), at) {
                        assert_eq!(chunk, expected.slice_clone(row, chunk.len()));
                        row += chunk.len();
                        // Boolean values are only shared from a 64-byte boundary
                        if !matches!(chunk, MArray::BooleanArray(_)) {
                            let (chunk_ptr, len, size) = chunk.data_ptr_and_byte_len();
                            assert_eq!(chunk_ptr, ptr, "the values are not copied");
                            ptr = ptr.wrapping_add(len * size);
                        }
                    }
                    assert_eq!(row, 16);
                    assert_eq!(shared, expected);
                }
            }
        }
    }

    #[test]
    fn rechunk_shares_the_values() {
        check_split(|array, at| {
            let mut chunks = SuperArray::from_arrays(vec![array]);
            chunks.rechunk(RechunkStrategy::Count(at)).unwrap();
            assert_eq!(chunks.n_chunks(), 16usize.div_ceil(at));
            chunks.into_chunks()
        });
    }

    #[test]
    fn rechunked_booleans_count_their_set_bits() {
        use minarrow::arr_bool;
        use minarrow::kernels::bitmask::popcount_bits;

        // Row 520 is on a byte boundary of the values, but not on a 64-byte boundary
        let array = arr_bool!((0..1024).map(|i| i % 3 == 0).collect::<Vec64<bool>>());
        let from_arrow = MArray::from_apache_arrow(&array.to_apache_arrow("x"));
        let mut chunks = SuperArray::from_arrays(vec![from_arrow]);
        chunks.rechunk(RechunkStrategy::Count(520)).unwrap();

        let values = chunks.into_chunks().remove(1).bool().data.clone();
        assert_eq!(popcount_bits((&values, 0, 504)), (520..1024).filter(|i| i % 3 == 0).count());
    }

    #[test]
    fn insert_rows_shares_the_values() {
        check_split(|array, at| {
            let other = array.slice_clone(0, 3);
            let mut chunks = SuperArray::from_arrays(vec![array]);
            chunks.insert_rows(at, other.clone()).unwrap();
            let mut chunks = chunks.into_chunks();
            assert_eq!(chunks.remove(1), other);
            chunks
        });
    }

    #[test]
    fn table_split_and_rechunk_share_the_values() {
        let column = |tables: SuperTable| -> Vec<MArray> {
            tables.batches().iter().map(|table| table.cols[0].array.clone()).collect()
        };
        check_split(|array, at| {
            column(tbl!("t", FieldArray::from_arr("x", array)).split(at).unwrap())
        });
        check_split(|array, at| {
            let table = tbl!("t", FieldArray::from_arr("x", array));
            let mut tables = SuperTable::from_batches(vec![Arc::new(table)], None);
            tables.rechunk(RechunkStrategy::Count(at)).unwrap();
            column(tables)
        });
    }
}
