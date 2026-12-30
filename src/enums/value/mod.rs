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

//! # **Value Module** - *Single *Whole Type Universe* Value Container*
//!
//! Contains the `Value` enum, a unified container for any Minarrow-supported data structure.
//!
//! ## Description
//! -Encapsulates scalars, arrays, tables, views, chunked collections, bitmasks, fields,
//! matrices, cubes, nested values, and custom user-defined types.
//!
//! ## Purpose
//! Used to create a global type universe for function signatures and dispatch, enabling
//! constructs like `Result<Value, MinarrowError>` without restricting the contained type.
//!
//! ## Supports:
//! - recursive containers (boxed, arced, tuples, vectors)
//! - `From`/`TryFrom` conversions for safe extraction
//! - equality comparison across all variants, including custom values
//! - custom extension types if needed

mod conversions;

#[cfg(feature = "cube")]
use crate::Cube;
#[cfg(feature = "matrix")]
use crate::Matrix;
#[cfg(all(feature = "matrix", feature = "views"))]
use crate::MatrixV;
#[cfg(feature = "ndarray")]
use crate::NdArray;
#[cfg(all(feature = "ndarray", feature = "views"))]
use crate::NdArrayV;
#[cfg(feature = "scalar_type")]
use crate::Scalar;
#[cfg(all(feature = "ndarray", feature = "chunked"))]
use crate::SuperNdArray;
#[cfg(all(feature = "ndarray", feature = "chunked", feature = "views"))]
use crate::SuperNdArrayV;
#[cfg(feature = "xarray")]
use crate::XArray;
use crate::{Array, ArrowType, Field, FieldArray, Table, traits::custom_value::CustomValue};
use std::sync::Arc;

#[cfg(feature = "chunked")]
use crate::{SuperArray, SuperTable};

#[cfg(feature = "views")]
use crate::{ArrayV, TableV};

#[cfg(all(feature = "chunked", feature = "views"))]
use crate::{SuperArrayV, SuperTableV};

mod impls;

/// # Value
///
/// Unified value enum representing any supported data structure.
///
/// ## Details
/// - Wraps scalar values, arrays, array windows, full tables, or table windows
/// under a single type for function signatures and downstream dispatch.
/// - This can be useful when you need a global *type universe*.
/// - It is not part of the `Arrow` specification, but is useful
/// because of the flexibility it adds unifying all types to a single one.
/// For example, to return `Result<Value, Error>`, particularly in engine contexts.
/// - It's enabled optionally via the `value_type` feature.
///
/// ## Usage
/// You can also use it to hold a custom type under the `Custom` entry.
/// As long as the object implements `Debug`, `Clone`, and `PartialEq`,
/// remains `Send + Sync`, and implements `Any` it can be stored in `Value::Custom`.
/// `Any` is implemented automatically for all Rust types with a `'static` lifetime.
#[derive(Debug, Clone)]
pub enum Value {
    #[cfg(feature = "scalar_type")]
    Scalar(Scalar),
    Array(Arc<Array>),
    #[cfg(feature = "views")]
    ArrayView(Arc<ArrayV>),
    FieldArray(Arc<FieldArray>),
    Table(Arc<Table>),
    #[cfg(feature = "views")]
    TableView(Arc<TableV>),
    #[cfg(feature = "chunked")]
    SuperArray(Arc<SuperArray>),
    #[cfg(all(feature = "chunked", feature = "views"))]
    SuperArrayView(Arc<SuperArrayV>),
    #[cfg(feature = "chunked")]
    SuperTable(Arc<SuperTable>),
    #[cfg(all(feature = "chunked", feature = "views"))]
    SuperTableView(Arc<SuperTableV>),
    #[cfg(feature = "matrix")]
    Matrix(Arc<Matrix>),
    #[cfg(all(feature = "matrix", feature = "views"))]
    MatrixView(Arc<MatrixV>),
    #[cfg(feature = "ndarray")]
    NdArray(Arc<NdArray<f64>>),
    #[cfg(all(feature = "ndarray", feature = "views"))]
    NdArrayView(Arc<NdArrayV<f64>>),
    #[cfg(all(feature = "ndarray", feature = "chunked"))]
    SuperNdArray(Arc<SuperNdArray<f64>>),
    #[cfg(all(feature = "ndarray", feature = "chunked", feature = "views"))]
    SuperNdArrayView(Arc<SuperNdArrayV<f64>>),
    #[cfg(feature = "xarray")]
    XArray(Arc<XArray<f64>>),
    #[cfg(feature = "cube")]
    Cube(Arc<Cube>),
    VecValue(Arc<Vec<Value>>),
    // For recursive
    BoxValue(Box<Value>),
    ArcValue(Arc<Value>),
    Tuple2(Arc<(Value, Value)>),
    Tuple3(Arc<(Value, Value, Value)>),
    Tuple4(Arc<(Value, Value, Value, Value)>),
    Tuple5(Arc<(Value, Value, Value, Value, Value)>),
    Tuple6(Arc<(Value, Value, Value, Value, Value, Value)>),

    /// Arbitrary user or library-defined payload.
    ///
    /// As long as the object implements `Debug`, `Clone`, and `PartialEq`,
    /// remains `Send + Sync`, and implements `Any` it can be stored in `Value::Custom`.
    /// `Any` is implemented automatically for all Rust types with a `'static` lifetime.
    ///
    /// Borrowed values **cannot** be used directly.
    /// These must be wrapped in `Arc` or otherwise promoted to `'static` to
    /// store inside `Value`.
    ///
    /// It's recommended that creators also implement `From` and `TryFrom`.
    Custom(Arc<dyn CustomValue>),
}

impl Value {
    // Length and Shape

    /// Computes the logical row/element count for the batch's input `Value`.
    ///
    /// This normalises the various `Value` representations so callers can consistently pass a
    /// `[start, len)` range to `execute_fn`. For the n-dimensional types
    /// this is the leading-axis observation count, matching the units
    /// `slice` windows over.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            #[cfg(feature = "scalar_type")]
            Value::Scalar(_) => 1,

            Value::Table(t) => t.n_rows,

            #[cfg(feature = "views")]
            Value::TableView(tv) => tv.len,

            Value::Array(a) => a.len(),

            #[cfg(feature = "views")]
            Value::ArrayView(av) => av.len(),

            Value::FieldArray(fa) => fa.array.len(),

            #[cfg(feature = "chunked")]
            Value::SuperArray(sa) => sa.len(),

            #[cfg(all(feature = "chunked", feature = "views"))]
            Value::SuperArrayView(sav) => sav.len(),

            #[cfg(feature = "chunked")]
            Value::SuperTable(st) => st.len(),

            #[cfg(all(feature = "chunked", feature = "views"))]
            Value::SuperTableView(stv) => stv.len,

            // Matrices count their rows, the axis that `slice` operations
            // window, matching the n-dimensional case below.
            #[cfg(feature = "matrix")]
            Value::Matrix(m) => m.n_rows,

            #[cfg(all(feature = "matrix", feature = "views"))]
            Value::MatrixView(mv) => mv.len,

            #[cfg(feature = "ndarray")]
            Value::NdArray(nd) => nd.shape()[0],

            #[cfg(all(feature = "ndarray", feature = "views"))]
            Value::NdArrayView(v) => v.shape()[0],

            #[cfg(all(feature = "ndarray", feature = "chunked"))]
            Value::SuperNdArray(snd) => snd.n_obs(),

            #[cfg(all(feature = "ndarray", feature = "chunked", feature = "views"))]
            Value::SuperNdArrayView(v) => v.n_obs(),

            #[cfg(feature = "xarray")]
            Value::XArray(xa) => xa.shape()[0],

            #[cfg(feature = "cube")]
            Value::Cube(c) => c.len(),

            // A vector of `Value`s is treated as a logical concatenation.
            Value::VecValue(vv) => vv.iter().map(|x| x.len()).sum(),

            // Recursive wrappers: delegate to the inner `Value`.
            Value::BoxValue(bv) => bv.len(),
            Value::ArcValue(av) => av.len(),

            // Tuples are treated as a logical concatenation of their elements.
            Value::Tuple2(t2) => t2.0.len() + t2.1.len(),
            Value::Tuple3(t3) => t3.0.len() + t3.1.len() + t3.2.len(),
            Value::Tuple4(t4) => t4.0.len() + t4.1.len() + t4.2.len() + t4.3.len(),
            Value::Tuple5(t5) => t5.0.len() + t5.1.len() + t5.2.len() + t5.3.len() + t5.4.len(),
            Value::Tuple6(t6) => {
                t6.0.len() + t6.1.len() + t6.2.len() + t6.3.len() + t6.4.len() + t6.5.len()
            }

            // Defer to the custom payload's notion of length (per `CustomValue` contract).
            Value::Custom(_cv) => panic!("Length is not implemented for custom value type."),
        }
    }

    /// Returns true if the value is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The fields on this value.
    ///
    /// ## Behaviour
    /// - Tables, table views and chunked tables return their field schema.
    /// - Field arrays and chunked arrays return their single field.
    /// - Arrays, array views and scalars construct an unnamed field that
    ///   includes their arrow type so the available documentation is still
    ///   present.
    /// - Cubes return the schema of their constituent tables.
    /// - Recursive wrappers return the fields of the inner value.
    /// - Matrices, n-dimensional arrays, lists, tuples and custom values have
    ///   no schema and return `None`.
    pub fn fields(&self) -> Option<Vec<Arc<Field>>> {
        match self {
            #[cfg(feature = "scalar_type")]
            Value::Scalar(s) => Some(vec![Arc::new(Field::new("", s.arrow_type(), true, None))]),

            Value::Table(t) => Some(t.schema()),

            #[cfg(feature = "views")]
            Value::TableView(tv) => Some(tv.fields.clone()),

            Value::Array(a) => {
                Some(vec![Arc::new(Field::new("", a.arrow_type(), a.is_nullable(), None))])
            }

            #[cfg(feature = "views")]
            Value::ArrayView(av) => Some(vec![Arc::new(Field::new(
                "",
                av.array.arrow_type(),
                av.array.is_nullable(),
                None,
            ))]),

            Value::FieldArray(fa) => Some(vec![fa.field.clone()]),

            #[cfg(feature = "chunked")]
            Value::SuperArray(sa) => sa.field().map(|f| vec![Arc::new(f.clone())]),

            #[cfg(all(feature = "chunked", feature = "views"))]
            Value::SuperArrayView(sav) => sav.field.clone().map(|f| vec![f]),

            #[cfg(feature = "chunked")]
            Value::SuperTable(st) => Some(st.schema().to_vec()),

            #[cfg(all(feature = "chunked", feature = "views"))]
            Value::SuperTableView(stv) => Some(stv.cols()),

            #[cfg(feature = "matrix")]
            Value::Matrix(_) => None,

            #[cfg(all(feature = "matrix", feature = "views"))]
            Value::MatrixView(_) => None,

            #[cfg(feature = "ndarray")]
            Value::NdArray(_) => None,

            #[cfg(all(feature = "ndarray", feature = "views"))]
            Value::NdArrayView(_) => None,

            #[cfg(all(feature = "ndarray", feature = "chunked"))]
            Value::SuperNdArray(_) => None,

            #[cfg(all(feature = "ndarray", feature = "chunked", feature = "views"))]
            Value::SuperNdArrayView(_) => None,

            #[cfg(feature = "xarray")]
            Value::XArray(_) => None,

            #[cfg(feature = "cube")]
            Value::Cube(c) => Some(c.schema()),

            Value::VecValue(_) => None,

            Value::BoxValue(bv) => bv.fields(),
            Value::ArcValue(av) => av.fields(),

            Value::Tuple2(_)
            | Value::Tuple3(_)
            | Value::Tuple4(_)
            | Value::Tuple5(_)
            | Value::Tuple6(_) => None,

            Value::Custom(_) => None,
        }
    }

    /// The arrow type of this value's elements.
    ///
    /// ## Behaviour
    /// - Scalars, arrays, array views and field arrays return their own type.
    /// - Chunked arrays and their views return the type of their field.
    /// - Matrices, n-dimensional arrays and labelled arrays hold `f64` and
    ///   return `Float64`.
    /// - Recursive wrappers return the type of the inner value.
    /// - Tables, cubes, lists, tuples and custom values hold several types
    ///   and return `None`.
    pub fn arrow_type(&self) -> Option<ArrowType> {
        match self {
            #[cfg(feature = "scalar_type")]
            Value::Scalar(s) => Some(s.arrow_type()),

            Value::Array(a) => Some(a.arrow_type()),

            #[cfg(feature = "views")]
            Value::ArrayView(av) => Some(av.array.arrow_type()),

            Value::FieldArray(fa) => Some(fa.arrow_type()),

            #[cfg(feature = "chunked")]
            Value::SuperArray(sa) => sa.field().map(|f| f.dtype.clone()),

            #[cfg(all(feature = "chunked", feature = "views"))]
            Value::SuperArrayView(sav) => sav.field.as_ref().map(|f| f.dtype.clone()),

            #[cfg(feature = "matrix")]
            Value::Matrix(_) => Some(ArrowType::Float64),

            #[cfg(all(feature = "matrix", feature = "views"))]
            Value::MatrixView(_) => Some(ArrowType::Float64),

            #[cfg(feature = "ndarray")]
            Value::NdArray(_) => Some(ArrowType::Float64),

            #[cfg(all(feature = "ndarray", feature = "views"))]
            Value::NdArrayView(_) => Some(ArrowType::Float64),

            #[cfg(all(feature = "ndarray", feature = "chunked"))]
            Value::SuperNdArray(_) => Some(ArrowType::Float64),

            #[cfg(all(feature = "ndarray", feature = "chunked", feature = "views"))]
            Value::SuperNdArrayView(_) => Some(ArrowType::Float64),

            #[cfg(feature = "xarray")]
            Value::XArray(_) => Some(ArrowType::Float64),

            Value::BoxValue(bv) => bv.arrow_type(),
            Value::ArcValue(av) => av.arrow_type(),

            Value::Table(_) => None,

            #[cfg(feature = "views")]
            Value::TableView(_) => None,

            #[cfg(feature = "chunked")]
            Value::SuperTable(_) => None,

            #[cfg(all(feature = "chunked", feature = "views"))]
            Value::SuperTableView(_) => None,

            #[cfg(feature = "cube")]
            Value::Cube(_) => None,

            Value::VecValue(_) => None,

            Value::Tuple2(_)
            | Value::Tuple3(_)
            | Value::Tuple4(_)
            | Value::Tuple5(_)
            | Value::Tuple6(_) => None,

            Value::Custom(_) => None,
        }
    }

    /// Returns a zero-copy view over `[offset .. offset + length)` rows of this Value.
    ///
    /// For table and array types this returns the corresponding view variant.
    /// For scalars, returns a clone since they are dimensionless.
    /// For recursive wrappers, delegates to the inner value.
    /// For tuples, slices each element independently.
    #[cfg(feature = "views")]
    pub fn slice(&self, offset: usize, length: usize) -> Value {
        match self {
            #[cfg(feature = "scalar_type")]
            Value::Scalar(s) => Value::Scalar(s.clone()),

            Value::Table(t) => Value::TableView(Arc::new(t.slice(offset, length))),
            Value::TableView(tv) => Value::TableView(Arc::new(tv.from_self(offset, length))),

            Value::Array(a) => {
                Value::ArrayView(Arc::new(ArrayV::new((**a).clone(), offset, length)))
            }
            Value::ArrayView(av) => Value::ArrayView(Arc::new(av.slice(offset, length))),

            Value::FieldArray(fa) => {
                Value::ArrayView(Arc::new(ArrayV::new(fa.array.clone(), offset, length)))
            }

            #[cfg(feature = "chunked")]
            Value::SuperArray(sa) => Value::SuperArrayView(Arc::new(sa.slice(offset, length))),
            #[cfg(all(feature = "chunked", feature = "views"))]
            Value::SuperArrayView(sav) => {
                Value::SuperArrayView(Arc::new(sav.slice(offset, length)))
            }
            #[cfg(feature = "chunked")]
            Value::SuperTable(st) => Value::SuperTableView(Arc::new(st.view(offset, length))),
            #[cfg(all(feature = "chunked", feature = "views"))]
            Value::SuperTableView(stv) => {
                Value::SuperTableView(Arc::new(stv.slice(offset, length)))
            }

            #[cfg(feature = "matrix")]
            Value::Matrix(m) => Value::MatrixView(Arc::new(MatrixV::from_arc_matrix(
                m.clone(),
                offset,
                length,
            ))),
            #[cfg(all(feature = "matrix", feature = "views"))]
            Value::MatrixView(mv) => {
                Value::MatrixView(Arc::new(mv.from_self(offset, length)))
            }
            #[cfg(feature = "ndarray")]
            Value::NdArray(nd) => {
                assert!(
                    offset + length <= nd.shape()[0],
                    "Value::slice: window {}..{} out of bounds for axis 0 (size {})",
                    offset, offset + length, nd.shape()[0]
                );
                let mut window_shape = vec![length];
                window_shape.extend_from_slice(&nd.shape()[1..]);
                Value::NdArrayView(Arc::new(NdArrayV::new(
                    nd.as_ref().clone(),
                    offset * nd.strides()[0],
                    &window_shape,
                    nd.strides(),
                )))
            }
            #[cfg(all(feature = "ndarray", feature = "views"))]
            Value::NdArrayView(v) => {
                assert!(
                    offset + length <= v.shape()[0],
                    "Value::slice: window {}..{} out of bounds for axis 0 (size {})",
                    offset, offset + length, v.shape()[0]
                );
                let mut window_shape = vec![length];
                window_shape.extend_from_slice(&v.shape()[1..]);
                Value::NdArrayView(Arc::new(NdArrayV::new(
                    v.source.clone(),
                    v.offset + offset * v.strides()[0],
                    &window_shape,
                    v.strides(),
                )))
            }
            #[cfg(all(feature = "ndarray", feature = "chunked"))]
            Value::SuperNdArray(snd) => {
                Value::SuperNdArrayView(Arc::new(snd.slice(offset, length)))
            }
            #[cfg(all(feature = "ndarray", feature = "chunked", feature = "views"))]
            Value::SuperNdArrayView(v) => {
                Value::SuperNdArrayView(Arc::new(v.slice(offset, length)))
            }
            #[cfg(all(feature = "xarray", feature = "select"))]
            Value::XArray(xa) => {
                // An axis-0 window through select, which narrows the
                // leading axis coords alongside the data.
                let range = offset..offset + length;
                let dim0 = xa.dim_names()[0].to_string();
                Value::XArray(Arc::new(xa.select(&[(dim0.as_str(), &range)])))
            }
            #[cfg(all(feature = "xarray", not(feature = "select")))]
            Value::XArray(_) => unimplemented!("XArray slicing requires the select feature"),
            #[cfg(feature = "cube")]
            Value::Cube(_) => unimplemented!("Cube slicing"),

            Value::VecValue(v) => {
                let end = (offset + length).min(v.len());
                Value::VecValue(Arc::new(v[offset..end].to_vec()))
            }

            Value::BoxValue(bv) => bv.slice(offset, length),
            Value::ArcValue(av) => av.slice(offset, length),

            Value::Tuple2(t) => Value::Tuple2(Arc::new((
                t.0.slice(offset, length),
                t.1.slice(offset, length),
            ))),
            Value::Tuple3(t) => Value::Tuple3(Arc::new((
                t.0.slice(offset, length),
                t.1.slice(offset, length),
                t.2.slice(offset, length),
            ))),
            Value::Tuple4(t) => Value::Tuple4(Arc::new((
                t.0.slice(offset, length),
                t.1.slice(offset, length),
                t.2.slice(offset, length),
                t.3.slice(offset, length),
            ))),
            Value::Tuple5(t) => Value::Tuple5(Arc::new((
                t.0.slice(offset, length),
                t.1.slice(offset, length),
                t.2.slice(offset, length),
                t.3.slice(offset, length),
                t.4.slice(offset, length),
            ))),
            Value::Tuple6(t) => Value::Tuple6(Arc::new((
                t.0.slice(offset, length),
                t.1.slice(offset, length),
                t.2.slice(offset, length),
                t.3.slice(offset, length),
                t.4.slice(offset, length),
                t.5.slice(offset, length),
            ))),

            Value::Custom(_) => panic!("Slicing is not implemented for custom value types."),
        }
    }

    /// Returns how many piped data arguments a Value carries.
    ///
    /// Non-tuple Values represent a single argument and return 1.
    /// Tuple variants carry multiple arguments and return their width (2-6).
    pub fn arity(&self) -> usize {
        match self {
            Value::Tuple2(_) => 2,
            Value::Tuple3(_) => 3,
            Value::Tuple4(_) => 4,
            Value::Tuple5(_) => 5,
            Value::Tuple6(_) => 6,
            _ => 1,
        }
    }
}

// Also see typed accessors in ./conversions.rs and trait impls in ./impls.rs

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    #[cfg(feature = "scalar_type")]
    use crate::enums::error::MinarrowError;
    use crate::{
        Array, ArrayV, ArrowType, Field, FieldArray, IntegerArray, MaskedArray, NumericArray, Table,
    };

    fn seq_array(n: usize) -> Array {
        let mut arr = IntegerArray::<i64>::default();
        for i in 0..n {
            arr.push(i as i64);
        }
        Array::NumericArray(NumericArray::Int64(Arc::new(arr)))
    }

    #[test]
    fn fields_of_a_table_are_its_schema() {
        let table = Table::new(
            "t".to_string(),
            Some(vec![
                FieldArray::from_arr("a", seq_array(3)),
                FieldArray::from_arr("b", seq_array(3)),
            ]),
        );
        let fields = Value::Table(Arc::new(table)).fields().expect("a table has fields");
        let names: Vec<&str> = fields.iter().map(|field| field.name.as_str()).collect();
        assert_eq!(names, vec!["a", "b"]);
    }

    #[test]
    fn fields_of_a_field_array_are_its_own_field() {
        let value = Value::FieldArray(Arc::new(FieldArray::from_arr("amount", seq_array(3))));
        let fields = value.fields().expect("a field array has a field");
        assert_eq!(fields.len(), 1);
        assert_eq!(fields[0].name, "amount");
    }

    #[test]
    fn an_unnamed_array_has_one_unnamed_field_of_its_type() {
        let fields = Value::Array(Arc::new(seq_array(3))).fields().expect("an array has a field");
        assert_eq!(fields.len(), 1);
        assert!(fields[0].name.starts_with("UnnamedField"), "{}", fields[0].name);
        assert_eq!(fields[0].dtype, ArrowType::Int64);
    }

    #[test]
    fn a_list_has_no_fields() {
        assert!(Value::VecValue(Arc::new(Vec::new())).fields().is_none());
    }

    #[test]
    fn arrow_type_of_an_array_and_a_field_array_is_their_element_type() {
        assert_eq!(Value::Array(Arc::new(seq_array(3))).arrow_type(), Some(ArrowType::Int64));
        let column = FieldArray::from_arr("amount", seq_array(3));
        assert_eq!(Value::FieldArray(Arc::new(column)).arrow_type(), Some(ArrowType::Int64));
    }

    #[cfg(feature = "views")]
    #[test]
    fn arrow_type_of_an_array_view_is_its_element_type() {
        let view = ArrayV::new(seq_array(10), 2, 5);
        assert_eq!(Value::ArrayView(Arc::new(view)).arrow_type(), Some(ArrowType::Int64));
    }

    #[test]
    fn arrow_type_of_a_wrapped_value_is_the_inner_type() {
        let inner = Value::Array(Arc::new(seq_array(3)));
        assert_eq!(Value::BoxValue(Box::new(inner)).arrow_type(), Some(ArrowType::Int64));
    }

    #[test]
    fn arrow_type_of_a_table_is_none() {
        let table = Table::new(
            "t".to_string(),
            Some(vec![FieldArray::from_arr("a", seq_array(3))]),
        );
        assert_eq!(Value::Table(Arc::new(table)).arrow_type(), None);
    }

    /// `len` counts the rows a view covers, so callers can pass the count
    /// straight to `slice`.
    #[cfg(feature = "views")]
    #[test]
    fn len_of_an_array_view_counts_the_window() {
        let view = ArrayV::new(seq_array(100), 30, 10);
        let value = Value::ArrayView(Arc::new(view));

        assert_eq!(value.len(), 10, "the window, not the backing array");
    }

    /// The two view variants agree, so an operator sizing its work from
    /// `len` behaves the same whichever shape it was handed.
    #[cfg(feature = "views")]
    #[test]
    fn len_agrees_across_the_view_variants() {
        let array = Value::ArrayView(Arc::new(ArrayV::new(seq_array(100), 30, 10)));

        let mut table = Table::new("t".to_string(), None);
        table.add_col(FieldArray::new(
            Field::new("v", ArrowType::Int64, false, None),
            seq_array(100),
        ));
        let table = Value::Table(Arc::new(table)).slice(30, 10);

        assert_eq!(array.len(), table.len());
    }

    /// `len` bounds a `slice` on the same value. The two are read together
    /// wherever work is split into row ranges, so a `len` drawn from the
    /// backing array would run a window past its own end.
    #[cfg(feature = "views")]
    #[test]
    fn len_bounds_a_slice_of_the_same_value() {
        let value = Value::ArrayView(Arc::new(ArrayV::new(seq_array(100), 30, 10)));

        let whole = value.slice(0, value.len());
        assert_eq!(whole.len(), 10);
    }

    #[cfg(feature = "views")]
    fn two_column_table() -> Table {
        Table::new(
            "t".to_string(),
            Some(vec![
                FieldArray::from_arr("a", seq_array(10)),
                FieldArray::from_arr("b", seq_array(10)),
            ]),
        )
    }

    #[cfg(feature = "views")]
    #[test]
    fn one_column_table_views_convert_to_array_views_without_copying() {
        let table = two_column_table();
        let one_column = Table::new("t".to_string(), Some(vec![table.cols[1].clone()]));
        let window = Value::Table(Arc::new(one_column)).slice(2, 5);

        let view = ArrayV::try_from(window).expect("one-column views convert");
        assert_eq!((view.offset, view.len()), (2, 5));
        // Shares the parent's buffer.
        assert!(view.array.ptr_eq(&table.cols[1].array));
    }

    #[cfg(all(feature = "views", feature = "select"))]
    #[test]
    fn one_active_column_of_a_wider_table_view_converts_without_copying() {
        use crate::traits::selection::ColumnSelection;

        let table = two_column_table();
        let projected = table.slice(2, 5).c(&["b"]);

        let view = ArrayV::try_from(Value::TableView(Arc::new(projected))).unwrap();
        assert_eq!((view.offset, view.len()), (2, 5));
        assert!(view.array.ptr_eq(&table.cols[1].array));
    }

    #[cfg(feature = "views")]
    #[test]
    fn wrapped_views_convert_through_the_same_paths() {
        let table = two_column_table();
        let one_column = Table::new("t".to_string(), Some(vec![table.cols[1].clone()]));
        let table_window = Value::Table(Arc::new(one_column)).slice(2, 5);
        let array_window = Value::ArrayView(Arc::new(ArrayV::new(table.cols[0].array.clone(), 3, 4)));

        for (value, parent, window) in [
            (table_window, &table.cols[1].array, (2, 5)),
            (array_window, &table.cols[0].array, (3, 4)),
        ] {
            for wrapped in [
                Value::BoxValue(Box::new(value.clone())),
                Value::ArcValue(Arc::new(value.clone())),
            ] {
                let view = ArrayV::try_from(wrapped).expect("wrapped views convert");
                assert_eq!((view.offset, view.len()), window);
                assert!(view.array.ptr_eq(parent));
            }
        }
    }

    #[cfg(feature = "views")]
    #[test]
    fn table_views_with_several_columns_do_not_convert() {
        let window = Value::Table(Arc::new(two_column_table())).slice(2, 5);
        assert!(ArrayV::try_from(window).is_err());
    }

    #[cfg(all(feature = "matrix", feature = "views"))]
    mod matrix_view_variant {
        use std::sync::Arc;

        use super::Value;
        use crate::enums::shape_dim::ShapeDim;
        use crate::traits::shape::Shape;
        use crate::{Matrix, MatrixV, mat};

        /// A 5-row, 2-column matrix encoding values `row + 10 * col`.
        fn sample() -> Matrix {
            mat![
                [0.0, 1.0, 2.0, 3.0, 4.0],
                [10.0, 11.0, 12.0, 13.0, 14.0]
            ]
        }

        ///`len` reports row count on both matrix arms, matching the slice window axis. 
        /// Element count would be 10 in this case.
        #[test]
        fn len_counts_rows_on_both_matrix_arms() {
            let owned = Value::Matrix(Arc::new(sample()));
            assert_eq!(owned.len(), 5);

            let windowed = owned.slice(1, 3);
            assert_eq!(windowed.len(), 3);
        }

        #[test]
        fn slicing_a_matrix_shares_the_backing_allocation() {
            let backing = Arc::new(sample());
            let value = Value::Matrix(backing.clone());

            let Value::MatrixView(view) = value.slice(1, 3) else {
                panic!("Expected Value::MatrixView");
            };
            assert!(
                Arc::ptr_eq(&backing, &view.matrix),
                "slicing a Matrix must not copy its buffer"
            );
            assert_eq!(view.offset, 1);
            assert_eq!(view.col(0), &[1.0, 2.0, 3.0]);
        }

        #[test]
        fn slicing_a_matrix_view_rewindows_against_the_same_backing() {
            let backing = Arc::new(sample());
            let value = Value::Matrix(backing.clone()).slice(1, 4);

            let Value::MatrixView(view) = value.slice(1, 2) else {
                panic!("Expected Value::MatrixView");
            };
            assert!(Arc::ptr_eq(&backing, &view.matrix));
            assert_eq!(view.offset, 2);
            assert_eq!(view.col(1), &[12.0, 13.0]);
        }

        #[test]
        fn shape_and_equality_read_the_window() {
            let value = Value::Matrix(Arc::new(sample())).slice(1, 3);
            assert_eq!(value.shape(), ShapeDim::Rank2 { rows: 3, cols: 2 });

            let same = Value::Matrix(Arc::new(sample())).slice(1, 3);
            assert_eq!(value, same);
            assert_ne!(value, Value::Matrix(Arc::new(sample())).slice(0, 3));
        }

        #[test]
        fn round_trips_through_from_and_try_from() {
            let view = MatrixV::from_matrix(sample(), 1, 3);
            let value = Value::from(view.clone());
            assert_eq!(MatrixV::try_from(value).unwrap(), view);

            // An owned matrix converts as a full-row window.
            let whole = MatrixV::try_from(Value::Matrix(Arc::new(sample()))).unwrap();
            assert_eq!(whole.n_rows(), 5);
            assert!(whole.spans_backing());
        }

        #[test]
        fn try_from_reports_a_type_mismatch() {
            let tuple = Value::Tuple2(Arc::new((
                Value::Matrix(Arc::new(sample())),
                Value::Matrix(Arc::new(sample())),
            )));
            assert!(MatrixV::try_from(tuple).is_err());

            let view = Value::Matrix(Arc::new(sample())).slice(1, 3);
            assert!(view.try_matv().is_ok());
            assert!(Value::Matrix(Arc::new(sample())).try_matv().is_err());
        }

        #[test]
        fn converting_to_a_matrix_materialises_the_window() {
            let value = Value::Matrix(Arc::new(sample())).slice(1, 3);
            let materialised = Matrix::try_from(value).unwrap();
            assert_eq!(materialised.n_rows, 3);
            assert_eq!(materialised.col(0), &[1.0, 2.0, 3.0]);
            assert_eq!(materialised.col(1), &[11.0, 12.0, 13.0]);
        }

        #[test]
        fn converting_to_a_table_carries_the_windowed_rows() {
            use crate::Table;

            let value = Value::Matrix(Arc::new(sample())).slice(2, 2);
            let table = Table::try_from(value).unwrap();
            assert_eq!(table.n_rows, 2);
            assert_eq!(table.n_cols(), 2);
        }
    }

    /// Decimal arrays flow through Value::Array and Value::ArrayView
    /// correctly. The Value enum wraps Arc<Array>, so decimal support is
    /// inherited from the Array and NumericArray enums.
    #[cfg(feature = "decimal")]
    mod decimal_value_tests {
        use super::*;

        fn decimal_array(n: usize) -> Array {
            let vals: Vec<i32> = (0..n as i32).map(|i| i * 100).collect();
            Array::from_decimal32(crate::DecimalArray::from_slice(&vals, 10, 2))
        }

        #[test]
        fn decimal_len_counts_correctly() {
            let value = Value::Array(Arc::new(decimal_array(5)));
            assert_eq!(value.len(), 5);
        }

        #[cfg(feature = "views")]
        #[test]
        fn decimal_slice_returns_array_view() {
            let value = Value::Array(Arc::new(decimal_array(10)));
            let sliced = value.slice(3, 4);

            if let Value::ArrayView(av) = &sliced {
                assert_eq!(av.len(), 4);
                assert_eq!(av.offset, 3);
            } else {
                panic!("Expected Value::ArrayView");
            }
            assert_eq!(sliced.len(), 4);
        }

        #[cfg(feature = "views")]
        #[test]
        fn decimal_view_re_slices() {
            let value = Value::Array(Arc::new(decimal_array(10)));
            let view = value.slice(2, 6);
            let sub = view.slice(1, 3);
            assert_eq!(sub.len(), 3);
        }

        #[test]
        fn decimal_round_trips_through_value() {
            let arr = decimal_array(3);
            let value = Value::Array(Arc::new(arr.clone()));
            let extracted = Array::try_from(value).unwrap();
            assert_eq!(extracted, arr);
        }
    }

    #[cfg(feature = "scalar_type")]
    fn one_cell_table(value: i64) -> Table {
        Table::new("t", Some(vec![FieldArray::from_arr("v", int_array(&[value]))]))
    }

    #[cfg(feature = "scalar_type")]
    fn int_array(values: &[i64]) -> Array {
        Array::from_int64(IntegerArray::<i64>::from_slice(values))
    }

    #[cfg(feature = "scalar_type")]
    #[test]
    fn single_cell_values_convert_to_scalars() {
        let cases = vec![
            Value::Scalar(Scalar::Int64(1)),
            Value::Array(Arc::new(int_array(&[1]))),
            Value::FieldArray(Arc::new(FieldArray::from_arr("v", int_array(&[1])))),
            Value::Table(Arc::new(one_cell_table(1))),
            Value::BoxValue(Box::new(Value::Array(Arc::new(int_array(&[1]))))),
            Value::ArcValue(Arc::new(Value::Table(Arc::new(one_cell_table(1))))),
        ];
        for value in cases {
            assert_eq!(Scalar::try_from(value).unwrap(), Scalar::Int64(1));
        }
    }

    #[cfg(all(feature = "scalar_type", feature = "views"))]
    #[test]
    fn single_cell_views_convert_to_scalars() {
        let array_view = Value::ArrayView(Arc::new(ArrayV::new(int_array(&[0, 1]), 1, 1)));
        let table_view = Value::TableView(Arc::new(one_cell_table(1).slice(0, 1)));
        assert_eq!(Scalar::try_from(array_view).unwrap(), Scalar::Int64(1));
        assert_eq!(Scalar::try_from(table_view).unwrap(), Scalar::Int64(1));
    }

    #[cfg(all(feature = "scalar_type", feature = "chunked"))]
    #[test]
    fn single_cell_chunked_values_convert_to_scalars() {
        let super_array = Value::SuperArray(Arc::new(SuperArray::from_arrays(vec![int_array(&[1])])));
        let super_table = Value::SuperTable(Arc::new(SuperTable::from_batches(
            vec![Arc::new(one_cell_table(1))],
            None,
        )));
        assert_eq!(Scalar::try_from(super_array).unwrap(), Scalar::Int64(1));
        assert_eq!(Scalar::try_from(super_table).unwrap(), Scalar::Int64(1));
    }

    #[cfg(all(feature = "scalar_type", feature = "chunked", feature = "views"))]
    #[test]
    fn single_cell_chunked_views_convert_to_scalars() {
        let chunked = SuperArray::from_arrays(vec![int_array(&[0]), int_array(&[1])]);
        let super_array_view = Value::SuperArrayView(Arc::new(chunked.slice(1, 1)));
        let batches = vec![Arc::new(one_cell_table(0)), Arc::new(one_cell_table(1))];
        let super_table_view =
            Value::SuperTableView(Arc::new(SuperTable::from_batches(batches, None).view(1, 1)));
        assert_eq!(Scalar::try_from(super_array_view).unwrap(), Scalar::Int64(1));
        assert_eq!(Scalar::try_from(super_table_view).unwrap(), Scalar::Int64(1));
    }

    #[cfg(all(
        feature = "scalar_type",
        feature = "matrix",
        feature = "xarray",
        feature = "cube"
    ))]
    #[test]
    fn single_cell_numeric_containers_convert_to_scalars() {
        let matrix = Value::Matrix(Arc::new(Matrix::fill(1, 1, 1.0, None::<String>)));
        let ndarray = Value::NdArray(Arc::new(NdArray::from_slice(&[1.0], &[1])));
        let xarray = Value::XArray(Arc::new(XArray::new(
            NdArray::from_slice(&[1.0], &[1]),
            &["time"],
        )));
        assert_eq!(Scalar::try_from(matrix).unwrap(), Scalar::Float64(1.0));
        assert_eq!(Scalar::try_from(ndarray).unwrap(), Scalar::Float64(1.0));
        assert_eq!(Scalar::try_from(xarray).unwrap(), Scalar::Float64(1.0));

        let cube = Cube::from_tables(vec![one_cell_table(1)], "c".to_string(), None);
        assert_eq!(Scalar::try_from(Value::Cube(Arc::new(cube))).unwrap(), Scalar::Int64(1));
    }

    #[cfg(all(
        feature = "scalar_type",
        feature = "matrix",
        feature = "ndarray",
        feature = "chunked",
        feature = "views"
    ))]
    #[test]
    fn single_cell_numeric_views_convert_to_scalars() {
        let matrix = Matrix::fill(2, 1, 1.0, None::<String>);
        let matrix_view = Value::MatrixView(Arc::new(MatrixV::from_matrix(matrix, 1, 1)));
        let ndarray = NdArray::from_slice(&[1.0], &[1]);
        let ndarray_view = Value::NdArrayView(Arc::new(NdArrayV::from_ndarray(ndarray)));
        let batches = vec![NdArray::from_slice(&[0.0], &[1]), NdArray::from_slice(&[1.0], &[1])];
        let chunked = SuperNdArray::from_batches(batches, "s");
        let super_ndarray_view = Value::SuperNdArrayView(Arc::new(chunked.slice(1, 1)));
        let super_ndarray = Value::SuperNdArray(Arc::new(SuperNdArray::from_batches(
            vec![NdArray::from_slice(&[1.0], &[1])],
            "s",
        )));
        for value in [matrix_view, ndarray_view, super_ndarray, super_ndarray_view] {
            assert_eq!(Scalar::try_from(value).unwrap(), Scalar::Float64(1.0));
        }
    }

    #[cfg(feature = "scalar_type")]
    #[test]
    fn several_cell_values_fail_to_convert() {
        let cases = vec![
            Value::Array(Arc::new(int_array(&[1, 2]))),
            Value::Table(Arc::new(Table::new(
                "t",
                Some(vec![FieldArray::from_arr("v", int_array(&[1, 2]))]),
            ))),
            Value::BoxValue(Box::new(Value::Array(Arc::new(int_array(&[])))))
        ];
        for value in cases {
            assert!(matches!(Scalar::try_from(value), Err(MinarrowError::TypeError { .. })));
        }
    }

    #[cfg(feature = "scalar_type")]
    #[test]
    fn other_variants_fail_to_convert() {
        let value = Value::VecValue(Arc::new(vec![Value::Scalar(Scalar::Int64(1))]));
        let Err(MinarrowError::TypeError { message, .. }) = Scalar::try_from(value) else {
            panic!("a vector of values does not convert to a scalar");
        };
        assert_eq!(message.as_deref(), Some("Value::VecValue does not convert to Scalar"));
    }
}
