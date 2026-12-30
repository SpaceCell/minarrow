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

//! Embedded Python runtime for Minarrow data.
//!
//! [`PyLiquid`] initialises CPython once and keeps it available for calls from a
//! Rust application. A Minarrow [`Table`] or [`Array`] is exposed to Python as
//! the corresponding native `minarrow` object, and the returned Python value is
//! converted to a Minarrow [`Value`].
//!
//! Columnar values cross the boundary through the Arrow C Data Interface.
//! Aligned numeric buffers with no null mask are taken over by pointer with no
//! copy. String offsets, null masks, and buffers that are not 64-byte aligned
//! are copied into Minarrow-owned memory during import.
//!
//! ## Memory and lifetime
//!
//! A returned value is consumed while it is still alive inside the closure. The
//! exported Arrow array records an owning reference to its buffers in the Arrow
//! `private_data` field, and the imported Minarrow value holds that array, so
//! the Minarrow value owns the buffers. They sit on the producing library's C
//! or Rust heap, not the Python object heap, so Python garbage collection and
//! destruction of the source object do not free them. They are freed once, when
//! the Minarrow value drops and the Arrow release callback runs.
//!
//! PyArrow and Polars back these buffers with C++ or Rust memory and release
//! them without the interpreter, so a Minarrow value can be read and dropped
//! from any thread regardless of Python activity.
//!
//! ## Supported return values
//!
//! Python values are mapped as follows:
//!
//! - `None`, `bool`, `int`, `float` and `str` become [`Value::Scalar`].
//! - A single Arrow array becomes [`Value::Array`]. This covers `minarrow.Array`,
//!   a bare `__arrow_c_array__` object, and an Arrow C stream whose schema is not
//!   a struct, such as a Series or chunked column.
//! - A table becomes [`Value::Table`]. This covers `minarrow.Table` and an Arrow C
//!   stream whose schema is a struct, such as a RecordBatch or DataFrame.
//! - `minarrow.ChunkedTable` becomes [`Value::SuperTable`].
//! - `minarrow.ChunkedArray` becomes [`Value::SuperArray`].
//! - `minarrow.NdArray` and compatible DLPack producers without an Arrow interface,
//!   such as a PyTorch tensor or NumPy `ndarray`, become `Value::NdArray`
//!   under the `ndarray` feature. `Value` pins its tensors to f64, so f32
//!   tensors upcast on the way in.
//! - Lists become [`Value::VecValue`] and are classified recursively.
//! - Tuples of two to six elements become the corresponding fixed-arity tuple
//!   variant and are classified recursively.
//!
//! An empty tuple becomes `Scalar::Null`, and a one-element tuple is unwrapped.
//! Tuples longer than six elements become [`Value::VecValue`].
//!
//! ## Linking
//!
//! Enable the `embed` feature when embedding Python in a Rust executable. This
//! mode links against `libpython` and must not be combined with
//! `extension-module`, which builds a module intended to be loaded by an
//! existing Python interpreter.

use std::ffi::CStr;
use std::sync::Arc;
use std::sync::Once;

use minarrow::ffi::arrow_c_ffi::{ArrowArrayStream, ArrowSchema};
#[cfg(feature = "ndarray")]
use minarrow::{NdArray, Vec64};
use minarrow::{Array, ArrayV, FieldArray, Scalar, SuperArray, SuperTable, Table, TableV, Value};
#[cfg(feature = "ndarray")]
use minarrow_pyo3::ffi::dlpack::import_dlpack;
use minarrow_pyo3::ffi::to_rust;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyList, PyTuple};

use crate::array::{PyArray, PyArrayInner};
use crate::chunked_array::PyChunkedArray;
use crate::chunked_table::PyChunkedTable;
#[cfg(feature = "ndarray")]
use crate::ndarray::{PyNdArray, PyNdArrayInner};
use crate::table::{PyTable, PyTableInner};

/// Resident embedded-Python runtime.
///
/// Call [`Self::start`] once during application initialisation. Modules required
/// by repeated operations can be loaded with [`Self::preimport`], and Python
/// operations are executed through [`Self::with_python`].
pub struct PyLiquid {
    /// Imported modules retained for the lifetime of the runtime.
    modules: Vec<Py<PyModule>>,
}

impl PyLiquid {
    /// Initialises CPython and registers the built-in `minarrow` module.
    ///
    /// Interpreter initialisation occurs once per process. Subsequent calls
    /// return another handle to the existing interpreter.
    pub fn start() -> Self {
        static INIT: Once = Once::new();

        INIT.call_once(|| {
            crate::append_minarrow_to_inittab();
            pyo3::Python::initialize();
        });

        PyLiquid {
            modules: Vec::new(),
        }
    }

    /// Imports modules and retains them for subsequent Python calls.
    ///
    /// Import failures are returned immediately. The runtime is returned to
    /// allow chained initialisation.
    pub fn preimport<I, S>(mut self, names: I) -> PyResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        Python::attach(|py| -> PyResult<()> {
            for name in names {
                let module = py.import(name.as_ref())?;
                self.modules.push(module.unbind());
            }
            Ok(())
        })?;

        Ok(self)
    }

    /// Passes `data` to Python, executes `f` under the GIL and converts the
    /// returned object to a Minarrow [`Value`].
    ///
    /// The closure receives the Python token and a native `minarrow` object.
    /// Returned columnar data is imported through the Arrow C Data Interface.
    /// Buffers are copied into aligned Minarrow storage where required.
    pub fn with_python<D, F>(&self, data: &D, f: F) -> PyResult<Value>
    where
        D: PyInput,
        F: for<'py> FnOnce(Python<'py>, Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>>,
    {
        Python::attach(|py| {
            let obj = data.to_python(py)?;
            let out = f(py, obj)?;
            classify(py, &out)
        })
    }
}

/// Converts a Minarrow value into its native Python representation.
pub trait PyInput {
    /// Creates the Python object passed to [`PyLiquid::with_python`].
    fn to_python<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>>;
}

impl PyInput for Table {
    fn to_python<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let obj = PyTable(PyTableInner::from(self.clone()));
        Ok(Bound::new(py, obj)?.into_any())
    }
}

impl PyInput for Array {
    fn to_python<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let obj = PyArray(PyArrayInner::from(self.clone()));
        Ok(Bound::new(py, obj)?.into_any())
    }
}

#[cfg(feature = "ndarray")]
impl PyInput for NdArray<f64> {
    fn to_python<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let obj = PyNdArray(PyNdArrayInner::from(self.clone()));
        Ok(Bound::new(py, obj)?.into_any())
    }
}

impl PyInput for FieldArray {
    fn to_python<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.array.clone().to_python(py)
    }
}

impl PyInput for TableV {
    fn to_python<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let obj = PyTable(PyTableInner::from(self.clone()));
        Ok(Bound::new(py, obj)?.into_any())
    }
}

impl PyInput for ArrayV {
    fn to_python<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let obj = PyArray(PyArrayInner::from(self.clone()));
        Ok(Bound::new(py, obj)?.into_any())
    }
}

impl PyInput for SuperTable {
    fn to_python<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let obj = PyChunkedTable(Arc::new(self.clone()), None);
        Ok(Bound::new(py, obj)?.into_any())
    }
}

impl PyInput for SuperArray {
    fn to_python<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let obj = PyChunkedArray(Arc::new(self.clone()));
        Ok(Bound::new(py, obj)?.into_any())
    }
}

impl PyInput for Scalar {
    fn to_python<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        use pyo3::IntoPyObject;
        match self {
            Scalar::Null => Ok(py.None().into_bound(py)),
            Scalar::Boolean(v) => Ok(PyBool::new(py, *v).to_owned().into_any()),
            #[cfg(feature = "extended_numeric_types")]
            Scalar::Int8(v) => Ok(v.into_pyobject(py)?.into_any()),
            #[cfg(feature = "extended_numeric_types")]
            Scalar::Int16(v) => Ok(v.into_pyobject(py)?.into_any()),
            Scalar::Int32(v) => Ok(v.into_pyobject(py)?.into_any()),
            Scalar::Int64(v) => Ok(v.into_pyobject(py)?.into_any()),
            #[cfg(feature = "extended_numeric_types")]
            Scalar::UInt8(v) => Ok(v.into_pyobject(py)?.into_any()),
            #[cfg(feature = "extended_numeric_types")]
            Scalar::UInt16(v) => Ok(v.into_pyobject(py)?.into_any()),
            Scalar::UInt32(v) => Ok(v.into_pyobject(py)?.into_any()),
            Scalar::UInt64(v) => Ok(v.into_pyobject(py)?.into_any()),
            Scalar::Float32(v) => Ok(v.into_pyobject(py)?.into_any()),
            Scalar::Float64(v) => Ok(v.into_pyobject(py)?.into_any()),
            #[cfg(feature = "decimal")]
            Scalar::Decimal32(v, _precision, scale) => {
                decimal_to_python(py, *v as i128, *scale)
            }
            #[cfg(feature = "decimal")]
            Scalar::Decimal64(v, _precision, scale) => {
                decimal_to_python(py, *v as i128, *scale)
            }
            #[cfg(feature = "decimal")]
            Scalar::Decimal128(v, _precision, scale) => {
                decimal_to_python(py, *v, *scale)
            }
            Scalar::String32(v) => Ok(v.into_pyobject(py)?.into_any()),
            #[cfg(feature = "large_string")]
            Scalar::String64(v) => Ok(v.into_pyobject(py)?.into_any()),
            #[cfg(feature = "datetime")]
            Scalar::Datetime32(v) => Ok(v.into_pyobject(py)?.into_any()),
            #[cfg(feature = "datetime")]
            Scalar::Datetime64(v) => Ok(v.into_pyobject(py)?.into_any()),
            #[cfg(feature = "datetime")]
            Scalar::Interval => Ok(py.None().into_bound(py)),
        }
    }
}

impl PyInput for Value {
    fn to_python<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self {
            Value::Scalar(s) => s.to_python(py),
            Value::Array(a) => a.as_ref().to_python(py),
            Value::ArrayView(av) => av.as_ref().to_python(py),
            Value::FieldArray(fa) => fa.as_ref().to_python(py),
            Value::Table(t) => t.as_ref().to_python(py),
            Value::TableView(tv) => tv.as_ref().to_python(py),
            Value::SuperArray(sa) => sa.as_ref().to_python(py),
            Value::SuperArrayView(_) => Ok(py.None().into_bound(py)), // unimplemented
            Value::SuperTable(st) => st.as_ref().to_python(py),
            Value::SuperTableView(_) => Ok(py.None().into_bound(py)), // unimplemented
            #[cfg(feature = "matrix")]
            Value::Matrix(m) => {
                let obj = crate::matrix::PyMatrix(m.clone());
                Ok(Bound::new(py, obj)?.into_any())
            }
            #[cfg(feature = "matrix")]
            Value::MatrixView(_) => Ok(py.None().into_bound(py)), // unimplemented
            #[cfg(feature = "ndarray")]
            Value::NdArray(nd) => nd.as_ref().to_python(py),
            #[cfg(feature = "ndarray")]
            Value::NdArrayView(ndv) => ndv.to_ndarray().to_python(py),
            #[cfg(feature = "ndarray")]
            Value::SuperNdArray(_) => Ok(py.None().into_bound(py)), // unimplemented
            #[cfg(feature = "ndarray")]
            Value::SuperNdArrayView(_) => Ok(py.None().into_bound(py)), // unimplemented
            #[cfg(feature = "ndarray")]
            Value::XArray(xa) => {
                let obj = crate::xarray::PyXArray(crate::xarray::PyXArrayInner::F64(xa.clone()));
                Ok(Bound::new(py, obj)?.into_any())
            }
            #[cfg(feature = "cube")]
            Value::Cube(c) => {
                let obj = crate::cube::PyCube(c.clone());
                Ok(Bound::new(py, obj)?.into_any())
            }
            Value::VecValue(items) => {
                let list = PyList::new(py, items.iter().map(|v| v.to_python(py)).collect::<PyResult<Vec<_>>>()?)?;
                Ok(list.into_any())
            }
            Value::BoxValue(inner) => inner.to_python(py),
            Value::ArcValue(inner) => inner.as_ref().to_python(py),
            Value::Tuple2(t) => {
                let elements = vec![t.0.to_python(py)?, t.1.to_python(py)?];
                Ok(PyTuple::new(py, elements)?.into_any())
            }
            Value::Tuple3(t) => {
                let elements = vec![t.0.to_python(py)?, t.1.to_python(py)?, t.2.to_python(py)?];
                Ok(PyTuple::new(py, elements)?.into_any())
            }
            Value::Tuple4(t) => {
                let elements = vec![t.0.to_python(py)?, t.1.to_python(py)?, t.2.to_python(py)?, t.3.to_python(py)?];
                Ok(PyTuple::new(py, elements)?.into_any())
            }
            Value::Tuple5(t) => {
                let elements = vec![t.0.to_python(py)?, t.1.to_python(py)?, t.2.to_python(py)?, t.3.to_python(py)?, t.4.to_python(py)?];
                Ok(PyTuple::new(py, elements)?.into_any())
            }
            Value::Tuple6(t) => {
                let elements = vec![t.0.to_python(py)?, t.1.to_python(py)?, t.2.to_python(py)?, t.3.to_python(py)?, t.4.to_python(py)?, t.5.to_python(py)?];
                Ok(PyTuple::new(py, elements)?.into_any())
            }
            Value::Custom(_) => Ok(py.None().into_bound(py)),
        }
    }
}

/// Converts an unscaled decimal integer to a Python `decimal.Decimal`.
///
/// This is only for the string display it does not end up widening the underlying type
#[cfg(feature = "decimal")]
fn decimal_to_python<'py>(
    py: Python<'py>,
    unscaled: i128,
    scale: i8,
) -> PyResult<Bound<'py, PyAny>> {
    let decimal_mod = py.import("decimal")?;
    let text = if scale <= 0 {
        let multiplier = 10i128.pow((-scale) as u32);
        format!("{}", unscaled * multiplier)
    } else {
        let divisor = 10i128.pow(scale as u32);
        let whole = unscaled / divisor;
        let frac = (unscaled % divisor).unsigned_abs();
        format!("{whole}.{frac:0>width$}", width = scale as usize)
    };
    decimal_mod.call_method1("Decimal", (text,))
}

/// Converts a supported Python object to a Minarrow [`Value`].
///
/// Lists and tuples are processed recursively. Arrow-compatible objects are
/// imported through their C Data Interface methods.
fn classify(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Value> {
    if obj.is_none() {
        return Ok(Value::Scalar(Scalar::Null));
    }

    // Python bool is a subclass of int, so it must be checked first.
    if obj.is_instance_of::<PyBool>() {
        return Ok(Value::Scalar(Scalar::Boolean(obj.extract()?)));
    }

    if let Ok(v) = obj.extract::<i64>() {
        return Ok(Value::Scalar(Scalar::Int64(v)));
    }

    if let Ok(v) = obj.extract::<f64>() {
        return Ok(Value::Scalar(Scalar::Float64(v)));
    }

    if let Ok(s) = obj.extract::<String>() {
        return Ok(Value::Scalar(Scalar::String32(s)));
    }

    // Check Minarrow classes before testing the generic Arrow interfaces so the
    // exact container variant is retained.
    if obj.cast::<PyArray>().is_ok() {
        return Ok(Value::Array(Arc::new(to_rust::array_to_rust(obj)?.array)));
    }

    if obj.cast::<PyChunkedTable>().is_ok() {
        return Ok(Value::SuperTable(Arc::new(to_rust::table_to_rust(obj)?)));
    }

    if obj.cast::<PyChunkedArray>().is_ok() {
        return Ok(Value::SuperArray(Arc::new(to_rust::chunked_array_to_rust(
            obj,
        )?)));
    }

    if obj.cast::<PyTable>().is_ok() {
        return Ok(Value::Table(Arc::new(to_rust::record_batch_to_rust(obj)?)));
    }

    // Objects from other Arrow-compatible libraries (polars, pandas, pyarrow,
    // duckdb). A stream with a struct schema is a table, a non-struct stream is a
    // column, and a bare array is a single column. A RecordBatch exposes itself
    // as a struct array through `__arrow_c_array__`, so it is routed by its stream
    // rather than that struct, which Minarrow does not import as a flat array.
    if obj.hasattr("__arrow_c_stream__")? {
        if stream_schema_is_struct(obj)? {
            return Ok(Value::Table(Arc::new(to_rust::record_batch_to_rust(obj)?)));
        }
        return Ok(Value::Array(Arc::new(to_rust::array_to_rust(obj)?.array)));
    }

    if obj.hasattr("__arrow_c_array__")? {
        return Ok(Value::Array(Arc::new(to_rust::array_to_rust(obj)?.array)));
    }

    // Tensors from compatible DLPack producers, including `minarrow.NdArray`,
    // PyTorch tensors, and NumPy arrays. `Value` pins its tensors to f64, so
    // f32 data upcasts.
    #[cfg(feature = "ndarray")]
    if obj.cast::<PyNdArray>().is_ok() || obj.hasattr("__dlpack__")? {
        return match import_dlpack(py, obj)? {
            PyNdArrayInner::F64(a) => Ok(Value::NdArray(a)),
            PyNdArrayInner::F64View(v) => {
                Ok(Value::NdArray(Arc::new(v.to_ndarray())))
            }
            PyNdArrayInner::F32(a) => {
                let flat: Vec64<f64> = (&*a).into_iter().map(|v| v as f64).collect();
                Ok(Value::NdArray(Arc::new(NdArray::from_slice(&flat, a.shape()))))
            }
            PyNdArrayInner::F32View(v) => {
                let flat: Vec64<f64> = (&*v).into_iter().map(|value| value as f64).collect();
                Ok(Value::NdArray(Arc::new(NdArray::from_slice(
                    &flat,
                    v.shape(),
                ))))
            }
        };
    }

    if let Ok(list) = obj.cast::<PyList>() {
        let mut items = Vec::with_capacity(list.len());

        for item in list.iter() {
            items.push(classify(py, &item)?);
        }

        return Ok(Value::VecValue(Arc::new(items)));
    }

    if let Ok(tuple) = obj.cast::<PyTuple>() {
        return classify_tuple(py, tuple);
    }

    Err(PyTypeError::new_err(
        "with_python: unsupported Python return type",
    ))
}

/// Reports whether an object's Arrow C stream carries a struct schema, which
/// marks a table rather than a single column. The stream is peeked for its
/// schema only and released without reading any data.
fn stream_schema_is_struct(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    let capsule = obj.call_method1("__arrow_c_stream__", (obj.py().None(),))?;
    let stream_ptr = unsafe {
        pyo3::ffi::PyCapsule_GetPointer(capsule.as_ptr(), c"arrow_array_stream".as_ptr())
    } as *mut ArrowArrayStream;
    if stream_ptr.is_null() {
        let _ = PyErr::take(obj.py());
        return Err(PyTypeError::new_err("invalid arrow_array_stream capsule"));
    }

    let mut schema = ArrowSchema::empty();
    let is_struct = unsafe {
        let get_schema = (*stream_ptr)
            .get_schema
            .ok_or_else(|| PyTypeError::new_err("arrow stream has no get_schema"))?;
        if get_schema(stream_ptr, &mut schema) != 0 {
            return Err(PyTypeError::new_err("arrow stream get_schema failed"));
        }
        let is_struct =
            !schema.format.is_null() && CStr::from_ptr(schema.format).to_bytes().starts_with(b"+s");
        if let Some(release) = schema.release {
            release(&mut schema);
        }
        is_struct
    };

    // `capsule` drops here, and its destructor releases the peeked stream.
    Ok(is_struct)
}

/// Converts a Python tuple to the corresponding Minarrow tuple representation.
///
/// Empty tuples become `Scalar::Null`, one-element tuples are unwrapped, and
/// tuples longer than six elements become [`Value::VecValue`].
fn classify_tuple(py: Python<'_>, tuple: &Bound<'_, PyTuple>) -> PyResult<Value> {
    let n = tuple.len();
    let mut values = Vec::with_capacity(n);

    for item in tuple.iter() {
        values.push(classify(py, &item)?);
    }

    let mut it = values.into_iter();

    Ok(match n {
        0 => Value::Scalar(Scalar::Null),
        1 => it.next().unwrap(),
        2 => Value::Tuple2(Arc::new((it.next().unwrap(), it.next().unwrap()))),
        3 => Value::Tuple3(Arc::new((
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
        ))),
        4 => Value::Tuple4(Arc::new((
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
        ))),
        5 => Value::Tuple5(Arc::new((
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
        ))),
        6 => Value::Tuple6(Arc::new((
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
        ))),
        _ => Value::VecValue(Arc::new(it.collect())),
    })
}
