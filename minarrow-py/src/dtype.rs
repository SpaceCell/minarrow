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

//! dtype surface: a 1:1 mirror of minarrow's type taxonomy.
//!
//! `DType` is the concrete array type. `TypeClass` is minarrow's `Array`
//! enum grouping. `ArrowType` is the mapped Arrow logical type. Physical
//! width rides on `Array.bit_width`. All three map straight off `minarrow`'s
//! own `ArrowType`, so the Python surface mirrors the Rust without invention.

use minarrow::ffi::arrow_dtype::{ArrowType, CategoricalIndexType};
#[cfg(feature = "datetime")]
use minarrow::ffi::arrow_dtype::Dt;
use pyo3::prelude::*;

/// minarrow's `Array` enum grouping.
#[pyclass(from_py_object, eq, eq_int, name = "TypeClass", module = "minarrow")]
#[derive(Clone, Copy, PartialEq)]
pub enum TypeClass {
    Numeric,
    Text,
    Temporal,
    Boolean,
    Null,
}

impl TypeClass {
    /// The grouping's display name.
    pub fn name(&self) -> &'static str {
        match self {
            TypeClass::Numeric => "Numeric",
            TypeClass::Text => "Text",
            TypeClass::Temporal => "Temporal",
            TypeClass::Boolean => "Boolean",
            TypeClass::Null => "Null",
        }
    }
}

#[pymethods]
impl TypeClass {
    fn __repr__(&self) -> &'static str {
        self.name()
    }

    fn __str__(&self) -> &'static str {
        self.name()
    }
}

/// The concrete minarrow array type.
#[pyclass(from_py_object, eq, eq_int, name = "DType", module = "minarrow")]
#[derive(Clone, Copy, PartialEq)]
pub enum DType {
    Integer,
    Float,
    Decimal,
    String,
    Categorical,
    Datetime,
    Boolean,
    Null,
}

impl DType {
    /// The dtype's display name.
    pub fn name(&self) -> &'static str {
        match self {
            DType::Integer => "Integer",
            DType::Float => "Float",
            DType::Decimal => "Decimal",
            DType::String => "String",
            DType::Categorical => "Categorical",
            DType::Datetime => "Datetime",
            DType::Boolean => "Boolean",
            DType::Null => "Null",
        }
    }
}

#[pymethods]
impl DType {
    fn __repr__(&self) -> &'static str {
        self.name()
    }

    fn __str__(&self) -> &'static str {
        self.name()
    }

    /// The grouping this dtype belongs to.
    #[getter]
    pub fn group(&self) -> TypeClass {
        match self {
            DType::Integer | DType::Float | DType::Decimal => TypeClass::Numeric,
            DType::String | DType::Categorical => TypeClass::Text,
            DType::Datetime => TypeClass::Temporal,
            DType::Boolean => TypeClass::Boolean,
            DType::Null => TypeClass::Null,
        }
    }

    #[getter]
    fn is_numeric(&self) -> bool {
        matches!(self, DType::Integer | DType::Float | DType::Decimal)
    }

    #[getter]
    fn is_temporal(&self) -> bool {
        matches!(self, DType::Datetime)
    }

    #[getter]
    fn is_text(&self) -> bool {
        matches!(self, DType::String | DType::Categorical)
    }
}

/// Map a minarrow `ArrowType` to its concrete `DType`.
pub fn dtype_from_arrow(at: &ArrowType) -> DType {
    use ArrowType::*;
    match at {
        Null => DType::Null,
        Boolean => DType::Boolean,
        Int32 | Int64 | UInt32 | UInt64 => DType::Integer,
        #[cfg(feature = "extended_numeric_types")]
        Int8 | Int16 | UInt8 | UInt16 => DType::Integer,
        Float32 | Float64 => DType::Float,
        #[cfg(feature = "decimal")]
        Decimal32(_, _) | Decimal64(_, _) | Decimal128(_, _) => DType::Decimal,
        String | Utf8View => DType::String,
        #[cfg(feature = "large_string")]
        LargeString => DType::String,
        Dictionary(_) => DType::Categorical,
        #[cfg(feature = "datetime")]
        DateTime(_) => DType::Datetime,
    }
}

/// Physical integer width in bits for a minarrow `ArrowType`: value width for
/// numerics, offset width for strings, index width for categoricals, 1 for
/// boolean, 0 where dimensionless.
pub fn width_from_arrow(at: &ArrowType) -> u32 {
    use ArrowType::*;
    match at {
        Null => 0,
        Boolean => 1,
        #[cfg(feature = "extended_numeric_types")]
        Int8 | UInt8 => 8,
        #[cfg(feature = "extended_numeric_types")]
        Int16 | UInt16 => 16,
        Int32 | UInt32 | Float32 => 32,
        Int64 | UInt64 | Float64 => 64,
        #[cfg(feature = "decimal")]
        Decimal32(_, _) => 32,
        #[cfg(feature = "decimal")]
        Decimal64(_, _) => 64,
        #[cfg(feature = "decimal")]
        Decimal128(_, _) => 128,
        String | Utf8View => 32,
        #[cfg(feature = "large_string")]
        LargeString => 64,
        Dictionary(idx) => cat_index_width(idx),
        #[cfg(feature = "datetime")]
        DateTime(
            Dt::Date32 | Dt::Time32(_) | Dt::Duration32(_),
        ) => 32,
        #[cfg(feature = "datetime")]
        DateTime(
            Dt::Date64
            | Dt::Time64(_)
            | Dt::Duration64(_)
            | Dt::Timestamp(_, _),
        ) => 64,
        #[cfg(feature = "datetime")]
        DateTime(Dt::Interval(_)) => 0,
    }
}

/// The dictionary index width in bits for a categorical type.
fn cat_index_width(idx: &CategoricalIndexType) -> u32 {
    use CategoricalIndexType::*;
    match idx {
        #[cfg(feature = "default_categorical_8")]
        UInt8 => 8,
        #[cfg(feature = "extended_categorical")]
        UInt16 => 16,
        UInt32 => 32,
        #[cfg(feature = "extended_categorical")]
        UInt64 => 64,
    }
}
