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

//! # **ArrowDType Module** - *Arrow type tagging for self-documenting data*
//!
//! Unified Minarrow representations of supported *Apache Arrow* data types.
//!
//! ## Overview
//! - Covers integer, floating-point, boolean, string, dictionary-encoded, and optional temporal types
//!   (date, time, duration, timestamp, interval).
//! - Each Minarrow array type implements `arrow_type()` to return its matching `ArrowType`.
//! - Enables consistent Arrow FFI compatibility without requiring the full Arrow type system.
//!
//! ## CategoricalIndexType
//! - Specifies the integer size of dictionary keys for categorical arrays.
//! - Supports multiple unsigned integer widths depending on feature flags.
//!
//! ## Dt
//! - Defines the temporal Arrow types, held by `ArrowType::DateTime` and by `DatetimeArray`.
//! - Fields built from temporal arrays use the array's `Dt`.
//!
//! ## Display
//! - Human-readable type names are produced for all variants.
//! - Temporal types include their units in the rendered output.
//!
//! ## Interoperability
//! - Implements a focused subset of the public Arrow specification.
//! - Maintains compatibility while keeping Minarrow minimal.
//!
//! ## Copyright Notice
//! - The `Minarrow` crate is not affiliated with the `Apache Arrow` project.
//! - The term `Apache Arrow` is a trademark of the *Apache Software Foundation*.
//! - The term `Arrow` is used here under fair use to implement the public FFI compatibility standard,
//!   in accordance with the official guidance: <https://www.apache.org/foundation/marks/>.
//!
//! See `./LICENSE` for more information.

use std::any::TypeId;
use std::fmt::{Display, Formatter, Result as FmtResult};

#[cfg(feature = "datetime")]
use crate::DatetimeArray;
#[cfg(feature = "datetime")]
use crate::enums::time_units::{IntervalUnit, TimeUnit};
#[cfg(feature = "datetime")]
use crate::structs::utf8::Utf8;
use crate::{BooleanArray, CategoricalArray, Float, FloatArray, Integer, StringArray};

/// # ArrowType
///
/// Unified representation of supported *Apache Arrow* data types in Minarrow.
///
/// ## Purpose
/// - Encodes the physical type and, for temporal variants, associated unit information for all supported Minarrow arrays.
/// - Provides a single discriminant used across the crate for schema definitions, type matching, and Arrow FFI export.
/// - Implements a focused subset of the official Arrow type specification:
///   <https://arrow.apache.org/docs/python/api/datatypes.html>.
///
/// ## Coverage
/// - **Core primitives**: integer, floating-point, boolean.
/// - **Strings**: UTF-8 (`String`) and optionally large UTF-8 (`LargeString`).
/// - **Dictionary-encoded strings**: via `Dictionary(CategoricalIndexType)`.
/// - **Optional temporal types**: `date`, `time`, `duration`, `timestamp`, and `interval`
///   with their units, via `DateTime(Dt)`.
/// - **`Null`**: placeholder or metadata-only fields.
///
/// ## Interoperability
/// - Directly compatible with the Apache Arrow C Data Interface type descriptors.
/// - Preserves type and temporal unit information when arrays are transmitted over FFI.
/// - Simplifies Minarrow’s type system *(e.g., one `DatetimeArray` type)* while tagging `ArrowType` on `Field` for ecosystem compatibility.
///
/// ## Notes
/// - Temporal types are defined by [`Dt`], which both `ArrowType::DateTime`
///   and `DatetimeArray` hold. Temporal arrays therefore report the same `ArrowType`
///   as their Fields.
/// - Dictionary key widths are defined by the associated `CategoricalIndexType`.
#[repr(u8)]
#[derive(PartialEq, Eq, Hash, Clone, Debug)]
pub enum ArrowType {
    Null = 0,
    Boolean = 1,
    #[cfg(feature = "extended_numeric_types")]
    Int8 = 2,
    #[cfg(feature = "extended_numeric_types")]
    Int16 = 3,
    Int32 = 4,
    Int64 = 5,
    #[cfg(feature = "extended_numeric_types")]
    UInt8 = 6,
    #[cfg(feature = "extended_numeric_types")]
    UInt16 = 7,
    UInt32 = 8,
    UInt64 = 9,
    Float32 = 10,
    Float64 = 11,
    // Dates, times of day, durations, timestamps and intervals.
    #[cfg(feature = "datetime")]
    DateTime(Dt) = 12,
    String = 13,
    #[cfg(feature = "large_string")]
    LargeString = 14,
    Utf8View = 15,

    #[cfg(feature = "decimal")]
    Decimal32(u8, i8) = 16,
    #[cfg(feature = "decimal")]
    Decimal64(u8, i8) = 17,
    #[cfg(feature = "decimal")]
    Decimal128(u8, i8) = 18,

    // Integer size for the categorical dictionary key,
    // and therefore how much storage space for each entry there is,
    // on top of the base string collection.
    Dictionary(CategoricalIndexType) = 19,
}

impl ArrowType {
    /// High-level typing categories: Numeric, Text, Boolean,
    /// Datetime, or `Null`.
    ///
    /// These are not part of the Apache Arrow specification.
    pub fn minarrow_category_label(&self) -> &'static str {
        match self {
            ArrowType::Null => "Null",
            ArrowType::Boolean => "Boolean",
            #[cfg(feature = "extended_numeric_types")]
            ArrowType::Int8 | ArrowType::Int16 | ArrowType::UInt8 | ArrowType::UInt16 => {
                "Numeric"
            }
            ArrowType::Int32
            | ArrowType::Int64
            | ArrowType::UInt32
            | ArrowType::UInt64
            | ArrowType::Float32
            | ArrowType::Float64 => "Numeric",
            #[cfg(feature = "decimal")]
            ArrowType::Decimal32(_, _)
            | ArrowType::Decimal64(_, _)
            | ArrowType::Decimal128(_, _) => "Numeric",
            #[cfg(feature = "datetime")]
            ArrowType::DateTime(_) => "Datetime",
            ArrowType::String | ArrowType::Utf8View => "Text",
            #[cfg(feature = "large_string")]
            ArrowType::LargeString => "Text",
            ArrowType::Dictionary(_) => "Text",
        }
    }

    /// Upcast target for a binary operation over a pair of input types.
    ///
    /// Returns the element type that carries the result of a binary
    /// operation across the two inputs, choosing the narrowest type that
    /// preserves the values of both. Symmetric in its arguments. Returns
    /// `None` for pairs with no defined upcast, i.e. unrelated families
    /// such as a date with a time-of-day, or non-numeric types.
    ///
    /// | Pair | Upcast |
    /// |---|---|
    /// | `T` x `T` | `T` |
    /// | signed x signed, unsigned x unsigned | the wider type |
    /// | signed x unsigned | narrowest signed type holding both ranges |
    /// | integer x float | the float type that preserves the integer range |
    /// | `Float32` x `Float64` | `Float64` |
    /// | `Date32` x `Date64` | `Date64` |
    /// | `Time32` / `Time64` | wider storage, finer `TimeUnit` |
    /// | `Duration64` x `Duration64` | finer `TimeUnit` |
    /// | `Timestamp` x `Timestamp` (same timezone) | finer `TimeUnit` |
    /// | `Interval` x `Interval` | `MonthDaysNs` when units differ |
    ///
    /// `UInt64` mixed with a signed integer upcasts to `Int64`, which
    /// narrows the unsigned range: converting implementations validate that
    /// each value fits `Int64` and surface an error when one does not.
    /// 64-bit integers upcast into `Float64` follow the universal convention
    /// that values beyond 2^53 lose integer precision. Timestamps with
    /// differing timezones carry no common frame and return `None`.
    pub fn upcast(&self, other: &ArrowType) -> Option<ArrowType> {
        use ArrowType::*;

        /// Promotion axis of a numeric type: family plus bit width.
        /// Numeric pairs promote on these two properties alone, so the
        /// standard numeric types resolve through one set of rules.
        /// Decimal types carry precision and scale alongside their width.
        enum PromotionVariant {
            Signed(u32),
            Unsigned(u32),
            Float(u32),
            #[cfg(feature = "decimal")]
            Decimal(u32, u8, i8),
        }
        /// Classifies a type onto its promotion axis. Exhaustive over
        /// every `ArrowType` variant so a new variant does not compile
        /// until it is classified.
        fn promotion_variant(t: &ArrowType) -> Option<PromotionVariant> {
            match t {
                #[cfg(feature = "extended_numeric_types")]
                ArrowType::Int8 => Some(PromotionVariant::Signed(8)),
                #[cfg(feature = "extended_numeric_types")]
                ArrowType::Int16 => Some(PromotionVariant::Signed(16)),
                ArrowType::Int32 => Some(PromotionVariant::Signed(32)),
                ArrowType::Int64 => Some(PromotionVariant::Signed(64)),
                #[cfg(feature = "extended_numeric_types")]
                ArrowType::UInt8 => Some(PromotionVariant::Unsigned(8)),
                #[cfg(feature = "extended_numeric_types")]
                ArrowType::UInt16 => Some(PromotionVariant::Unsigned(16)),
                ArrowType::UInt32 => Some(PromotionVariant::Unsigned(32)),
                ArrowType::UInt64 => Some(PromotionVariant::Unsigned(64)),
                ArrowType::Float32 => Some(PromotionVariant::Float(32)),
                ArrowType::Float64 => Some(PromotionVariant::Float(64)),
                #[cfg(feature = "decimal")]
                ArrowType::Decimal32(p, s) => Some(PromotionVariant::Decimal(32, *p, *s)),
                #[cfg(feature = "decimal")]
                ArrowType::Decimal64(p, s) => Some(PromotionVariant::Decimal(64, *p, *s)),
                #[cfg(feature = "decimal")]
                ArrowType::Decimal128(p, s) => Some(PromotionVariant::Decimal(128, *p, *s)),
                ArrowType::Null | ArrowType::Boolean => None,
                ArrowType::String | ArrowType::Utf8View | ArrowType::Dictionary(_) => None,
                #[cfg(feature = "large_string")]
                ArrowType::LargeString => None,
                #[cfg(feature = "datetime")]
                ArrowType::DateTime(_) => None,
            }
        }
        fn signed(bits: u32) -> ArrowType {
            match bits {
                #[cfg(feature = "extended_numeric_types")]
                8 => ArrowType::Int8,
                #[cfg(feature = "extended_numeric_types")]
                16 => ArrowType::Int16,
                32 => ArrowType::Int32,
                _ => ArrowType::Int64,
            }
        }
        fn unsigned(bits: u32) -> ArrowType {
            match bits {
                #[cfg(feature = "extended_numeric_types")]
                8 => ArrowType::UInt8,
                #[cfg(feature = "extended_numeric_types")]
                16 => ArrowType::UInt16,
                32 => ArrowType::UInt32,
                _ => ArrowType::UInt64,
            }
        }
        #[cfg(feature = "decimal")]
        fn decimal(bits: u32, precision: u8, scale: i8) -> ArrowType {
            match bits {
                32 => ArrowType::Decimal32(precision, scale),
                64 => ArrowType::Decimal64(precision, scale),
                _ => ArrowType::Decimal128(precision, scale),
            }
        }

        if let (Some(a), Some(b)) = (promotion_variant(self), promotion_variant(other)) {
            use PromotionVariant::*;
            return Some(match (a, b) {
                (Float(x), Float(y)) => {
                    if x.max(y) == 32 {
                        Float32
                    } else {
                        Float64
                    }
                }
                // A float preserves an integer when the integer's width
                // fits the float's mantissa: 24 bits for Float32, with
                // 64-bit integers into Float64 by the 2^53 convention.
                (Float(f), Signed(w) | Unsigned(w)) | (Signed(w) | Unsigned(w), Float(f)) => {
                    if f == 64 || w >= 32 { Float64 } else { Float32 }
                }
                (Signed(x), Signed(y)) => signed(x.max(y)),
                (Unsigned(x), Unsigned(y)) => unsigned(x.max(y)),
                // The narrowest signed type holding both ranges: an
                // unsigned width doubles to cover its full range, capped
                // at 64 bits where conversion validates the values.
                (Signed(s), Unsigned(u)) | (Unsigned(u), Signed(s)) => {
                    signed(s.max((u * 2).min(64)))
                }
                // Demote to Float64 so the caller accepts the precision trade.
                #[cfg(feature = "decimal")]
                (Decimal(_, _, _), Float(_)) | (Float(_), Decimal(_, _, _)) => Float64,
                // Promote the integer into the decimal's width and scale.
                #[cfg(feature = "decimal")]
                (Decimal(w, p, s), Signed(_) | Unsigned(_))
                | (Signed(_) | Unsigned(_), Decimal(w, p, s)) => decimal(w, p, s),
                // Widen to the broader width with the finer scale and max precision.
                #[cfg(feature = "decimal")]
                (Decimal(w1, p1, s1), Decimal(w2, p2, s2)) => {
                    decimal(w1.max(w2), p1.max(p2), s1.max(s2))
                }
            });
        }

        #[cfg(feature = "datetime")]
        {
            use crate::enums::time_units::TimeUnit;
            fn finer(a: &TimeUnit, b: &TimeUnit) -> TimeUnit {
                fn rank(u: &TimeUnit) -> u8 {
                    match u {
                        TimeUnit::Days => 0,
                        TimeUnit::Seconds => 1,
                        TimeUnit::Milliseconds => 2,
                        TimeUnit::Microseconds => 3,
                        TimeUnit::Nanoseconds => 4,
                    }
                }
                if rank(a) >= rank(b) {
                    a.clone()
                } else {
                    b.clone()
                }
            }

            if let (DateTime(a), DateTime(b)) = (self, other) {
                use Dt as D;
                let upcast = match (a, b) {
                    (D::Date32, D::Date32) => Some(D::Date32),
                    (D::Date32, D::Date64) | (D::Date64, D::Date32) | (D::Date64, D::Date64) => {
                        Some(D::Date64)
                    }
                    (D::Time32(a), D::Time32(b)) => Some(D::Time32(finer(a, b))),
                    (D::Time64(a), D::Time64(b))
                    | (D::Time32(a), D::Time64(b))
                    | (D::Time64(a), D::Time32(b)) => Some(D::Time64(finer(a, b))),
                    (D::Duration64(a), D::Duration64(b)) => Some(D::Duration64(finer(a, b))),
                    (D::Timestamp(a, tz_a), D::Timestamp(b, tz_b)) => {
                        if tz_a == tz_b {
                            Some(D::Timestamp(finer(a, b), tz_a.clone()))
                        } else {
                            None
                        }
                    }
                    (D::Interval(a), D::Interval(b)) => Some(if a == b {
                        D::Interval(a.clone())
                    } else {
                        D::Interval(IntervalUnit::MonthDaysNs)
                    }),
                    _ => None,
                };
                return upcast.map(DateTime);
            }
        }

        // Remaining pairs span unrelated families: temporal types crossed
        // with anything outside their own family, non-numeric types, and
        // numeric crossed with non-numeric. Exhaustive so a new variant
        // does not compile until it is placed.
        match (self, other) {
            #[cfg(feature = "datetime")]
            (DateTime(_), _) | (_, DateTime(_)) => None,
            (Null | Boolean | String | Utf8View | Dictionary(_), _)
            | (_, Null | Boolean | String | Utf8View | Dictionary(_)) => None,
            #[cfg(feature = "large_string")]
            (LargeString, _) | (_, LargeString) => None,
            #[cfg(all(feature = "extended_numeric_types", feature = "decimal"))]
            (
                Int8 | Int16 | UInt8 | UInt16 | Int32 | Int64 | UInt32 | UInt64 | Float32 | Float64
                | Decimal32(_, _) | Decimal64(_, _) | Decimal128(_, _),
                Int8 | Int16 | UInt8 | UInt16 | Int32 | Int64 | UInt32 | UInt64 | Float32 | Float64
                | Decimal32(_, _) | Decimal64(_, _) | Decimal128(_, _),
            ) => unreachable!("numeric pairs resolve in the numeric rules above"),
            #[cfg(all(feature = "extended_numeric_types", not(feature = "decimal")))]
            (
                Int8 | Int16 | UInt8 | UInt16 | Int32 | Int64 | UInt32 | UInt64 | Float32 | Float64,
                Int8 | Int16 | UInt8 | UInt16 | Int32 | Int64 | UInt32 | UInt64 | Float32 | Float64,
            ) => unreachable!("numeric pairs resolve in the numeric rules above"),
            #[cfg(all(not(feature = "extended_numeric_types"), feature = "decimal"))]
            (
                Int32 | Int64 | UInt32 | UInt64 | Float32 | Float64
                | Decimal32(_, _) | Decimal64(_, _) | Decimal128(_, _),
                Int32 | Int64 | UInt32 | UInt64 | Float32 | Float64
                | Decimal32(_, _) | Decimal64(_, _) | Decimal128(_, _),
            ) => unreachable!("numeric pairs resolve in the numeric rules above"),
            #[cfg(not(any(feature = "extended_numeric_types", feature = "decimal")))]
            (
                Int32 | Int64 | UInt32 | UInt64 | Float32 | Float64,
                Int32 | Int64 | UInt32 | UInt64 | Float32 | Float64,
            ) => unreachable!("numeric pairs resolve in the numeric rules above"),
        }
    }
}

/// # Dt
///
/// Temporal *Apache Arrow* types supported by Minarrow.
///
/// ## Role
/// - Held by `ArrowType::DateTime` on a `Field`, and by `DatetimeArray` as its `dtype`.
/// - Gives the temporal type one definition, shared by the schema and the array.
/// - Distinguishes dates, times of day, durations, timestamps and intervals that
///   share the same physical storage.
///
/// ## Storage
/// - `Date32` and `Time32` use 32-bit storage, `DatetimeArray<i32>`.
/// - `Date64`, `Time64`, `Duration64` and `Timestamp` use 64-bit storage, `DatetimeArray<i64>`.
/// - `Date32` values are days since the UNIX epoch, and `Date64` values are milliseconds
///   since the UNIX epoch.
/// - `Interval` is available for schema descriptions. `DatetimeArray` does not hold
///   interval data.
///
/// ## Timezones
/// The optional timezone on `Timestamp` is an Arrow timezone string, such as "UTC" or
/// "America/New_York". Stored values remain UTC, and the timezone affects only
/// interpretation and display.
///
/// Its text is stored in a C-ABI compatible form of `String`, which is internal to
/// Minarrow. Use `.into()` to provide it from a `&str` or `String`, and `as_deref()` to
/// read it as a `&str`:
///
/// ```rust
/// use minarrow::{Dt, TimeUnit};
///
/// let dtype = Dt::Timestamp(TimeUnit::Seconds, Some("UTC".into()));
/// if let Dt::Timestamp(_, timezone) = &dtype {
///     assert_eq!(timezone.as_deref(), Some("UTC"));
/// }
/// ```
#[cfg(feature = "datetime")]
#[repr(u8)]
#[derive(PartialEq, Eq, Hash, Clone, Debug)]
pub enum Dt {
    Date32 = 0,
    Date64 = 1,
    Time32(TimeUnit) = 2,
    Time64(TimeUnit) = 3,
    // Leave 4 unassigned, as it was set aside for a 32-bit duration type.
    Duration64(TimeUnit) = 5,
    Timestamp(TimeUnit, Option<Utf8>) = 6,
    Interval(IntervalUnit) = 7,
}

// Compile-time check that `None` is stored as a null pointer, for the C-ABI compatible layout.
#[cfg(feature = "datetime")]
const _: () = assert!(size_of::<Option<Utf8>>() == size_of::<Utf8>());

// Compile-time checks for the C-ABI compatible layout.
#[cfg(feature = "datetime")]
const _: () = {
    assert!(size_of::<Dt>() == 4 * size_of::<usize>());
    assert!(size_of::<ArrowType>() == 5 * size_of::<usize>());
    assert!(align_of::<ArrowType>() == align_of::<usize>());
};

/// # CategoricalIndexType
///
/// Specifies the unsigned integer width used for dictionary keys in categorical arrays.
///
/// ## Overview
/// - Determines the storage size of the key column that indexes into the categorical dictionary.
/// - Smaller widths reduce memory footprint for low-cardinality data.
/// - Larger widths enable more distinct categories without overflow.
/// - Variant availability depends on feature flags:
///   - `UInt8` requires `default_categorical_8` or `extended_categorical`.
///   - `UInt16` and `UInt64` require `extended_categorical`.
///   - `UInt32` is always available.
///
/// ## Interoperability
/// - Maps directly to the integer index type in Apache Arrow's `DictionaryType`.
/// - Preserved when sending categorical arrays over the Arrow C Data Interface.

#[repr(u8)]
#[derive(PartialEq, Eq, Hash, Clone, Debug)]
pub enum CategoricalIndexType {
    #[cfg(feature = "default_categorical_8")]
    UInt8 = 0,
    #[cfg(feature = "extended_categorical")]
    UInt16 = 1,
    UInt32 = 2,
    #[cfg(feature = "extended_categorical")]
    UInt64 = 3,
}

impl CategoricalIndexType {
    /// The Arrow name of the integer type that carries the dictionary's keys,
    /// as used by Arrow and PyArrow.
    ///
    /// The variants present in a build depend on the categorical width
    /// features. A downstream crate reads the name here rather than matching on
    /// the enum, because such a match compiles only while both crates select
    /// the same widths.
    pub fn arrow_index_name(&self) -> &'static str {
        match self {
            #[cfg(feature = "default_categorical_8")]
            CategoricalIndexType::UInt8 => "uint8",
            #[cfg(feature = "extended_categorical")]
            CategoricalIndexType::UInt16 => "uint16",
            CategoricalIndexType::UInt32 => "uint32",
            #[cfg(feature = "extended_categorical")]
            CategoricalIndexType::UInt64 => "uint64",
        }
    }
}

// Design documentation: arrow_type()
//
// Whilst `arrow_type()` could be on a trait, the ergonomics of using one aren't great
// due to then needing to import the trait at every usage point, for one method.
// For this reason, they are here on the main objects as regular methods, so that they
// are available for most individual cases. Adding it to MaskedArray as a method is also
// not a great option, as customising it per type and variant would require extra type
// storage on the MaskedArray trait which is too much for this.
// The other option is to use our types, rather than Arrow's for `Field`s, but that complicates
// FFI, as it's much better that once that's written it's compatible, so we settle on the below,
// which means the experience is:
// - "Field::new("myfield", existing_arr.arrow_type(), false, None)",
// - "Field::new("key", ArrowType::DateTime(Dt::Date32), false, None)" when working with dates.
// `DatetimeArray::arrow_type()` returns the array's `Dt` wrapped in
// `ArrowType::DateTime`.

impl BooleanArray<()> {
    /// The arrow type that backs this array
    pub fn arrow_type() -> ArrowType {
        ArrowType::Boolean
    }
}

impl<T: Integer> CategoricalArray<T> {
    /// The arrow type that backs this array
    pub fn arrow_type() -> ArrowType {
        let t = TypeId::of::<T>();
        #[cfg(feature = "default_categorical_8")]
        if t == TypeId::of::<u8>() {
            return ArrowType::Dictionary(CategoricalIndexType::UInt8);
        }
        #[cfg(feature = "extended_categorical")]
        if t == TypeId::of::<u16>() {
            return ArrowType::Dictionary(CategoricalIndexType::UInt16);
        }
        if t == TypeId::of::<u32>() {
            return ArrowType::Dictionary(CategoricalIndexType::UInt32);
        }
        #[cfg(feature = "extended_categorical")]
        if t == TypeId::of::<u64>() {
            return ArrowType::Dictionary(CategoricalIndexType::UInt64);
        }
        unsafe { std::hint::unreachable_unchecked() }
    }
}

impl<T: Float> FloatArray<T> {
    /// The arrow type that backs this array
    pub fn arrow_type() -> ArrowType {
        let t = TypeId::of::<T>();
        if t == TypeId::of::<f32>() {
            ArrowType::Float32
        } else if t == TypeId::of::<f64>() {
            ArrowType::Float64
        } else {
            unsafe { std::hint::unreachable_unchecked() }
        }
    }
}

impl<T: Integer> StringArray<T> {
    /// The arrow type that backs this array
    pub fn arrow_type() -> ArrowType {
        let t = TypeId::of::<T>();
        if t == TypeId::of::<u32>() {
            return ArrowType::String;
        }
        #[cfg(feature = "large_string")]
        if t == TypeId::of::<u64>() {
            return ArrowType::LargeString;
        }
        unsafe { std::hint::unreachable_unchecked() }
    }
}

#[cfg(feature = "datetime")]
impl<T: Integer> DatetimeArray<T> {
    /// The arrow type that backs this array, read from its `dtype`.
    pub fn arrow_type(&self) -> ArrowType {
        ArrowType::DateTime(self.dtype.clone())
    }
}

impl Display for ArrowType {
    /// Render the ArrowType as its variant name, including associated units where applicable.
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            ArrowType::Null => f.write_str("Null"),
            ArrowType::Boolean => f.write_str("Boolean"),

            #[cfg(feature = "extended_numeric_types")]
            ArrowType::Int8 => f.write_str("Int8"),
            #[cfg(feature = "extended_numeric_types")]
            ArrowType::Int16 => f.write_str("Int16"),
            ArrowType::Int32 => f.write_str("Int32"),
            ArrowType::Int64 => f.write_str("Int64"),
            #[cfg(feature = "extended_numeric_types")]
            ArrowType::UInt8 => f.write_str("UInt8"),
            #[cfg(feature = "extended_numeric_types")]
            ArrowType::UInt16 => f.write_str("UInt16"),
            ArrowType::UInt32 => f.write_str("UInt32"),
            ArrowType::UInt64 => f.write_str("UInt64"),

            ArrowType::Float32 => f.write_str("Float32"),
            ArrowType::Float64 => f.write_str("Float64"),

            #[cfg(feature = "decimal")]
            ArrowType::Decimal32(p, s) => write!(f, "Decimal32({p}, {s})"),
            #[cfg(feature = "decimal")]
            ArrowType::Decimal64(p, s) => write!(f, "Decimal64({p}, {s})"),
            #[cfg(feature = "decimal")]
            ArrowType::Decimal128(p, s) => write!(f, "Decimal128({p}, {s})"),

            #[cfg(feature = "datetime")]
            ArrowType::DateTime(dtype) => Display::fmt(dtype, f),

            ArrowType::String => f.write_str("String"),
            #[cfg(feature = "large_string")]
            ArrowType::LargeString => f.write_str("LargeString"),
            ArrowType::Utf8View => f.write_str("Utf8View"),

            ArrowType::Dictionary(key_type) => write!(f, "Dictionary({key_type})"),
        }
    }
}

#[cfg(feature = "datetime")]
impl Display for Dt {
    /// Render the Dt as its variant name, including associated units where applicable.
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Dt::Date32 => f.write_str("Date32"),
            Dt::Date64 => f.write_str("Date64"),
            Dt::Time32(unit) => write!(f, "Time32({unit})"),
            Dt::Time64(unit) => write!(f, "Time64({unit})"),
            Dt::Duration64(unit) => write!(f, "Duration64({unit})"),
            Dt::Timestamp(unit, tz) => {
                if let Some(tz_str) = tz {
                    write!(f, "Timestamp({unit}, {})", tz_str)
                } else {
                    write!(f, "Timestamp({unit})")
                }
            }
            Dt::Interval(interval) => write!(f, "Interval({interval})"),
        }
    }
}

impl Display for CategoricalIndexType {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            #[cfg(feature = "default_categorical_8")]
            CategoricalIndexType::UInt8 => f.write_str("UInt8"),
            #[cfg(feature = "extended_categorical")]
            CategoricalIndexType::UInt16 => f.write_str("UInt16"),
            CategoricalIndexType::UInt32 => f.write_str("UInt32"),
            #[cfg(feature = "extended_categorical")]
            CategoricalIndexType::UInt64 => f.write_str("UInt64"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::from_ref;

    /// Every numeric type available under the active feature set.
    fn numeric_types() -> Vec<ArrowType> {
        vec![
            #[cfg(feature = "extended_numeric_types")]
            ArrowType::Int8,
            #[cfg(feature = "extended_numeric_types")]
            ArrowType::Int16,
            ArrowType::Int32,
            ArrowType::Int64,
            #[cfg(feature = "extended_numeric_types")]
            ArrowType::UInt8,
            #[cfg(feature = "extended_numeric_types")]
            ArrowType::UInt16,
            ArrowType::UInt32,
            ArrowType::UInt64,
            ArrowType::Float32,
            ArrowType::Float64,
        ]
    }

    #[test]
    fn upcast_identity_over_numerics() {
        for t in numeric_types() {
            assert_eq!(t.upcast(&t), Some(t.clone()), "identity for {t:?}");
        }
    }

    #[test]
    fn upcast_is_symmetric() {
        for a in numeric_types() {
            for b in numeric_types() {
                assert_eq!(a.upcast(&b), b.upcast(&a), "symmetry for {a:?} x {b:?}");
            }
        }
    }

    #[test]
    fn upcast_integer_widening() {
        use ArrowType::*;
        assert_eq!(Int32.upcast(&Int64), Some(Int64));
        assert_eq!(UInt32.upcast(&UInt64), Some(UInt64));
    }

    #[test]
    fn upcast_signed_unsigned_takes_narrowest_signed() {
        use ArrowType::*;
        assert_eq!(Int32.upcast(&UInt32), Some(Int64));
        assert_eq!(Int64.upcast(&UInt32), Some(Int64));
        assert_eq!(Int32.upcast(&UInt64), Some(Int64));
        assert_eq!(Int64.upcast(&UInt64), Some(Int64));
    }

    #[test]
    fn upcast_integer_float_preserves_integer_range() {
        use ArrowType::*;
        assert_eq!(Int32.upcast(&Float32), Some(Float64));
        assert_eq!(Int64.upcast(&Float32), Some(Float64));
        assert_eq!(UInt64.upcast(&Float32), Some(Float64));
        assert_eq!(Int64.upcast(&Float64), Some(Float64));
        assert_eq!(Float32.upcast(&Float64), Some(Float64));
    }

    #[cfg(feature = "extended_numeric_types")]
    #[test]
    fn upcast_extended_integers() {
        use ArrowType::*;
        assert_eq!(Int8.upcast(&Int16), Some(Int16));
        assert_eq!(UInt8.upcast(&UInt16), Some(UInt16));
        assert_eq!(Int8.upcast(&UInt8), Some(Int16));
        assert_eq!(Int16.upcast(&UInt16), Some(Int32));
        assert_eq!(Int8.upcast(&Int64), Some(Int64));
        assert_eq!(UInt16.upcast(&Int32), Some(Int32));
        assert_eq!(UInt8.upcast(&Float32), Some(Float32));
        assert_eq!(Int16.upcast(&Float32), Some(Float32));
        assert_eq!(Int16.upcast(&Float64), Some(Float64));
    }

    #[cfg(feature = "datetime")]
    #[test]
    fn upcast_temporal_families() {
        use crate::enums::time_units::TimeUnit;
        use ArrowType::DateTime;
        use Dt::*;
        assert_eq!(DateTime(Date32).upcast(&DateTime(Date64)), Some(DateTime(Date64)));
        assert_eq!(DateTime(Date32).upcast(&DateTime(Date32)), Some(DateTime(Date32)));
        assert_eq!(
            DateTime(Time32(TimeUnit::Seconds)).upcast(&DateTime(Time64(TimeUnit::Nanoseconds))),
            Some(DateTime(Time64(TimeUnit::Nanoseconds)))
        );
        assert_eq!(
            DateTime(Time32(TimeUnit::Seconds)).upcast(&DateTime(Time32(TimeUnit::Milliseconds))),
            Some(DateTime(Time32(TimeUnit::Milliseconds)))
        );
        assert_eq!(
            DateTime(Duration64(TimeUnit::Seconds))
                .upcast(&DateTime(Duration64(TimeUnit::Microseconds))),
            Some(DateTime(Duration64(TimeUnit::Microseconds)))
        );
        assert_eq!(
            DateTime(Timestamp(TimeUnit::Milliseconds, Some("UTC".into())))
                .upcast(&DateTime(Timestamp(TimeUnit::Nanoseconds, Some("UTC".into())))),
            Some(DateTime(Timestamp(TimeUnit::Nanoseconds, Some("UTC".into()))))
        );
        assert_eq!(
            DateTime(Timestamp(TimeUnit::Milliseconds, Some("UTC".into()))).upcast(&DateTime(
                Timestamp(TimeUnit::Milliseconds, Some("America/New_York".into()))
            )),
            None
        );
        assert_eq!(
            DateTime(Interval(IntervalUnit::YearMonth))
                .upcast(&DateTime(Interval(IntervalUnit::DaysTime))),
            Some(DateTime(Interval(IntervalUnit::MonthDaysNs)))
        );
        assert_eq!(DateTime(Date32).upcast(&DateTime(Time32(TimeUnit::Seconds))), None);
        assert_eq!(DateTime(Date64).upcast(&ArrowType::Int64), None);
    }

    #[cfg(feature = "datetime")]
    #[test]
    fn datetime_display_matches_variant_names() {
        use crate::enums::time_units::TimeUnit;
        use Dt::*;
        let cases = [
            (Date32, "Date32"),
            (Date64, "Date64"),
            (Time32(TimeUnit::Seconds), "Time32(Seconds)"),
            (Time64(TimeUnit::Nanoseconds), "Time64(Nanoseconds)"),
            (Duration64(TimeUnit::Milliseconds), "Duration64(Milliseconds)"),
            (Duration64(TimeUnit::Microseconds), "Duration64(Microseconds)"),
            (Timestamp(TimeUnit::Seconds, None), "Timestamp(Seconds)"),
            (
                Timestamp(TimeUnit::Milliseconds, Some("UTC".into())),
                "Timestamp(Milliseconds, UTC)",
            ),
            (Interval(IntervalUnit::YearMonth), "Interval(YearMonth)"),
        ];
        for (dtype, expected) in cases {
            assert_eq!(dtype.to_string(), expected);
            assert_eq!(ArrowType::DateTime(dtype.clone()).to_string(), expected);
            assert_eq!(
                ArrowType::DateTime(dtype).minarrow_category_label(),
                "Datetime"
            );
        }
    }

    #[test]
    fn upcast_undefined_pairs() {
        use ArrowType::*;
        assert_eq!(Boolean.upcast(&Int32), None);
        assert_eq!(String.upcast(&Float64), None);
        assert_eq!(Null.upcast(&Null), None);
        assert_eq!(Boolean.upcast(&Boolean), None);
        assert_eq!(String.upcast(&String), None);
    }

    // ---- Decimal tests ----

    #[cfg(feature = "decimal")]
    #[test]
    fn decimal_display() {
        assert_eq!(ArrowType::Decimal32(9, 2).to_string(), "Decimal32(9, 2)");
        assert_eq!(ArrowType::Decimal64(18, 4).to_string(), "Decimal64(18, 4)");
        assert_eq!(
            ArrowType::Decimal128(38, 10).to_string(),
            "Decimal128(38, 10)"
        );
    }

    #[cfg(feature = "decimal")]
    #[test]
    fn decimal_negative_scale_display() {
        assert_eq!(
            ArrowType::Decimal128(10, -3).to_string(),
            "Decimal128(10, -3)"
        );
    }

    #[cfg(feature = "decimal")]
    #[test]
    fn decimal_category_label() {
        assert_eq!(ArrowType::Decimal32(9, 2).minarrow_category_label(), "Numeric");
        assert_eq!(ArrowType::Decimal64(18, 4).minarrow_category_label(), "Numeric");
        assert_eq!(
            ArrowType::Decimal128(38, 10).minarrow_category_label(),
            "Numeric"
        );
    }

    #[cfg(feature = "decimal")]
    #[test]
    fn upcast_decimal_identity() {
        let d32 = ArrowType::Decimal32(9, 2);
        let d64 = ArrowType::Decimal64(18, 4);
        let d128 = ArrowType::Decimal128(38, 10);
        assert_eq!(d32.upcast(&d32), Some(d32));
        assert_eq!(d64.upcast(&d64), Some(d64));
        assert_eq!(d128.upcast(&d128), Some(d128));
    }

    #[cfg(feature = "decimal")]
    #[test]
    fn upcast_decimal_same_width_same_scale_max_precision() {
        let a = ArrowType::Decimal128(20, 5);
        let b = ArrowType::Decimal128(30, 5);
        assert_eq!(a.upcast(&b), Some(ArrowType::Decimal128(30, 5)));
        assert_eq!(b.upcast(&a), Some(ArrowType::Decimal128(30, 5)));
    }

    #[cfg(feature = "decimal")]
    #[test]
    fn upcast_decimal_different_width() {
        let d32 = ArrowType::Decimal32(9, 2);
        let d64 = ArrowType::Decimal64(18, 4);
        let d128 = ArrowType::Decimal128(38, 10);

        // Wider width wins, finer scale preserved
        let r = d32.upcast(&d64).unwrap();
        assert_eq!(r, ArrowType::Decimal64(18, 4));

        let r = d32.upcast(&d128).unwrap();
        assert_eq!(r, ArrowType::Decimal128(38, 10));

        let r = d64.upcast(&d128).unwrap();
        assert_eq!(r, ArrowType::Decimal128(38, 10));
    }

    #[cfg(feature = "decimal")]
    #[test]
    fn upcast_decimal_symmetry() {
        let types = vec![
            ArrowType::Decimal32(9, 2),
            ArrowType::Decimal64(18, 4),
            ArrowType::Decimal128(38, 10),
        ];
        for a in &types {
            for b in &types {
                assert_eq!(
                    a.upcast(b),
                    b.upcast(a),
                    "decimal upcast symmetry for {a:?} x {b:?}"
                );
            }
        }
    }

    #[cfg(feature = "decimal")]
    #[test]
    fn upcast_decimal_x_integer() {
        let d128 = ArrowType::Decimal128(38, 10);
        assert_eq!(d128.upcast(&ArrowType::Int32), Some(d128.clone()));
        assert_eq!(ArrowType::Int32.upcast(&d128), Some(d128.clone()));
        assert_eq!(ArrowType::Int64.upcast(&d128), Some(d128.clone()));
        assert_eq!(ArrowType::UInt64.upcast(&d128), Some(d128.clone()));

        let d32 = ArrowType::Decimal32(9, 2);
        assert_eq!(d32.upcast(&ArrowType::Int64), Some(d32.clone()));
        assert_eq!(ArrowType::UInt32.upcast(&d32), Some(d32.clone()));
    }

    #[cfg(feature = "decimal")]
    #[test]
    fn upcast_decimal_x_float() {
        let d128 = ArrowType::Decimal128(38, 10);
        assert_eq!(d128.upcast(&ArrowType::Float32), Some(ArrowType::Float64));
        assert_eq!(d128.upcast(&ArrowType::Float64), Some(ArrowType::Float64));
        assert_eq!(ArrowType::Float32.upcast(&d128), Some(ArrowType::Float64));
        assert_eq!(ArrowType::Float64.upcast(&d128), Some(ArrowType::Float64));
    }

    #[cfg(feature = "decimal")]
    #[test]
    fn upcast_decimal_x_non_numeric() {
        let d128 = ArrowType::Decimal128(38, 10);
        assert_eq!(d128.upcast(&ArrowType::Boolean), None);
        assert_eq!(d128.upcast(&ArrowType::String), None);
        assert_eq!(d128.upcast(&ArrowType::Null), None);
        assert_eq!(ArrowType::Boolean.upcast(&d128), None);
        assert_eq!(ArrowType::String.upcast(&d128), None);
    }

    #[test]
    fn arrow_type_variant_numbers() {
        fn number(dtype: &ArrowType) -> u8 {
            // SAFETY: The first byte of a `repr(C, u8)` enum is always its variant number.
            unsafe { from_ref(dtype).cast::<u8>().read() }
        }

        assert_eq!(number(&ArrowType::Null), 0);
        assert_eq!(number(&ArrowType::Boolean), 1);
        #[cfg(feature = "extended_numeric_types")]
        {
            assert_eq!(number(&ArrowType::Int8), 2);
            assert_eq!(number(&ArrowType::Int16), 3);
            assert_eq!(number(&ArrowType::UInt8), 6);
            assert_eq!(number(&ArrowType::UInt16), 7);
        }
        assert_eq!(number(&ArrowType::Int32), 4);
        assert_eq!(number(&ArrowType::Int64), 5);
        assert_eq!(number(&ArrowType::UInt32), 8);
        assert_eq!(number(&ArrowType::UInt64), 9);
        assert_eq!(number(&ArrowType::Float32), 10);
        assert_eq!(number(&ArrowType::Float64), 11);
        #[cfg(feature = "datetime")]
        assert_eq!(number(&ArrowType::DateTime(Dt::Date32)), 12);
        assert_eq!(number(&ArrowType::String), 13);
        #[cfg(feature = "large_string")]
        assert_eq!(number(&ArrowType::LargeString), 14);
        assert_eq!(number(&ArrowType::Utf8View), 15);
        #[cfg(feature = "decimal")]
        {
            assert_eq!(number(&ArrowType::Decimal32(9, 2)), 16);
            assert_eq!(number(&ArrowType::Decimal64(18, 2)), 17);
            assert_eq!(number(&ArrowType::Decimal128(38, 2)), 18);
        }
        assert_eq!(number(&ArrowType::Dictionary(CategoricalIndexType::UInt32)), 19);
    }

    #[cfg(feature = "datetime")]
    #[test]
    fn dt_variant_numbers() {
        fn number(dtype: &Dt) -> u8 {
            // SAFETY: The first byte of a `repr(C, u8)` enum is always its variant number.
            unsafe { from_ref(dtype).cast::<u8>().read() }
        }

        assert_eq!(number(&Dt::Date32), 0);
        assert_eq!(number(&Dt::Date64), 1);
        assert_eq!(number(&Dt::Time32(TimeUnit::Seconds)), 2);
        assert_eq!(number(&Dt::Time64(TimeUnit::Nanoseconds)), 3);
        assert_eq!(number(&Dt::Duration64(TimeUnit::Seconds)), 5);
        assert_eq!(number(&Dt::Timestamp(TimeUnit::Seconds, None)), 6);
        assert_eq!(number(&Dt::Timestamp(TimeUnit::Seconds, Some("UTC".into()))), 6);
        assert_eq!(number(&Dt::Interval(IntervalUnit::YearMonth)), 7);
    }

    #[test]
    fn categorical_index_type_variant_numbers() {
        #[cfg(feature = "default_categorical_8")]
        assert_eq!(CategoricalIndexType::UInt8 as u8, 0);
        #[cfg(feature = "extended_categorical")]
        {
            assert_eq!(CategoricalIndexType::UInt16 as u8, 1);
            assert_eq!(CategoricalIndexType::UInt64 as u8, 3);
        }
        assert_eq!(CategoricalIndexType::UInt32 as u8, 2);
        assert_eq!(size_of::<CategoricalIndexType>(), 1);
    }
}
