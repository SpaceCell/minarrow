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

//! # **TemporalArray Module** - *High-Level DateTimes Array Type for Unified Signature Dispatch*
//!
//! TemporalArray unifies all datetime-based arrays into a single enum for
//! standardised temporal operations.
//!   
//! ## Features:
//! - direct variant access
//! - zero-cost casts when the type is known
//! - lossless conversions between 32-bit and 64-bit datetime types.  
//! - simplifies function signatures by accepting `impl Into<TemporalArray>`
//! - centralises dispatch
//! - preserves SIMD-aligned buffers across all temporal variants.

use std::{
    fmt::{Display, Formatter},
    sync::Arc,
};

use crate::ffi::arrow_dtype::ArrowType;
use crate::{Bitmask, DatetimeArray, MaskedArray, TimeUnit};
use crate::{
    enums::{error::MinarrowError, shape_dim::ShapeDim},
    traits::{concatenate::Concatenate, shape::Shape},
};

/// Temporal Array
///
/// Unified datetime array container
///
/// ## Purpose
/// Exists to unify datetime operations,
/// simplify API's and streamline user ergonomics.
///
/// ## Usage:
/// - It is accessible from `Array` using `.dt()`,
/// and provides typed variant access via for e.g.,
/// `.dt32()`, so one can drill down to the required
/// granularity via `myarr.dt().dt32()`
/// - This streamlines function implementations *(at least for the `NumericArray`
/// case where this pattern is the most useful)*,
/// and, despite the additional `enum` layer,
/// matching lanes in many real-world scenarios.
/// This is because one can for e.g., unify a
/// function signature with `impl Into<TemporalArray>`,
/// and all of the subtypes, plus `Array` and `TemporalArray`,
/// all qualify.
/// - Additionally, you can then use one `Temporal` implementation
/// on the enum dispatch arm for all `Temporal` variants, or,
/// in many cases, for the entire datetime arm when they are the same.
///
/// ### Handling Times, Durations, etc.
/// We use one Physical type to hold all datetime variants,
/// i.e., the *Apache Arrow* types `DATE32`, `TIME32`, `DURATION` etc.,
/// given they have the same underlying data representation. The logical type of
/// each `DatetimeArray` is held in its `dtype` as a `Dt`, which includes
/// the `TimeUnit` and, for timestamps, the timezone. To treat them differently in
/// API usage, match on the array's `dtype`, or on `arrow_type()`, which returns the
/// same value wrapped in `ArrowType::DateTime`. Fields built from temporal arrays
/// use the same type.
///
/// ### Typecasting behaviour
/// - If the enum already holds the given type *(which should be known at compile-time)*,
/// then using accessors like `.dt32()` is zero-cost, as it transfers ownership.
/// - If you want to keep the original, of course use `.clone()` beforehand.
/// - If you use an accessor to a different base type, e.g., `.dt64()` when it's a
/// `.dt32()` already in the enum, it will convert it. Therefore, be mindful
/// of performance when this occurs.
#[repr(C, u8, align(64))]
#[derive(PartialEq, Clone, Debug, Default)]
pub enum TemporalArray {
    // The datetimes are chunked by their common memory layout, with the logical type
    // of each array held in its `Dt`.
    Datetime32(Arc<DatetimeArray<i32>>) = 1, // DATE32, TIME32 (32-bit)
    // DATE64, TIMESTAMP (s/ms/us/ns), DURATION (s/ms/us/ns), TIME64
    Datetime64(Arc<DatetimeArray<i64>>) = 2,
    #[default]
    Null = 0, // Default Marker for mem::take
}

impl TemporalArray {
    /// Returns the Arrow type of this temporal array, read from the array's `Dt`.
    pub fn arrow_type(&self) -> ArrowType {
        match self {
            TemporalArray::Datetime32(arr) => arr.arrow_type(),
            TemporalArray::Datetime64(arr) => arr.arrow_type(),
            TemporalArray::Null => ArrowType::Null,
        }
    }

    /// Returns the logical length of the temporal array.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            TemporalArray::Datetime32(arr) => arr.len(),
            TemporalArray::Datetime64(arr) => arr.len(),
            TemporalArray::Null => 0,
        }
    }

    /// The time unit the samples are measured in i.e. seconds, milliseconds,
    /// microseconds, nanoseconds, or days.
    ///
    /// Returns `None` for the `Null` placeholder variant, which carries no
    /// datetime payload and therefore no unit.
    #[inline]
    pub fn time_unit(&self) -> Option<TimeUnit> {
        match self {
            TemporalArray::Datetime32(arr) => Some(arr.time_unit()),
            TemporalArray::Datetime64(arr) => Some(arr.time_unit()),
            TemporalArray::Null => None,
        }
    }

    /// Removes the rows in `[start, end)`, shifting later rows left.
    /// A shared inner array is cloned first i.e. copy-on-write.
    ///
    /// # Panics
    /// Panics if `start > end` or `end > len`.
    pub fn delete_range(&mut self, start: usize, end: usize) {
        match self {
            TemporalArray::Datetime32(arr) => arr.delete_range(start, end),
            TemporalArray::Datetime64(arr) => arr.delete_range(start, end),
            TemporalArray::Null => {
                assert!(
                    start == 0 && end == 0,
                    "TemporalArray::Null: delete_range out of bounds"
                );
            }
        }
    }

    /// Returns the underlying null mask, if any.
    #[inline]
    pub fn null_mask(&self) -> Option<&Bitmask> {
        match self {
            TemporalArray::Datetime32(arr) => arr.null_mask.as_ref(),
            TemporalArray::Datetime64(arr) => arr.null_mask.as_ref(),
            TemporalArray::Null => None,
        }
    }

    /// Returns true when the variant holds at least one null.
    ///
    /// Delegates to each inner array's `MaskedArray::has_nulls`; `Null` is
    /// treated as empty (no elements means no nulls).
    #[inline]
    pub fn has_nulls(&self) -> bool {
        match self {
            TemporalArray::Datetime32(arr) => arr.has_nulls(),
            TemporalArray::Datetime64(arr) => arr.has_nulls(),
            TemporalArray::Null => false,
        }
    }

    /// Appends all values (and null mask if present) from `other` into `self`.
    ///
    /// Panics if the two arrays are of different variants or incompatible types.
    ///
    /// This function uses copy-on-write semantics for arrays wrapped in `Arc`.
    /// If `self` is the only owner of its data, appends are performed in place without copying.
    /// If the array data is shared (`Arc` reference count > 1), the data is first cloned
    /// (so the mutation does not affect other owners), and the append is then performed on the unique copy.
    ///
    /// This ensures that calling `append_array` never mutates data referenced elsewhere,
    /// but also avoids unnecessary cloning when the data is uniquely owned.
    /// Whether `self` and `other` are the same array, holding one shared
    /// inner allocation.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (TemporalArray::Datetime32(a), TemporalArray::Datetime32(b)) => Arc::ptr_eq(a, b),
            (TemporalArray::Datetime64(a), TemporalArray::Datetime64(b)) => Arc::ptr_eq(a, b),
            (TemporalArray::Null, TemporalArray::Null) => true,
            (TemporalArray::Datetime32(_), _) => false,
            (TemporalArray::Datetime64(_), _) => false,
            (TemporalArray::Null, _) => false,
        }
    }

    /// Returns one array spanning `self` followed by `other` when both are
    /// consecutive windows over the same allocations, without copying.
    ///
    /// See [`MaskedArray::adjacent_window`]. Returns `None` for differing
    /// variants.
    pub fn adjacent_window(&self, other: &Self) -> Option<Self> {
        match (self, other) {
            (TemporalArray::Datetime32(a), TemporalArray::Datetime32(b)) => {
                a.adjacent_window(b).map(TemporalArray::Datetime32)
            }
            (TemporalArray::Datetime64(a), TemporalArray::Datetime64(b)) => {
                a.adjacent_window(b).map(TemporalArray::Datetime64)
            }
            (TemporalArray::Null, TemporalArray::Null) => Some(TemporalArray::Null),
            // Arrays of differing variants hold no consecutive windows.
            (TemporalArray::Datetime32(_), _) => None,
            (TemporalArray::Datetime64(_), _) => None,
            (TemporalArray::Null, _) => None,
        }
    }

    pub fn append_array(&mut self, other: &Self) {
        match (self, other) {
            (TemporalArray::Datetime32(a), TemporalArray::Datetime32(b)) => {
                Arc::make_mut(a).append_array(b)
            }
            (TemporalArray::Datetime64(a), TemporalArray::Datetime64(b)) => {
                Arc::make_mut(a).append_array(b)
            }
            (TemporalArray::Null, TemporalArray::Null) => (),
            (lhs, rhs) => panic!("Cannot append {:?} into {:?}", rhs, lhs),
        }
    }

    pub fn append_range(
        &mut self,
        other: &Self,
        offset: usize,
        len: usize,
    ) -> Result<(), MinarrowError> {
        match (self, other) {
            (TemporalArray::Datetime32(a), TemporalArray::Datetime32(b)) => {
                Arc::make_mut(a).append_range(b, offset, len)
            }
            (TemporalArray::Datetime64(a), TemporalArray::Datetime64(b)) => {
                Arc::make_mut(a).append_range(b, offset, len)
            }
            (TemporalArray::Null, TemporalArray::Null) => Ok(()),
            (lhs, rhs) => Err(MinarrowError::TypeError {
                from: "TemporalArray",
                to: "TemporalArray",
                message: Some(format!("Cannot append_range {:?} into {:?}", rhs, lhs)),
            }),
        }
    }

    /// Inserts all values (and null mask if present) from `other` into `self` at the specified index.
    ///
    /// This is an **O(n)** operation.
    ///
    /// Returns an error if the two arrays are of different variants or incompatible types,
    /// or if the index is out of bounds.
    ///
    /// This function uses copy-on-write semantics for arrays wrapped in `Arc`.
    pub fn insert_rows(&mut self, index: usize, other: &Self) -> Result<(), MinarrowError> {
        match (self, other) {
            (TemporalArray::Datetime32(a), TemporalArray::Datetime32(b)) => {
                Arc::make_mut(a).insert_rows(index, b)
            }
            (TemporalArray::Datetime64(a), TemporalArray::Datetime64(b)) => {
                Arc::make_mut(a).insert_rows(index, b)
            }
            (TemporalArray::Null, TemporalArray::Null) => Ok(()),
            (lhs, rhs) => Err(MinarrowError::TypeError {
                from: "TemporalArray",
                to: "TemporalArray",
                message: Some(format!(
                    "Cannot insert {} into {}: incompatible types",
                    rhs.arrow_type(),
                    lhs.arrow_type()
                )),
            }),
        }
    }

    /// Splits the TemporalArray at the specified index, consuming self and returning two arrays.
    pub fn split(self, index: usize) -> Result<(Self, Self), MinarrowError> {
        use std::sync::Arc;

        match self {
            TemporalArray::Datetime32(a) => {
                let (left, right) = Arc::try_unwrap(a)
                    .unwrap_or_else(|arc| (*arc).clone())
                    .split(index)?;
                Ok((
                    TemporalArray::Datetime32(Arc::new(left)),
                    TemporalArray::Datetime32(Arc::new(right)),
                ))
            }
            TemporalArray::Datetime64(a) => {
                let (left, right) = Arc::try_unwrap(a)
                    .unwrap_or_else(|arc| (*arc).clone())
                    .split(index)?;
                Ok((
                    TemporalArray::Datetime64(Arc::new(left)),
                    TemporalArray::Datetime64(Arc::new(right)),
                ))
            }
            TemporalArray::Null => Err(MinarrowError::IndexError(
                "Cannot split Null array".to_string(),
            )),
        }
    }

    /// Returns the inner array as `Arc<DatetimeArray<i32>>`, casting when the variant differs.
    ///
    /// - The matching variant returns as a shared handle without copying data.
    /// - Panics on failure. Consider the try variant for a safe alternative.
    #[inline]
    pub fn dt32(&self) -> Arc<DatetimeArray<i32>> {
        self.try_dt32().unwrap()
    }

    /// Returns an Arc<DatetimeArray<i32>> (casting if needed).
    ///
    /// The matching variant returns as a shared handle without copying data.
    pub fn try_dt32(&self) -> Result<Arc<DatetimeArray<i32>>, MinarrowError> {
        match self {
            TemporalArray::Datetime32(arr) => Ok(arr.clone()),
            TemporalArray::Datetime64(arr) => Ok(Arc::new(DatetimeArray::<i32>::try_from(&**arr)?)),
            TemporalArray::Null => Err(MinarrowError::NullError { message: None }),
        }
    }

    /// Returns the inner array as `Arc<DatetimeArray<i64>>`, casting when the variant differs.
    ///
    /// - The matching variant returns as a shared handle without copying data.
    /// - Panics on failure. Consider the try variant for a safe alternative.
    #[inline]
    pub fn dt64(&self) -> Arc<DatetimeArray<i64>> {
        self.try_dt64().unwrap()
    }

    /// Returns an Arc<DatetimeArray<i64>> (casting if needed).
    ///
    /// The matching variant returns as a shared handle without copying data.
    pub fn try_dt64(&self) -> Result<Arc<DatetimeArray<i64>>, MinarrowError> {
        match self {
            TemporalArray::Datetime64(arr) => Ok(arr.clone()),
            TemporalArray::Datetime32(arr) => Ok(Arc::new(DatetimeArray::<i64>::from(&**arr))),
            TemporalArray::Null => Err(MinarrowError::NullError { message: None }),
        }
    }
}

impl Shape for TemporalArray {
    fn shape(&self) -> ShapeDim {
        ShapeDim::Rank1(self.len())
    }
}

impl Concatenate for TemporalArray {
    fn concat(self, other: Self) -> Result<Self, MinarrowError> {
        match (self, other) {
            (TemporalArray::Datetime32(a), TemporalArray::Datetime32(b)) => {
                let a = Arc::try_unwrap(a).unwrap_or_else(|arc| (*arc).clone());
                let b = Arc::try_unwrap(b).unwrap_or_else(|arc| (*arc).clone());
                Ok(TemporalArray::Datetime32(Arc::new(a.concat(b)?)))
            }
            (TemporalArray::Datetime64(a), TemporalArray::Datetime64(b)) => {
                let a = Arc::try_unwrap(a).unwrap_or_else(|arc| (*arc).clone());
                let b = Arc::try_unwrap(b).unwrap_or_else(|arc| (*arc).clone());
                Ok(TemporalArray::Datetime64(Arc::new(a.concat(b)?)))
            }
            (TemporalArray::Null, TemporalArray::Null) => Ok(TemporalArray::Null),
            (lhs, rhs) => Err(MinarrowError::IncompatibleTypeError {
                from: "TemporalArray",
                to: "TemporalArray",
                message: Some(format!(
                    "Cannot concatenate mismatched TemporalArray variants: {:?} and {:?}",
                    lhs.arrow_type(),
                    rhs.arrow_type()
                )),
            }),
        }
    }
}

#[cfg(feature = "datetime_ops")]
use crate::DatetimeOps;

#[cfg(feature = "datetime_ops")]
use crate::enums::time_units::TimePeriod;

#[cfg(feature = "datetime_ops")]
use time::{Duration, Weekday};

#[cfg(feature = "datetime_ops")]
use crate::structs::variants::{boolean::BooleanArray, integer::IntegerArray};

#[cfg(feature = "datetime_ops")]
impl DatetimeOps for TemporalArray {
    // Component Extraction - delegate to inner variant, return directly

    fn year(&self) -> IntegerArray<i32> {
        match self {
            TemporalArray::Datetime32(arr) => arr.year(),
            TemporalArray::Datetime64(arr) => arr.year(),
            TemporalArray::Null => IntegerArray::default(),
        }
    }

    fn month(&self) -> IntegerArray<i32> {
        match self {
            TemporalArray::Datetime32(arr) => arr.month(),
            TemporalArray::Datetime64(arr) => arr.month(),
            TemporalArray::Null => IntegerArray::default(),
        }
    }

    fn day(&self) -> IntegerArray<i32> {
        match self {
            TemporalArray::Datetime32(arr) => arr.day(),
            TemporalArray::Datetime64(arr) => arr.day(),
            TemporalArray::Null => IntegerArray::default(),
        }
    }

    fn hour(&self) -> IntegerArray<i32> {
        match self {
            TemporalArray::Datetime32(arr) => arr.hour(),
            TemporalArray::Datetime64(arr) => arr.hour(),
            TemporalArray::Null => IntegerArray::default(),
        }
    }

    fn minute(&self) -> IntegerArray<i32> {
        match self {
            TemporalArray::Datetime32(arr) => arr.minute(),
            TemporalArray::Datetime64(arr) => arr.minute(),
            TemporalArray::Null => IntegerArray::default(),
        }
    }

    fn second(&self) -> IntegerArray<i32> {
        match self {
            TemporalArray::Datetime32(arr) => arr.second(),
            TemporalArray::Datetime64(arr) => arr.second(),
            TemporalArray::Null => IntegerArray::default(),
        }
    }

    fn weekday(&self) -> IntegerArray<i32> {
        match self {
            TemporalArray::Datetime32(arr) => arr.weekday(),
            TemporalArray::Datetime64(arr) => arr.weekday(),
            TemporalArray::Null => IntegerArray::default(),
        }
    }

    fn day_of_year(&self) -> IntegerArray<i32> {
        match self {
            TemporalArray::Datetime32(arr) => arr.day_of_year(),
            TemporalArray::Datetime64(arr) => arr.day_of_year(),
            TemporalArray::Null => IntegerArray::default(),
        }
    }

    fn iso_week(&self) -> IntegerArray<i32> {
        match self {
            TemporalArray::Datetime32(arr) => arr.iso_week(),
            TemporalArray::Datetime64(arr) => arr.iso_week(),
            TemporalArray::Null => IntegerArray::default(),
        }
    }

    fn quarter(&self) -> IntegerArray<i32> {
        match self {
            TemporalArray::Datetime32(arr) => arr.quarter(),
            TemporalArray::Datetime64(arr) => arr.quarter(),
            TemporalArray::Null => IntegerArray::default(),
        }
    }

    fn week_of_year(&self) -> IntegerArray<i32> {
        match self {
            TemporalArray::Datetime32(arr) => arr.week_of_year(),
            TemporalArray::Datetime64(arr) => arr.week_of_year(),
            TemporalArray::Null => IntegerArray::default(),
        }
    }

    fn is_leap_year(&self) -> BooleanArray<()> {
        match self {
            TemporalArray::Datetime32(arr) => arr.is_leap_year(),
            TemporalArray::Datetime64(arr) => arr.is_leap_year(),
            TemporalArray::Null => BooleanArray::default(),
        }
    }

    // Arithmetic - delegate, wrap result back into enum variant

    fn add_duration(&self, duration: Duration) -> Result<Self, MinarrowError> {
        match self {
            TemporalArray::Datetime32(arr) => Ok(TemporalArray::Datetime32(Arc::new(
                arr.add_duration(duration)?,
            ))),
            TemporalArray::Datetime64(arr) => Ok(TemporalArray::Datetime64(Arc::new(
                arr.add_duration(duration)?,
            ))),
            TemporalArray::Null => Err(MinarrowError::NullError { message: None }),
        }
    }

    fn sub_duration(&self, duration: Duration) -> Result<Self, MinarrowError> {
        match self {
            TemporalArray::Datetime32(arr) => Ok(TemporalArray::Datetime32(Arc::new(
                arr.sub_duration(duration)?,
            ))),
            TemporalArray::Datetime64(arr) => Ok(TemporalArray::Datetime64(Arc::new(
                arr.sub_duration(duration)?,
            ))),
            TemporalArray::Null => Err(MinarrowError::NullError { message: None }),
        }
    }

    fn add_days(&self, days: i64) -> Result<Self, MinarrowError> {
        match self {
            TemporalArray::Datetime32(arr) => {
                Ok(TemporalArray::Datetime32(Arc::new(arr.add_days(days)?)))
            }
            TemporalArray::Datetime64(arr) => {
                Ok(TemporalArray::Datetime64(Arc::new(arr.add_days(days)?)))
            }
            TemporalArray::Null => Err(MinarrowError::NullError { message: None }),
        }
    }

    fn add_months(&self, months: i32) -> Result<Self, MinarrowError> {
        match self {
            TemporalArray::Datetime32(arr) => {
                Ok(TemporalArray::Datetime32(Arc::new(arr.add_months(months)?)))
            }
            TemporalArray::Datetime64(arr) => {
                Ok(TemporalArray::Datetime64(Arc::new(arr.add_months(months)?)))
            }
            TemporalArray::Null => Err(MinarrowError::NullError { message: None }),
        }
    }

    fn add_years(&self, years: i32) -> Result<Self, MinarrowError> {
        match self {
            TemporalArray::Datetime32(arr) => {
                Ok(TemporalArray::Datetime32(Arc::new(arr.add_years(years)?)))
            }
            TemporalArray::Datetime64(arr) => {
                Ok(TemporalArray::Datetime64(Arc::new(arr.add_years(years)?)))
            }
            TemporalArray::Null => Err(MinarrowError::NullError { message: None }),
        }
    }

    // Comparison - match on (self, other) tuple, verify same variant

    fn diff(&self, other: &Self, unit: TimeUnit) -> Result<IntegerArray<i64>, MinarrowError> {
        match (self, other) {
            (TemporalArray::Datetime32(a), TemporalArray::Datetime32(b)) => a.diff(b, unit),
            (TemporalArray::Datetime64(a), TemporalArray::Datetime64(b)) => a.diff(b, unit),
            (TemporalArray::Null, _) | (_, TemporalArray::Null) => {
                Err(MinarrowError::NullError { message: None })
            }
            _ => Err(MinarrowError::TypeError {
                from: "TemporalArray",
                to: "TemporalArray",
                message: Some("Mismatched temporal variants".to_string()),
            }),
        }
    }

    fn abs_diff(&self, other: &Self, unit: TimeUnit) -> Result<IntegerArray<i64>, MinarrowError> {
        match (self, other) {
            (TemporalArray::Datetime32(a), TemporalArray::Datetime32(b)) => a.abs_diff(b, unit),
            (TemporalArray::Datetime64(a), TemporalArray::Datetime64(b)) => a.abs_diff(b, unit),
            (TemporalArray::Null, _) | (_, TemporalArray::Null) => {
                Err(MinarrowError::NullError { message: None })
            }
            _ => Err(MinarrowError::TypeError {
                from: "TemporalArray",
                to: "TemporalArray",
                message: Some("Mismatched temporal variants".to_string()),
            }),
        }
    }

    fn is_before(&self, other: &Self) -> Result<BooleanArray<()>, MinarrowError> {
        match (self, other) {
            (TemporalArray::Datetime32(a), TemporalArray::Datetime32(b)) => a.is_before(b),
            (TemporalArray::Datetime64(a), TemporalArray::Datetime64(b)) => a.is_before(b),
            (TemporalArray::Null, _) | (_, TemporalArray::Null) => {
                Err(MinarrowError::NullError { message: None })
            }
            _ => Err(MinarrowError::TypeError {
                from: "TemporalArray",
                to: "TemporalArray",
                message: Some("Mismatched temporal variants".to_string()),
            }),
        }
    }

    fn is_after(&self, other: &Self) -> Result<BooleanArray<()>, MinarrowError> {
        match (self, other) {
            (TemporalArray::Datetime32(a), TemporalArray::Datetime32(b)) => a.is_after(b),
            (TemporalArray::Datetime64(a), TemporalArray::Datetime64(b)) => a.is_after(b),
            (TemporalArray::Null, _) | (_, TemporalArray::Null) => {
                Err(MinarrowError::NullError { message: None })
            }
            _ => Err(MinarrowError::TypeError {
                from: "TemporalArray",
                to: "TemporalArray",
                message: Some("Mismatched temporal variants".to_string()),
            }),
        }
    }

    fn between(&self, start: &Self, end: &Self) -> Result<BooleanArray<()>, MinarrowError> {
        match (self, start, end) {
            (
                TemporalArray::Datetime32(a),
                TemporalArray::Datetime32(s),
                TemporalArray::Datetime32(e),
            ) => a.between(s, e),
            (
                TemporalArray::Datetime64(a),
                TemporalArray::Datetime64(s),
                TemporalArray::Datetime64(e),
            ) => a.between(s, e),
            (TemporalArray::Null, _, _)
            | (_, TemporalArray::Null, _)
            | (_, _, TemporalArray::Null) => Err(MinarrowError::NullError { message: None }),
            _ => Err(MinarrowError::TypeError {
                from: "TemporalArray",
                to: "TemporalArray",
                message: Some("Mismatched temporal variants".to_string()),
            }),
        }
    }

    // Truncation - delegate, wrap result back into enum variant

    fn truncate<P: Into<TimePeriod>>(&self, period: P) -> Self {
        let period = period.into();
        match self {
            TemporalArray::Datetime32(arr) => {
                TemporalArray::Datetime32(Arc::new(arr.truncate(period)))
            }
            TemporalArray::Datetime64(arr) => {
                TemporalArray::Datetime64(Arc::new(arr.truncate(period)))
            }
            TemporalArray::Null => TemporalArray::Null,
        }
    }

    fn truncate_week(&self, first_day: Option<Weekday>) -> Self {
        match self {
            TemporalArray::Datetime32(arr) => {
                TemporalArray::Datetime32(Arc::new(arr.truncate_week(first_day)))
            }
            TemporalArray::Datetime64(arr) => {
                TemporalArray::Datetime64(Arc::new(arr.truncate_week(first_day)))
            }
            TemporalArray::Null => TemporalArray::Null,
        }
    }

    fn us(&self) -> Self {
        match self {
            TemporalArray::Datetime32(arr) => TemporalArray::Datetime32(Arc::new(arr.us())),
            TemporalArray::Datetime64(arr) => TemporalArray::Datetime64(Arc::new(arr.us())),
            TemporalArray::Null => TemporalArray::Null,
        }
    }

    fn ms(&self) -> Self {
        match self {
            TemporalArray::Datetime32(arr) => TemporalArray::Datetime32(Arc::new(arr.ms())),
            TemporalArray::Datetime64(arr) => TemporalArray::Datetime64(Arc::new(arr.ms())),
            TemporalArray::Null => TemporalArray::Null,
        }
    }

    fn sec(&self) -> Self {
        match self {
            TemporalArray::Datetime32(arr) => TemporalArray::Datetime32(Arc::new(arr.sec())),
            TemporalArray::Datetime64(arr) => TemporalArray::Datetime64(Arc::new(arr.sec())),
            TemporalArray::Null => TemporalArray::Null,
        }
    }

    fn min(&self) -> Self {
        match self {
            TemporalArray::Datetime32(arr) => TemporalArray::Datetime32(Arc::new(arr.min())),
            TemporalArray::Datetime64(arr) => TemporalArray::Datetime64(Arc::new(arr.min())),
            TemporalArray::Null => TemporalArray::Null,
        }
    }

    fn hr(&self) -> Self {
        match self {
            TemporalArray::Datetime32(arr) => TemporalArray::Datetime32(Arc::new(arr.hr())),
            TemporalArray::Datetime64(arr) => TemporalArray::Datetime64(Arc::new(arr.hr())),
            TemporalArray::Null => TemporalArray::Null,
        }
    }

    fn week(&self) -> Self {
        match self {
            TemporalArray::Datetime32(arr) => TemporalArray::Datetime32(Arc::new(arr.week())),
            TemporalArray::Datetime64(arr) => TemporalArray::Datetime64(Arc::new(arr.week())),
            TemporalArray::Null => TemporalArray::Null,
        }
    }

    // Type Casting

    fn cast_time_unit(&self, new_unit: TimeUnit) -> Result<Self, MinarrowError> {
        match self {
            TemporalArray::Datetime32(arr) => Ok(TemporalArray::Datetime32(Arc::new(
                arr.cast_time_unit(new_unit)?,
            ))),
            TemporalArray::Datetime64(arr) => Ok(TemporalArray::Datetime64(Arc::new(
                arr.cast_time_unit(new_unit)?,
            ))),
            TemporalArray::Null => Err(MinarrowError::NullError { message: None }),
        }
    }
}

impl Display for TemporalArray {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            TemporalArray::Datetime32(arr) => {
                write_temporal_array_with_header(f, "Datetime32", arr.as_ref())
            }
            TemporalArray::Datetime64(arr) => {
                write_temporal_array_with_header(f, "Datetime64", arr.as_ref())
            }
            TemporalArray::Null => writeln!(f, "TemporalArray::Null [0 values]"),
        }
    }
}

/// Writes the standard header, then delegates to the contained array's Display.
fn write_temporal_array_with_header(
    f: &mut Formatter<'_>,
    dtype: &str,
    arr: &(impl MaskedArray + Display + ?Sized),
) -> std::fmt::Result {
    writeln!(
        f,
        "TemporalArray [{dtype}] [{} values] (null count: {})",
        arr.len(),
        arr.null_count()
    )?;
    Display::fmt(arr, f)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Dt, arr_dt32, arr_dt64};
    use std::ptr::from_ref;

    #[test]
    fn test_temporal_array_variant_numbers() {
        fn number(array: &TemporalArray) -> u8 {
            // SAFETY: The first byte of a `repr(C, u8)` enum is always its variant number.
            unsafe { from_ref(array).cast::<u8>().read() }
        }

        assert_eq!(number(&TemporalArray::Null), 0);
        assert_eq!(number(&arr_dt32![Dt::Date32; 1, 2].dt()), 1);
        assert_eq!(number(&arr_dt64![Dt::Date64; 1, 2].dt()), 2);
        assert_eq!(number(&TemporalArray::default()), 0);
    }

    #[test]
    fn test_temporal_array_size_and_alignment() {
        assert_eq!((size_of::<TemporalArray>(), align_of::<TemporalArray>()), (64, 64));
    }
}
