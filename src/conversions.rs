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

//! # **Conversions & Views** - *Most To/From Boilerplate Implements Here*
//!
//! Implementations that convert between Minarrow array types and wire them into the
//! unified [`Array`] enum, plus `View` impls where the `views` feature is enabled.
//!
//! ## What’s included
//! - **Numeric <-> Numeric**
//!   - *Widening* `From<&IntegerArray<S>> for IntegerArray<D>` and `From<&IntegerArray<S>> for FloatArray<D>`.
//!   - *Narrowing / signedness changes* via `TryFrom<&IntegerArray<S>> for IntegerArray<D>` with
//!     [`MinarrowError::Overflow`] on out-of-range values.
//! - **Float <-> Integer**
//!   - `TryFrom<&FloatArray<F>> for IntegerArray<I>` with strict checks (finite + exact truncation);
////!     returns [`MinarrowError::LossyCast`] if fidelity is lost.
//! - **Booleans <-> Primitives**
//!   - `From<&BooleanArray<u8>>` to integer/float (true->1/1.0, false->0/0.0).
//!   - `From<&IntegerArray<T>>` / `From<&FloatArray<T>>` to `BooleanArray<u8>` (non-zero -> true).
//! - **Numerics/Booleans -> Strings**
//!   - `From<&IntegerArray<T>>`, `From<&FloatArray<T>>`, and `From<&BooleanArray<u8>>` to
//!     `StringArray<u32>` (UTF-8), preserving null masks.
//! - **Strings <-> Categoricals**
//!   - `TryFrom<&StringArray<Off>> for CategoricalArray<Idx>` builds a dictionary with stable codes.
//!   - `TryFrom<StringAVT<Off>> for CategoricalArray<Idx>` converts a string array window in place.
//!   - `TryFrom<&CategoricalArray<Idx>> for StringArray<Off>` materialises codes back to UTF-8.
//!   - Widening/narrowing categorical index conversions (`From`/`TryFrom`) with overflow checks.
//! - **String offset width changes**
//!   - `From<&StringArray<u32>> for StringArray<u64>` and `TryFrom<&StringArray<u64>> for StringArray<u32>`.
//! - **Datetime conversions** *(feature `datetime`)*
//!   - Integer view of datetimes and width changes between `DatetimeArray<i32>` and `DatetimeArray<i64>`.
//! - **Into [`Array`] enum**
//!   - `From<Arc<...>> for Array` and `From<...> for Array` for all core variants,
//!     using cheap `Arc` clones for zero-copy wrapping.
//! - **`View` trait impls** *(feature `views`)*
//!   - Provides `BufferT` for owned and `Arc` array variants so you can call `.view(...)` / `.view_tuple(...)`.
//!
//! ## Null masks & semantics
//! Unless noted, conversions **preserve the source null mask**. Errors are explicit:
//! overflows use [`MinarrowError::Overflow`]; inexact float->int casts use [`MinarrowError::LossyCast`].
//!
//! ## Feature gates
//! Some conversions are available only with `extended_numeric_types`, `extended_categorical`,
//! `large_string`, `datetime`, or `views`. Enable the features you need in `Cargo.toml`.

use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::convert::{From, TryFrom};
use std::hash::{BuildHasher, Hasher};
use std::sync::Arc;

use crate::enums::error::MinarrowError;
use crate::traits::concatenate::Concatenate;
#[cfg(feature = "views")]
use crate::traits::view::View;
use crate::{
    Array, Bitmask, BooleanArray, CategoricalArray, FloatArray, Integer, IntegerArray,
    NumericArray, StringAVT, StringArray, TextArray, Vec64,
};
use num_traits::FromPrimitive;

#[cfg(feature = "datetime")]
use crate::{Dt, DatetimeArray, TemporalArray, TimeUnit};

#[cfg(feature = "scalar_type")]
use crate::Scalar;
#[cfg(all(feature = "scalar_type", feature = "views"))]
use crate::{ArrayV, TableV};
#[cfg(all(feature = "scalar_type", feature = "chunked"))]
use crate::{SuperArray, SuperTable};
#[cfg(all(feature = "scalar_type", feature = "chunked", feature = "views"))]
use crate::{SuperArrayV, SuperTableV};
#[cfg(all(feature = "scalar_type", feature = "cube"))]
use crate::Cube;
#[cfg(all(feature = "scalar_type", feature = "matrix"))]
use crate::Matrix;
#[cfg(all(feature = "scalar_type", feature = "ndarray"))]
use crate::{Float, NdArray};
#[cfg(all(feature = "scalar_type", feature = "xarray"))]
use crate::XArray;
#[cfg(all(feature = "scalar_type", feature = "matrix", feature = "views"))]
use crate::MatrixV;
#[cfg(all(feature = "scalar_type", feature = "ndarray", feature = "views"))]
use crate::NdArrayV;
#[cfg(all(feature = "scalar_type", feature = "ndarray", feature = "chunked"))]
use crate::SuperNdArray;
#[cfg(all(feature = "scalar_type", feature = "ndarray", feature = "chunked", feature = "views"))]
use crate::SuperNdArrayV;

// Integer <-> Float

macro_rules! int_to_float_from {
    ($src:ty, $dst:ty) => {
        impl From<&IntegerArray<$src>> for FloatArray<$dst> {
            fn from(src: &IntegerArray<$src>) -> Self {
                let data = src.data.iter().map(|&x| x as $dst).collect();
                FloatArray {
                    data,
                    null_mask: src.null_mask.clone(),
                }
            }
        }
    };
}

#[cfg(feature = "extended_numeric_types")]
int_to_float_from!(i8, f32);
#[cfg(feature = "extended_numeric_types")]
int_to_float_from!(i8, f64);
#[cfg(feature = "extended_numeric_types")]
int_to_float_from!(i16, f32);
#[cfg(feature = "extended_numeric_types")]
int_to_float_from!(i16, f64);
int_to_float_from!(i32, f32);
int_to_float_from!(i32, f64);
int_to_float_from!(i64, f32);
int_to_float_from!(i64, f64);
#[cfg(feature = "extended_numeric_types")]
int_to_float_from!(u8, f32);
#[cfg(feature = "extended_numeric_types")]
int_to_float_from!(u8, f64);
#[cfg(feature = "extended_numeric_types")]
int_to_float_from!(u16, f32);
#[cfg(feature = "extended_numeric_types")]
int_to_float_from!(u16, f64);
int_to_float_from!(u32, f32);
int_to_float_from!(u32, f64);
int_to_float_from!(u64, f32);
int_to_float_from!(u64, f64);

macro_rules! int_to_int_from {
    ($src:ty, $dst:ty) => {
        impl From<&IntegerArray<$src>> for IntegerArray<$dst> {
            fn from(src: &IntegerArray<$src>) -> Self {
                let data = src.data.iter().map(|&x| x as $dst).collect();
                IntegerArray {
                    data,
                    null_mask: src.null_mask.clone(),
                }
            }
        }
    };
}

int_to_int_from!(i32, i64);
int_to_int_from!(i32, u64);
int_to_int_from!(u32, u64);
int_to_int_from!(u32, i64);

#[cfg(feature = "extended_numeric_types")]
int_to_int_from!(i8, i16);
#[cfg(feature = "extended_numeric_types")]
int_to_int_from!(i8, i32);
#[cfg(feature = "extended_numeric_types")]
int_to_int_from!(i8, i64);
#[cfg(feature = "extended_numeric_types")]
int_to_int_from!(i8, u16);
#[cfg(feature = "extended_numeric_types")]
int_to_int_from!(i8, u32);
#[cfg(feature = "extended_numeric_types")]
int_to_int_from!(i8, u64);
#[cfg(feature = "extended_numeric_types")]
int_to_int_from!(i16, i32);
#[cfg(feature = "extended_numeric_types")]
int_to_int_from!(i16, i64);
#[cfg(feature = "extended_numeric_types")]
int_to_int_from!(i16, u32);
#[cfg(feature = "extended_numeric_types")]
int_to_int_from!(i16, u64);

#[cfg(feature = "extended_numeric_types")]
int_to_int_from!(u8, u16);
#[cfg(feature = "extended_numeric_types")]
int_to_int_from!(u8, u32);
#[cfg(feature = "extended_numeric_types")]
int_to_int_from!(u8, u64);
#[cfg(feature = "extended_numeric_types")]
int_to_int_from!(u8, i16);
#[cfg(feature = "extended_numeric_types")]
int_to_int_from!(u8, i32);
#[cfg(feature = "extended_numeric_types")]
int_to_int_from!(u8, i64);
#[cfg(feature = "extended_numeric_types")]
int_to_int_from!(u16, u32);
#[cfg(feature = "extended_numeric_types")]
int_to_int_from!(u16, u64);
#[cfg(feature = "extended_numeric_types")]
int_to_int_from!(u16, i32);
#[cfg(feature = "extended_numeric_types")]
int_to_int_from!(u16, i64);

// TryFrom impls for IntegerArray<T> -> IntegerArray<U> (narrowing/signedness)

macro_rules! int_to_int_tryfrom {
    ($src:ty, $dst:ty) => {
        impl TryFrom<&IntegerArray<$src>> for IntegerArray<$dst> {
            type Error = MinarrowError;
            fn try_from(src: &IntegerArray<$src>) -> Result<Self, Self::Error> {
                let mut data = Vec64::with_capacity(src.data.len());
                for &x in &src.data {
                    let v = <$dst>::try_from(x).map_err(|_| MinarrowError::Overflow {
                        value: x.to_string(),
                        target: stringify!($dst),
                    })?;
                    data.push(v);
                }
                Ok(IntegerArray {
                    data: data.into(),
                    null_mask: src.null_mask.clone(),
                })
            }
        }
    };
}

// All lossily/narrowing/signedness-changing combinations
int_to_int_tryfrom!(i64, u32);
int_to_int_tryfrom!(u64, i32);
int_to_int_tryfrom!(u64, u32);
int_to_int_tryfrom!(i64, i32);
int_to_int_tryfrom!(i64, u64);
int_to_int_tryfrom!(u32, i32);
int_to_int_tryfrom!(u64, i64);
int_to_int_tryfrom!(i32, u32);

#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(i16, i8);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(i32, i8);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(i32, i16);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(i64, i8);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(i64, i16);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(u16, u8);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(u32, u8);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(u32, u16);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(u64, u8);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(u64, u16);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(i8, u8);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(i16, u8);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(i16, u16);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(i32, u8);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(i32, u16);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(i64, u8);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(i64, u16);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(u8, i8);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(u16, i8);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(u16, i16);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(u32, i8);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(u32, i16);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(u64, i8);
#[cfg(feature = "extended_numeric_types")]
int_to_int_tryfrom!(u64, i16);

macro_rules! float_to_float_from {
    ($src:ty, $dst:ty) => {
        impl From<&FloatArray<$src>> for FloatArray<$dst> {
            fn from(src: &FloatArray<$src>) -> Self {
                let data = src.data.iter().map(|&x| x as $dst).collect();
                FloatArray {
                    data,
                    null_mask: src.null_mask.clone(),
                }
            }
        }
    };
}
float_to_float_from!(f32, f32);
float_to_float_from!(f32, f64);
float_to_float_from!(f64, f32);
float_to_float_from!(f64, f64);

macro_rules! float_to_int_tryfrom {
    ($src:ty, $dst:ty) => {
        impl TryFrom<&FloatArray<$src>> for IntegerArray<$dst> {
            type Error = MinarrowError;
            fn try_from(src: &FloatArray<$src>) -> Result<Self, Self::Error> {
                let mut data = Vec64::with_capacity(src.data.len());
                for &v in src.data.iter() {
                    // Accept only values that are finite and within target bounds
                    if !v.is_finite() {
                        return Err(MinarrowError::LossyCast {
                            value: v.to_string(),
                            target: stringify!($dst),
                        });
                    }
                    let cast = v as $dst;
                    // Reverse cast and check for fidelity (handles over/underflow and truncation)
                    if cast as $src != v.trunc() {
                        return Err(MinarrowError::LossyCast {
                            value: v.to_string(),
                            target: stringify!($dst),
                        });
                    }
                    data.push(cast);
                }
                Ok(IntegerArray {
                    data: data.into(),
                    null_mask: src.null_mask.clone(),
                })
            }
        }
    };
}

float_to_int_tryfrom!(f32, i64);
float_to_int_tryfrom!(f64, i64);
float_to_int_tryfrom!(f32, i32);
float_to_int_tryfrom!(f64, i32);
float_to_int_tryfrom!(f32, u32);
float_to_int_tryfrom!(f64, u32);
float_to_int_tryfrom!(f32, u64);
float_to_int_tryfrom!(f64, u64);

// Macro to implement From<&BooleanArray<u8>> for IntegerArray<T> and FloatArray<T>
macro_rules! bool_to_primitive_from {
    ($($ity:ty => $one:expr, $zero:expr),* ; $($fty:ty => $fone:expr, $fzero:expr),*) => {
        $(
            impl From<&BooleanArray<u8>> for IntegerArray<$ity> {
                fn from(src: &BooleanArray<u8>) -> Self {
                    let n = src.len();
                    let mut data = Vec64::with_capacity(n);
                    for i in 0..n {
                        data.push(if unsafe { src.data.get_unchecked(i) } { $one } else { $zero });
                    }
                    IntegerArray { data: data.into(), null_mask: src.null_mask.clone() }
                }
            }
        )*
        $(
            impl From<&BooleanArray<u8>> for FloatArray<$fty> {
                fn from(src: &BooleanArray<u8>) -> Self {
                    let n = src.len();
                    let mut data = Vec64::with_capacity(n);
                    for i in 0..n {
                        data.push(if unsafe { src.data.get_unchecked(i) } { $fone } else { $fzero });
                    }
                    FloatArray { data: data.into(), null_mask: src.null_mask.clone() }
                }
            }
        )*
    };
}

// Usage
bool_to_primitive_from!(
    i32 => 1, 0,
    i64 => 1, 0,
    u32 => 1, 0,
    u64 => 1, 0;
    f32 => 1.0, 0.0,
    f64 => 1.0, 0.0
);

// IntegerArray<T> -> BooleanArray<u8>
macro_rules! int_to_bool_from {
    ($src:ty) => {
        impl From<&IntegerArray<$src>> for BooleanArray<u8> {
            fn from(src: &IntegerArray<$src>) -> Self {
                let mut data = Bitmask::with_capacity(src.data.len());
                for (i, &v) in src.data.iter().enumerate() {
                    // Any non-zero value is true
                    data.set(i, v != 0);
                }
                // Null mask remains identical
                BooleanArray::new(data, src.null_mask.clone())
            }
        }
    };
}

int_to_bool_from!(i32);
int_to_bool_from!(u32);
int_to_bool_from!(i64);
int_to_bool_from!(u64);

#[cfg(feature = "extended_numeric_types")]
int_to_bool_from!(i8);
#[cfg(feature = "extended_numeric_types")]
int_to_bool_from!(u8);
#[cfg(feature = "extended_numeric_types")]
int_to_bool_from!(i16);
#[cfg(feature = "extended_numeric_types")]
int_to_bool_from!(u16);

// FloatArray<T> -> BooleanArray<u8>
macro_rules! float_to_bool_from {
    ($src:ty) => {
        impl From<&FloatArray<$src>> for BooleanArray<u8> {
            fn from(src: &FloatArray<$src>) -> Self {
                let mut data = Bitmask::with_capacity(src.data.len());
                for (i, &v) in src.data.iter().enumerate() {
                    data.set(i, v != 0.0);
                }
                BooleanArray::new(data, src.null_mask.clone())
            }
        }
    };
}

float_to_bool_from!(f32);
float_to_bool_from!(f64);

// Primitive to string
macro_rules! numeric_to_string {
    ($src:ty) => {
        impl From<&$src> for StringArray<u32> {
            fn from(src: &$src) -> Self {
                let mut data = Vec64::new();
                let mut offsets = Vec64::with_capacity(src.data.len() + 1);
                let mut offset = 0u32;
                offsets.push(offset);
                for v in src.data.iter() {
                    let s = v.to_string();
                    let bytes = s.as_bytes();
                    data.extend_from_slice(bytes);
                    offset += bytes.len() as u32;
                    offsets.push(offset);
                }
                StringArray {
                    offsets: offsets.into(),
                    data: data.into(),
                    null_mask: src.null_mask.clone(),
                }
            }
        }
    };
}

#[cfg(feature = "extended_numeric_types")]
numeric_to_string!(IntegerArray<i8>);
#[cfg(feature = "extended_numeric_types")]
numeric_to_string!(IntegerArray<u8>);
#[cfg(feature = "extended_numeric_types")]
numeric_to_string!(IntegerArray<i16>);
#[cfg(feature = "extended_numeric_types")]
numeric_to_string!(IntegerArray<u16>);
numeric_to_string!(IntegerArray<i32>);
numeric_to_string!(IntegerArray<u32>);
numeric_to_string!(IntegerArray<i64>);
numeric_to_string!(IntegerArray<u64>);
numeric_to_string!(FloatArray<f32>);
numeric_to_string!(FloatArray<f64>);

impl From<&BooleanArray<u8>> for StringArray<u32> {
    fn from(src: &BooleanArray<u8>) -> Self {
        let n = src.len();
        let mut data = Vec64::new();
        let mut offsets = Vec64::with_capacity(n + 1);
        let mut offset = 0u32;
        offsets.push(offset);
        for i in 0..n {
            let s = if unsafe { src.data.get_unchecked(i) } {
                "1"
            } else {
                "0"
            };
            let bytes = s.as_bytes();
            data.extend_from_slice(bytes);
            offset += bytes.len() as u32;
            offsets.push(offset);
        }
        StringArray {
            offsets: offsets.into(),
            data: data.into(),
            null_mask: src.null_mask.clone(),
        }
    }
}

// Categorical <-> String

/// Multiplier for the folded multiply in [`DictKeyHasher`].
const DICT_KEY_MULTIPLIER: u64 = 0x5851_F42D_4C95_7F2D;

/// Hash state for the dictionary lookup in the string to categorical
/// conversion.
///
/// The seed is drawn from the standard library's randomised `RandomState`
/// once per conversion, ensuring hash values differ between conversions and
/// processes.
#[derive(Clone, Copy)]
struct DictKeyState(u64);

impl DictKeyState {
    fn new() -> Self {
        Self(RandomState::new().hash_one(0u8))
    }
}

impl BuildHasher for DictKeyState {
    type Hasher = DictKeyHasher;

    #[inline(always)]
    fn build_hasher(&self) -> DictKeyHasher {
        DictKeyHasher(self.0)
    }
}

/// Hasher for the `&str` keys of the string to categorical dictionary.
///
/// Key bytes are read in 8-byte little-endian words, with the length mixed
/// in first, and each word is combined through a folded multiply. Codes and
/// dictionary order come from first appearance. This ensures the hasher affects
/// speed rather than the result.
struct DictKeyHasher(u64);

impl DictKeyHasher {
    #[inline(always)]
    fn mix(&mut self, word: u64) {
        let product = (self.0 ^ word) as u128 * DICT_KEY_MULTIPLIER as u128;
        self.0 = (product as u64) ^ ((product >> 64) as u64);
    }
}

impl Hasher for DictKeyHasher {
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        self.mix(bytes.len() as u64);
        let mut words = bytes.chunks_exact(8);
        for word in &mut words {
            self.mix(u64::from_le_bytes(word.try_into().unwrap()));
        }
        let tail = words.remainder();
        if !tail.is_empty() {
            let mut buf = [0u8; 8];
            buf[..tail.len()].copy_from_slice(tail);
            self.mix(u64::from_le_bytes(buf));
        }
    }

    #[inline(always)]
    fn write_u8(&mut self, i: u8) {
        self.mix(i as u64);
    }

    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }
}

// ---------- String<Idx>  ->  Categorical<Idx> ----------
macro_rules! string_to_cat {
    ($off:ty, $idx:ty) => {
        impl TryFrom<&StringArray<$off>> for CategoricalArray<$idx> {
            type Error = MinarrowError;

            fn try_from(src: &StringArray<$off>) -> Result<Self, Self::Error> {
                CategoricalArray::try_from((src, 0, src.offsets.len().saturating_sub(1)))
            }
        }

        /// Converts the string array window to a categorical array.
        ///
        /// The window is read in place, and the result holds only the
        /// window's rows with codes assigned in order of first appearance.
        /// Returns `MinarrowError::IndexError` when the window extends past
        /// the end of the array.
        impl<'a> TryFrom<StringAVT<'a, $off>> for CategoricalArray<$idx> {
            type Error = MinarrowError;

            fn try_from(
                (src, offset, len): StringAVT<'a, $off>,
            ) -> Result<Self, Self::Error> {
                let n_rows = src.offsets.len().saturating_sub(1);
                if offset + len > n_rows {
                    return Err(MinarrowError::IndexError(format!(
                        "String window {}..{} is out of bounds for an array of length {}",
                        offset,
                        offset + len,
                        n_rows
                    )));
                }

                // The window's byte range is validated as UTF-8 once. Rows
                // whose bytes lie inside that text on character boundaries
                // are read from it, and any other row takes the per-row
                // slice and validation path with its original errors.
                let text = match (src.offsets.get(offset), src.offsets.get(offset + len)) {
                    (Some(&lo), Some(&hi)) if len > 0 => {
                        let lo = lo.to_usize();
                        src.data
                            .get(lo..hi.to_usize())
                            .and_then(|bytes| std::str::from_utf8(bytes).ok())
                            .map(|text| (lo, text))
                    }
                    _ => None,
                };

                let mut dict =
                    HashMap::<&str, $idx, DictKeyState>::with_hasher(DictKeyState::new());
                let mut uniq = Vec64::new();
                let mut codes = Vec64::with_capacity(len);

                for win in src.offsets[offset..].windows(2).take(len) {
                    let (start, end) = (win[0].to_usize(), win[1].to_usize());
                    let row = text.and_then(|(lo, text)| {
                        text.get(start.wrapping_sub(lo)..end.wrapping_sub(lo))
                    });
                    let s = match row {
                        Some(s) => s,
                        None => {
                            let slice = &src.data[start..end];
                            std::str::from_utf8(slice).map_err(|e| MinarrowError::TypeError {
                                from: "String",
                                to: "Categorical",
                                message: Some(e.to_string()),
                            })?
                        }
                    };

                    let code = *dict.entry(s).or_insert_with(|| {
                        let next = uniq.len();
                        let idx_val: $idx = FromPrimitive::from_usize(next)
                            .ok_or_else(|| MinarrowError::Overflow {
                                value: next.to_string(),
                                target: stringify!($idx),
                            })
                            .unwrap(); // checked above
                        uniq.push(s.to_owned());
                        idx_val
                    });
                    codes.push(code);
                }

                // Whole-array windows reuse the source mask. Partial windows
                // copy their range of the mask into a new bitmask.
                let null_mask = if offset == 0 && len == n_rows {
                    src.null_mask.clone()
                } else {
                    src.null_mask.as_ref().map(|mask| mask.slice_clone(offset, len))
                };

                Ok(CategoricalArray {
                    data: codes.into(),
                    #[cfg(not(feature = "shared_dict"))]
                    unique_values: uniq,
                    #[cfg(feature = "shared_dict")]
                    dictionary: $crate::Dictionary::from(uniq),
                    null_mask,
                })
            }
        }
    };
}

#[cfg(feature = "default_categorical_8")]
string_to_cat!(u32, u8);
#[cfg(feature = "extended_categorical")]
string_to_cat!(u32, u16);
string_to_cat!(u32, u32);
#[cfg(feature = "extended_categorical")]
string_to_cat!(u32, u64);
#[cfg(feature = "default_categorical_8")]
#[cfg(feature = "large_string")]
string_to_cat!(u64, u8);
#[cfg(feature = "extended_categorical")]
#[cfg(feature = "large_string")]
string_to_cat!(u64, u16);
#[cfg(feature = "large_string")]
string_to_cat!(u64, u32);
#[cfg(feature = "extended_categorical")]
#[cfg(feature = "large_string")]
string_to_cat!(u64, u64);

macro_rules! cat_to_string {
    ($idx:ty, $off:ty) => {
        impl TryFrom<&CategoricalArray<$idx>> for StringArray<$off> {
            type Error = MinarrowError;

            fn try_from(src: &CategoricalArray<$idx>) -> Result<Self, Self::Error> {
                let mut data = Vec64::new();
                let mut offsets = Vec64::with_capacity(src.data.len() + 1);
                let mut pos: $off = <$off>::from(0u8); // starting offset = 0
                offsets.push(pos);

                for &code in &src.data {
                    let idx = code.to_usize();
                    // A code that indexes past the dictionary resolves to the
                    // empty string rather than indexing out of bounds.
                    let s = src.unique_values().get(idx).map(|s| s.as_str()).unwrap_or("");
                    let bytes = s.as_bytes();
                    data.extend_from_slice(bytes);

                    // checked add in native width
                    let added =
                        <$off>::try_from(bytes.len()).map_err(|_| MinarrowError::Overflow {
                            value: bytes.len().to_string(),
                            target: stringify!($off),
                        })?;
                    pos = pos.checked_add(added).ok_or(MinarrowError::Overflow {
                        value: added.to_string(),
                        target: stringify!($off),
                    })?;
                    offsets.push(pos);
                }

                Ok(StringArray {
                    offsets: offsets.into(),
                    data: data.into(),
                    null_mask: src.null_mask.clone(),
                })
            }
        }
    };
}

#[cfg(feature = "default_categorical_8")]
cat_to_string!(u8, u32);
#[cfg(feature = "extended_categorical")]
cat_to_string!(u16, u32);
cat_to_string!(u32, u32);
#[cfg(feature = "extended_categorical")]
cat_to_string!(u64, u32);
#[cfg(feature = "default_categorical_8")]
#[cfg(feature = "large_string")]
cat_to_string!(u8, u64);
#[cfg(feature = "large_string")]
#[cfg(feature = "extended_categorical")]
cat_to_string!(u16, u64);
#[cfg(feature = "large_string")]
cat_to_string!(u32, u64);
#[cfg(feature = "large_string")]
#[cfg(feature = "extended_categorical")]
cat_to_string!(u64, u64);

// =
// StringArray<T>  ⇄  StringArray<U>
// =

#[cfg(feature = "large_string")]
impl From<&StringArray<u32>> for StringArray<u64> {
    fn from(src: &StringArray<u32>) -> Self {
        let offsets = src
            .offsets
            .iter()
            .map(|&o| o as u64)
            .collect::<Vec64<u64>>();
        Self {
            offsets: offsets.into(),
            data: src.data.clone(),
            null_mask: src.null_mask.clone(),
        }
    }
}

#[cfg(feature = "large_string")]
impl TryFrom<&StringArray<u64>> for StringArray<u32> {
    type Error = MinarrowError;
    fn try_from(src: &StringArray<u64>) -> Result<Self, Self::Error> {
        let mut offsets = Vec64::with_capacity(src.offsets.len());
        for &o in &src.offsets {
            offsets.push(u32::try_from(o).map_err(|_| MinarrowError::Overflow {
                value: o.to_string(),
                target: "u32",
            })?);
        }
        Ok(Self {
            offsets: offsets.into(),
            data: src.data.clone(),
            null_mask: src.null_mask.clone(),
        })
    }
}

#[cfg(any(feature = "default_categorical_8", feature = "extended_categorical"))]
macro_rules! cat_to_cat_widen {
    ($src:ty, $dst:ty) => {
        impl From<&CategoricalArray<$src>> for CategoricalArray<$dst> {
            fn from(src: &CategoricalArray<$src>) -> Self {
                let data = src.data.iter().map(|&x| x as $dst).collect();
                let values: Vec<String> = src.unique_values().to_vec();
                CategoricalArray {
                    data,
                    #[cfg(not(feature = "shared_dict"))]
                    unique_values: $crate::Vec64::from(values),
                    #[cfg(feature = "shared_dict")]
                    dictionary: $crate::Dictionary::<$dst>::from(values),
                    null_mask: src.null_mask.clone(),
                }
            }
        }
    };
}

#[cfg(any(feature = "default_categorical_8", feature = "extended_categorical"))]
macro_rules! cat_to_cat_narrow {
    ($src:ty, $dst:ty) => {
        impl TryFrom<&CategoricalArray<$src>> for CategoricalArray<$dst> {
            type Error = MinarrowError;
            fn try_from(src: &CategoricalArray<$src>) -> Result<Self, Self::Error> {
                let mut data = Vec64::with_capacity(src.data.len());
                for (i, &v) in src.data.iter().enumerate() {
                    data.push(match <$dst>::try_from(v) {
                        Ok(code) => code,
                        // Null rows may contain codes that do not fit, which are replaced with 0.
                        Err(_) if src.null_mask.as_ref().is_some_and(|mask| !mask.get(i)) => 0,
                        Err(_) => {
                            return Err(MinarrowError::Overflow {
                                value: v.to_string(),
                                target: stringify!($dst),
                            });
                        }
                    });
                }
                let values: Vec<String> = src.unique_values().to_vec();
                #[cfg(feature = "shared_dict")]
                let dictionary = $crate::Dictionary::<$dst>::default();
                #[cfg(feature = "shared_dict")]
                for value in &values {
                    dictionary.add_cat(value)?;
                }
                Ok(CategoricalArray {
                    data: data.into(),
                    #[cfg(not(feature = "shared_dict"))]
                    unique_values: $crate::Vec64::from(values),
                    #[cfg(feature = "shared_dict")]
                    dictionary,
                    null_mask: src.null_mask.clone(),
                })
            }
        }
    };
}

#[cfg(feature = "default_categorical_8")]
cat_to_cat_widen!(u8, u16);
#[cfg(feature = "default_categorical_8")]
cat_to_cat_widen!(u8, u32);
#[cfg(feature = "default_categorical_8")]
cat_to_cat_widen!(u8, u64);
#[cfg(feature = "extended_categorical")]
cat_to_cat_widen!(u16, u32);
#[cfg(feature = "extended_categorical")]
cat_to_cat_widen!(u16, u64);
#[cfg(feature = "extended_categorical")]
cat_to_cat_widen!(u32, u64);
#[cfg(feature = "default_categorical_8")]
cat_to_cat_narrow!(u16, u8);
#[cfg(feature = "default_categorical_8")]
cat_to_cat_narrow!(u32, u8);
#[cfg(feature = "default_categorical_8")]
cat_to_cat_narrow!(u64, u8);
#[cfg(feature = "extended_categorical")]
cat_to_cat_narrow!(u32, u16);
#[cfg(feature = "extended_categorical")]
cat_to_cat_narrow!(u64, u16);
#[cfg(feature = "extended_categorical")]
cat_to_cat_narrow!(u64, u32);

// identity conversions (Arc-clone) for completeness
#[cfg(feature = "default_categorical_8")]
impl From<&CategoricalArray<u8>> for CategoricalArray<u8> {
    fn from(c: &CategoricalArray<u8>) -> Self {
        c.clone()
    }
}
#[cfg(feature = "extended_categorical")]
impl From<&CategoricalArray<u16>> for CategoricalArray<u16> {
    fn from(c: &CategoricalArray<u16>) -> Self {
        c.clone()
    }
}
#[cfg(feature = "extended_categorical")]
impl From<&CategoricalArray<u64>> for CategoricalArray<u64> {
    fn from(c: &CategoricalArray<u64>) -> Self {
        c.clone()
    }
}

// Datetime -> Integer
#[cfg(feature = "datetime")]
impl<T: Copy> From<&DatetimeArray<T>> for IntegerArray<T> {
    fn from(src: &DatetimeArray<T>) -> Self {
        IntegerArray {
            data: src.data.clone(),
            null_mask: src.null_mask.clone(),
        }
    }
}

// Datetime <-> Datetime
//
// Width conversions keep the stored values and their time unit. Times of day keep
// their variant at the new width. Widened `Date32` values are typed `Timestamp` in
// days, and narrow back to `Date32`. `Date64`, `Duration64` and other `Timestamp`
// types have no 32-bit form, and narrowing them returns an error.
#[cfg(feature = "datetime")]
impl TryFrom<&DatetimeArray<i64>> for DatetimeArray<i32> {
    type Error = MinarrowError;
    fn try_from(src: &DatetimeArray<i64>) -> Result<Self, Self::Error> {
        let dtype = match &src.dtype {
            Dt::Time64(unit) => Dt::Time32(*unit),
            Dt::Timestamp(TimeUnit::Days, _) => Dt::Date32,
            // 32-bit types pass through unchanged.
            Dt::Date32 | Dt::Time32(_) => {
                src.dtype.clone()
            }
            Dt::Date64 | Dt::Duration64(_) | Dt::Timestamp(_, _) | Dt::Interval(_) => {
                return Err(MinarrowError::IncompatibleTypeError {
                    from: "DatetimeArray<i64>",
                    to: "DatetimeArray<i32>",
                    message: Some(format!("{} has no 32-bit temporal type", src.dtype)),
                });
            }
        };
        let mut data = Vec64::with_capacity(src.data.len());
        for &v in &src.data {
            if v < i32::MIN as i64 || v > i32::MAX as i64 {
                return Err(MinarrowError::Overflow {
                    value: v.to_string(),
                    target: "i32",
                });
            }
            data.push(v as i32);
        }
        Ok(DatetimeArray {
            data: data.into(),
            null_mask: src.null_mask.clone(),
            dtype,
        })
    }
}

#[cfg(feature = "datetime")]
impl From<&DatetimeArray<i32>> for DatetimeArray<i64> {
    fn from(src: &DatetimeArray<i32>) -> Self {
        let dtype = match &src.dtype {
            // 64-bit day counts are typed `Timestamp` in days, as `Date64` is in milliseconds.
            Dt::Date32 => Dt::Timestamp(TimeUnit::Days, None),
            Dt::Time32(unit) => Dt::Time64(*unit),
            // 64-bit types pass through unchanged.
            Dt::Date64
            | Dt::Time64(_)
            | Dt::Duration64(_)
            | Dt::Timestamp(_, _)
            | Dt::Interval(_) => src.dtype.clone(),
        };
        let data = src.data.iter().map(|&v| v as i64).collect();
        DatetimeArray {
            data,
            null_mask: src.null_mask.clone(),
            dtype,
        }
    }
}

// --------------------------------
//      From Arc<T> for Array
// --------------------------------

// --------- NumericArray Variants ---------

#[cfg(feature = "extended_numeric_types")]
impl From<Arc<IntegerArray<i8>>> for Array {
    fn from(a: Arc<IntegerArray<i8>>) -> Self {
        Array::NumericArray(NumericArray::Int8(a))
    }
}

#[cfg(feature = "views")]
#[cfg(feature = "extended_numeric_types")]
impl View for Arc<IntegerArray<i8>> {
    type BufferT = i8;
}

#[cfg(feature = "extended_numeric_types")]
impl From<Arc<IntegerArray<i16>>> for Array {
    fn from(a: Arc<IntegerArray<i16>>) -> Self {
        Array::NumericArray(NumericArray::Int16(a))
    }
}

#[cfg(feature = "views")]
#[cfg(feature = "extended_numeric_types")]
impl View for Arc<IntegerArray<i16>> {
    type BufferT = i16;
}

impl From<Arc<IntegerArray<i32>>> for Array {
    fn from(a: Arc<IntegerArray<i32>>) -> Self {
        Array::NumericArray(NumericArray::Int32(a))
    }
}

#[cfg(feature = "views")]
impl View for Arc<IntegerArray<i32>> {
    type BufferT = i32;
}

impl From<Arc<IntegerArray<i64>>> for Array {
    fn from(a: Arc<IntegerArray<i64>>) -> Self {
        Array::NumericArray(NumericArray::Int64(a))
    }
}

#[cfg(feature = "views")]
impl View for Arc<IntegerArray<i64>> {
    type BufferT = i64;
}

#[cfg(feature = "extended_numeric_types")]
impl From<Arc<IntegerArray<u8>>> for Array {
    fn from(a: Arc<IntegerArray<u8>>) -> Self {
        Array::NumericArray(NumericArray::UInt8(a))
    }
}

#[cfg(feature = "views")]
#[cfg(feature = "extended_numeric_types")]
impl View for Arc<IntegerArray<u8>> {
    type BufferT = u8;
}

#[cfg(feature = "extended_numeric_types")]
impl From<Arc<IntegerArray<u16>>> for Array {
    fn from(a: Arc<IntegerArray<u16>>) -> Self {
        Array::NumericArray(NumericArray::UInt16(a))
    }
}

#[cfg(feature = "views")]
#[cfg(feature = "extended_numeric_types")]
impl View for Arc<IntegerArray<u16>> {
    type BufferT = u16;
}

impl From<Arc<IntegerArray<u32>>> for Array {
    fn from(a: Arc<IntegerArray<u32>>) -> Self {
        Array::NumericArray(NumericArray::UInt32(a))
    }
}

#[cfg(feature = "views")]
impl View for Arc<IntegerArray<u32>> {
    type BufferT = u32;
}

impl From<Arc<IntegerArray<u64>>> for Array {
    fn from(a: Arc<IntegerArray<u64>>) -> Self {
        Array::NumericArray(NumericArray::UInt64(a))
    }
}

#[cfg(feature = "views")]
impl View for Arc<IntegerArray<u64>> {
    type BufferT = u64;
}

impl From<Arc<FloatArray<f32>>> for Array {
    fn from(a: Arc<FloatArray<f32>>) -> Self {
        Array::NumericArray(NumericArray::Float32(a))
    }
}

#[cfg(feature = "views")]
impl View for Arc<FloatArray<f32>> {
    type BufferT = f32;
}

impl From<Arc<FloatArray<f64>>> for Array {
    fn from(a: Arc<FloatArray<f64>>) -> Self {
        Array::NumericArray(NumericArray::Float64(a))
    }
}

#[cfg(feature = "views")]
impl View for Arc<FloatArray<f64>> {
    type BufferT = f64;
}

// --------- TemporalArray Variants ---------

#[cfg(feature = "datetime")]
impl From<Arc<DatetimeArray<i32>>> for Array {
    fn from(a: Arc<DatetimeArray<i32>>) -> Self {
        Array::TemporalArray(TemporalArray::Datetime32(a))
    }
}

#[cfg(feature = "views")]
#[cfg(feature = "datetime")]
impl View for Arc<DatetimeArray<i32>> {
    type BufferT = i32;
}

#[cfg(feature = "datetime")]
impl From<Arc<DatetimeArray<i64>>> for Array {
    fn from(a: Arc<DatetimeArray<i64>>) -> Self {
        Array::TemporalArray(TemporalArray::Datetime64(a))
    }
}

#[cfg(feature = "views")]
#[cfg(feature = "datetime")]
impl View for Arc<DatetimeArray<i64>> {
    type BufferT = i64;
}

// --------- TextArray Variants ---------

impl From<Arc<StringArray<u32>>> for Array {
    fn from(a: Arc<StringArray<u32>>) -> Self {
        Array::TextArray(TextArray::String32(a))
    }
}

#[cfg(feature = "views")]
impl View for Arc<StringArray<u32>> {
    type BufferT = u8;
}

#[cfg(feature = "large_string")]
impl From<Arc<StringArray<u64>>> for Array {
    fn from(a: Arc<StringArray<u64>>) -> Self {
        Array::TextArray(TextArray::String64(a))
    }
}

#[cfg(feature = "views")]
#[cfg(feature = "large_string")]
impl View for Arc<StringArray<u64>> {
    type BufferT = u8;
}

#[cfg(feature = "default_categorical_8")]
impl From<Arc<CategoricalArray<u8>>> for Array {
    fn from(a: Arc<CategoricalArray<u8>>) -> Self {
        Array::TextArray(TextArray::Categorical8(a))
    }
}

#[cfg(feature = "views")]
#[cfg(feature = "default_categorical_8")]
impl View for Arc<CategoricalArray<u8>> {
    type BufferT = u8;
}

#[cfg(feature = "extended_categorical")]
impl From<Arc<CategoricalArray<u16>>> for Array {
    fn from(a: Arc<CategoricalArray<u16>>) -> Self {
        Array::TextArray(TextArray::Categorical16(a))
    }
}

#[cfg(feature = "views")]
#[cfg(feature = "extended_categorical")]
impl View for Arc<CategoricalArray<u16>> {
    type BufferT = u16;
}

impl From<Arc<CategoricalArray<u32>>> for Array {
    fn from(a: Arc<CategoricalArray<u32>>) -> Self {
        Array::TextArray(TextArray::Categorical32(a))
    }
}

#[cfg(feature = "views")]
impl View for Arc<CategoricalArray<u32>> {
    type BufferT = u32;
}

#[cfg(feature = "extended_categorical")]
impl From<Arc<CategoricalArray<u64>>> for Array {
    fn from(a: Arc<CategoricalArray<u64>>) -> Self {
        Array::TextArray(TextArray::Categorical64(a))
    }
}

#[cfg(feature = "views")]
#[cfg(feature = "extended_categorical")]
impl View for Arc<CategoricalArray<u64>> {
    type BufferT = u64;
}

// --------- BooleanArray ---------

impl From<Arc<BooleanArray<()>>> for Array {
    fn from(a: Arc<BooleanArray<()>>) -> Self {
        Array::BooleanArray(a)
    }
}

#[cfg(feature = "views")]
impl View for Arc<BooleanArray<()>> {
    type BufferT = u8;
}

// --------------------------------
//      From T for Array
// --------------------------------

#[cfg(feature = "extended_numeric_types")]
impl From<IntegerArray<i8>> for Array {
    fn from(a: IntegerArray<i8>) -> Self {
        Array::NumericArray(NumericArray::Int8(a.into()))
    }
}

#[cfg(feature = "views")]
#[cfg(feature = "extended_numeric_types")]
impl View for IntegerArray<i8> {
    type BufferT = i8;
}

#[cfg(feature = "extended_numeric_types")]
impl From<IntegerArray<i16>> for Array {
    fn from(a: IntegerArray<i16>) -> Self {
        Array::NumericArray(NumericArray::Int16(a.into()))
    }
}

#[cfg(feature = "views")]
#[cfg(feature = "extended_numeric_types")]
impl View for IntegerArray<i16> {
    type BufferT = i16;
}

impl From<IntegerArray<i32>> for Array {
    fn from(a: IntegerArray<i32>) -> Self {
        Array::NumericArray(NumericArray::Int32(a.into()))
    }
}

#[cfg(feature = "views")]
impl View for IntegerArray<i32> {
    type BufferT = i32;
}

impl From<IntegerArray<i64>> for Array {
    fn from(a: IntegerArray<i64>) -> Self {
        Array::NumericArray(NumericArray::Int64(a.into()))
    }
}

#[cfg(feature = "views")]
impl View for IntegerArray<i64> {
    type BufferT = i64;
}

#[cfg(feature = "extended_numeric_types")]
impl From<IntegerArray<u8>> for Array {
    fn from(a: IntegerArray<u8>) -> Self {
        Array::NumericArray(NumericArray::UInt8(a.into()))
    }
}

#[cfg(feature = "views")]
#[cfg(feature = "extended_numeric_types")]
impl View for IntegerArray<u8> {
    type BufferT = u8;
}

#[cfg(feature = "extended_numeric_types")]
impl From<IntegerArray<u16>> for Array {
    fn from(a: IntegerArray<u16>) -> Self {
        Array::NumericArray(NumericArray::UInt16(a.into()))
    }
}

#[cfg(feature = "views")]
#[cfg(feature = "extended_numeric_types")]
impl View for IntegerArray<u16> {
    type BufferT = u16;
}

impl From<IntegerArray<u32>> for Array {
    fn from(a: IntegerArray<u32>) -> Self {
        Array::NumericArray(NumericArray::UInt32(a.into()))
    }
}

#[cfg(feature = "views")]
impl View for IntegerArray<u32> {
    type BufferT = u32;
}

impl From<IntegerArray<u64>> for Array {
    fn from(a: IntegerArray<u64>) -> Self {
        Array::NumericArray(NumericArray::UInt64(a.into()))
    }
}

#[cfg(feature = "views")]
impl View for IntegerArray<u64> {
    type BufferT = u64;
}

impl From<FloatArray<f32>> for Array {
    fn from(a: FloatArray<f32>) -> Self {
        Array::NumericArray(NumericArray::Float32(a.into()))
    }
}

#[cfg(feature = "views")]
impl View for FloatArray<f32> {
    type BufferT = f32;
}

impl From<FloatArray<f64>> for Array {
    fn from(a: FloatArray<f64>) -> Self {
        Array::NumericArray(NumericArray::Float64(a.into()))
    }
}

#[cfg(feature = "views")]
impl View for FloatArray<f64> {
    type BufferT = f64;
}

// --------- DecimalArray Variants ---------

#[cfg(feature = "decimal")]
impl From<crate::DecimalArray<i32>> for Array {
    fn from(a: crate::DecimalArray<i32>) -> Self {
        Array::NumericArray(NumericArray::Decimal32(Arc::new(a)))
    }
}

#[cfg(feature = "decimal")]
impl From<crate::DecimalArray<i64>> for Array {
    fn from(a: crate::DecimalArray<i64>) -> Self {
        Array::NumericArray(NumericArray::Decimal64(Arc::new(a)))
    }
}

#[cfg(feature = "decimal")]
impl From<crate::DecimalArray<i128>> for Array {
    fn from(a: crate::DecimalArray<i128>) -> Self {
        Array::NumericArray(NumericArray::Decimal128(Arc::new(a)))
    }
}

#[cfg(feature = "decimal")]
impl From<Arc<crate::DecimalArray<i32>>> for Array {
    fn from(a: Arc<crate::DecimalArray<i32>>) -> Self {
        Array::NumericArray(NumericArray::Decimal32(a))
    }
}

#[cfg(feature = "decimal")]
impl From<Arc<crate::DecimalArray<i64>>> for Array {
    fn from(a: Arc<crate::DecimalArray<i64>>) -> Self {
        Array::NumericArray(NumericArray::Decimal64(a))
    }
}

#[cfg(feature = "decimal")]
impl From<Arc<crate::DecimalArray<i128>>> for Array {
    fn from(a: Arc<crate::DecimalArray<i128>>) -> Self {
        Array::NumericArray(NumericArray::Decimal128(a))
    }
}

// --------- TemporalArray Variants ---------

#[cfg(feature = "datetime")]
impl From<DatetimeArray<i32>> for Array {
    fn from(a: DatetimeArray<i32>) -> Self {
        Array::TemporalArray(TemporalArray::Datetime32(a.into()))
    }
}

#[cfg(feature = "views")]
#[cfg(feature = "datetime")]
impl View for DatetimeArray<i32> {
    type BufferT = i32;
}

#[cfg(feature = "datetime")]
impl From<DatetimeArray<i64>> for Array {
    fn from(a: DatetimeArray<i64>) -> Self {
        Array::TemporalArray(TemporalArray::Datetime64(a.into()))
    }
}

#[cfg(feature = "views")]
#[cfg(feature = "datetime")]
impl View for DatetimeArray<i64> {
    type BufferT = i64;
}

// --------- TextArray Variants ---------

impl From<StringArray<u32>> for Array {
    fn from(a: StringArray<u32>) -> Self {
        Array::TextArray(TextArray::String32(a.into()))
    }
}

#[cfg(feature = "views")]
impl View for StringArray<u32> {
    type BufferT = u8;
}

#[cfg(feature = "large_string")]
impl From<StringArray<u64>> for Array {
    fn from(a: StringArray<u64>) -> Self {
        Array::TextArray(TextArray::String64(a.into()))
    }
}

#[cfg(feature = "views")]
#[cfg(feature = "large_string")]
impl View for StringArray<u64> {
    type BufferT = u8;
}

#[cfg(feature = "default_categorical_8")]
impl From<CategoricalArray<u8>> for Array {
    fn from(a: CategoricalArray<u8>) -> Self {
        Array::TextArray(TextArray::Categorical8(a.into()))
    }
}

#[cfg(feature = "views")]
#[cfg(feature = "default_categorical_8")]
impl View for CategoricalArray<u8> {
    type BufferT = u8;
}

#[cfg(feature = "extended_categorical")]
impl From<CategoricalArray<u16>> for Array {
    fn from(a: CategoricalArray<u16>) -> Self {
        Array::TextArray(TextArray::Categorical16(a.into()))
    }
}

#[cfg(feature = "views")]
#[cfg(feature = "extended_categorical")]
impl View for CategoricalArray<u16> {
    type BufferT = u16;
}

impl From<CategoricalArray<u32>> for Array {
    fn from(a: CategoricalArray<u32>) -> Self {
        Array::TextArray(TextArray::Categorical32(a.into()))
    }
}

#[cfg(feature = "views")]
impl View for CategoricalArray<u32> {
    type BufferT = u32;
}

#[cfg(feature = "extended_categorical")]
impl From<CategoricalArray<u64>> for Array {
    fn from(a: CategoricalArray<u64>) -> Self {
        Array::TextArray(TextArray::Categorical64(a.into()))
    }
}

#[cfg(feature = "views")]
#[cfg(feature = "extended_categorical")]
impl View for CategoricalArray<u64> {
    type BufferT = u64;
}

// --------- BooleanArray ---------

impl From<BooleanArray<()>> for Array {
    fn from(a: BooleanArray<()>) -> Self {
        Array::BooleanArray(a.into())
    }
}

#[cfg(feature = "views")]
impl View for BooleanArray<()> {
    type BufferT = u8;
}

// --------------------------------
//      From Scalar for Array
// --------------------------------

impl TryFrom<Vec<Array>> for Array {
    type Error = MinarrowError;


    /// Joins a sequence of arrays
    fn try_from(value: Vec<Array>) -> Result<Self, Self::Error> {
        let mut pieces = value.into_iter();
        let Some(mut joined) = pieces.next() else {
            return Ok(Array::default());
        };
        for next in pieces {
            joined = joined.concat(next)?;
        }
        Ok(joined)
    }
}

#[cfg(feature = "scalar_type")]
impl TryFrom<Array> for Scalar {
    type Error = MinarrowError;

    /// Reads a single-element array as that element.
    ///
    /// Rejects lengths > 1.
    fn try_from(value: Array) -> Result<Self, Self::Error> {
        match value.len() {
            1 => value.get_scalar(0).ok_or_else(|| MinarrowError::TypeError {
                from: "Array",
                to: "Scalar",
                message: Some("the element could not be read as a scalar".to_owned()),
            }),
            n => Err(MinarrowError::TypeError {
                from: "Array",
                to: "Scalar",
                message: Some(format!(
                    "a single value is needed, the array held {n} elements"
                )),
            }),
        }
    }
}

#[cfg(all(feature = "scalar_type", feature = "views"))]
impl TryFrom<ArrayV> for Scalar {
    type Error = MinarrowError;

    /// Converts the sole element of an array view to a scalar.
    ///
    /// # Errors
    ///
    /// Returns `MinarrowError::TypeError` if the view does not contain exactly
    /// one element or the element cannot be read as a scalar.
    fn try_from(value: ArrayV) -> Result<Self, Self::Error> {
        match value.len() {
            1 => value.get_scalar(0).ok_or_else(|| MinarrowError::TypeError {
                from: "ArrayV",
                to: "Scalar",
                message: Some("the element could not be read as a scalar".to_owned()),
            }),
            n => Err(MinarrowError::TypeError {
                from: "ArrayV",
                to: "Scalar",
                message: Some(format!(
                    "a single value is needed, the array view held {n} elements"
                )),
            }),
        }
    }
}

#[cfg(all(feature = "scalar_type", feature = "views"))]
impl TryFrom<TableV> for Scalar {
    type Error = MinarrowError;

    /// Converts a 1 × 1 table view to a scalar. A null cell yields `Scalar::Null`.
    ///
    /// # Errors
    ///
    /// Returns `MinarrowError::TypeError` if the view is not 1 × 1.
    fn try_from(value: TableV) -> Result<Self, Self::Error> {
        match (value.n_cols(), value.n_rows()) {
            (1, 1) => Ok(value
                .col_window(0)
                .and_then(|column| column.get_scalar(0))
                .unwrap_or(Scalar::Null)),
            (cols, rows) => Err(MinarrowError::TypeError {
                from: "TableV",
                to: "Scalar",
                message: Some(format!(
                    "Expected a table view with one column and one row, found {cols} columns and {rows} rows"
                )),
            }),
        }
    }
}

#[cfg(all(feature = "scalar_type", feature = "chunked"))]
impl TryFrom<SuperArray> for Scalar {
    type Error = MinarrowError;

    /// Converts a chunked array with exactly one element across all chunks to a scalar.
    fn try_from(value: SuperArray) -> Result<Self, Self::Error> {
        match value.len() {
            1 => match value.into_chunks().into_iter().find(|chunk| chunk.len() == 1) {
                Some(chunk) => Scalar::try_from(chunk),
                None => Err(MinarrowError::TypeError {
                    from: "SuperArray",
                    to: "Scalar",
                    message: Some("the element could not be read as a scalar".to_owned()),
                }),
            },
            n => Err(MinarrowError::TypeError {
                from: "SuperArray",
                to: "Scalar",
                message: Some(format!(
                    "a single value is needed, the chunked array held {n} elements"
                )),
            }),
        }
    }
}

#[cfg(all(feature = "scalar_type", feature = "chunked", feature = "views"))]
impl TryFrom<SuperArrayV> for Scalar {
    type Error = MinarrowError;

    /// Converts a chunked array view with exactly one element across all slices
    /// to a scalar.
    fn try_from(value: SuperArrayV) -> Result<Self, Self::Error> {
        match value.len() {
            1 => match value.slices.into_iter().find(|slice| slice.len() == 1) {
                Some(slice) => Scalar::try_from(slice),
                None => Err(MinarrowError::TypeError {
                    from: "SuperArrayV",
                    to: "Scalar",
                    message: Some("the element could not be read as a scalar".to_owned()),
                }),
            },
            n => Err(MinarrowError::TypeError {
                from: "SuperArrayV",
                to: "Scalar",
                message: Some(format!(
                    "a single value is needed, the chunked array view held {n} elements"
                )),
            }),
        }
    }
}

#[cfg(all(feature = "scalar_type", feature = "chunked"))]
impl TryFrom<SuperTable> for Scalar {
    type Error = MinarrowError;

    /// Converts a chunked table with one column and one row across all batches
    /// to a scalar.
    fn try_from(value: SuperTable) -> Result<Self, Self::Error> {
        match (value.n_cols(), value.n_rows()) {
            (1, 1) => match value.batches.into_iter().find(|batch| batch.n_rows() == 1) {
                Some(batch) => Scalar::try_from(Arc::unwrap_or_clone(batch)),
                None => Err(MinarrowError::TypeError {
                    from: "SuperTable",
                    to: "Scalar",
                    message: Some("the cell could not be read as a scalar".to_owned()),
                }),
            },
            (cols, rows) => Err(MinarrowError::TypeError {
                from: "SuperTable",
                to: "Scalar",
                message: Some(format!(
                    "Expected a chunked table with one column and one row, found {cols} columns and {rows} rows"
                )),
            }),
        }
    }
}

#[cfg(all(feature = "scalar_type", feature = "chunked", feature = "views"))]
impl TryFrom<SuperTableV> for Scalar {
    type Error = MinarrowError;

    /// Converts a chunked table view with one column and one row across all slices
    /// to a scalar.
    fn try_from(value: SuperTableV) -> Result<Self, Self::Error> {
        match (value.n_cols(), value.n_rows()) {
            (1, 1) => match value.slices.into_iter().find(|slice| slice.n_rows() == 1) {
                Some(slice) => Scalar::try_from(slice),
                None => Err(MinarrowError::TypeError {
                    from: "SuperTableV",
                    to: "Scalar",
                    message: Some("the cell could not be read as a scalar".to_owned()),
                }),
            },
            (cols, rows) => Err(MinarrowError::TypeError {
                from: "SuperTableV",
                to: "Scalar",
                message: Some(format!(
                    "Expected a chunked table view with one column and one row, found {cols} columns and {rows} rows"
                )),
            }),
        }
    }
}

#[cfg(all(feature = "scalar_type", feature = "matrix"))]
impl TryFrom<Matrix> for Scalar {
    type Error = MinarrowError;

    /// Converts the sole element of a 1 × 1 matrix to `Scalar::Float64`.
    fn try_from(value: Matrix) -> Result<Self, Self::Error> {
        match (value.n_rows(), value.n_cols()) {
            (1, 1) => Ok(Scalar::Float64(value.get(0, 0))),
            (rows, cols) => Err(MinarrowError::TypeError {
                from: "Matrix",
                to: "Scalar",
                message: Some(format!(
                    "Expected a matrix with one row and one column, found {rows} rows and {cols} columns"
                )),
            }),
        }
    }
}

#[cfg(all(feature = "scalar_type", feature = "ndarray"))]
impl<T: Float> TryFrom<NdArray<T>> for Scalar
where
    Scalar: From<T>,
{
    type Error = MinarrowError;

    /// Converts the sole element of an n-dimensional array to a scalar.
    fn try_from(value: NdArray<T>) -> Result<Self, Self::Error> {
        match value.len() {
            1 => Ok(Scalar::from(value.get(&vec![0; value.ndim()]))),
            _ => Err(MinarrowError::TypeError {
                from: "NdArray",
                to: "Scalar",
                message: Some(format!(
                    "a single value is needed, the array has shape {:?}",
                    value.shape()
                )),
            }),
        }
    }
}

#[cfg(all(feature = "scalar_type", feature = "matrix", feature = "views"))]
impl TryFrom<MatrixV> for Scalar {
    type Error = MinarrowError;

    /// Converts the sole element of a 1 × 1 matrix view to `Scalar::Float64`.
    fn try_from(value: MatrixV) -> Result<Self, Self::Error> {
        match (value.n_rows(), value.n_cols()) {
            (1, 1) => Ok(Scalar::Float64(value.get(0, 0))),
            (rows, cols) => Err(MinarrowError::TypeError {
                from: "MatrixV",
                to: "Scalar",
                message: Some(format!(
                    "Expected a matrix view with one row and one column, found {rows} rows and {cols} columns"
                )),
            }),
        }
    }
}

#[cfg(all(feature = "scalar_type", feature = "ndarray", feature = "views"))]
impl<T: Float> TryFrom<NdArrayV<T>> for Scalar
where
    Scalar: From<T>,
{
    type Error = MinarrowError;

    /// Converts the sole element in an n-dimensional array view to a scalar.
    fn try_from(value: NdArrayV<T>) -> Result<Self, Self::Error> {
        match value.len() {
            1 => Ok(Scalar::from(value.get(&vec![0; value.ndim()]))),
            _ => Err(MinarrowError::TypeError {
                from: "NdArrayV",
                to: "Scalar",
                message: Some(format!(
                    "a single value is needed, the array view has shape {:?}",
                    value.shape()
                )),
            }),
        }
    }
}

#[cfg(all(feature = "scalar_type", feature = "ndarray", feature = "chunked"))]
impl<T: Float> TryFrom<SuperNdArray<T>> for Scalar
where
    Scalar: From<T>,
{
    type Error = MinarrowError;

    /// Converts a chunked n-dimensional array with exactly one element across all
    /// batches to a scalar.
    fn try_from(value: SuperNdArray<T>) -> Result<Self, Self::Error> {
        let shape = value.shape();
        match value.len() {
            1 => match value.into_batches().into_iter().find(|batch| batch.len() == 1) {
                Some(batch) => Scalar::try_from(batch),
                None => Err(MinarrowError::TypeError {
                    from: "SuperNdArray",
                    to: "Scalar",
                    message: Some("the element could not be read as a scalar".to_owned()),
                }),
            },
            _ => Err(MinarrowError::TypeError {
                from: "SuperNdArray",
                to: "Scalar",
                message: Some(format!(
                    "a single value is needed, the chunked array has shape {shape:?}"
                )),
            }),
        }
    }
}

#[cfg(all(feature = "scalar_type", feature = "ndarray", feature = "chunked", feature = "views"))]
impl<T: Float> TryFrom<SuperNdArrayV<T>> for Scalar
where
    Scalar: From<T>,
{
    type Error = MinarrowError;

    /// Converts a chunked n-dimensional array view with exactly one element across
    /// all slices to a scalar.
    fn try_from(value: SuperNdArrayV<T>) -> Result<Self, Self::Error> {
        let shape = value.shape();
        match value.len() {
            1 => match value.slices.into_iter().find(|slice| slice.len() == 1) {
                Some(slice) => Scalar::try_from(slice),
                None => Err(MinarrowError::TypeError {
                    from: "SuperNdArrayV",
                    to: "Scalar",
                    message: Some("the element could not be read as a scalar".to_owned()),
                }),
            },
            _ => Err(MinarrowError::TypeError {
                from: "SuperNdArrayV",
                to: "Scalar",
                message: Some(format!(
                    "a single value is needed, the chunked array view has shape {shape:?}"
                )),
            }),
        }
    }
}

#[cfg(all(feature = "scalar_type", feature = "xarray"))]
impl<T: Float> TryFrom<XArray<T>> for Scalar
where
    Scalar: From<T>,
{
    type Error = MinarrowError;

    /// Converts the sole element of a labelled n-dimensional array to a scalar.
    fn try_from(value: XArray<T>) -> Result<Self, Self::Error> {
        Scalar::try_from(value.into_ndarray())
    }
}

#[cfg(all(feature = "scalar_type", feature = "cube"))]
impl TryFrom<Cube> for Scalar {
    type Error = MinarrowError;

    /// Converts a cube with exactly one table of one row and one column to a scalar.
    fn try_from(value: Cube) -> Result<Self, Self::Error> {
        let n_tables = value.n_tables();
        match value.tables.into_iter().next() {
            Some(table) if n_tables == 1 => Scalar::try_from(Arc::unwrap_or_clone(table)),
            _ => Err(MinarrowError::TypeError {
                from: "Cube",
                to: "Scalar",
                message: Some(format!(
                    "Expected a cube with one table, found {n_tables} tables"
                )),
            }),
        }
    }
}

// Primitive numerics -> Array for a one-element array.
// This matches broadcasting pattern requirements.

macro_rules! impl_numeric_to_array {
    ($($ty:ty => $ctor:ident, $arr:ident);* $(;)?) => {
        $(
            impl From<$ty> for Array {
                #[inline]
                fn from(v: $ty) -> Self {
                    Array::$ctor($arr::from_slice(&[v]))
                }
            }
        )*
    };
}

impl_numeric_to_array!(
    i32 => from_int32, IntegerArray;
    i64 => from_int64, IntegerArray;
    u32 => from_uint32, IntegerArray;
    u64 => from_uint64, IntegerArray;
    f32 => from_float32, FloatArray;
    f64 => from_float64, FloatArray;
);

#[cfg(feature = "scalar_type")]
impl From<Scalar> for Array {
    fn from(scalar: Scalar) -> Self {
        use crate::Scalar::*;
        match scalar {
            Null => Array::from_int32(IntegerArray::from_slice(&[0i32])),
            Boolean(v) => Array::from_bool(BooleanArray::from_slice(&[v])),
            #[cfg(feature = "extended_numeric_types")]
            Int8(v) => Array::from_int8(IntegerArray::from_slice(&[v])),
            #[cfg(feature = "extended_numeric_types")]
            Int16(v) => Array::from_int16(IntegerArray::from_slice(&[v])),
            Int32(v) => Array::from_int32(IntegerArray::from_slice(&[v])),
            Int64(v) => Array::from_int64(IntegerArray::from_slice(&[v])),
            #[cfg(feature = "extended_numeric_types")]
            UInt8(v) => Array::from_uint8(IntegerArray::from_slice(&[v])),
            #[cfg(feature = "extended_numeric_types")]
            UInt16(v) => Array::from_uint16(IntegerArray::from_slice(&[v])),
            UInt32(v) => Array::from_uint32(IntegerArray::from_slice(&[v])),
            UInt64(v) => Array::from_uint64(IntegerArray::from_slice(&[v])),
            Float32(v) => Array::from_float32(FloatArray::from_slice(&[v])),
            Float64(v) => Array::from_float64(FloatArray::from_slice(&[v])),
            String32(v) => Array::from_string32(StringArray::from_slice(&[v.as_str()])),
            #[cfg(feature = "large_string")]
            String64(v) => Array::from_string64(StringArray::from_slice(&[v.as_str()])),
            #[cfg(feature = "datetime")]
            Datetime32(v) => {
                Array::from_datetime_i32(DatetimeArray::from_slice(&[v], Dt::Date32))
            }
            #[cfg(feature = "datetime")]
            Datetime64(v) => {
                Array::from_datetime_i64(DatetimeArray::from_slice(&[v], Dt::Date64))
            }
            #[cfg(feature = "datetime")]
            Interval => Array::from_int32(IntegerArray::from_slice(&[0i32])),
            #[cfg(feature = "decimal")]
            Decimal32(v, p, s) => Array::from_decimal32(
                crate::DecimalArray::from_slice(&[v], p, s),
            ),
            #[cfg(feature = "decimal")]
            Decimal64(v, p, s) => Array::from_decimal64(
                crate::DecimalArray::from_slice(&[v], p, s),
            ),
            #[cfg(feature = "decimal")]
            Decimal128(v, p, s) => Array::from_decimal128(
                crate::DecimalArray::from_slice(&[v.get()], p, s),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vec64;
    #[cfg(feature = "default_categorical_8")]
    use crate::{MaskedArray, arr_cat32};

    #[cfg(feature = "default_categorical_8")]
    type Code = u8;
    #[cfg(not(feature = "default_categorical_8"))]
    type Code = u32;

    // The window covers rows 10 to 29 of a 100-row string array.
    const WINDOW_OFFSET: usize = 10;
    const WINDOW_LEN: usize = 20;

    // Returns 100 labels cycling through seven values, with every fifth row null.
    fn window_labels() -> (Vec<String>, Vec<bool>) {
        let labels = (0..100).map(|i| format!("label_{}", i % 7)).collect();
        let validity = (0..100).map(|i| i % 5 != 3).collect();
        (labels, validity)
    }

    // The expected arrays are the outputs of the previous whole-array
    // implementation, which assigned codes in order of first appearance and
    // shared the source mask.
    #[test]
    fn test_string_to_categorical_whole_array_matches_previous_implementation() {
        let mask = Bitmask::from_bools(&[true, true, true, false, true, true]);
        let expected = CategoricalArray::<Code>::from_parts(
            vec64![0, 1, 0, 2, 3, 1],
            vec64!["b".to_string(), "a".to_string(), "".to_string(), "c".to_string()],
            Some(mask.clone()),
        );

        let string32 =
            StringArray::<u32>::from_vec(vec!["b", "a", "b", "", "c", "a"], Some(mask.clone()));
        assert_eq!(CategoricalArray::<Code>::try_from(&string32).unwrap(), expected);

        #[cfg(feature = "large_string")]
        {
            let string64 =
                StringArray::<u64>::from_vec(vec!["b", "a", "b", "", "c", "a"], Some(mask));
            assert_eq!(CategoricalArray::<Code>::try_from(&string64).unwrap(), expected);
        }
    }

    #[test]
    fn test_string_to_categorical_window_matches_new_array() {
        let (labels, validity) = window_labels();
        let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
        let window_end = WINDOW_OFFSET + WINDOW_LEN;

        let backing =
            StringArray::<u32>::from_vec(labels.clone(), Some(Bitmask::from_bools(&validity)));
        let reference = StringArray::<u32>::from_vec(
            labels[WINDOW_OFFSET..window_end].to_vec(),
            Some(Bitmask::from_bools(&validity[WINDOW_OFFSET..window_end])),
        );

        let expected = CategoricalArray::<Code>::try_from(&reference).unwrap();
        let window =
            CategoricalArray::<Code>::try_from((&backing, WINDOW_OFFSET, WINDOW_LEN)).unwrap();
        assert_eq!(expected.data.len(), WINDOW_LEN);
        assert_eq!(window, expected);
    }

    #[cfg(feature = "large_string")]
    #[test]
    fn test_large_string_to_categorical_window_matches_new_array() {
        let (labels, validity) = window_labels();
        let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
        let window_end = WINDOW_OFFSET + WINDOW_LEN;

        let backing =
            StringArray::<u64>::from_vec(labels.clone(), Some(Bitmask::from_bools(&validity)));
        let reference = StringArray::<u64>::from_vec(
            labels[WINDOW_OFFSET..window_end].to_vec(),
            Some(Bitmask::from_bools(&validity[WINDOW_OFFSET..window_end])),
        );

        let expected = CategoricalArray::<Code>::try_from(&reference).unwrap();
        let window =
            CategoricalArray::<Code>::try_from((&backing, WINDOW_OFFSET, WINDOW_LEN)).unwrap();
        assert_eq!(expected.data.len(), WINDOW_LEN);
        assert_eq!(window, expected);
    }

    #[test]
    fn test_string_to_categorical_window_out_of_bounds() {
        let strings = StringArray::<u32>::from_slice(&["a", "b", "c"]);
        let result = CategoricalArray::<Code>::try_from((&strings, 2, 2));
        assert!(matches!(result, Err(MinarrowError::IndexError(_))));
    }

    #[cfg(feature = "default_categorical_8")]
    #[test]
    fn categorical_narrowing_accepts_null_rows_with_codes_that_do_not_fit() {
        let mut src = Arc::unwrap_or_clone(arr_cat32!("c", "d").str().cat32());
        let narrowed = CategoricalArray::<u8>::try_from(&src).unwrap();
        assert_eq!(narrowed.data.as_slice(), &[0, 1]);
        assert!(narrowed.null_mask.is_none());

        // The second row is null, with code 9999.
        src.set_null(1);
        src.data.as_mut_slice()[1] = 9999;
        let narrowed = CategoricalArray::<u8>::try_from(&src).unwrap();
        assert_eq!(narrowed.data.as_slice(), &[0, 0]);
        assert_eq!(narrowed.get_str(0), Some("c"));
        assert_eq!(narrowed.get_str(1), None);
    }

    #[cfg(feature = "default_categorical_8")]
    #[test]
    fn categorical_narrowing_rejects_valid_rows_with_codes_that_do_not_fit() {
        let mut src = Arc::unwrap_or_clone(arr_cat32!("c", "d", "e").str().cat32());
        src.data.as_mut_slice()[1] = 9999;
        let overflow = MinarrowError::Overflow { value: "9999".to_string(), target: "u8" };
        assert_eq!(CategoricalArray::<u8>::try_from(&src).unwrap_err(), overflow);

        // The null in the third row does not affect the valid second row.
        src.set_null(2);
        assert_eq!(CategoricalArray::<u8>::try_from(&src).unwrap_err(), overflow);
    }

    #[cfg(all(feature = "default_categorical_8", feature = "shared_dict"))]
    #[test]
    fn categorical_narrowing_rejects_a_dictionary_larger_than_the_target_width() {
        let labels: Vec<String> = (0..257).map(|i| i.to_string()).collect();
        let labels: Vec64<&str> = labels.iter().map(String::as_str).collect();
        let mut src = Arc::unwrap_or_clone(arr_cat32!(labels).str().cat32());

        // Code 256 is the only one that does not fit, and its row is null.
        src.set_null(256);
        src.data.as_mut_slice()[256] = 256;
        assert_eq!(
            CategoricalArray::<u8>::try_from(&src).unwrap_err(),
            MinarrowError::DictionaryOverflow
        );
    }
}

#[cfg(all(test, feature = "scalar_type"))]
mod scalar_tests {
    use super::*;
    #[cfg(feature = "views")]
    use crate::traits::masked_array::MaskedArray;
    use crate::{FieldArray, Table};

    fn ints(values: &[i64]) -> Array {
        Array::from_int64(IntegerArray::<i64>::from_slice(values))
    }

    #[cfg(any(feature = "views", feature = "chunked", feature = "cube"))]
    fn int_table(values: &[i64]) -> Table {
        Table::new("t", Some(vec![FieldArray::from_arr("v", ints(values))]))
    }

    fn type_error_message(err: MinarrowError) -> String {
        match err {
            MinarrowError::TypeError { message, .. } => message.unwrap_or_default(),
            other => panic!("expected a type error, received {other:?}"),
        }
    }

    #[test]
    fn one_element_array_converts() {
        assert_eq!(Scalar::try_from(ints(&[7])).unwrap(), Scalar::Int64(7));
    }

    #[test]
    fn several_element_array_fails() {
        let message = type_error_message(Scalar::try_from(ints(&[7, 8])).unwrap_err());
        assert!(message.contains("2 elements"), "{message}");
    }

    #[test]
    fn one_cell_field_array_converts() {
        let field_array = FieldArray::from_arr("v", ints(&[4]));
        assert_eq!(Scalar::try_from(field_array.array).unwrap(), Scalar::Int64(4));
    }

    #[cfg(feature = "views")]
    #[test]
    fn one_element_array_view_converts() {
        let view = ArrayV::new(ints(&[1, 2, 3]), 1, 1);
        assert_eq!(Scalar::try_from(view).unwrap(), Scalar::Int64(2));
    }

    #[cfg(feature = "views")]
    #[test]
    fn several_element_array_view_fails() {
        let view = ArrayV::new(ints(&[1, 2, 3]), 0, 3);
        let message = type_error_message(Scalar::try_from(view).unwrap_err());
        assert!(message.contains("3 elements"), "{message}");
    }

    #[cfg(feature = "views")]
    #[test]
    fn one_cell_table_view_converts() {
        let view = int_table(&[1, 2, 3]).slice(2, 1);
        assert_eq!(Scalar::try_from(view).unwrap(), Scalar::Int64(3));
    }

    #[cfg(feature = "views")]
    #[test]
    fn null_cell_table_view_converts_to_null() {
        let mut column = IntegerArray::<i64>::from_slice(&[5]);
        column.set_null(0);
        let table = Table::new("t", Some(vec![FieldArray::from_arr("v", Array::from_int64(column))]));
        assert_eq!(Scalar::try_from(table.slice(0, 1)).unwrap(), Scalar::Null);
    }

    #[cfg(feature = "views")]
    #[test]
    fn several_row_table_view_fails() {
        let view = int_table(&[1, 2, 3]).slice(0, 2);
        let message = type_error_message(Scalar::try_from(view).unwrap_err());
        assert!(message.contains("1 columns and 2 rows"), "{message}");
    }

    #[cfg(feature = "chunked")]
    #[test]
    fn one_element_super_array_converts() {
        let chunked = SuperArray::from_arrays(vec![ints(&[]), ints(&[5])]);
        assert_eq!(Scalar::try_from(chunked).unwrap(), Scalar::Int64(5));
    }

    #[cfg(feature = "chunked")]
    #[test]
    fn several_element_super_array_fails() {
        let chunked = SuperArray::from_arrays(vec![ints(&[1]), ints(&[5])]);
        let message = type_error_message(Scalar::try_from(chunked).unwrap_err());
        assert!(message.contains("2 elements"), "{message}");
    }

    #[cfg(feature = "chunked")]
    #[test]
    fn one_cell_super_table_converts() {
        let chunked = SuperTable::from_batches(vec![Arc::new(int_table(&[6]))], None);
        assert_eq!(Scalar::try_from(chunked).unwrap(), Scalar::Int64(6));
    }

    #[cfg(feature = "chunked")]
    #[test]
    fn several_row_super_table_fails() {
        let batches = vec![Arc::new(int_table(&[6])), Arc::new(int_table(&[7]))];
        let chunked = SuperTable::from_batches(batches, None);
        let message = type_error_message(Scalar::try_from(chunked).unwrap_err());
        assert!(message.contains("1 columns and 2 rows"), "{message}");
    }

    #[cfg(all(feature = "chunked", feature = "views"))]
    #[test]
    fn one_element_super_array_view_converts() {
        let view = SuperArray::from_arrays(vec![ints(&[1, 2]), ints(&[3])]).slice(2, 1);
        assert_eq!(Scalar::try_from(view).unwrap(), Scalar::Int64(3));
    }

    #[cfg(all(feature = "chunked", feature = "views"))]
    #[test]
    fn several_element_super_array_view_fails() {
        let view = SuperArray::from_arrays(vec![ints(&[1, 2]), ints(&[3])]).slice(0, 3);
        let message = type_error_message(Scalar::try_from(view).unwrap_err());
        assert!(message.contains("3 elements"), "{message}");
    }

    #[cfg(all(feature = "chunked", feature = "views"))]
    #[test]
    fn one_cell_super_table_view_converts() {
        let batches = vec![Arc::new(int_table(&[1, 2])), Arc::new(int_table(&[3]))];
        let view = SuperTable::from_batches(batches, None).view(1, 1);
        assert_eq!(Scalar::try_from(view).unwrap(), Scalar::Int64(2));
    }

    #[cfg(all(feature = "chunked", feature = "views"))]
    #[test]
    fn several_row_super_table_view_fails() {
        let batches = vec![Arc::new(int_table(&[1, 2])), Arc::new(int_table(&[3]))];
        let view = SuperTable::from_batches(batches, None).view(0, 3);
        let message = type_error_message(Scalar::try_from(view).unwrap_err());
        assert!(message.contains("1 columns and 3 rows"), "{message}");
    }

    #[cfg(feature = "matrix")]
    #[test]
    fn one_cell_matrix_converts() {
        let matrix = Matrix::fill(1, 1, 2.5, None::<String>);
        assert_eq!(Scalar::try_from(matrix).unwrap(), Scalar::Float64(2.5));
    }

    #[cfg(feature = "matrix")]
    #[test]
    fn several_cell_matrix_fails() {
        let matrix = Matrix::fill(2, 3, 2.5, None::<String>);
        let message = type_error_message(Scalar::try_from(matrix).unwrap_err());
        assert!(message.contains("2 rows and 3 columns"), "{message}");
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn one_element_ndarray_converts() {
        let array = NdArray::from_slice(&[4.5_f64], &[1, 1, 1]);
        assert_eq!(Scalar::try_from(array).unwrap(), Scalar::Float64(4.5));
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn several_element_ndarray_fails() {
        let array = NdArray::from_slice(&[1.0_f64, 2.0], &[2, 1]);
        let message = type_error_message(Scalar::try_from(array).unwrap_err());
        assert!(message.contains("[2, 1]"), "{message}");
    }

    #[cfg(feature = "xarray")]
    #[test]
    fn one_element_xarray_converts() {
        let array = XArray::new(NdArray::from_slice(&[3.5_f64], &[1, 1]), &["time", "asset"]);
        assert_eq!(Scalar::try_from(array).unwrap(), Scalar::Float64(3.5));
    }

    #[cfg(feature = "xarray")]
    #[test]
    fn several_element_xarray_fails() {
        let array = XArray::new(NdArray::from_slice(&[1.0_f64, 2.0], &[1, 2]), &["time", "asset"]);
        let message = type_error_message(Scalar::try_from(array).unwrap_err());
        assert!(message.contains("[1, 2]"), "{message}");
    }

    #[cfg(feature = "cube")]
    #[test]
    fn one_cell_cube_converts() {
        let cube = Cube::from_tables(vec![int_table(&[8])], "c".to_string(), None);
        assert_eq!(Scalar::try_from(cube).unwrap(), Scalar::Int64(8));
    }

    #[cfg(feature = "cube")]
    #[test]
    fn several_table_cube_fails() {
        let mut second = int_table(&[9]);
        second.name = "u".to_string();
        let cube = Cube::from_tables(vec![int_table(&[8]), second], "c".to_string(), None);
        let message = type_error_message(Scalar::try_from(cube).unwrap_err());
        assert!(message.contains("2 tables"), "{message}");
    }

    #[cfg(all(feature = "matrix", feature = "views"))]
    #[test]
    fn one_cell_matrix_view_converts() {
        let mut matrix = Matrix::fill(3, 1, 0.0, None::<String>);
        matrix.set(1, 0, 6.5);
        let view = MatrixV::from_matrix(matrix, 1, 1);
        assert_eq!(Scalar::try_from(view).unwrap(), Scalar::Float64(6.5));
    }

    #[cfg(all(feature = "matrix", feature = "views"))]
    #[test]
    fn several_cell_matrix_view_fails() {
        let view = MatrixV::from_matrix(Matrix::fill(3, 2, 0.0, None::<String>), 0, 2);
        let message = type_error_message(Scalar::try_from(view).unwrap_err());
        assert!(message.contains("2 rows and 2 columns"), "{message}");
    }

    #[cfg(all(feature = "ndarray", feature = "views"))]
    #[test]
    fn one_element_ndarray_view_converts() {
        let source = NdArray::from_slice(&[1.0_f64, 2.0, 3.0], &[3]);
        let view = NdArrayV::new(source, 1, &[1], &[1]);
        assert_eq!(Scalar::try_from(view).unwrap(), Scalar::Float64(2.0));
    }

    #[cfg(all(feature = "ndarray", feature = "views"))]
    #[test]
    fn several_element_ndarray_view_fails() {
        let view = NdArrayV::from_ndarray(NdArray::from_slice(&[1.0_f64, 2.0, 3.0], &[3]));
        let message = type_error_message(Scalar::try_from(view).unwrap_err());
        assert!(message.contains("[3]"), "{message}");
    }

    #[cfg(all(feature = "ndarray", feature = "chunked"))]
    #[test]
    fn one_element_super_ndarray_converts() {
        let chunked = SuperNdArray::from_batches(vec![NdArray::from_slice(&[7.5_f64], &[1])], "s");
        assert_eq!(Scalar::try_from(chunked).unwrap(), Scalar::Float64(7.5));
    }

    #[cfg(all(feature = "ndarray", feature = "chunked"))]
    #[test]
    fn several_element_super_ndarray_fails() {
        let batches = vec![
            NdArray::from_slice(&[1.0_f64], &[1]),
            NdArray::from_slice(&[2.0_f64], &[1]),
        ];
        let chunked = SuperNdArray::from_batches(batches, "s");
        let message = type_error_message(Scalar::try_from(chunked).unwrap_err());
        assert!(message.contains("[2]"), "{message}");
    }

    #[cfg(all(feature = "ndarray", feature = "chunked", feature = "views"))]
    #[test]
    fn one_element_super_ndarray_view_converts() {
        let batches = vec![
            NdArray::from_slice(&[1.0_f64, 2.0], &[2]),
            NdArray::from_slice(&[3.0_f64], &[1]),
        ];
        let view = SuperNdArray::from_batches(batches, "s").slice(2, 1);
        assert_eq!(Scalar::try_from(view).unwrap(), Scalar::Float64(3.0));
    }

    #[cfg(all(feature = "ndarray", feature = "chunked", feature = "views"))]
    #[test]
    fn several_element_super_ndarray_view_fails() {
        let batches = vec![
            NdArray::from_slice(&[1.0_f64, 2.0], &[2]),
            NdArray::from_slice(&[3.0_f64], &[1]),
        ];
        let view = SuperNdArray::from_batches(batches, "s").slice(0, 3);
        let message = type_error_message(Scalar::try_from(view).unwrap_err());
        assert!(message.contains("[3]"), "{message}");
    }
}
