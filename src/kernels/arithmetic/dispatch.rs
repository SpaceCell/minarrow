// Copyright 2025 Peter Garfield Bower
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

//! # **Arithmetic Dispatch Module** - *SIMD/Scalar Dispatch Layer for Arithmetic Operations*
//!
//! High-performance arithmetic kernel dispatcher that automatically selects between SIMD and scalar
//! implementations based on data alignment and feature flags.
//!
//! ## Overview
//! - **Dual-path execution**: SIMD-accelerated path with scalar fallback for unaligned data
//! - **Type-specific dispatch**: Optimised kernels for integers (i32/i64/u32/u64), floats (f32/f64), and datetime types
//! - **Null-aware operations**: Arrow-compatible null mask propagation and handling
//! - **Build-time SIMD lanes**: Lane counts determined at build time based on target architecture
//!
//! ## Supported Operations
//! - **Basic arithmetic**: Add, subtract, multiply, divide, remainder, power
//! - **Fused multiply-add (FMA)**: Hardware-accelerated `a * b + c` operations for floats
//! - **Datetime arithmetic**: Temporal operations with integer kernel delegation
//!
//! ## Performance Strategy
//! - SIMD requires 64-byte aligned input data. This is automatic with Vec64.
//! - Scalar fallback ensures correctness regardless of input alignment

include!(concat!(env!("OUT_DIR"), "/simd_lanes.rs"));

#[cfg(feature = "datetime")]
use crate::DatetimeAVT;
#[cfg(feature = "datetime")]
use crate::DatetimeArray;
#[cfg(feature = "datetime")]
use crate::TemporalArray;
#[cfg(feature = "datetime")]
use std::sync::Arc;
#[cfg(feature = "datetime_ops")]
use crate::DatetimeOps;
#[cfg(feature = "datetime")]
use crate::enums::time_units::TimeUnit;
#[cfg(feature = "datetime")]
use crate::ffi::arrow_dtype::{ArrowType, Dt};
#[cfg(feature = "datetime")]
use crate::traits::type_unions::Integer;
#[cfg(feature = "datetime")]
use num_traits::FromPrimitive;
use crate::enums::error::KernelError;
use crate::enums::operators::ArithmeticOperator::{self};
#[cfg(feature = "simd")]
use crate::kernels::arithmetic::simd::{
    float_dense_body_f32_simd, float_dense_body_f64_simd, float_masked_body_f32_simd,
    float_masked_body_f64_simd, fma_dense_body_f32_simd, fma_dense_body_f64_simd,
    fma_masked_body_f32_simd, fma_masked_body_f64_simd, int_dense_body_simd, int_masked_body_simd,
};
use crate::kernels::arithmetic::std::{
    float_dense_body_std, float_masked_body_std, int_dense_body_std, int_masked_body_std,
};
use crate::structs::variants::float::FloatArray;
use crate::structs::variants::integer::IntegerArray;
use crate::utils::confirm_equal_len;
#[cfg(feature = "simd")]
use crate::utils::is_simd_aligned;
use crate::{Bitmask, Vec64};
// Kernels

/// Generates element-wise integer arithmetic functions with SIMD/scalar dispatch.
/// Creates functions that operate on `&[T]` slices, returning `IntegerArray<T>` with proper null handling.
/// Automatically selects SIMD path for 64-byte aligned inputs, falls back to scalar otherwise.
macro_rules! impl_apply_int {
    ($fn_name:ident, $ty:ty, $lanes:expr) => {
        #[doc = concat!(
            "Performs element-wise integer `ArithmeticOperator` over two `&[", stringify!($ty),
            "]`, SIMD-accelerated using ", stringify!($lanes), " lanes if available, \
            otherwise falls back to scalar. \
            Returns `IntegerArray<", stringify!($ty), ">` with appropriate null-mask handling."
        )]
        #[inline(always)]
        pub fn $fn_name(
            lhs: &[$ty],
            rhs: &[$ty],
            op: ArithmeticOperator,
            mask: Option<&Bitmask>
        ) -> Result<IntegerArray<$ty>, KernelError> {
            let len = lhs.len();
            confirm_equal_len("apply numeric: length mismatch", len, rhs.len())?;

            #[cfg(feature = "simd")]
            {
                // Check if both arrays are 64-byte aligned for SIMD
                if is_simd_aligned(lhs) && is_simd_aligned(rhs) {
                    // SIMD path - safe because we verified alignment
                    let mut out = Vec64::with_capacity(len);
                    unsafe { out.set_len(len) };
                    match mask {
                        Some(mask) => {
                            let mut out_mask = crate::Bitmask::new_set_all(len, true);
                            int_masked_body_simd::<$ty, $lanes>(op, lhs, rhs, mask, &mut out, &mut out_mask);
                            return Ok(IntegerArray {
                                data: out.into(),
                                null_mask: Some(out_mask),
                            });
                        }
                        None => {
                            int_dense_body_simd::<$ty, $lanes>(op, lhs, rhs, &mut out);
                            return Ok(IntegerArray {
                                data: out.into(),
                                null_mask: None,
                            });
                        }
                    }
                }
                // Fall through to scalar path if alignment check failed
            }

            // Scalar fallback - alignment check failed
            let mut out = Vec64::with_capacity(len);
            unsafe { out.set_len(len) };
            match mask {
                Some(mask) => {
                    let mut out_mask = crate::Bitmask::new_set_all(len, true);
                    int_masked_body_std::<$ty>(op, lhs, rhs, mask, &mut out, &mut out_mask);
                    Ok(IntegerArray {
                        data: out.into(),
                        null_mask: Some(out_mask),
                    })
                }
                None => {
                    int_dense_body_std::<$ty>(op, lhs, rhs, &mut out);
                    Ok(IntegerArray {
                        data: out.into(),
                        null_mask: None,
                    })
                }
            }
        }
    };
}

/// `into` apply variant that writes the result into the caller-provided `out` slice
/// to avoid allocation overhead. The null mask path writes into a caller-provided `out_mask`.
macro_rules! impl_apply_int_into {
    ($fn_name:ident, $ty:ty, $lanes:expr) => {
        #[doc = concat!(
            "Destination-passing variant of `apply_int_", stringify!($ty), "`. Writes the \
            element-wise integer `ArithmeticOperator` result directly into `out: &mut [", stringify!($ty),
            "]`. SIMD-accelerated using ", stringify!($lanes), " lanes when both inputs are \
            64-byte aligned; falls back to scalar otherwise. Returns `Ok(())` on success."
        )]
        #[inline(always)]
        pub fn $fn_name(
            lhs: &[$ty],
            rhs: &[$ty],
            op: ArithmeticOperator,
            mask: Option<&Bitmask>,
            out: &mut [$ty],
            out_mask: Option<&mut Bitmask>,
        ) -> Result<(), KernelError> {
            let len = lhs.len();
            confirm_equal_len("apply numeric: length mismatch", len, rhs.len())?;
            confirm_equal_len("apply numeric: out length mismatch", len, out.len())?;

            #[cfg(feature = "simd")]
            {
                if is_simd_aligned(lhs) && is_simd_aligned(rhs) {
                    match (mask, out_mask) {
                        (Some(mask), Some(out_mask)) => {
                            int_masked_body_simd::<$ty, $lanes>(op, lhs, rhs, mask, out, out_mask);
                            return Ok(());
                        }
                        (None, _) => {
                            int_dense_body_simd::<$ty, $lanes>(op, lhs, rhs, out);
                            return Ok(());
                        }
                        (Some(_), None) => {
                            return Err(KernelError::InvalidArguments(
                                "apply_int_into: input mask supplied without an output mask".to_string()
                            ));
                        }
                    }
                }
            }

            match (mask, out_mask) {
                (Some(mask), Some(out_mask)) => {
                    int_masked_body_std::<$ty>(op, lhs, rhs, mask, out, out_mask);
                    Ok(())
                }
                (None, _) => {
                    int_dense_body_std::<$ty>(op, lhs, rhs, out);
                    Ok(())
                }
                (Some(_), None) => Err(KernelError::InvalidArguments(
                    "apply_int_into: input mask supplied without an output mask".to_string()
                )),
            }
        }
    };
}

/// Generates element-wise floating-point arithmetic functions with SIMD/scalar dispatch.
/// Creates functions that operate on `&[T]` slices, returning `FloatArray<T>` with proper null handling.
/// Supports hardware-accelerated operations including FMA when available.
macro_rules! impl_apply_float {
    ($fn_name:ident, $ty:ty, $lanes:expr, $dense_body_simd:ident, $masked_body_simd:ident) => {
        #[doc = concat!(
                    "Performs element-wise float `ArithmeticOperator` on `&[", stringify!($ty),
                    "]` using SIMD (", stringify!($lanes), " lanes) for dense/masked cases,  \
                    Falls back to standard scalar ops when the `simd` feature is not enabled. \
            Returns `FloatArray<", stringify!($ty), ">` and handles optional null-mask."
                )]
        #[inline(always)]
        pub fn $fn_name(
            lhs: &[$ty],
            rhs: &[$ty],
            op: ArithmeticOperator,
            mask: Option<&Bitmask>
        ) -> Result<FloatArray<$ty>, KernelError> {
            let len = lhs.len();
            confirm_equal_len("apply numeric: length mismatch", len, rhs.len())?;

            #[cfg(feature = "simd")]
            {
                // Check if both arrays are 64-byte aligned for SIMD
                if is_simd_aligned(lhs) && is_simd_aligned(rhs) {
                    // SIMD path - safe because we verified alignment
                    let mut out = Vec64::with_capacity(len);
                    unsafe { out.set_len(len) };
                    match mask {
                        Some(mask) => {
                            let mut out_mask = crate::Bitmask::new_set_all(len, true);
                            $masked_body_simd::<$lanes>(op, lhs, rhs, mask, &mut out, &mut out_mask);
                            return Ok(FloatArray {
                                data: out.into(),
                                null_mask: Some(out_mask),
                            });
                        }
                        None => {
                            $dense_body_simd::<$lanes>(op, lhs, rhs, &mut out);
                            return Ok(FloatArray {
                                data: out.into(),
                                null_mask: None,
                            });
                        }
                    }
                }
                // Fall through to scalar path if alignment check failed
            }

            // Scalar fallback - alignment check failed
            let mut out = Vec64::with_capacity(len);
            unsafe { out.set_len(len) };
            match mask {
                Some(mask) => {
                    let mut out_mask = crate::Bitmask::new_set_all(len, true);
                    float_masked_body_std::<$ty>(op, lhs, rhs, mask, &mut out, &mut out_mask);
                    Ok(FloatArray {
                        data: out.into(),
                        null_mask: Some(out_mask),
                    })
                }
                None => {
                    float_dense_body_std::<$ty>(op, lhs, rhs, &mut out);
                    Ok(FloatArray {
                        data: out.into(),
                        null_mask: None,
                    })
                }
            }
        }
    };
}

/// `into` apply variant that writes the result into the caller-provided `out` slice
/// to avoid allocation overhead. The null mask path writes into a caller-provided `out_mask`.
macro_rules! impl_apply_float_into {
    ($fn_name:ident, $ty:ty, $lanes:expr, $dense_body_simd:ident, $masked_body_simd:ident) => {
        #[doc = concat!(
            "Destination-passing variant of `apply_float_", stringify!($ty), "`. Writes the \
            element-wise float `ArithmeticOperator` result directly into `out: &mut [", stringify!($ty),
            "]`. SIMD-accelerated using ", stringify!($lanes), " lanes when both inputs are \
            64-byte aligned; falls back to scalar otherwise. Returns `Ok(())` on success."
        )]
        #[inline(always)]
        pub fn $fn_name(
            lhs: &[$ty],
            rhs: &[$ty],
            op: ArithmeticOperator,
            mask: Option<&Bitmask>,
            out: &mut [$ty],
            out_mask: Option<&mut Bitmask>,
        ) -> Result<(), KernelError> {
            let len = lhs.len();
            confirm_equal_len("apply numeric: length mismatch", len, rhs.len())?;
            confirm_equal_len("apply numeric: out length mismatch", len, out.len())?;

            #[cfg(feature = "simd")]
            {
                if is_simd_aligned(lhs) && is_simd_aligned(rhs) {
                    match (mask, out_mask) {
                        (Some(mask), Some(out_mask)) => {
                            $masked_body_simd::<$lanes>(op, lhs, rhs, mask, out, out_mask);
                            return Ok(());
                        }
                        (None, _) => {
                            $dense_body_simd::<$lanes>(op, lhs, rhs, out);
                            return Ok(());
                        }
                        (Some(_), None) => {
                            return Err(KernelError::InvalidArguments(
                                "apply_float_into: input mask supplied without an output mask".to_string()
                            ));
                        }
                    }
                }
            }

            match (mask, out_mask) {
                (Some(mask), Some(out_mask)) => {
                    float_masked_body_std::<$ty>(op, lhs, rhs, mask, out, out_mask);
                    Ok(())
                }
                (None, _) => {
                    float_dense_body_std::<$ty>(op, lhs, rhs, out);
                    Ok(())
                }
                (Some(_), None) => Err(KernelError::InvalidArguments(
                    "apply_float_into: input mask supplied without an output mask".to_string()
                )),
            }
        }
    };
}

/// Generates fused multiply-add (FMA) functions with SIMD/scalar dispatch.
/// Creates `a * b + c` operations on `&[T]` slices, returning `FloatArray<T>`.
/// Uses `mul_add()`, which leverages hardware FMA when available.
macro_rules! impl_apply_fma_float {
    ($fn_name:ident, $ty:ty, $lanes:expr, $dense_simd:ident, $masked_simd:ident) => {
        #[doc = concat!(
            "Performs element-wise fused multiply-add (`a * b + acc`) on `&[", stringify!($ty),
            "]` using SIMD (", stringify!($lanes), " lanes; dense or masked, via `",
            stringify!($dense), "`/`", stringify!($masked), "` as needed. \
            Falls back to standard scalar ops when the `simd` feature is not enabled. \
            Results in a `FloatArray<", stringify!($ty), ">`."
        )]
        #[inline(always)]
        pub fn $fn_name(
            lhs: &[$ty],
            rhs: &[$ty],
            acc: &[$ty],
            mask: Option<&Bitmask>
        ) -> Result<FloatArray<$ty>, KernelError> {
            let len = lhs.len();
            confirm_equal_len("apply numeric: length mismatch", len, rhs.len())?;
            confirm_equal_len("acc length mismatch", len, acc.len())?;

            let mut out = Vec64::with_capacity(len);
            unsafe { out.set_len(len) };
            let mut out_mask = crate::Bitmask::new_set_all(len, true);

            #[cfg(feature = "simd")]
            {
                // Check if all arrays are properly aligned for SIMD (cheap runtime check)
                if is_simd_aligned(lhs) && is_simd_aligned(rhs) && is_simd_aligned(acc) {
                    // SIMD path - safe because we verified alignment
                    match mask {
                        Some(mask) => {
                            $masked_simd::<$lanes>(lhs, rhs, acc, mask, &mut out, &mut out_mask);
                            return Ok(FloatArray {
                                data: out.into(),
                                null_mask: Some(out_mask),
                            });
                        }
                        None => {
                            $dense_simd::<$lanes>(lhs, rhs, acc, &mut out);
                            return Ok(FloatArray {
                                data: out.into(),
                                null_mask: None,
                            });
                        }
                    }
                }
                // Fall through to scalar path if alignment check failed
            }

            // Scalar fallback - alignment check failed
            match mask {
                Some(mask) => {
                    // Masked FMA: a * b + acc with null handling
                    for i in 0..len {
                        if unsafe { mask.get_unchecked(i) } {
                            out[i] = lhs[i] * rhs[i] + acc[i];
                        } else {
                            out[i] = 0 as $ty;  // Initialize masked values to zero
                            out_mask.set(i, false);
                        }
                    }
                    Ok(FloatArray {
                        data: out.into(),
                        null_mask: Some(out_mask),
                    })
                }
                None => {
                    // Dense FMA: a * b + acc
                    for i in 0..len {
                        out[i] = lhs[i] * rhs[i] + acc[i];
                    }
                    Ok(FloatArray {
                        data: out.into(),
                        null_mask: None,
                    })
                }
            }
        }
    };
}

/// Generates element-wise datetime addition and subtraction functions that use the
/// integer SIMD or scalar kernels.
///
/// The signed variants return `TemporalArray`, with 64-bit storage when required
/// by the result type. The unsigned variants return `DatetimeArray<T>`.
///
/// # Errors
///
/// Operators other than `Add` and `Subtract` return `KernelError::UnsupportedType`.
/// A required unit conversion returns the same error if `datetime_ops` is disabled.
///
/// # Result types
/// | Left | Op | Right | Result |
/// |---|---|---|---|
/// | `Timestamp` | `-` | `Timestamp` (same time zone) | `Duration64`, finer unit |
/// | `Timestamp` | `+` or `-` | `Duration64` | `Timestamp`, finer unit, left time zone |
/// | `Date32` | `-` | `Date32` | `Duration64(Seconds)` |
/// | `Date64` | `-` | `Date64` | `Duration64(Milliseconds)` |
///
/// For the combinations in the table, `DatetimeOps::cast_time_unit` converts inputs
/// to the result unit where necessary. Rows that overflow during conversion become
/// null. For other combinations, the kernels operate on the stored values and retain
/// the left input's type.
///
/// Each output row is null if either input row is null. The kernels read each
/// validity mask at the corresponding window offset.
#[cfg(feature = "datetime")]
macro_rules! impl_apply_datetime {
    ($fn_name:ident, $core:ident, $ty:ty, $lanes:expr, $ret:ty, $narrow:expr, $wide:expr) => {
        #[inline(always)]
        pub fn $fn_name(
            lhs: DatetimeAVT<$ty>,
            rhs: DatetimeAVT<$ty>,
            op: ArithmeticOperator,
        ) -> Result<$ret, KernelError> {
            let (larr, loff, llen) = lhs;
            let (rarr, roff, rlen) = rhs;
            confirm_equal_len("apply_datetime: length mismatch", llen, rlen)?;

            let (unit, dtype) = match datetime_result_type(op, &larr.dtype, &rarr.dtype)? {
                Some((unit, dtype)) => (Some(unit), dtype),
                None => (None, larr.dtype.clone()),
            };
            // Widen 32-bit inputs before unit conversion and arithmetic when the
            // result requires 64-bit storage.
            if std::mem::size_of::<$ty>() < 8 && datetime_storage_bits(&dtype) == 64 {
                let lwide = widened_datetime_window(larr, loff, llen, unit)?;
                let rwide = widened_datetime_window(rarr, roff, rlen, unit)?;
                let mut result =
                    apply_datetime_values_i64((&lwide, 0, llen), (&rwide, 0, rlen), op, None, dtype.clone())?;
                result.dtype = dtype;
                return ($wide)(result);
            }
            $core(lhs, rhs, op, unit, dtype).map($narrow)
        }

        /// Converts the windows to `unit` when specified, then applies the integer
        /// kernel and assigns the result type `dtype`.
        #[inline(always)]
        fn $core(
            lhs: DatetimeAVT<$ty>,
            rhs: DatetimeAVT<$ty>,
            op: ArithmeticOperator,
            unit: Option<TimeUnit>,
            dtype: Dt,
        ) -> Result<DatetimeArray<$ty>, KernelError> {
            let (larr, loff, llen) = lhs;
            let (rarr, roff, rlen) = rhs;
            let lcast = aligned_datetime_window(larr, loff, llen, unit)?;
            let rcast = aligned_datetime_window(rarr, roff, rlen, unit)?;
            let (ldata, lmask, lmask_off) = match &lcast {
                Some(a) => (&a.data[..], a.null_mask.as_ref(), 0),
                None => (&larr.data[loff..loff + llen], larr.null_mask.as_ref(), loff),
            };
            let (rdata, rmask, rmask_off) = match &rcast {
                Some(a) => (&a.data[..], a.null_mask.as_ref(), 0),
                None => (&rarr.data[roff..roff + rlen], rarr.null_mask.as_ref(), roff),
            };

            let out_mask = match (lmask, rmask) {
                (None, None) => None,
                _ => {
                    let mut mask = Bitmask::new_set_all(llen, true);
                    for i in 0..llen {
                        let valid = lmask.map_or(true, |m| m.get(lmask_off + i))
                            && rmask.map_or(true, |m| m.get(rmask_off + i));
                        mask.set(i, valid);
                    }
                    Some(mask)
                }
            };

            let mut out = Vec64::<$ty>::with_capacity(llen);
            unsafe {
                out.set_len(llen);
            }

            match out_mask.as_ref() {
                Some(mask) => {
                    let mut result_mask = crate::Bitmask::new_set_all(llen, true);
                    #[cfg(feature = "simd")]
                    {
                        int_masked_body_simd::<$ty, $lanes>(
                            op,
                            ldata,
                            rdata,
                            mask,
                            &mut out,
                            &mut result_mask,
                        );
                    }
                    #[cfg(not(feature = "simd"))]
                    {
                        int_masked_body_std::<$ty>(
                            op,
                            ldata,
                            rdata,
                            mask,
                            &mut out,
                            &mut result_mask,
                        );
                    }
                    Ok(DatetimeArray::from_vec64(out, Some(result_mask), dtype))
                }
                None => {
                    #[cfg(feature = "simd")]
                    {
                        int_dense_body_simd::<$ty, $lanes>(op, ldata, rdata, &mut out);
                    }
                    #[cfg(not(feature = "simd"))]
                    {
                        int_dense_body_std::<$ty>(op, ldata, rdata, &mut out);
                    }
                    Ok(DatetimeArray::from_vec64(out, None, dtype))
                }
            }
        }
    };
}

/// Determines the computation unit and result type for datetime addition or
/// subtraction.
///
/// Returns `None` when the operation uses the stored units and retains the left
/// input's type. Other operators return `KernelError::UnsupportedType`.
#[cfg(feature = "datetime")]
fn datetime_result_type(
    op: ArithmeticOperator,
    lhs: &Dt,
    rhs: &Dt,
) -> Result<Option<(TimeUnit, Dt)>, KernelError> {
    use ArithmeticOperator::{Add, Subtract};

    if !matches!(op, Add | Subtract) {
        return Err(KernelError::UnsupportedType(format!(
            "{op:?} is not supported on datetime values, received {lhs} and {rhs}. \
             Datetime values support Add and Subtract only."
        )));
    }
    // Use Arrow's type promotion rules to select the finer time unit.
    let finer = |a: TimeUnit, b: TimeUnit| match ArrowType::DateTime(Dt::Duration64(a))
        .upcast(&ArrowType::DateTime(Dt::Duration64(b)))
    {
        Some(ArrowType::DateTime(Dt::Duration64(unit))) => unit,
        _ => unreachable!("Duration64 pairs upcast to Duration64"),
    };
    Ok(match (lhs, rhs, op) {
        (Dt::Timestamp(_, _), Dt::Timestamp(_, _), Subtract) => {
            match ArrowType::DateTime(lhs.clone()).upcast(&ArrowType::DateTime(rhs.clone())) {
                Some(ArrowType::DateTime(Dt::Timestamp(unit, _))) => {
                    Some((unit, Dt::Duration64(unit)))
                }
                _ => None,
            }
        }
        (Dt::Timestamp(t, tz), Dt::Duration64(d), _) => {
            let unit = finer(*t, *d);
            Some((unit, Dt::Timestamp(unit, tz.clone())))
        }
        (Dt::Date32, Dt::Date32, Subtract) => {
            Some((TimeUnit::Seconds, Dt::Duration64(TimeUnit::Seconds)))
        }
        (Dt::Date64, Dt::Date64, Subtract) => {
            Some((TimeUnit::Milliseconds, Dt::Duration64(TimeUnit::Milliseconds)))
        }
        _ => None,
    })
}

/// Returns the storage width in bits of a datetime type.
#[cfg(feature = "datetime")]
fn datetime_storage_bits(dtype: &Dt) -> usize {
    match dtype {
        Dt::Date32 | Dt::Time32(_) | Dt::Duration32(_) => 32,
        _ => 64,
    }
}

/// Widens the window to `i64` and converts it to `unit` when specified.
///
/// Representing the widened values as `Duration64` lets `cast_time_unit` scale
/// them as offsets from the source unit. For `Date32`, the source unit is days.
#[cfg(feature = "datetime")]
fn widened_datetime_window<T: Integer>(
    arr: &DatetimeArray<T>,
    offset: usize,
    len: usize,
    unit: Option<TimeUnit>,
) -> Result<DatetimeArray<i64>, KernelError> {
    let source_unit = arr.time_unit();
    let data: Vec64<i64> = arr.data[offset..offset + len]
        .iter()
        .map(|v| v.to_i64().expect("datetime storage values fit i64"))
        .collect();
    let window = DatetimeArray::from_vec64(
        data,
        arr.null_mask.as_ref().map(|m| m.slice_clone(offset, len)),
        Dt::Duration64(source_unit),
    );
    match unit {
        Some(unit) if unit != source_unit => {
            #[cfg(feature = "datetime_ops")]
            {
                window
                    .cast_time_unit(unit)
                    .map_err(|e| KernelError::UnsupportedType(e.to_string()))
            }
            #[cfg(not(feature = "datetime_ops"))]
            {
                Err(KernelError::UnsupportedType(format!(
                    "aligning {} to {unit} requires the `datetime_ops` feature",
                    arr.dtype
                )))
            }
        }
        _ => Ok(window),
    }
}

/// Returns a converted copy of the window when `unit` differs from the stored
/// unit. Returns `None` when the original window can be used directly.
#[cfg(feature = "datetime")]
fn aligned_datetime_window<T: Integer + FromPrimitive>(
    arr: &DatetimeArray<T>,
    offset: usize,
    len: usize,
    unit: Option<TimeUnit>,
) -> Result<Option<DatetimeArray<T>>, KernelError> {
    let Some(unit) = unit else {
        return Ok(None);
    };
    if arr.time_unit() == unit {
        return Ok(None);
    }
    #[cfg(feature = "datetime_ops")]
    {
        let window = DatetimeArray::from_vec64(
            Vec64::from_slice(&arr.data[offset..offset + len]),
            arr.null_mask.as_ref().map(|m| m.slice_clone(offset, len)),
            arr.dtype.clone(),
        );
        window
            .cast_time_unit(unit)
            .map(Some)
            .map_err(|e| KernelError::UnsupportedType(e.to_string()))
    }
    #[cfg(not(feature = "datetime_ops"))]
    {
        let _ = (offset, len);
        Err(KernelError::UnsupportedType(format!(
            "aligning {} to {unit} requires the `datetime_ops` feature",
            arr.dtype
        )))
    }
}

// Generates i32, u32, i64, u64, f32, f64 variants using lane counts via simd_lanes.rs

impl_apply_int!(apply_int_i32, i32, W32);
impl_apply_int!(apply_int_u32, u32, W32);
impl_apply_int!(apply_int_i64, i64, W64);
impl_apply_int!(apply_int_u64, u64, W64);
#[cfg(feature = "extended_numeric_types")]
impl_apply_int!(apply_int_i16, i16, W16);
#[cfg(feature = "extended_numeric_types")]
impl_apply_int!(apply_int_u16, u16, W16);
#[cfg(feature = "extended_numeric_types")]
impl_apply_int!(apply_int_i8, i8, W8);
#[cfg(feature = "extended_numeric_types")]
impl_apply_int!(apply_int_u8, u8, W8);

impl_apply_int_into!(apply_int_i32_into, i32, W32);
impl_apply_int_into!(apply_int_u32_into, u32, W32);
impl_apply_int_into!(apply_int_i64_into, i64, W64);
impl_apply_int_into!(apply_int_u64_into, u64, W64);
#[cfg(feature = "extended_numeric_types")]
impl_apply_int_into!(apply_int_i16_into, i16, W16);
#[cfg(feature = "extended_numeric_types")]
impl_apply_int_into!(apply_int_u16_into, u16, W16);
#[cfg(feature = "extended_numeric_types")]
impl_apply_int_into!(apply_int_i8_into, i8, W8);
#[cfg(feature = "extended_numeric_types")]
impl_apply_int_into!(apply_int_u8_into, u8, W8);

impl_apply_float!(
    apply_float_f32,
    f32,
    W32,
    float_dense_body_f32_simd,
    float_masked_body_f32_simd
);
impl_apply_float!(
    apply_float_f64,
    f64,
    W64,
    float_dense_body_f64_simd,
    float_masked_body_f64_simd
);

impl_apply_float_into!(
    apply_float_f32_into,
    f32,
    W32,
    float_dense_body_f32_simd,
    float_masked_body_f32_simd
);
impl_apply_float_into!(
    apply_float_f64_into,
    f64,
    W64,
    float_dense_body_f64_simd,
    float_masked_body_f64_simd
);

impl_apply_fma_float!(
    apply_fma_f32,
    f32,
    W32,
    fma_dense_body_f32_simd,
    fma_masked_body_f32_simd
);

impl_apply_fma_float!(
    apply_fma_f64,
    f64,
    W64,
    fma_dense_body_f64_simd,
    fma_masked_body_f64_simd
);

#[cfg(feature = "datetime")]
impl_apply_datetime!(
    apply_datetime_i32,
    apply_datetime_values_i32,
    i32,
    W32,
    TemporalArray,
    |a| TemporalArray::Datetime32(Arc::new(a)),
    |a| Ok(TemporalArray::Datetime64(Arc::new(a)))
);
#[cfg(feature = "datetime")]
impl_apply_datetime!(
    apply_datetime_u32,
    apply_datetime_values_u32,
    u32,
    W32,
    DatetimeArray<u32>,
    |a| a,
    |_| Err(KernelError::UnsupportedType(
        "apply_datetime_u32: the result type requires 64-bit storage".to_string()
    ))
);
#[cfg(feature = "datetime")]
impl_apply_datetime!(
    apply_datetime_i64,
    apply_datetime_values_i64,
    i64,
    W64,
    TemporalArray,
    |a| TemporalArray::Datetime64(Arc::new(a)),
    |a| Ok(TemporalArray::Datetime64(Arc::new(a)))
);
#[cfg(feature = "datetime")]
impl_apply_datetime!(
    apply_datetime_u64,
    apply_datetime_values_u64,
    u64,
    W64,
    DatetimeArray<u64>,
    |a| a,
    |a: DatetimeArray<i64>| Err(KernelError::UnsupportedType(format!(
        "apply_datetime_u64: no u64 result for {}",
        a.dtype
    )))
);

#[cfg(all(test, feature = "datetime"))]
mod datetime_tests {
    use super::*;
    use crate::TimeUnit::{Microseconds as US, Milliseconds as MS, Nanoseconds as NS, Seconds as S};

    // Expected values use DuckDB 2.0.1 with `epoch_us` for microsecond results.
    // Zoned timestamp differences use Polars 2.2.0 for elapsed time across daylight
    // saving transitions.
    // Masked cases use a null at index 1 on the left and index 2 on the right.

    // 2024-03-10 12:34:56.789123, 1990-05-05 05:05:05.5, 1965-07-01 00:00:01.25,
    // 2000-02-29 23:59:59.999999
    const LEFT_US: [i64; 4] =
        [1_710_074_096_789_123, 641_883_905_500_000, -142_127_998_750_000, 951_868_799_999_999];
    // 2024-01-01 00:00:00.000001, 1970-01-01, 2001-01-01, 1969-12-31 23:59:59.999999
    const RIGHT_US: [i64; 4] = [1_704_067_200_000_001, 0, 978_307_200_000_000, -1];
    const DURATION_US: [i64; 4] = [90_061_001_001, 5_000, 7, -3_600_500_001];
    // DuckDB: epoch_us(TIMESTAMP l - TIMESTAMP r)
    const LEFT_MINUS_RIGHT_US: [i64; 4] =
        [6_006_896_789_122, 641_883_905_500_000, -1_120_435_198_750_000, 951_868_800_000_000];
    // DuckDB: epoch_us(TIMESTAMP l + to_microseconds(d))
    const LEFT_PLUS_DURATION_US: [i64; 4] =
        [1_710_164_157_790_124, 641_883_905_505_000, -142_127_998_749_993, 951_865_199_499_998];
    // DuckDB: epoch_us(TIMESTAMP l - to_microseconds(d))
    const LEFT_MINUS_DURATION_US: [i64; 4] =
        [1_709_984_035_788_122, 641_883_905_495_000, -142_127_998_750_007, 951_872_400_500_000];
    // 2024-03-10, 1990-05-05, 1965-07-01, 2000-02-29 and 2024-01-01, 1970-01-01,
    // 2001-01-01, 1969-12-31
    const LEFT_DAYS: [i32; 4] = [19_792, 7_429, -1_645, 11_016];
    const RIGHT_DAYS: [i32; 4] = [19_723, 0, 11_323, -1];
    // DuckDB: DATE l - DATE r, in days.
    const LEFT_MINUS_RIGHT_DAYS: [i64; 4] = [69, 7_429, -12_968, 11_017];
    const HOUR_US: i64 = 3_600_000_000;

    fn mask(null_row: usize) -> Bitmask {
        let mut mask = Bitmask::new_set_all(4, true);
        mask.set(null_row, false);
        mask
    }

    fn array64(values: &[i64], dtype: Dt, null_mask: Option<Bitmask>) -> DatetimeArray<i64> {
        DatetimeArray::new(values.iter().copied().collect::<Vec64<i64>>(), null_mask, dtype)
    }

    fn array32(values: &[i32], dtype: Dt, null_mask: Option<Bitmask>) -> DatetimeArray<i32> {
        DatetimeArray::new(values.iter().copied().collect::<Vec64<i32>>(), null_mask, dtype)
    }

    fn run64(lhs: &DatetimeArray<i64>, rhs: &DatetimeArray<i64>, op: ArithmeticOperator) -> TemporalArray {
        apply_datetime_i64((lhs, 0, lhs.len()), (rhs, 0, rhs.len()), op)
            .unwrap_or_else(|e| panic!("{op:?}: {e}"))
    }

    fn values(result: &TemporalArray) -> (Dt, Vec<Option<i64>>) {
        match result {
            TemporalArray::Datetime64(a) => (a.dtype.clone(), (0..a.len()).map(|i| a.value(i)).collect()),
            TemporalArray::Datetime32(a) => (
                a.dtype.clone(),
                (0..a.len()).map(|i| a.value(i).map(i64::from)).collect(),
            ),
            TemporalArray::Null => panic!("Null temporal result"),
        }
    }

    fn some(values: &[i64]) -> Vec<Option<i64>> {
        values.iter().copied().map(Some).collect()
    }

    fn masked(values: &[i64]) -> Vec<Option<i64>> {
        let mut out = some(values);
        out[1] = None;
        out[2] = None;
        out
    }

    #[test]
    fn timestamp_minus_timestamp_is_a_duration() {
        let ts = Dt::Timestamp(US, None);
        let result = run64(
            &array64(&LEFT_US, ts.clone(), None),
            &array64(&RIGHT_US, ts.clone(), None),
            ArithmeticOperator::Subtract,
        );
        assert_eq!(values(&result), (Dt::Duration64(US), some(&LEFT_MINUS_RIGHT_US)));

        let result = run64(
            &array64(&LEFT_US, ts.clone(), Some(mask(1))),
            &array64(&RIGHT_US, ts, Some(mask(2))),
            ArithmeticOperator::Subtract,
        );
        assert_eq!(values(&result), (Dt::Duration64(US), masked(&LEFT_MINUS_RIGHT_US)));
    }

    #[test]
    fn timestamp_plus_and_minus_duration_is_a_timestamp() {
        let ts = Dt::Timestamp(US, None);
        let dur = Dt::Duration64(US);
        for (op, expected) in [
            (ArithmeticOperator::Add, LEFT_PLUS_DURATION_US),
            (ArithmeticOperator::Subtract, LEFT_MINUS_DURATION_US),
        ] {
            let result = run64(
                &array64(&LEFT_US, ts.clone(), None),
                &array64(&DURATION_US, dur.clone(), None),
                op,
            );
            assert_eq!(values(&result), (ts.clone(), some(&expected)));

            let result = run64(
                &array64(&LEFT_US, ts.clone(), Some(mask(1))),
                &array64(&DURATION_US, dur.clone(), Some(mask(2))),
                op,
            );
            assert_eq!(values(&result), (ts.clone(), masked(&expected)));
        }
    }

    #[cfg(feature = "datetime_ops")]
    #[test]
    fn date32_minus_date32_is_a_duration_in_seconds() {
        let seconds: Vec<i64> = LEFT_MINUS_RIGHT_DAYS.iter().map(|d| d * 86_400).collect();
        for (lmask, rmask, expected) in [
            (None, None, some(&seconds)),
            (Some(mask(1)), Some(mask(2)), masked(&seconds)),
        ] {
            let lhs = array32(&LEFT_DAYS, Dt::Date32, lmask);
            let rhs = array32(&RIGHT_DAYS, Dt::Date32, rmask);
            let result =
                apply_datetime_i32((&lhs, 0, 4), (&rhs, 0, 4), ArithmeticOperator::Subtract).unwrap();
            assert_eq!(values(&result), (Dt::Duration64(S), expected));
        }
    }

    #[test]
    fn date64_minus_date64_is_a_duration_in_milliseconds() {
        let to_ms = |days: &[i32]| days.iter().map(|&d| d as i64 * 86_400_000).collect::<Vec<_>>();
        let millis: Vec<i64> = LEFT_MINUS_RIGHT_DAYS.iter().map(|d| d * 86_400_000).collect();
        let result = run64(
            &array64(&to_ms(&LEFT_DAYS), Dt::Date64, Some(mask(1))),
            &array64(&to_ms(&RIGHT_DAYS), Dt::Date64, Some(mask(2))),
            ArithmeticOperator::Subtract,
        );
        assert_eq!(values(&result), (Dt::Duration64(MS), masked(&millis)));
    }

    #[cfg(feature = "datetime_ops")]
    #[test]
    fn different_units_align_to_the_finer_unit() {
        // DuckDB: epoch_us(TIMESTAMP_S '2024-03-10 12:34:56' - TIMESTAMP_MS '2024-01-01 00:00:00.001')
        // is 6_006_895_999_000, which is 6_006_895_999 milliseconds.
        let result = run64(
            &array64(&[1_710_074_096], Dt::Timestamp(S, None), None),
            &array64(&[1_704_067_200_001], Dt::Timestamp(MS, None), None),
            ArithmeticOperator::Subtract,
        );
        assert_eq!(values(&result), (Dt::Duration64(MS), vec![Some(6_006_895_999)]));

        // DuckDB: epoch_us(TIMESTAMP '2024-03-10 12:34:56.789123' + INTERVAL 90061 SECOND)
        let result = run64(
            &array64(&[LEFT_US[0]], Dt::Timestamp(US, None), None),
            &array64(&[90_061], Dt::Duration64(S), None),
            ArithmeticOperator::Add,
        );
        assert_eq!(values(&result), (Dt::Timestamp(US, None), vec![Some(1_710_164_157_789_123)]));

        // DuckDB: epoch_us(TIMESTAMP '2000-02-29 23:59:59.999999' - INTERVAL (-3601) SECOND)
        let result = run64(
            &array64(&[LEFT_US[3]], Dt::Timestamp(US, None), None),
            &array64(&[-3_601], Dt::Duration64(S), None),
            ArithmeticOperator::Subtract,
        );
        assert_eq!(values(&result), (Dt::Timestamp(US, None), vec![Some(951_872_400_999_999)]));

        let result = run64(
            &array64(&[1_710_074_096], Dt::Timestamp(S, None), None),
            &array64(&[1], Dt::Duration64(NS), None),
            ArithmeticOperator::Add,
        );
        assert_eq!(values(&result), (Dt::Timestamp(NS, None), vec![Some(1_710_074_096_000_000_001)]));
    }

    #[cfg(feature = "datetime_ops")]
    #[test]
    fn alignment_overflow_is_null() {
        // Converting 9_300_000_000 seconds to nanoseconds exceeds i64::MAX.
        let result = run64(
            &array64(&[9_300_000_000, 1], Dt::Timestamp(S, None), None),
            &array64(&[0, 0], Dt::Timestamp(NS, None), None),
            ArithmeticOperator::Subtract,
        );
        assert_eq!(values(&result), (Dt::Duration64(NS), vec![None, Some(1_000_000_000)]));
    }

    #[cfg(not(feature = "datetime_ops"))]
    #[test]
    fn different_units_require_datetime_ops() {
        let result = apply_datetime_i64(
            (&array64(&[1], Dt::Timestamp(S, None), None), 0, 1),
            (&array64(&[1], Dt::Timestamp(MS, None), None), 0, 1),
            ArithmeticOperator::Subtract,
        );
        assert!(result.is_err());
    }

    #[test]
    fn windows_read_their_own_rows_and_null_bits() {
        let ts = Dt::Timestamp(US, None);
        let lhs = array64(&LEFT_US, ts.clone(), Some(mask(1)));
        let rhs = array64(&RIGHT_US, ts, Some(mask(2)));
        let result =
            apply_datetime_i64((&lhs, 1, 3), (&rhs, 1, 3), ArithmeticOperator::Subtract).unwrap();
        assert_eq!(
            values(&result),
            (
                Dt::Duration64(US),
                vec![None, None, Some(LEFT_MINUS_RIGHT_US[3])]
            )
        );
    }

    #[test]
    fn multiply_divide_remainder_and_power_are_errors() {
        let ts = array64(&LEFT_US, Dt::Timestamp(US, None), None);
        let dur = array64(&DURATION_US, Dt::Duration64(US), None);
        let date = array32(&LEFT_DAYS, Dt::Date32, None);
        for op in [
            ArithmeticOperator::Multiply,
            ArithmeticOperator::Divide,
            ArithmeticOperator::Remainder,
            ArithmeticOperator::FloorDiv,
            ArithmeticOperator::Power,
        ] {
            let err = apply_datetime_i64((&ts, 0, 4), (&dur, 0, 4), op).unwrap_err();
            assert_eq!(
                err.to_string(),
                format!(
                    "Unsupported type: {op:?} is not supported on datetime values, received \
                     Timestamp(Microseconds) and Duration64(Microseconds). Datetime values \
                     support Add and Subtract only."
                )
            );
            assert!(apply_datetime_i32((&date, 0, 4), (&date, 0, 4), op).is_err());
        }
    }

    #[test]
    fn other_pairs_keep_the_left_type() {
        let ts = Dt::Timestamp(US, None);
        let result = run64(
            &array64(&[10, 20], ts.clone(), None),
            &array64(&[1, 2], ts.clone(), None),
            ArithmeticOperator::Add,
        );
        assert_eq!(values(&result), (ts.clone(), vec![Some(11), Some(22)]));

        let result = run64(
            &array64(&[1, 2], Dt::Duration64(US), None),
            &array64(&[10, 20], ts, None),
            ArithmeticOperator::Add,
        );
        assert_eq!(values(&result), (Dt::Duration64(US), vec![Some(11), Some(22)]));
    }

    #[cfg(feature = "time_zones")]
    #[test]
    fn daylight_saving_transitions() {
        let sydney = Some("Australia/Sydney".to_string());
        let london = Some("Europe/London".to_string());

        // DuckDB reference values include the epoch microseconds and local hour
        // after adding a duration in each configured time zone.
        let shifted = [
            // 2024-04-07 01:30+11:00 + 2h = 02:30+10:00
            (&sydney, 1_712_413_800_000_000i64, 2 * HOUR_US, 1_712_421_000_000_000i64, 2),
            // 2024-10-06 01:30+10:00 + 1h = 03:30+11:00
            (&sydney, 1_728_142_200_000_000, HOUR_US, 1_728_145_800_000_000, 3),
            // 2024-03-31 00:30+00:00 + 1h = 02:30+01:00
            (&london, 1_711_845_000_000_000, HOUR_US, 1_711_848_600_000_000, 2),
            // 2024-10-27 00:30+01:00 + 2h = 01:30+00:00
            (&london, 1_729_985_400_000_000, 2 * HOUR_US, 1_729_992_600_000_000, 1),
        ];
        for (zone, start, duration, expected, local_hour) in shifted {
            let dtype = Dt::Timestamp(US, zone.clone());
            let duration = array64(&[duration], Dt::Duration64(US), None);
            let result = run64(&array64(&[start], dtype.clone(), None), &duration, ArithmeticOperator::Add);
            assert_eq!(values(&result), (dtype.clone(), vec![Some(expected)]), "{zone:?}");
            assert_eq!(result.hour().data.as_slice(), &[local_hour], "{zone:?}");
            let result =
                run64(&array64(&[expected], dtype.clone(), None), &duration, ArithmeticOperator::Subtract);
            assert_eq!(values(&result), (dtype, vec![Some(start)]), "{zone:?}");
        }

        // Polars computes the elapsed microseconds between successive local midnights.
        let elapsed = [
            // 2024-04-08 00:00+10:00 - 2024-04-07 00:00+11:00
            (&sydney, 1_712_498_400_000_000i64, 1_712_408_400_000_000i64, 25 * HOUR_US),
            // 2024-10-07 00:00+11:00 - 2024-10-06 00:00+10:00
            (&sydney, 1_728_219_600_000_000, 1_728_136_800_000_000, 23 * HOUR_US),
            // 2024-04-01 00:00+01:00 - 2024-03-31 00:00+00:00
            (&london, 1_711_926_000_000_000, 1_711_843_200_000_000, 23 * HOUR_US),
            // 2024-10-28 00:00+00:00 - 2024-10-27 00:00+01:00
            (&london, 1_730_073_600_000_000, 1_729_983_600_000_000, 25 * HOUR_US),
        ];
        for (zone, later, earlier, expected) in elapsed {
            let dtype = Dt::Timestamp(US, zone.clone());
            let result = run64(
                &array64(&[later], dtype.clone(), None),
                &array64(&[earlier], dtype, None),
                ArithmeticOperator::Subtract,
            );
            assert_eq!(values(&result), (Dt::Duration64(US), vec![Some(expected)]), "{zone:?}");
        }
    }
}
