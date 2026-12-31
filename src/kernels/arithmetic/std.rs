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

//! # **Standard Arithmetic Kernels Module** - *Scalar Fallback / Non-SIMD Implementations*
//!
//! Portable scalar implementations of arithmetic operations for compatibility and unaligned data.
//!
//! Prefer dispatch.rs for easily handling the general case, otherwise you can use these inner functions
//! directly (e.g., "dense_std") vs. "maybe masked, maybe std".
//!
//! ## Overview
//! - **Scalar loops**: Standard element-wise operations without vectorisation
//! - **Fallback role**: Used when SIMD alignment requirements aren't met or SIMD is disabled
//! - **Full compatibility**: Works on any architecture regardless of SIMD support
//! - **Null-aware**: Supports Arrow-compatible null mask propagation
//!
//! ## Design Notes
//! - Each kernel dispatches on the `ArithmeticOperator` once and runs a dedicated
//!   branch-free loop per operation
//! - Intentionally avoids parallelisation to allow higher-level chunking strategies
//! - Wrapping arithmetic for integers to prevent overflow panics
//! - `Divide` and `FloorDiv` share one arm: integer `/` truncates toward zero,
//!   so the result is corrected to floor towards negative infinity
//! - Division by zero handling: panics for integers, produces Inf/NaN for floats

use crate::Bitmask;
use crate::enums::operators::ArithmeticOperator;
use num_traits::{Float, PrimInt, ToPrimitive, WrappingAdd, WrappingMul, WrappingSub, Zero};

/// Wrapping integer exponentiation by squaring.
///
/// Overflow wraps modulo the lane width, matching the wrapping
/// add/subtract/multiply arms, so a large power never panics. Wrapping
/// multiplication is associative modulo `2^n`, so squaring produces the same
/// result as repeated multiplication.
#[inline(always)]
pub fn wrapping_pow_u32<T: PrimInt + WrappingMul>(base: T, exp: u32) -> T {
    let mut acc = T::one();
    let mut base = base;
    let mut exp = exp;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = acc.wrapping_mul(&base);
        }
        base = base.wrapping_mul(&base);
        exp >>= 1;
    }
    acc
}

/// Scalar integer arithmetic kernel for dense arrays (no nulls).
/// Performs element-wise operations using wrapping arithmetic to prevent overflow panics.
/// Panics on division/remainder by zero, or on a `Power` exponent outside `u32` range.
#[inline(always)]
pub fn int_dense_body_std<T: PrimInt + ToPrimitive + WrappingAdd + WrappingSub + WrappingMul>(
    op: ArithmeticOperator,
    lhs: &[T],
    rhs: &[T],
    out: &mut [T],
) {
    let n = lhs.len();
    macro_rules! run {
        (|$x:ident, $y:ident| $scalar:expr) => {{
            for i in 0..n {
                let $x = lhs[i];
                let $y = rhs[i];
                out[i] = $scalar;
            }
        }};
    }
    match op {
        ArithmeticOperator::Add => run!(|x, y| x.wrapping_add(&y)),
        ArithmeticOperator::Subtract => run!(|x, y| x.wrapping_sub(&y)),
        ArithmeticOperator::Multiply => run!(|x, y| x.wrapping_mul(&y)),
        // Integer `/` truncates toward zero, so this arm corrects the result
        // to floor towards negative infinity, giving Divide and FloorDiv the
        // same result and letting them share one arm.
        ArithmeticOperator::Divide | ArithmeticOperator::FloorDiv => run!(|x, y| {
            if y == T::zero() {
                panic!("Division by zero")
            } else {
                let d = x / y;
                let r = x % y;
                // If remainder is non-zero and signs differ, floor toward -inf
                if r != T::zero() && (x ^ y) < T::zero() {
                    d - T::one()
                } else {
                    d
                }
            }
        }),
        ArithmeticOperator::Remainder => run!(|x, y| {
            if y == T::zero() {
                panic!("Remainder by zero")
            } else {
                x % y
            }
        }),
        ArithmeticOperator::Power => run!(|x, y| match y.to_u32() {
            Some(e) => wrapping_pow_u32(x, e),
            None => panic!("Power exponent out of u32 range"),
        }),
    }
}

/// Runs a masked operation over the whole 64-bit words of the masks, and returns
/// the number of rows processed.
///
/// Every row is computed, and null rows are then replaced with zero. The operation
/// must therefore be valid on every input. The caller processes the remaining rows.
///
/// The function is not inlined, which keeps the row loops of the calling kernels
/// small for short inputs.
#[inline(never)]
pub(crate) fn masked_words<T: Copy + Zero>(
    lhs: &[T],
    rhs: &[T],
    mask: &Bitmask,
    out: &mut [T],
    out_mask: &mut Bitmask,
    op: impl Fn(T, T) -> T,
) -> usize {
    let chunk_end = lhs
        .len()
        .min(rhs.len())
        .min(out.len())
        .min(mask.len())
        .min(out_mask.len())
        / 64
        * 64;
    for i in (0..chunk_end).step_by(64) {
        let bytes = i / 8..i / 8 + 8;
        let word = u64::from_le_bytes(mask.bits[bytes.clone()].try_into().unwrap());
        let (a, b) = (&lhs[i..i + 64], &rhs[i..i + 64]);
        let c = &mut out[i..i + 64];
        for j in 0..64 {
            let result = op(a[j], b[j]);
            c[j] = if (word >> j) & 1 != 0 { result } else { T::zero() };
        }
        out_mask.bits[bytes].copy_from_slice(&word.to_le_bytes());
    }
    chunk_end
}

/// Runs a masked multiply-add over the whole 64-bit words of the masks, and returns
/// the number of rows processed. Behaves as [`masked_words`] with a third input.
#[inline(never)]
pub(crate) fn fma_masked_words<T: Copy + Zero>(
    lhs: &[T],
    rhs: &[T],
    acc: &[T],
    mask: &Bitmask,
    out: &mut [T],
    out_mask: &mut Bitmask,
    op: impl Fn(T, T, T) -> T,
) -> usize {
    let chunk_end = lhs
        .len()
        .min(rhs.len())
        .min(acc.len())
        .min(out.len())
        .min(mask.len())
        .min(out_mask.len())
        / 64
        * 64;
    for i in (0..chunk_end).step_by(64) {
        let bytes = i / 8..i / 8 + 8;
        let word = u64::from_le_bytes(mask.bits[bytes.clone()].try_into().unwrap());
        let (a, b, c) = (&lhs[i..i + 64], &rhs[i..i + 64], &acc[i..i + 64]);
        let d = &mut out[i..i + 64];
        for j in 0..64 {
            let result = op(a[j], b[j], c[j]);
            d[j] = if (word >> j) & 1 != 0 { result } else { T::zero() };
        }
        out_mask.bits[bytes].copy_from_slice(&word.to_le_bytes());
    }
    chunk_end
}

/// Scalar integer arithmetic kernel with null mask support.
/// Handles division by zero gracefully by marking results as null instead of panicking.
/// A cleared input bit, a zero divisor, and a `Power` exponent outside `u32`
/// range all produce a null output rather than panicking.
#[inline(always)]
pub fn int_masked_body_std<T: PrimInt + ToPrimitive + WrappingAdd + WrappingSub + WrappingMul>(
    op: ArithmeticOperator,
    lhs: &[T],
    rhs: &[T],
    mask: &Bitmask,
    out: &mut [T],
    out_mask: &mut Bitmask,
) {
    let n = lhs.len();
    macro_rules! run {
        (|$x:ident, $y:ident| $scalar:expr) => {
            run!(0, |$x, $y| $scalar)
        };
        ($start:expr, |$x:ident, $y:ident| $scalar:expr) => {{
            let start = $start;
            if start == n {
                return;
            }
            // Read both mask buffers once, as each access checks the storage type.
            let bits = mask.bits.as_slice();
            let out_bits: &mut [u8] = &mut out_mask.bits;
            for i in start..n {
                let bit = 1u8 << (i % 8);
                let valid = bits[i / 8] & bit != 0;
                if valid {
                    let $x = lhs[i];
                    let $y = rhs[i];
                    let (result, final_valid) = $scalar;
                    out[i] = result;
                    if final_valid {
                        out_bits[i / 8] |= bit;
                    } else {
                        out_bits[i / 8] &= !bit;
                    }
                } else {
                    out[i] = T::zero();
                    out_bits[i / 8] &= !bit;
                }
            }
        }};
    }
    // Runs the whole mask words first for operations that are valid on every
    // input, then the remaining rows. Short inputs only run the row loop.
    macro_rules! run_words {
        (|$x:ident, $y:ident| $scalar:expr) => {{
            let start = if n < 64 {
                0
            } else {
                masked_words(lhs, rhs, mask, out, out_mask, |$x, $y| $scalar)
            };
            run!(start, |$x, $y| ($scalar, true))
        }};
    }
    match op {
        ArithmeticOperator::Add => run_words!(|x, y| x.wrapping_add(&y)),
        ArithmeticOperator::Subtract => run_words!(|x, y| x.wrapping_sub(&y)),
        ArithmeticOperator::Multiply => run_words!(|x, y| x.wrapping_mul(&y)),
        // Integer `/` truncates toward zero, so this arm corrects the result
        // to floor towards negative infinity, giving Divide and FloorDiv the
        // same result and letting them share one arm.
        ArithmeticOperator::Divide | ArithmeticOperator::FloorDiv => run!(|x, y| {
            if y == T::zero() {
                (T::zero(), false) // division by zero -> invalid
            } else {
                let d = x / y;
                let r = x % y;
                if r != T::zero() && (x ^ y) < T::zero() {
                    (d - T::one(), true)
                } else {
                    (d, true)
                }
            }
        }),
        ArithmeticOperator::Remainder => run!(|x, y| {
            if y == T::zero() {
                (T::zero(), false) // remainder by zero -> invalid
            } else {
                (x % y, true)
            }
        }),
        ArithmeticOperator::Power => run!(|x, y| match y.to_u32() {
            Some(e) => (wrapping_pow_u32(x, e), true),
            None => (T::zero(), false), // exponent out of u32 range -> null
        }),
    }
}

/// Scalar floating-point arithmetic kernel for dense arrays (no nulls).
/// Division by zero produces Inf/NaN rather than panicking.
/// Power operations use logarithmic exponentiation: `exp(b * ln(a))`.
#[inline(always)]
pub fn float_dense_body_std<T: Float>(op: ArithmeticOperator, lhs: &[T], rhs: &[T], out: &mut [T]) {
    let n = lhs.len();
    macro_rules! run {
        (|$x:ident, $y:ident| $scalar:expr) => {{
            for i in 0..n {
                let $x = lhs[i];
                let $y = rhs[i];
                out[i] = $scalar;
            }
        }};
    }
    match op {
        ArithmeticOperator::Add => run!(|x, y| x + y),
        ArithmeticOperator::Subtract => run!(|x, y| x - y),
        ArithmeticOperator::Multiply => run!(|x, y| x * y),
        ArithmeticOperator::Divide => run!(|x, y| x / y),
        ArithmeticOperator::Remainder => run!(|x, y| x % y),
        ArithmeticOperator::Power => run!(|x, y| (y * x.ln()).exp()),
        ArithmeticOperator::FloorDiv => run!(|x, y| (x / y).floor()),
    }
}

/// Scalar floating-point arithmetic kernel with null mask support.
/// Preserves IEEE 754 semantics: division by zero produces Inf/NaN, no panicking.
/// Invalid inputs (mask=false) produce null outputs with zero values.
#[inline(always)]
pub fn float_masked_body_std<T: Float>(
    op: ArithmeticOperator,
    lhs: &[T],
    rhs: &[T],
    mask: &Bitmask,
    out: &mut [T],
    out_mask: &mut Bitmask,
) {
    let n = lhs.len();
    macro_rules! run {
        (|$x:ident, $y:ident| $scalar:expr) => {
            run!(0, |$x, $y| $scalar)
        };
        ($start:expr, |$x:ident, $y:ident| $scalar:expr) => {{
            let start = $start;
            if start == n {
                return;
            }
            // Read both mask buffers once, as each access checks the storage type.
            let bits = mask.bits.as_slice();
            let out_bits: &mut [u8] = &mut out_mask.bits;
            for i in start..n {
                let bit = 1u8 << (i % 8);
                let valid = bits[i / 8] & bit != 0;
                if valid {
                    let $x = lhs[i];
                    let $y = rhs[i];
                    out[i] = $scalar;
                    out_bits[i / 8] |= bit;
                } else {
                    out[i] = T::zero();
                    out_bits[i / 8] &= !bit;
                }
            }
        }};
    }
    // Runs the whole mask words first for operations that are valid on every
    // input, then the remaining rows. Short inputs only run the row loop.
    macro_rules! run_words {
        (|$x:ident, $y:ident| $scalar:expr) => {{
            let start = if n < 64 {
                0
            } else {
                masked_words(lhs, rhs, mask, out, out_mask, |$x, $y| $scalar)
            };
            run!(start, |$x, $y| $scalar)
        }};
    }
    match op {
        ArithmeticOperator::Add => run_words!(|x, y| x + y),
        ArithmeticOperator::Subtract => run_words!(|x, y| x - y),
        ArithmeticOperator::Multiply => run_words!(|x, y| x * y),
        ArithmeticOperator::Divide => run_words!(|x, y| x / y),
        ArithmeticOperator::Remainder => run!(|x, y| x % y),
        ArithmeticOperator::Power => run!(|x, y| (y * x.ln()).exp()),
        ArithmeticOperator::FloorDiv => run!(|x, y| (x / y).floor()),
    }
}

/// Fused multiply add (a * b + acc) with null mask
#[inline(always)]
pub fn fma_masked_body_std<T: Float>(
    lhs: &[T],
    rhs: &[T],
    acc: &[T],
    mask: &Bitmask,
    out: &mut [T],
    out_mask: &mut Bitmask,
) {
    let n = lhs.len();
    for i in 0..n {
        let valid = unsafe { mask.get_unchecked(i) };
        if valid {
            out[i] = lhs[i].mul_add(rhs[i], acc[i]);
            unsafe {
                out_mask.set_unchecked(i, true);
            }
        } else {
            out[i] = T::zero();
            unsafe {
                out_mask.set_unchecked(i, false);
            }
        }
    }
}

/// Dense fused multiply add (a * b + acc)
#[inline(always)]
pub fn fma_dense_body_std<T: Float>(lhs: &[T], rhs: &[T], acc: &[T], out: &mut [T]) {
    let n = lhs.len();
    for i in 0..n {
        out[i] = lhs[i].mul_add(rhs[i], acc[i]);
    }
}
