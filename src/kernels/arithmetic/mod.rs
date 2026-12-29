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

//! # **Arithmetic Kernels Module** - *High-Performance Arithmetic*
//!
//! SIMD-optimised arithmetic operations for numeric arrays with null-aware semantics.
//!
//! ## Modules
//! - **`dispatch`**: Smart dispatch layer selecting SIMD vs scalar implementations based on alignment
//! - **`simd`**: SIMD-accelerated implementations using `std::simd` with portable vectorisation  
//! - **`std`**: Scalar fallback implementations for compatibility and unaligned data
//! - **`string`**: Specialised arithmetic operations for string concatenation and manipulation
//!
//! ## Operations
//! Supports standard arithmetic operations (add, subtract, multiply, divide, remainder, power)
//! plus fused multiply-add (FMA) for floating-point types with hardware acceleration.
//!
//! ## Scope
//! **These do not leverage parallel-thread processing, as this is expected to be applied in the engine layer,
//! which is app-specific.**.

pub mod dispatch;
#[cfg(feature = "decimal")]
pub mod decimal;
#[cfg(feature = "simd")]
pub mod simd;
pub mod std;
pub mod string;
pub mod string_ops;
#[cfg(all(feature = "broadcast", feature = "value_type", feature = "views"))]
pub mod types;

// Shared tests for SIMD and Std

#[cfg(test)]
mod tests {
    use crate::kernels::bitmask::merge_bitmasks_to_new;
    use crate::structs::variants::float::FloatArray;
    use crate::structs::variants::integer::IntegerArray;
    use crate::{Bitmask, MaskedArray, Vec64, vec64};

    use crate::enums::error::KernelError;
    use crate::enums::operators::ArithmeticOperator;
    use crate::kernels::arithmetic::dispatch::{
        apply_float_f32, apply_float_f64, apply_fma_f32, apply_fma_f64, apply_int_i32,
        apply_int_i64, apply_int_u32, apply_int_u64,
    };
    use crate::kernels::arithmetic::dispatch::{
        apply_float_f32_into, apply_float_f64_into, apply_int_i32_into, apply_int_i64_into,
    };
    #[cfg(feature = "extended_numeric_types")]
    use crate::kernels::arithmetic::dispatch::{
        apply_int_i8, apply_int_i16, apply_int_u8, apply_int_u16,
    };
    #[cfg(feature = "simd")]
    use crate::kernels::arithmetic::simd::int_dense_body_simd;

    fn assert_int<T>(arr: &IntegerArray<T>, values: &[T], valid: Option<&[bool]>)
    where
        T: num_traits::PrimInt + std::fmt::Debug,
    {
        assert_eq!(arr.data.as_slice(), values);
        match (valid, &arr.null_mask) {
            (None, None) => {}
            (Some(expected), Some(mask)) => {
                for (i, bit) in expected.iter().enumerate() {
                    assert_eq!(
                        unsafe { mask.get_unchecked(i) },
                        *bit,
                        "mask mismatch at {i}"
                    );
                }
            }
            (None, Some(mask)) => {
                assert!(mask.all_true(), "mask unexpectedly present");
            }
            (Some(_), None) => panic!("expected mask missing"),
        }
    }

    fn assert_float<T>(arr: &FloatArray<T>, values: &[T], valid: Option<&[bool]>)
    where
        T: num_traits::Float + std::fmt::Debug,
    {
        assert_eq!(arr.data.as_slice(), values);
        match (valid, &arr.null_mask) {
            (None, None) => {}
            (Some(expected), Some(mask)) => {
                for (i, bit) in expected.iter().enumerate() {
                    assert_eq!(
                        unsafe { mask.get_unchecked(i) },
                        *bit,
                        "mask mismatch at {i}"
                    );
                }
            }
            (None, Some(mask)) => {
                assert!(mask.all_true(), "mask unexpectedly present");
            }
            (Some(_), None) => panic!("expected mask missing"),
        }
    }

    fn bitmask(bits: &[bool]) -> Bitmask {
        let mut m = Bitmask::new_set_all(bits.len(), false);
        for (i, b) in bits.iter().enumerate() {
            unsafe { m.set_unchecked(i, *b) };
        }
        m
    }

    macro_rules! int_kernel_suite {
        ($fn_dense:ident, $fn_masked:ident, $fn_empty:ident, $ty:ty, $apply_fn:ident) => {
            #[test]
            fn $fn_dense() {
                let lhs = vec64![1, 4, 9, 16];
                let rhs = vec64![1, 2, 3, 4];

                let out = $apply_fn(&lhs, &rhs, ArithmeticOperator::Add, None).unwrap();
                assert_int(
                    &out,
                    &IntegerArray::<$ty>::from_slice(&[2, 6, 12, 20]),
                    None,
                );

                let out = $apply_fn(&lhs, &rhs, ArithmeticOperator::Subtract, None).unwrap();
                assert_int(&out, &IntegerArray::<$ty>::from_slice(&[0, 2, 6, 12]), None);

                let out = $apply_fn(&lhs, &rhs, ArithmeticOperator::Multiply, None).unwrap();
                assert_int(
                    &out,
                    &IntegerArray::<$ty>::from_slice(&[1, 8, 27, 64]),
                    None,
                );

                let out = $apply_fn(&lhs, &rhs, ArithmeticOperator::Divide, None).unwrap();
                assert_int(&out, &IntegerArray::<$ty>::from_slice(&[1, 2, 3, 4]), None);

                let out = $apply_fn(&lhs, &rhs, ArithmeticOperator::Remainder, None).unwrap();
                assert_int(&out, &IntegerArray::<$ty>::from_slice(&[0, 0, 0, 0]), None);

                let expected: Vec<$ty> = lhs
                    .iter()
                    .zip(rhs.iter())
                    .map(|(&a, &b)| {
                        let mut acc = <$ty as num_traits::One>::one();
                        for _ in 0..(b as u32) {
                            acc = acc.wrapping_mul(a);
                        }
                        acc
                    })
                    .collect();
                let out = $apply_fn(&lhs, &rhs, ArithmeticOperator::Power, None).unwrap();
                assert_int(&out, &IntegerArray::<$ty>::from_slice(&expected), None);

                // Division by zero should panic
                let rhs_divzero: &[$ty] = &[0, 0, 0, 0];
                let result = std::panic::catch_unwind(|| {
                    $apply_fn(&lhs, rhs_divzero, ArithmeticOperator::Divide, None).unwrap()
                });
                assert!(
                    result.is_err(),
                    "Dense integer kernel division by zero must panic"
                );

                let result = std::panic::catch_unwind(|| {
                    $apply_fn(&lhs, rhs_divzero, ArithmeticOperator::Remainder, None).unwrap()
                });
                assert!(
                    result.is_err(),
                    "Dense integer kernel remainder by zero must panic"
                );
            }

            #[test]
            fn $fn_masked() {
                let lhs = vec64![10, 20, 30, 40];
                let rhs = vec64![2, 0, 3, 5];
                let mask = bitmask(&[true, false, true, false]);

                // Division: mask==true and rhs!=0 are valid, otherwise null
                let out = $apply_fn(&lhs, &rhs, ArithmeticOperator::Divide, Some(&mask)).unwrap();
                assert_int(
                    &out,
                    &IntegerArray::<$ty>::from_slice(&[5, 0, 10, 0]),
                    Some(&[true, false, true, false]),
                );

                // Remainder with mask, matching above
                let out =
                    $apply_fn(&lhs, &rhs, ArithmeticOperator::Remainder, Some(&mask)).unwrap();
                assert_int(
                    &out,
                    &IntegerArray::<$ty>::from_slice(&[0, 0, 0, 0]),
                    Some(&[true, false, true, false]),
                );

                // Division by zero where mask is true but rhs is zero must yield null in mask (false) and output 0
                let mask_divzero = bitmask(&[true, true, true, true]);
                let rhs_divzero: &[$ty] = &[1, 0, 2, 0];
                let lhs2: &[$ty] = &[100, 100, 100, 100];

                let out = $apply_fn(
                    lhs2,
                    rhs_divzero,
                    ArithmeticOperator::Divide,
                    Some(&mask_divzero),
                )
                .unwrap();
                assert_int(
                    &out,
                    &IntegerArray::<$ty>::from_slice(&[100, 0, 50, 0]),
                    Some(&[true, false, true, false]),
                );
            }

            #[test]
            fn $fn_empty() {
                let lhs = vec64![];
                let rhs = vec64![];
                let out = $apply_fn(&lhs, &rhs, ArithmeticOperator::Add, None).unwrap();
                assert!(out.is_empty());
            }
        };
    }

    #[cfg(feature = "extended_numeric_types")]
    int_kernel_suite!(
        apply_int_i8_dense,
        apply_int_i8_masked,
        apply_int_i8_empty,
        i8,
        apply_int_i8
    );
    #[cfg(feature = "extended_numeric_types")]
    int_kernel_suite!(
        apply_int_u8_dense,
        apply_int_u8_masked,
        apply_int_u8_empty,
        u8,
        apply_int_u8
    );
    #[cfg(feature = "extended_numeric_types")]
    int_kernel_suite!(
        apply_int_i16_dense,
        apply_int_i16_masked,
        apply_int_i16_empty,
        i16,
        apply_int_i16
    );
    #[cfg(feature = "extended_numeric_types")]
    int_kernel_suite!(
        apply_int_u16_dense,
        apply_int_u16_masked,
        apply_int_u16_empty,
        u16,
        apply_int_u16
    );
    int_kernel_suite!(
        apply_int_i32_dense,
        apply_int_i32_masked,
        apply_int_i32_empty,
        i32,
        apply_int_i32
    );
    int_kernel_suite!(
        apply_int_u32_dense,
        apply_int_u32_masked,
        apply_int_u32_empty,
        u32,
        apply_int_u32
    );
    int_kernel_suite!(
        apply_int_i64_dense,
        apply_int_i64_masked,
        apply_int_i64_empty,
        i64,
        apply_int_i64
    );
    int_kernel_suite!(
        apply_int_u64_dense,
        apply_int_u64_masked,
        apply_int_u64_empty,
        u64,
        apply_int_u64
    );

    // At the slice-kernel level, integer division rounds towards negative
    // infinity. Rust's `/` truncates towards zero, so the two differ on
    // every negative inexact quotient: -7 / 2 floors to -4 where truncation
    // gives -3. Divide and FloorDiv therefore agree on integer slices.
    // Remainder keeps the dividend's sign per Rust's `%`.

    #[test]
    fn int_divide_floors_towards_negative_infinity_dense() {
        let lhs = vec64![-7i64, 7, -7, 8, -8];
        let rhs = vec64![2i64, 2, -2, 2, 2];

        let out = apply_int_i64(&lhs, &rhs, ArithmeticOperator::Divide, None).unwrap();
        assert_int(&out, &[-4, 3, 3, 4, -4], None);

        let floor = apply_int_i64(&lhs, &rhs, ArithmeticOperator::FloorDiv, None).unwrap();
        assert_eq!(
            out.data.as_slice(),
            floor.data.as_slice(),
            "Divide and FloorDiv agree on integers"
        );
    }

    #[test]
    fn int_divide_floors_towards_negative_infinity_masked() {
        let lhs = vec64![-7i64, 8, 9];
        let rhs = vec64![2i64, 0, 3];
        let mask = bitmask(&[true, true, true]);

        let out = apply_int_i64(&lhs, &rhs, ArithmeticOperator::Divide, Some(&mask)).unwrap();
        assert_int(&out, &[-4, 0, 3], Some(&[true, false, true]));
    }

    #[test]
    fn int_divide_unsigned_never_rounds() {
        // Unsigned quotients never round below zero, so the floor rule
        // leaves them identical to truncation.
        let lhs = vec64![7u64, 9];
        let rhs = vec64![2u64, 4];

        let out = apply_int_u64(&lhs, &rhs, ArithmeticOperator::Divide, None).unwrap();
        assert_int(&out, &[3, 2], None);
    }

    #[test]
    fn int_remainder_keeps_dividend_sign() {
        let lhs = vec64![-7i64, 7, -7];
        let rhs = vec64![2i64, -2, -2];

        let out = apply_int_i64(&lhs, &rhs, ArithmeticOperator::Remainder, None).unwrap();
        assert_int(&out, &[-1, 1, -1], None);
    }

    #[cfg(feature = "scalar_type")]
    #[test]
    fn scalar_divide_is_true_division() {
        use crate::Scalar;
        use crate::kernels::routing::arithmetic::scalar_arithmetic;

        let out = scalar_arithmetic(
            Scalar::Int64(-7),
            Scalar::Int64(2),
            ArithmeticOperator::Divide,
        )
        .unwrap();
        assert_eq!(out, Scalar::Float64(-3.5));

        let out = scalar_arithmetic(
            Scalar::UInt32(7),
            Scalar::UInt32(2),
            ArithmeticOperator::Divide,
        )
        .unwrap();
        assert_eq!(out, Scalar::Float64(3.5));
    }

    macro_rules! float_kernel_suite {
        ($test_fn:ident, $ty:ty, $apply_fn:ident, $eps:expr) => {
            #[test]
            fn $test_fn() {
                let lhs = vec64![1.0, 4.0, 9.0, 16.0];
                let rhs = vec64![0.5, 2.0, 3.0, 4.0];

                let lhs: &[$ty] = lhs.as_slice();
                let rhs: &[$ty] = rhs.as_slice();

                let arr = $apply_fn(lhs, rhs, ArithmeticOperator::Add, None).unwrap();
                assert_eq!(arr.data.as_slice(), &[1.5 as $ty, 6.0, 12.0, 20.0]);

                let arr = $apply_fn(lhs, rhs, ArithmeticOperator::Subtract, None).unwrap();
                assert_eq!(arr.data.as_slice(), &[0.5 as $ty, 2.0, 6.0, 12.0]);

                let arr = $apply_fn(lhs, rhs, ArithmeticOperator::Multiply, None).unwrap();
                assert_eq!(arr.data.as_slice(), &[0.5 as $ty, 8.0, 27.0, 64.0]);

                let arr = $apply_fn(lhs, rhs, ArithmeticOperator::Divide, None).unwrap();
                assert_eq!(arr.data.as_slice(), &[2.0 as $ty, 2.0, 3.0, 4.0]);

                let arr = $apply_fn(lhs, rhs, ArithmeticOperator::Remainder, None).unwrap();
                assert!(
                    arr.data
                        .as_slice()
                        .iter()
                        .zip(
                            [1.0 % 0.5, 4.0 % 2.0, 9.0 % 3.0, 16.0 % 4.0]
                                .iter()
                                .map(|&x| x as $ty)
                        )
                        .all(|(a, b)| (*a - b).abs() < $eps)
                );

                let arr = $apply_fn(lhs, rhs, ArithmeticOperator::Power, None).unwrap();
                let expected: Vec<$ty> = lhs
                    .iter()
                    .zip(rhs.iter())
                    .map(|(&a, &b)| (b * a.ln()).exp())
                    .collect();
                assert!(
                    arr.data
                        .as_slice()
                        .iter()
                        .zip(expected.iter())
                        .all(|(a, b)| (*a - *b).abs() < $eps)
                );

                // Division by zero for floats yields Inf/NaN, never panics
                let rhs_divzero: &[$ty] = &[0.0, 0.0, 0.0, 0.0];
                let arr = $apply_fn(lhs, rhs_divzero, ArithmeticOperator::Divide, None).unwrap();
                assert!(
                    arr.data.iter().all(|&x| x.is_infinite()),
                    "Float division by zero should yield Inf"
                );

                let arr = $apply_fn(lhs, rhs_divzero, ArithmeticOperator::Remainder, None).unwrap();
                assert!(
                    arr.data.iter().all(|&x| x.is_nan()),
                    "Float remainder by zero should yield NaN"
                );

                // Masked test
                let mask = bitmask(&[true, false, true, false]);
                let arr = $apply_fn(lhs, rhs, ArithmeticOperator::Multiply, Some(&mask)).unwrap();
                assert_eq!(arr.data.as_slice(), &[0.5 as $ty, 0.0, 27.0, 0.0]);
                assert_eq!(arr.null_mask.as_ref().unwrap().len(), 4);

                // Empty
                let arr = $apply_fn(&[], &[], ArithmeticOperator::Add, None).unwrap();
                assert!(arr.is_empty());
            }
        };
    }

    float_kernel_suite!(apply_float_f32_dense, f32, apply_float_f32, 1e-6f32);
    float_kernel_suite!(apply_float_f64_dense, f64, apply_float_f64, 1e-12f64);

    #[test]
    fn fma_f32() {
        let lhs = vec64![1.0f32, 2.0, 3.0];
        let rhs = vec64![4.0f32, 5.0, 6.0];
        let acc = vec64![0.5f32, 0.5, 0.5];
        let out = apply_fma_f32(&lhs, &rhs, &acc, None).unwrap();
        assert_float(&out, &[4.5, 10.5, 18.5], None);

        let mask = bitmask(&[true, false, true]);
        let out = apply_fma_f32(&lhs, &rhs, &acc, Some(&mask)).unwrap();
        assert_float(&out, &[4.5, 0.0, 18.5], Some(&[true, false, true]));

        let out = apply_fma_f32(&[], &[], &[], None).unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn fma_f64() {
        let lhs = vec64![1.0f64, 2.0, 3.0];
        let rhs = vec64![4.0f64, 5.0, 6.0];
        let acc = vec64![0.5f64, 0.5, 0.5];
        let out = apply_fma_f64(&lhs, &rhs, &acc, None).unwrap();
        assert_float(&out, &[4.5, 10.5, 18.5], None);

        let mask = bitmask(&[true, false, true]);
        let out = apply_fma_f64(&lhs, &rhs, &acc, Some(&mask)).unwrap();
        assert_float(&out, &[4.5, 0.0, 18.5], Some(&[true, false, true]));
    }

    /// Masked kernels given an all-set mask must match a scalar reference, here 
    /// performed at every length up to 256, including the lengths that end 57 to 63 rows into a
    /// 64-bit mask word. The inputs are small multiples of 0.5, which ensure the
    /// fused multiply-add products and sums are exact.
    #[test]
    fn all_set_mask_matches_scalar_reference() {
        use ArithmeticOperator::{Add, Divide, FloorDiv, Multiply, Remainder, Subtract};
        let ops = [Add, Subtract, Multiply, Divide, Remainder, FloorDiv];
        // Floats compare by bit pattern, with every NaN equal to every NaN.
        let same_f64 = |x: f64, y: f64| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
        let same_f32 = |x: f32, y: f32| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
        for len in 0..=256usize {
            let mask = Bitmask::new_set_all(len, true);
            let a: Vec64<f64> = (0..len).map(|i| i as f64 * 1.5 - 40.0).collect();
            let b: Vec64<f64> = (0..len).map(|i| (i % 7) as f64 - 3.0).collect();
            let c: Vec64<f64> = (0..len).map(|i| (i % 13) as f64 * 0.5).collect();
            let a32: Vec64<f32> = a.iter().map(|&v| v as f32).collect();
            let b32: Vec64<f32> = b.iter().map(|&v| v as f32).collect();
            let c32: Vec64<f32> = c.iter().map(|&v| v as f32).collect();
            let x: Vec64<i64> = (0..len).map(|i| i as i64 * 37 - 500).collect();
            let y: Vec64<i64> = (0..len).map(|i| (i % 9) as i64 - 4).collect();

            for op in ops {
                let out64 = apply_float_f64(&a, &b, op, Some(&mask)).unwrap();
                let out32 = apply_float_f32(&a32, &b32, op, Some(&mask)).unwrap();
                let out_int = apply_int_i64(&x, &y, op, Some(&mask)).unwrap();
                let mask64 = out64.null_mask.as_ref().unwrap();
                let mask32 = out32.null_mask.as_ref().unwrap();
                let mask_int = out_int.null_mask.as_ref().unwrap();
                for i in 0..len {
                    let (e64, e32) = match op {
                        Add => (a[i] + b[i], a32[i] + b32[i]),
                        Subtract => (a[i] - b[i], a32[i] - b32[i]),
                        Multiply => (a[i] * b[i], a32[i] * b32[i]),
                        Divide => (a[i] / b[i], a32[i] / b32[i]),
                        Remainder => (a[i] % b[i], a32[i] % b32[i]),
                        _ => ((a[i] / b[i]).floor(), (a32[i] / b32[i]).floor()),
                    };
                    assert!(same_f64(out64.data[i], e64), "f64 {op:?}, len {len}, row {i}");
                    assert!(same_f32(out32.data[i], e32), "f32 {op:?}, len {len}, row {i}");
                    assert!(mask64.get(i) && mask32.get(i), "float {op:?}, len {len}, row {i}");

                    // Integer rows with a zero divisor are null.
                    let e_int = match op {
                        Add => Some(x[i].wrapping_add(y[i])),
                        Subtract => Some(x[i].wrapping_sub(y[i])),
                        Multiply => Some(x[i].wrapping_mul(y[i])),
                        _ if y[i] == 0 => None,
                        Remainder => Some(x[i] % y[i]),
                        _ => Some((x[i] as f64 / y[i] as f64).floor() as i64),
                    };
                    assert_eq!(mask_int.get(i), e_int.is_some(), "i64 {op:?}, len {len}, row {i}");
                    if let Some(e) = e_int {
                        assert_eq!(out_int.data[i], e, "i64 {op:?}, len {len}, row {i}");
                    }
                }
            }

            let fma64 = apply_fma_f64(&a, &b, &c, Some(&mask)).unwrap();
            let fma32 = apply_fma_f32(&a32, &b32, &c32, Some(&mask)).unwrap();
            let fma_mask64 = fma64.null_mask.as_ref().unwrap();
            let fma_mask32 = fma32.null_mask.as_ref().unwrap();
            for i in 0..len {
                let (e64, e32) = (a[i] * b[i] + c[i], a32[i] * b32[i] + c32[i]);
                assert!(same_f64(fma64.data[i], e64), "fma f64, len {len}, row {i}");
                assert!(same_f32(fma32.data[i], e32), "fma f32, len {len}, row {i}");
                assert!(fma_mask64.get(i) && fma_mask32.get(i), "fma, len {len}, row {i}");
            }
        }
    }

    /// Masked kernels match a scalar reference at every mask length from 1 to
    /// 130 bits, for 64-byte aligned input and for input offset by one row.
    #[test]
    fn masked_kernels_match_scalar_reference_at_every_mask_length() {
        let add = ArithmeticOperator::Add;
        for len in 1..=130usize {
            let valid: Vec<bool> = (0..len).map(|i| i % 5 != 2 && i + 1 != len).collect();
            let mask = bitmask(&valid);
            let x: Vec64<i64> = (0..=len).map(|i| i as i64 * 3 - 50).collect();
            let x32: Vec64<i32> = x.iter().map(|&v| v as i32).collect();
            let f: Vec64<f64> = x.iter().map(|&v| v as f64).collect();
            let f32s: Vec64<f32> = x.iter().map(|&v| v as f32).collect();

            for start in 0..2 {
                let rows = start..start + len;
                let (x, x32) = (&x[rows.clone()], &x32[rows.clone()]);
                let (f, f32s) = (&f[rows.clone()], &f32s[rows]);

                let i64s = apply_int_i64(x, x, add, Some(&mask)).unwrap();
                let i32s = apply_int_i32(x32, x32, add, Some(&mask)).unwrap();
                let f64s = apply_float_f64(f, f, add, Some(&mask)).unwrap();
                let f32_sums = apply_float_f32(f32s, f32s, add, Some(&mask)).unwrap();
                let fma64 = apply_fma_f64(f, f, f, Some(&mask)).unwrap();
                let fma32 = apply_fma_f32(f32s, f32s, f32s, Some(&mask)).unwrap();

                // The `_into` variants overwrite an output mask of the same length.
                let mut into = vec![0i64; len];
                let mut into_mask = Bitmask::new_set_all(len, false);
                apply_int_i64_into(x, x, add, Some(&mask), &mut into, Some(&mut into_mask))
                    .unwrap();

                for i in 0..len {
                    let sum = if valid[i] { x[i] * 2 } else { 0 };
                    let fma = if valid[i] { f[i] * f[i] + f[i] } else { 0.0 };
                    assert_eq!(i64s.data[i], sum, "len {len}, start {start}, row {i}");
                    assert_eq!(i32s.data[i], sum as i32, "len {len}, start {start}, row {i}");
                    assert_eq!(f64s.data[i], sum as f64, "len {len}, start {start}, row {i}");
                    assert_eq!(f32_sums.data[i], sum as f32, "len {len}, start {start}, row {i}");
                    assert_eq!(fma64.data[i], fma, "len {len}, start {start}, row {i}");
                    assert_eq!(fma32.data[i], fma as f32, "len {len}, start {start}, row {i}");
                    assert_eq!(into[i], sum, "len {len}, start {start}, row {i}");
                    for out_mask in [
                        i64s.null_mask.as_ref().unwrap(),
                        i32s.null_mask.as_ref().unwrap(),
                        f64s.null_mask.as_ref().unwrap(),
                        f32_sums.null_mask.as_ref().unwrap(),
                        fma64.null_mask.as_ref().unwrap(),
                        fma32.null_mask.as_ref().unwrap(),
                        &into_mask,
                    ] {
                        assert_eq!(out_mask.get(i), valid[i], "len {len}, start {start}, row {i}");
                    }
                }
            }
        }
    }

    /// Input masks shorter than the data return `LengthMismatch` from every
    /// masked entry point, on the SIMD and scalar paths.
    #[test]
    fn short_input_masks_return_length_mismatch() {
        let add = ArithmeticOperator::Add;
        let x: Vec64<i64> = (0..131).collect();
        let x32: Vec64<i32> = (0..131).collect();
        let f = vec64![1.0f64; 131];
        let f32s = vec64![1.0f32; 131];
        for mask_len in [0usize, 1, 8, 64, 129] {
            for all_valid in [true, false] {
                let short = Bitmask::new_set_all(mask_len, all_valid);
                let short = Some(&short);
                for start in 0..2 {
                    let rows = start..start + 130;
                    let (x, x32) = (&x[rows.clone()], &x32[rows.clone()]);
                    let (f, f32s) = (&f[rows.clone()], &f32s[rows]);
                    let mut out_mask = Bitmask::new_set_all(130, true);
                    let results = [
                        apply_int_i64(x, x, add, short).err(),
                        apply_int_i32(x32, x32, add, short).err(),
                        apply_float_f64(f, f, add, short).err(),
                        apply_float_f32(f32s, f32s, add, short).err(),
                        apply_fma_f64(f, f, f, short).err(),
                        apply_fma_f32(f32s, f32s, f32s, short).err(),
                        apply_int_i64_into(x, x, add, short, &mut [0; 130], Some(&mut out_mask))
                            .err(),
                        apply_float_f64_into(f, f, add, short, &mut [0.0; 130], Some(&mut out_mask))
                            .err(),
                    ];
                    for (i, result) in results.iter().enumerate() {
                        assert!(
                            matches!(result, Some(KernelError::LengthMismatch(_))),
                            "call {i}, mask length {mask_len}, start {start}: {result:?}"
                        );
                    }
                }
            }
        }
    }

    /// Output masks shorter than the data return `LengthMismatch` from the
    /// `_into` variants.
    #[test]
    fn short_output_masks_return_length_mismatch() {
        let add = ArithmeticOperator::Add;
        let x: Vec64<i64> = (0..131).collect();
        let x32: Vec64<i32> = (0..131).collect();
        let f = vec64![1.0f64; 131];
        let f32s = vec64![1.0f32; 131];
        for all_valid in [true, false] {
            let mask = Bitmask::new_set_all(130, all_valid);
            for start in 0..2 {
                let rows = start..start + 130;
                let (x, x32) = (&x[rows.clone()], &x32[rows.clone()]);
                let (f, f32s) = (&f[rows.clone()], &f32s[rows]);
                for mask in [Some(&mask), None] {
                    let mut short = Bitmask::new_set_all(129, true);
                    let results = [
                        apply_int_i64_into(x, x, add, mask, &mut [0; 130], Some(&mut short)),
                        apply_int_i32_into(x32, x32, add, mask, &mut [0; 130], Some(&mut short)),
                        apply_float_f64_into(f, f, add, mask, &mut [0.0; 130], Some(&mut short)),
                        apply_float_f32_into(
                            f32s,
                            f32s,
                            add,
                            mask,
                            &mut [0.0; 130],
                            Some(&mut short),
                        ),
                    ];
                    for (i, result) in results.iter().enumerate() {
                        assert!(
                            matches!(result, Err(KernelError::LengthMismatch(_))),
                            "call {i}, start {start}: {result:?}"
                        );
                    }
                }
            }
        }
    }

    /// Masks longer than the data are valid, and output bits past the data keep
    /// their values.
    #[test]
    fn masks_longer_than_the_data_are_valid() {
        let x: Vec64<i64> = (0..10).collect();
        let mut mask = Bitmask::new_set_all(200, true);
        mask.set(3, false);
        let mut out = [0i64; 10];
        let mut out_mask = Bitmask::new_set_all(200, false);
        let add = ArithmeticOperator::Add;
        apply_int_i64_into(&x, &x, add, Some(&mask), &mut out, Some(&mut out_mask)).unwrap();
        for i in 0..200 {
            assert_eq!(out_mask.get(i), i < 10 && i != 3, "row {i}");
        }
        assert_eq!(out, [0, 2, 4, 0, 8, 10, 12, 14, 16, 18]);
    }

    /// Threads writing adjacent `from_unsafe_mut` windows of one allocation do
    /// not touch each other's bytes. Window sizes are not multiples of 8 bytes,
    /// and the later windows therefore start and end within a 64-bit word.
    #[test]
    fn masked_kernels_write_only_their_own_mask_window() {
        let add = ArithmeticOperator::Add;
        for rows in [1usize, 8, 40, 64, 70, 130] {
            let valid: Vec<bool> = (0..rows).map(|i| i % 3 != 1).collect();
            let mask = bitmask(&valid);
            let x: Vec64<i64> = (0..rows as i64).collect();
            let f: Vec64<f64> = x.iter().map(|&v| v as f64).collect();
            let window_bytes = (rows + 7) / 8;
            let mut bytes = vec![0xFFu8; window_bytes * 4];

            std::thread::scope(|scope| {
                for (w, window) in bytes.chunks_mut(window_bytes).enumerate() {
                    let (mask, x, f) = (&mask, &x, &f);
                    scope.spawn(move || {
                        // SAFETY: each thread owns its chunk of the allocation.
                        let mut out_mask =
                            unsafe { Bitmask::from_unsafe_mut(window.as_mut_ptr(), rows) };
                        if w % 2 == 0 {
                            let mut out = vec![0i64; rows];
                            apply_int_i64_into(x, x, add, Some(mask), &mut out, Some(&mut out_mask))
                                .unwrap();
                        } else {
                            let mut out = vec![0f64; rows];
                            apply_float_f64_into(
                                f,
                                f,
                                add,
                                Some(mask),
                                &mut out,
                                Some(&mut out_mask),
                            )
                            .unwrap();
                        }
                    });
                }
            });

            for (w, window) in bytes.chunks(window_bytes).enumerate() {
                for i in 0..rows {
                    let bit = window[i / 8] >> (i % 8) & 1 != 0;
                    assert_eq!(bit, valid[i], "rows {rows}, window {w}, row {i}");
                }
            }
        }
    }

    #[cfg(feature = "lbuffer")]
    #[test]
    fn read_lb_masks() {
        use crate::LBuffer;

        for len in 65..=130usize {
            let mut values = LBuffer::<i64>::with_capacity_masked(256);
            for i in 0..len {
                if i % 5 == 1 {
                    values.push_null().unwrap();
                } else {
                    values.push(i as i64).unwrap();
                }
            }
            let x: Vec64<i64> = (0..len as i64).collect();
            let mask = values.as_bitmask();
            let out = apply_int_i64(&x, &x, ArithmeticOperator::Add, Some(&mask)).unwrap();
            let out_mask = out.null_mask.as_ref().unwrap();
            for i in 0..len {
                assert_eq!(out_mask.get(i), i % 5 != 1, "len {len}, row {i}");
            }
        }
    }

    #[test]
    fn merge_masks_correctness() {
        let a = bitmask(&[true, false, true, true]);
        let b = bitmask(&[true, true, false, true]);
        let merged = merge_bitmasks_to_new(Some(&a), Some(&b), 4).unwrap();
        let expected = vec![true, false, false, true];
        let merged_vec: Vec<bool> = (0..4).map(|i| merged.get(i)).collect();
        assert_eq!(merged_vec, expected);
    }

    // Datetime Kernels
    #[cfg(feature = "datetime")]
    use crate::structs::variants::datetime::DatetimeArray;
    #[cfg(feature = "datetime")]
    use crate::{Dt, TimeUnit};

    #[cfg(feature = "datetime")]
    use crate::kernels::arithmetic::dispatch::apply_datetime_i64;

    #[cfg(feature = "datetime")]
    #[test]
    fn datetime_add() {
        let lhs = DatetimeArray::<i64>::from_slice(
            &[1_000i64, 2_000, 3_000],
            Dt::Timestamp(TimeUnit::Milliseconds, None),
        );
        let rhs = DatetimeArray::<i64>::from_slice(
            &[10, 20, 30],
            Dt::Timestamp(TimeUnit::Milliseconds, None),
        );
        let lhs_slice = (&lhs, 0, lhs.len());
        let rhs_slice = (&rhs, 0, rhs.len());
        let out = apply_datetime_i64(lhs_slice, rhs_slice, ArithmeticOperator::Add).unwrap();
        assert_eq!(out.data.as_slice(), &[1_010, 2_020, 3_030]);
        assert!(out.null_mask.is_none());
    }

    #[cfg(feature = "datetime")]
    #[test]
    fn datetime_all_ops() {
        let lhs = DatetimeArray::<i64>::from_slice(
            &[10, 20, 30, 40],
            Dt::Timestamp(TimeUnit::Milliseconds, None),
        );
        let rhs = DatetimeArray::<i64>::from_slice(
            &[1, 2, 3, 4],
            Dt::Timestamp(TimeUnit::Milliseconds, None),
        );
        let lhs_slice = (&lhs, 0, lhs.len());
        let rhs_slice = (&rhs, 0, rhs.len());

        let out = apply_datetime_i64(lhs_slice, rhs_slice, ArithmeticOperator::Add).unwrap();
        assert_eq!(out.data.as_slice(), &[11, 22, 33, 44]);

        let out = apply_datetime_i64(lhs_slice, rhs_slice, ArithmeticOperator::Subtract).unwrap();
        assert_eq!(out.data.as_slice(), &[9, 18, 27, 36]);

        let out = apply_datetime_i64(lhs_slice, rhs_slice, ArithmeticOperator::Multiply).unwrap();
        assert_eq!(out.data.as_slice(), &[10, 40, 90, 160]);

        let out = apply_datetime_i64(lhs_slice, rhs_slice, ArithmeticOperator::Divide).unwrap();
        assert_eq!(out.data.as_slice(), &[10, 10, 10, 10]);

        let out = apply_datetime_i64(lhs_slice, rhs_slice, ArithmeticOperator::Remainder).unwrap();
        assert_eq!(out.data.as_slice(), &[0, 0, 0, 0]);

        let out = apply_datetime_i64(lhs_slice, rhs_slice, ArithmeticOperator::Power).unwrap();
        assert_eq!(
            out.data.as_slice(),
            &[10_i64.pow(1), 20_i64.pow(2), 30_i64.pow(3), 40_i64.pow(4)]
        );
    }

    #[cfg(feature = "datetime")]
    #[test]
    fn datetime_masked_and_empty() {
        let lhs = DatetimeArray::<i64>::from_slice(
            &[10, 20, 30, 40],
            Dt::Timestamp(TimeUnit::Milliseconds, None),
        );
        let rhs = DatetimeArray::<i64>::from_slice(
            &[1, 2, 3, 4],
            Dt::Timestamp(TimeUnit::Milliseconds, None),
        );
        let mask = bitmask(&[true, false, true, true]);
        let lhs_slice = (&lhs, 0, lhs.len());
        let rhs_slice = (&rhs, 0, rhs.len());

        let out = apply_datetime_i64(lhs_slice, rhs_slice, ArithmeticOperator::Add).unwrap();
        assert_eq!(out.data.as_slice(), &[11, 22, 33, 44]);

        // Masked
        let mut lhs_masked = lhs.clone();
        lhs_masked.null_mask = Some(mask.clone());
        let lhs_slice_masked = (&lhs_masked, 0, lhs_masked.len());
        let out = apply_datetime_i64(lhs_slice_masked, rhs_slice, ArithmeticOperator::Add).unwrap();
        let expected = vec![11, 0, 33, 44];
        let mask_vec: Vec<bool> = (0..4).map(|i| mask.get(i)).collect();
        assert_eq!(out.data.as_slice(), &expected);
        assert_eq!(
            out.null_mask
                .as_ref()
                .map(|m| (0..4).map(|i| m.get(i)).collect::<Vec<_>>()),
            Some(mask_vec)
        );

        // Empty
        let lhs_empty = DatetimeArray::<i64>::from_slice(
            &[],
            Dt::Timestamp(TimeUnit::Milliseconds, None),
        );
        let rhs_empty = DatetimeArray::<i64>::from_slice(
            &[],
            Dt::Timestamp(TimeUnit::Milliseconds, None),
        );
        let lhs_slice = (&lhs_empty, 0, lhs_empty.len());
        let rhs_slice = (&rhs_empty, 0, rhs_empty.len());
        let out = apply_datetime_i64(lhs_slice, rhs_slice, ArithmeticOperator::Add).unwrap();
        assert!(out.is_empty());
    }

    #[cfg(feature = "datetime")]
    #[test]
    #[should_panic(expected = "apply_datetime: length mismatch")]
    fn datetime_len_mismatch_panics() {
        let lhs = DatetimeArray::<i64>::from_slice(
            &[1_000i64, 2_000],
            Dt::Timestamp(TimeUnit::Milliseconds, None),
        );
        let rhs = DatetimeArray::<i64>::from_slice(
            &[10],
            Dt::Timestamp(TimeUnit::Milliseconds, None),
        );
        let lhs_slice = (&lhs, 0, lhs.len());
        let rhs_slice = (&rhs, 0, rhs.len());
        let _ = apply_datetime_i64(lhs_slice, rhs_slice, ArithmeticOperator::Add).unwrap();
    }

    /// Null masks shorter than the window return `LengthMismatch`.
    #[cfg(feature = "datetime")]
    #[test]
    fn datetime_short_null_masks_return_length_mismatch() {
        let dtype = Dt::Timestamp(TimeUnit::Milliseconds, None);
        let full = DatetimeArray::<i64>::from_slice(&[1, 2, 3, 4], dtype);
        let mut short = full.clone();
        short.null_mask = Some(Bitmask::new_set_all(3, true));
        for (lhs, rhs) in [(&short, &full), (&full, &short)] {
            let out = apply_datetime_i64((lhs, 2, 2), (rhs, 2, 2), ArithmeticOperator::Add);
            assert!(matches!(out, Err(KernelError::LengthMismatch(_))));
        }
    }

    #[cfg(feature = "simd")]
    #[test]
    fn test_int_dense_power_short_vs_long_input_simd() {
        let lhs_short = vec64![2u32; 16];
        let rhs_short = vec64![10u32; 16];
        let mut out_short = vec64![0u32; 16];

        let lhs_long = vec64![2u32; 128];
        let rhs_long = vec64![10u32; 128];
        let mut out_long = vec64![0u32; 128];

        int_dense_body_simd::<u32, 4>(
            ArithmeticOperator::Power,
            &lhs_short,
            &rhs_short,
            &mut out_short,
        );
        int_dense_body_simd::<u32, 4>(
            ArithmeticOperator::Power,
            &lhs_long,
            &rhs_long,
            &mut out_long,
        );

        for &v in out_short.iter() {
            assert_eq!(v, 1024);
        }
        for &v in out_long.iter() {
            assert_eq!(v, 1024);
        }
    }
}
