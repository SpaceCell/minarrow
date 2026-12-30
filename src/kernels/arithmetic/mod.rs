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

    use crate::enums::operators::ArithmeticOperator;
    use crate::kernels::arithmetic::dispatch::{
        apply_float_f32, apply_float_f64, apply_fma_f32, apply_fma_f64, apply_int_i32,
        apply_int_i64, apply_int_u32, apply_int_u64,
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
                        .all(|(a, b)| {
                            // Miri varies the precision of `exp` and `ln`, which
                            // requires a tolerance relative to the result.
                            let eps = if cfg!(miri) {
                                80.0 * <$ty>::EPSILON * b.abs()
                            } else {
                                $eps
                            };
                            (*a - *b).abs() < eps
                        })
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

    /// Mask lengths checked under Miri, covering the ends of bytes, SIMD lanes
    /// and 64-bit mask words. Other test runs check every length.
    const MIRI_MASK_LENGTHS: [usize; 18] = [
        1, 3, 4, 5, 7, 8, 9, 16, 17, 31, 32, 33, 57, 63, 64, 65, 128, 130,
    ];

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
        for len in (0..=256usize).filter(|len| !cfg!(miri) || MIRI_MASK_LENGTHS.contains(len)) {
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

    /// Masked integer kernels match a scalar reference at every mask length
    /// from 1 to 130, with and without nulls.
    #[test]
    fn mask_lengths_int_matches_scalar_reference() {
        use ArithmeticOperator::{Add, FloorDiv, Power, Remainder};
        for len in (1..=130usize).filter(|len| !cfg!(miri) || MIRI_MASK_LENGTHS.contains(len)) {
            let x: Vec64<i64> = (0..len).map(|i| i as i64 * 37 - 500).collect();
            let y: Vec64<i64> = (0..len).map(|i| (i % 5) as i64 - 1).collect();
            for nulls in [false, true] {
                let valid: Vec<bool> = (0..len).map(|i| !nulls || i % 3 != 0).collect();
                let mask = bitmask(&valid);
                for op in [Add, Remainder, Power, FloorDiv] {
                    let out = apply_int_i64(&x, &y, op, Some(&mask)).unwrap();
                    let out_mask = out.null_mask.as_ref().unwrap();
                    for i in 0..len {
                        let expected = match op {
                            _ if !valid[i] => None,
                            Add => Some(x[i] + y[i]),
                            Power => u32::try_from(y[i]).ok().map(|e| x[i].pow(e)),
                            _ if y[i] == 0 => None,
                            Remainder => Some(x[i] % y[i]),
                            _ => Some((x[i] as f64 / y[i] as f64).floor() as i64),
                        };
                        assert_eq!(
                            (out.data[i], out_mask.get(i)),
                            (expected.unwrap_or(0), expected.is_some()),
                            "{op:?}, len {len}, nulls {nulls}, row {i}"
                        );
                    }
                }

                // The widest lane count, up to a whole mask word per chunk.
                #[cfg(feature = "extended_numeric_types")]
                {
                    let x: Vec64<i8> = (0..len).map(|i| i as i8).collect();
                    let y: Vec64<i8> = (0..len).map(|i| (i % 7) as i8).collect();
                    let out = apply_int_i8(&x, &y, Add, Some(&mask)).unwrap();
                    let out_mask = out.null_mask.as_ref().unwrap();
                    for i in 0..len {
                        let expected = if valid[i] { x[i].wrapping_add(y[i]) } else { 0 };
                        assert_eq!(out_mask.get(i), valid[i], "i8, len {len}, row {i}");
                        assert_eq!(out.data[i], expected, "i8, len {len}, row {i}");
                    }
                }
            }
        }
    }

    /// Masked float kernels match a scalar reference at every mask length from
    /// 1 to 130, with and without nulls.
    #[test]
    fn mask_lengths_float_matches_scalar_reference() {
        for len in (1..=130usize).filter(|len| !cfg!(miri) || MIRI_MASK_LENGTHS.contains(len)) {
            let a: Vec64<f64> = (0..len).map(|i| i as f64 * 1.5 - 40.0).collect();
            let b: Vec64<f64> = (0..len).map(|i| (i % 7) as f64 - 3.0).collect();
            let a32: Vec64<f32> = a.iter().map(|&v| v as f32).collect();
            let b32: Vec64<f32> = b.iter().map(|&v| v as f32).collect();
            for nulls in [false, true] {
                let valid: Vec<bool> = (0..len).map(|i| !nulls || i % 3 != 0).collect();
                let mask = bitmask(&valid);
                let out64 =
                    apply_float_f64(&a, &b, ArithmeticOperator::Multiply, Some(&mask)).unwrap();
                let out32 =
                    apply_float_f32(&a32, &b32, ArithmeticOperator::Multiply, Some(&mask)).unwrap();
                let e64: Vec<f64> =
                    (0..len).map(|i| if valid[i] { a[i] * b[i] } else { 0.0 }).collect();
                let e32: Vec<f32> =
                    (0..len).map(|i| if valid[i] { a32[i] * b32[i] } else { 0.0 }).collect();
                assert_float(&out64, &e64, Some(&valid));
                assert_float(&out32, &e32, Some(&valid));
            }
        }
    }

    /// Masked fused multiply-add kernels match a scalar reference at every mask
    /// length from 1 to 130, with and without nulls.
    #[test]
    fn mask_lengths_fma_matches_scalar_reference() {
        for len in (1..=130usize).filter(|len| !cfg!(miri) || MIRI_MASK_LENGTHS.contains(len)) {
            let a: Vec64<f64> = (0..len).map(|i| i as f64 * 1.5 - 40.0).collect();
            let b: Vec64<f64> = (0..len).map(|i| (i % 7) as f64 - 3.0).collect();
            let c: Vec64<f64> = (0..len).map(|i| (i % 13) as f64 * 0.5).collect();
            let a32: Vec64<f32> = a.iter().map(|&v| v as f32).collect();
            let b32: Vec64<f32> = b.iter().map(|&v| v as f32).collect();
            let c32: Vec64<f32> = c.iter().map(|&v| v as f32).collect();
            for nulls in [false, true] {
                let valid: Vec<bool> = (0..len).map(|i| !nulls || i % 3 != 0).collect();
                let mask = bitmask(&valid);
                let out64 = apply_fma_f64(&a, &b, &c, Some(&mask)).unwrap();
                let out32 = apply_fma_f32(&a32, &b32, &c32, Some(&mask)).unwrap();
                let e64: Vec<f64> = (0..len)
                    .map(|i| if valid[i] { a[i].mul_add(b[i], c[i]) } else { 0.0 })
                    .collect();
                let e32: Vec<f32> = (0..len)
                    .map(|i| if valid[i] { a32[i].mul_add(b32[i], c32[i]) } else { 0.0 })
                    .collect();
                assert_float(&out64, &e64, Some(&valid));
                assert_float(&out32, &e32, Some(&valid));
            }
        }
    }

    #[test]
    fn merge_masks_correctness() {
        let a = bitmask(&[true, false, true, true]);
        let b = bitmask(&[true, true, false, true]);
        let merged = merge_bitmasks_to_new(Some((&a, 0, 4)), Some((&b, 0, 4))).unwrap();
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

    /// Datetime windows read the null masks of their own rows.
    #[cfg(feature = "datetime")]
    #[test]
    fn datetime_window_null_masks() {
        use crate::kernels::arithmetic::dispatch::apply_datetime_i32;
        use crate::{arr_dt32, arr_dt32_opt, arr_dt64, arr_dt64_opt};

        // Date32: the last two rows of four, with a null in the last row.
        let a = arr_dt32_opt![Dt::Date32; Some(1), Some(2), Some(3), None::<i32>].dt().dt32();
        let out = apply_datetime_i32((&a, 2, 2), (&a, 2, 2), ArithmeticOperator::Add).unwrap();
        assert_eq!((out.get(0), out.get(1)), (Some(6), None));

        let l = (0..150).map(|i| (i % 3 != 0).then_some(i + 1)).collect::<Vec64<_>>();
        let r = (0..150).map(|i| (i % 5 != 0).then_some(i + 1)).collect::<Vec64<_>>();
        let l = arr_dt32_opt![Dt::Date32; l].dt().dt32();
        let r = arr_dt32_opt![Dt::Date32; r].dt().dt32();
        let dense = arr_dt32![Dt::Date32; (1..=150).collect::<Vec64<_>>()].dt().dt32();
        for (loff, roff, len) in [(0, 0, 150), (5, 5, 70), (3, 17, 130), (64, 1, 64)] {
            for rhs in [&r, &dense] {
                let (lc, rc) = (l.slice_clone(loff, len), rhs.slice_clone(roff, len));
                for op in [ArithmeticOperator::Add, ArithmeticOperator::Subtract] {
                    let window = apply_datetime_i32((&l, loff, len), (rhs, roff, len), op).unwrap();
                    let copied = apply_datetime_i32((&lc, 0, len), (&rc, 0, len), op).unwrap();
                    assert_eq!(window, copied, "{op:?}, offsets {loff} {roff}, len {len}");
                }
            }
        }

        // Date64: the last two rows of four, with a null in the last row.
        let a = arr_dt64_opt![Dt::Date64; Some(1), Some(2), Some(3), None::<i64>].dt().dt64();
        let out = apply_datetime_i64((&a, 2, 2), (&a, 2, 2), ArithmeticOperator::Add).unwrap();
        assert_eq!((out.get(0), out.get(1)), (Some(6), None));

        let l = (0..150).map(|i| (i % 3 != 0).then_some(i + 1)).collect::<Vec64<_>>();
        let r = (0..150).map(|i| (i % 5 != 0).then_some(i + 1)).collect::<Vec64<_>>();
        let l = arr_dt64_opt![Dt::Date64; l].dt().dt64();
        let r = arr_dt64_opt![Dt::Date64; r].dt().dt64();
        let dense = arr_dt64![Dt::Date64; (1..=150).collect::<Vec64<_>>()].dt().dt64();
        for (loff, roff, len) in [(0, 0, 150), (5, 5, 70), (3, 17, 130), (64, 1, 64)] {
            for rhs in [&r, &dense] {
                let (lc, rc) = (l.slice_clone(loff, len), rhs.slice_clone(roff, len));
                for op in [ArithmeticOperator::Add, ArithmeticOperator::Subtract] {
                    let window = apply_datetime_i64((&l, loff, len), (rhs, roff, len), op).unwrap();
                    let copied = apply_datetime_i64((&lc, 0, len), (&rc, 0, len), op).unwrap();
                    assert_eq!(window, copied, "{op:?}, offsets {loff} {roff}, len {len}");
                }
            }
        }
    }
}
