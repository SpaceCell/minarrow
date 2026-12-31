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

//! # **Bitmask SIMD Kernels** - *Vectorised High-Performance Bitmask Operations*
//!
//! SIMD-accelerated implementations of bitmask operations using portable vectorisation with `std::simd`.
//! These kernels provide optimal performance for large bitmask operations through
//! SIMD-parallel processing of multiple 64-bit words simultaneously.
//!
//! ## Overview
//!
//! This module contains vectorised implementations of all bitmask operations.
//! it uses configurable SIMD lane counts to adapt to different CPU architectures whilst maintaining code portability.
//!
//! We do not check for SIMD alignment here because it is guaranteed by the `Bitmask` as it is backed by *Minarrow*'s `Vec64`.
//!
//! ## Architecture Principles
//!
//! - **Portable SIMD**: Uses `std::simd` for cross-platform vectorisation without target-specific code
//! - **Configurable lanes**: Lane counts determined at build time for optimal performance per architecture
//! - **Hybrid processing**: SIMD inner loops with scalar tail handling for non-aligned lengths
//! - **Low-cost abstraction**: `Bitmask` is a light-weight structure over a `Vec64`. See Minarrow for details and benchmarks
//! demonstrating very low abstraction cost.
//!
//!
//! ### **Memory Access Patterns**
//! - Vectorised loads process multiple words per memory operation
//! - Sequential access patterns optimise cache utilisation
//! - Aligned access where possible for maximum performance
//! - Streaming patterns for large bitmask operations
//!
//! ## Specialised Algorithms
//!
//! ### **Population Count (Popcount)**
//! Uses SIMD reduction for optimal performance:
//! ```rust,ignore
//! let counts = simd_vector.count_ones();
//! total += counts.reduce_sum() as usize;
//! ```
//!
//! ### **Equality Testing**
//! Leverages SIMD comparison operations:
//! ```rust,ignore
//! let eq_mask = vector_a.simd_eq(vector_b);
//! if !eq_mask.all() { return false; }
//! ```

use core::simd::{Simd, Swizzle};

use crate::kernels::arithmetic::simd::{W8, W16, W32, W64};
use crate::{Bitmask, BitmaskVT};

use crate::enums::operators::{LogicalOperator, UnaryOperator};
use crate::kernels::bitmask::{
    bitmask_window_bytes, bitmask_window_bytes_mut, load_word, mask_bits_as_words,
};

/// Swizzle index `[1, 2, ..., N]` over two concatenated vectors.
///
/// Applied to consecutive vectors of mask words `cur` and `nxt`, the result
/// contains the word that follows each lane of `cur`. The swizzle is a register
/// permute, for example `valignq` on AVX-512, rather than a memory load.
struct NextWords;

impl<const N: usize> Swizzle<N> for NextWords {
    const INDEX: [usize; N] = {
        let mut index = [0; N];
        let mut i = 0;
        while i < N {
            index[i] = i + 1;
            i += 1;
        }
        index
    };
}

/// Primitive bit ops

/// Performs vectorised bitwise binary operations (AND/OR/XOR) with configurable lane counts.
///
/// Core SIMD implementation for logical operations between bitmask windows. Processes data using
/// vectorised instructions with automatic scalar tail handling for optimal performance across
/// different data sizes and architectures.
///
/// # Type Parameters
/// - `LANES`: Number of u64 lanes to process simultaneously (typically 8, 16, 32, or 64)
///
/// # Parameters
/// - `lhs`: Left-hand side bitmask window as `(mask, offset, length)` tuple
/// - `rhs`: Right-hand side bitmask window as `(mask, offset, length)` tuple
/// - `op`: Logical operation to perform (AND, OR, XOR)
///
/// # Returns
/// A new `Bitmask` containing the vectorised operation results with proper trailing bit handling.
///
/// # Performance Characteristics
/// - Vectorised inner loop processes `LANES` words per iteration
/// - Scalar tail handling ensures correctness for non-aligned lengths
/// - Memory access patterns optimised for cache efficiency
/// - Lane count scaling provides architecture-specific optimisation
#[inline(always)]
pub fn bitmask_binop_simd<const LANES: usize>(
    lhs: BitmaskVT<'_>,
    rhs: BitmaskVT<'_>,
    op: LogicalOperator,
) -> Bitmask {
    let len = lhs.2;
    let mut out = Bitmask::new_set_all(len, false);
    bitmask_binop_simd_into::<LANES>(&mut out, 0, lhs, rhs, op);
    out
}

/// Performs vectorised bitwise unary operations (NOT) with configurable lane counts.
///
/// Core SIMD implementation for unary logical operations on bitmask windows. Processes data using
/// vectorised instructions with automatic scalar tail handling for optimal performance across
/// different data sizes and CPU architectures.
///
/// # Type Parameters
/// - `LANES`: Number of u64 lanes to process simultaneously (typically 8, 16, 32, or 64)
///
/// # Parameters
/// - `src`: Source bitmask window as `(mask, offset, length)` tuple
/// - `op`: Unary operation to perform (currently only NOT supported)
///
/// # Returns
/// A new `Bitmask` containing the vectorised operation results with proper trailing bit handling.
///
/// # Implementation Details
/// - Vectorised inner loop processes `LANES` words per iteration using SIMD NOT operations
/// - Scalar tail handling ensures correctness for non-aligned lengths
/// - Memory access patterns optimised for cache efficiency and sequential processing
/// - Lane count scaling provides architecture-specific optimisation for different CPU capabilities
///
/// # Performance Characteristics
/// - Memory bandwidth: Vectorised loads/stores improve memory subsystem utilisation
/// - Instruction throughput: Reduced total instruction count for large operations
/// - Pipeline efficiency: Better utilisation of modern CPU execution units
/// - Cache locality: Sequential access patterns optimise cache utilisation
#[inline(always)]
pub fn bitmask_unop_simd<const LANES: usize>(src: BitmaskVT<'_>, op: UnaryOperator) -> Bitmask {
    let len = src.2;
    let mut out = Bitmask::new_set_all(len, false);
    bitmask_unop_simd_into::<LANES>(&mut out, 0, src, op);
    out
}

/// Vectorised binary logical AND, OR or XOR, writing the result into `out` at
/// bit offset `out_off` rather than allocating a fresh mask.
///
/// Full 64-bit words lying entirely within `[0, len)` run word-wise, `LANES`
/// words per SIMD step and then any remaining whole words scalar. The final
/// `len % 64` bits run one bit at a time, so the write touches only valid
/// positions and never the trailing bits past `len`. With a byte-aligned
/// `out_off` the words never straddle a window edge. Adjacent windows of a
/// shared output buffer therefore stay independent.
///
/// When every input offset is a multiple of 64, whole words are loaded from
/// the window. Otherwise, for an input window that starts at bit `s` of mask
/// word `w0`, window word `k` is formed from mask words `w0 + k` and
/// `w0 + k + 1` as `(cur >> s) | (next << (64 - s))`. Both paths load whole
/// words only. Whole result words are written with aligned stores when
/// `out_off` is a multiple of 64, and as little-endian bytes otherwise.
///
/// Input offsets may be any bit position. `out_off` is byte-aligned, i.e. a
/// multiple of 8 bits.
#[inline(always)]
pub fn bitmask_binop_simd_into<const LANES: usize>(
    out: &mut Bitmask,
    out_off: usize,
    lhs: BitmaskVT<'_>,
    rhs: BitmaskVT<'_>,
    op: LogicalOperator,
) {
    let (lhs_mask, lhs_off, len) = lhs;
    let (rhs_mask, rhs_off, _) = rhs;
    if len == 0 {
        return;
    }
    debug_assert_eq!(
        out_off % 8,
        0,
        "bitmask_binop_simd_into: out_off must be byte-aligned"
    );
    let full_words = len / 64;
    let tail_bits = len % 64;
    if lhs_off % 64 == 0 && rhs_off % 64 == 0 {
        let lhs_bytes = bitmask_window_bytes(lhs_mask, lhs_off, len);
        let rhs_bytes = bitmask_window_bytes(rhs_mask, rhs_off, len);
        let out_bytes = bitmask_window_bytes_mut(out, out_off, len);
        // SAFETY: Both input offsets are multiples of 64 and mask buffers start on a
        // 64-byte boundary, which makes `lp` and `rp` aligned `u64` pointers. Words
        // `0..full_words` lie inside each input window and the output window. Whole
        // words are written through `dp` as `u64` only when `out_off` is a multiple
        // of 64, and as 8 bytes otherwise, which needs no alignment.
        unsafe {
            let lp = lhs_bytes.as_ptr().cast::<u64>();
            let rp = rhs_bytes.as_ptr().cast::<u64>();
            let dp = out_bytes.as_mut_ptr().cast::<u64>();
            let mut i = 0;
            while i + LANES <= full_words {
                let a =
                    Simd::<u64, LANES>::from_slice(std::slice::from_raw_parts(lp.add(i), LANES));
                let b =
                    Simd::<u64, LANES>::from_slice(std::slice::from_raw_parts(rp.add(i), LANES));
                let r = match op {
                    LogicalOperator::And => a & b,
                    LogicalOperator::Or => a | b,
                    LogicalOperator::Xor => a ^ b,
                };
                if out_off % 64 == 0 {
                    std::ptr::copy_nonoverlapping(r.as_array().as_ptr(), dp.add(i), LANES);
                } else {
                    for (j, w) in r.as_array().iter().enumerate() {
                        dp.add(i + j).cast::<[u8; 8]>().write(w.to_le_bytes());
                    }
                }
                i += LANES;
            }
            // Scalar word tail when full_words is not a multiple of LANES.
            for k in i..full_words {
                let a = *lp.add(k);
                let b = *rp.add(k);
                let w = match op {
                    LogicalOperator::And => a & b,
                    LogicalOperator::Or => a | b,
                    LogicalOperator::Xor => a ^ b,
                };
                if out_off % 64 == 0 {
                    *dp.add(k) = w;
                } else {
                    dp.add(k).cast::<[u8; 8]>().write(w.to_le_bytes());
                }
            }
        }
    } else {
        let (lw0, ls) = (lhs_off / 64, (lhs_off % 64) as u64);
        let (rw0, rs) = (rhs_off / 64, (rhs_off % 64) as u64);
        // SAFETY: Mask buffers start on a 64-byte boundary, which aligns the buffer
        // start for `u64`, and `bits.len() / 8` whole words lie inside the buffer.
        let lwords = unsafe {
            std::slice::from_raw_parts(mask_bits_as_words(&lhs_mask.bits), lhs_mask.bits.len() / 8)
        };
        // SAFETY: The same holds for the rhs mask buffer.
        let rwords = unsafe {
            std::slice::from_raw_parts(mask_bits_as_words(&rhs_mask.bits), rhs_mask.bits.len() / 8)
        };
        let out_bytes = bitmask_window_bytes_mut(out, out_off, len);
        let dp = out_bytes.as_mut_ptr().cast::<u64>();
        // SIMD steps run while the following vector of each input lies inside
        // its buffer.
        let steps = (full_words / LANES)
            .min(lwords.len().saturating_sub(lw0 + LANES) / LANES)
            .min(rwords.len().saturating_sub(rw0 + LANES) / LANES);
        let mut i = 0;
        if steps > 0 {
            let (lshift, lback) = (Simd::splat(ls), Simd::splat(64 - ls));
            let (rshift, rback) = (Simd::splat(rs), Simd::splat(64 - rs));
            let mut lcur = Simd::<u64, LANES>::from_slice(&lwords[lw0..lw0 + LANES]);
            let mut rcur = Simd::<u64, LANES>::from_slice(&rwords[rw0..rw0 + LANES]);
            for _ in 0..steps {
                let lj = lw0 + i + LANES;
                let rj = rw0 + i + LANES;
                let lnxt = Simd::<u64, LANES>::from_slice(&lwords[lj..lj + LANES]);
                let rnxt = Simd::<u64, LANES>::from_slice(&rwords[rj..rj + LANES]);
                // Inputs at offsets that are multiples of 64 are used without
                // a shift.
                let a = if ls == 0 {
                    lcur
                } else {
                    (lcur >> lshift) | (NextWords::concat_swizzle(lcur, lnxt) << lback)
                };
                let b = if rs == 0 {
                    rcur
                } else {
                    (rcur >> rshift) | (NextWords::concat_swizzle(rcur, rnxt) << rback)
                };
                let r = match op {
                    LogicalOperator::And => a & b,
                    LogicalOperator::Or => a | b,
                    LogicalOperator::Xor => a ^ b,
                };
                // SAFETY: `i + LANES <= full_words`, which keeps words `i..i + LANES` inside
                // the output window. They are written as aligned `u64` words only when
                // `out_off` is a multiple of 64, and as 8 bytes each otherwise.
                unsafe {
                    if out_off % 64 == 0 {
                        std::ptr::copy_nonoverlapping(r.as_array().as_ptr(), dp.add(i), LANES);
                    } else {
                        for (j, w) in r.as_array().iter().enumerate() {
                            dp.add(i + j).cast::<[u8; 8]>().write(w.to_le_bytes());
                        }
                    }
                }
                lcur = lnxt;
                rcur = rnxt;
                i += LANES;
            }
        }
        // Remaining whole words one at a time. Mask words that are not whole
        // inside the buffer are read with `load_word`, which reads bytes past
        // the end of the buffer as zero.
        let lword = |j: usize| {
            lwords
                .get(j)
                .copied()
                .unwrap_or_else(|| load_word(lhs_mask, j * 64))
        };
        let rword = |j: usize| {
            rwords
                .get(j)
                .copied()
                .unwrap_or_else(|| load_word(rhs_mask, j * 64))
        };
        let mut lcur = lword(lw0 + i);
        let mut rcur = rword(rw0 + i);
        for k in i..full_words {
            let lnext = lword(lw0 + k + 1);
            let rnext = rword(rw0 + k + 1);
            let a = if ls == 0 {
                lcur
            } else {
                (lcur >> ls) | (lnext << (64 - ls))
            };
            let b = if rs == 0 {
                rcur
            } else {
                (rcur >> rs) | (rnext << (64 - rs))
            };
            let w = match op {
                LogicalOperator::And => a & b,
                LogicalOperator::Or => a | b,
                LogicalOperator::Xor => a ^ b,
            };
            // SAFETY: `k < full_words`, which keeps word `k` inside the output window. It
            // is written as an aligned `u64` only when `out_off` is a multiple of 64,
            // and as 8 bytes otherwise.
            unsafe {
                if out_off % 64 == 0 {
                    *dp.add(k) = w;
                } else {
                    dp.add(k).cast::<[u8; 8]>().write(w.to_le_bytes());
                }
            }
            lcur = lnext;
            rcur = rnext;
        }
    }
    // Final partial word written one bit at a time.
    let base = full_words * 64;
    unsafe {
        for i in 0..tail_bits {
            let a = lhs_mask.get_unchecked(lhs_off + base + i);
            let b = rhs_mask.get_unchecked(rhs_off + base + i);
            let v = match op {
                LogicalOperator::And => a & b,
                LogicalOperator::Or => a | b,
                LogicalOperator::Xor => a ^ b,
            };
            out.set_unchecked(out_off + base + i, v);
        }
    }
}

/// Vectorised unary `NOT`, writing the result into `out` at bit offset
/// `out_off` rather than allocating a fresh mask.
///
/// Full 64-bit words run word-wise, `LANES` words per SIMD step and then any
/// remaining whole words scalar. The final `len % 64` bits run one bit at a
/// time, so the write never touches the trailing bits past `len`.
///
/// When `offset` is a multiple of 64, whole words are loaded from the window.
/// Otherwise, for a window that starts at bit `s` of mask word `w0`, window
/// word `k` is formed from mask words `w0 + k` and `w0 + k + 1` as
/// `(cur >> s) | (next << (64 - s))`. Both paths load whole words only. Whole
/// result words are written with aligned stores when `out_off` is a multiple
/// of 64, and as little-endian bytes otherwise.
///
/// The input offset may be any bit position. `out_off` is byte-aligned, i.e. a
/// multiple of 8 bits.
#[inline(always)]
pub fn bitmask_unop_simd_into<const LANES: usize>(
    out: &mut Bitmask,
    out_off: usize,
    src: BitmaskVT<'_>,
    op: UnaryOperator,
) {
    let (mask, offset, len) = src;
    if len == 0 {
        return;
    }
    debug_assert_eq!(
        out_off % 8,
        0,
        "bitmask_unop_simd_into: out_off must be byte-aligned"
    );
    let full_words = len / 64;
    let tail_bits = len % 64;
    if offset % 64 == 0 {
        let src_bytes = bitmask_window_bytes(mask, offset, len);
        let out_bytes = bitmask_window_bytes_mut(out, out_off, len);
        // SAFETY: The input offset is a multiple of 64 and mask buffers start on a
        // 64-byte boundary, which makes `sp` an aligned `u64` pointer. Words
        // `0..full_words` lie inside the input window and the output window. Whole
        // words are written through `dp` as `u64` only when `out_off` is a multiple
        // of 64, and as 8 bytes otherwise, which needs no alignment.
        unsafe {
            let sp = src_bytes.as_ptr().cast::<u64>();
            let dp = out_bytes.as_mut_ptr().cast::<u64>();
            let mut i = 0;
            while i + LANES <= full_words {
                let a =
                    Simd::<u64, LANES>::from_slice(std::slice::from_raw_parts(sp.add(i), LANES));
                let r = match op {
                    UnaryOperator::Not => !a,
                    _ => unreachable!(),
                };
                if out_off % 64 == 0 {
                    std::ptr::copy_nonoverlapping(r.as_array().as_ptr(), dp.add(i), LANES);
                } else {
                    for (j, w) in r.as_array().iter().enumerate() {
                        dp.add(i + j).cast::<[u8; 8]>().write(w.to_le_bytes());
                    }
                }
                i += LANES;
            }
            // Scalar word tail when full_words is not a multiple of LANES.
            for k in i..full_words {
                let w = match op {
                    UnaryOperator::Not => !*sp.add(k),
                    _ => unreachable!(),
                };
                if out_off % 64 == 0 {
                    *dp.add(k) = w;
                } else {
                    dp.add(k).cast::<[u8; 8]>().write(w.to_le_bytes());
                }
            }
        }
    } else {
        let (w0, s) = (offset / 64, (offset % 64) as u64);
        // SAFETY: Mask buffers start on a 64-byte boundary, which aligns the buffer
        // start for `u64`, and `bits.len() / 8` whole words lie inside the buffer.
        let words = unsafe {
            std::slice::from_raw_parts(mask_bits_as_words(&mask.bits), mask.bits.len() / 8)
        };
        let out_bytes = bitmask_window_bytes_mut(out, out_off, len);
        let dp = out_bytes.as_mut_ptr().cast::<u64>();
        // SIMD steps run while the following vector lies inside the buffer.
        let steps = (full_words / LANES).min(words.len().saturating_sub(w0 + LANES) / LANES);
        let mut i = 0;
        if steps > 0 {
            let (shift, back) = (Simd::splat(s), Simd::splat(64 - s));
            let mut cur = Simd::<u64, LANES>::from_slice(&words[w0..w0 + LANES]);
            for _ in 0..steps {
                let at = w0 + i + LANES;
                let nxt = Simd::<u64, LANES>::from_slice(&words[at..at + LANES]);
                let a = (cur >> shift) | (NextWords::concat_swizzle(cur, nxt) << back);
                let r = match op {
                    UnaryOperator::Not => !a,
                    _ => unreachable!(),
                };
                // SAFETY: `i + LANES <= full_words`, which keeps words `i..i + LANES` inside
                // the output window. They are written as aligned `u64` words only when
                // `out_off` is a multiple of 64, and as 8 bytes each otherwise.
                unsafe {
                    if out_off % 64 == 0 {
                        std::ptr::copy_nonoverlapping(r.as_array().as_ptr(), dp.add(i), LANES);
                    } else {
                        for (j, w) in r.as_array().iter().enumerate() {
                            dp.add(i + j).cast::<[u8; 8]>().write(w.to_le_bytes());
                        }
                    }
                }
                cur = nxt;
                i += LANES;
            }
        }
        // Remaining whole words one at a time. Mask words that are not whole
        // inside the buffer are read with `load_word`, which reads bytes past
        // the end of the buffer as zero.
        let word = |j: usize| {
            words
                .get(j)
                .copied()
                .unwrap_or_else(|| load_word(mask, j * 64))
        };
        let mut cur = word(w0 + i);
        for k in i..full_words {
            let next = word(w0 + k + 1);
            let w = match op {
                UnaryOperator::Not => !((cur >> s) | (next << (64 - s))),
                _ => unreachable!(),
            };
            // SAFETY: `k < full_words`, which keeps word `k` inside the output window. It
            // is written as an aligned `u64` only when `out_off` is a multiple of 64,
            // and as 8 bytes otherwise.
            unsafe {
                if out_off % 64 == 0 {
                    *dp.add(k) = w;
                } else {
                    dp.add(k).cast::<[u8; 8]>().write(w.to_le_bytes());
                }
            }
            cur = next;
        }
    }
    // Final partial word written one bit at a time.
    let base = full_words * 64;
    unsafe {
        for i in 0..tail_bits {
            let v = match op {
                UnaryOperator::Not => !mask.get_unchecked(offset + base + i),
                _ => unreachable!(),
            };
            out.set_unchecked(out_off + base + i, v);
        }
    }
}

// ---- Entry points ----
/// Performs vectorised bitwise AND operation between two bitmask windows.
///
/// High-performance SIMD implementation of logical AND using configurable lane counts for optimal
/// CPU architecture utilisation. Delegates to the core `bitmask_binop_simd` implementation with
/// the AND operator.
///
/// # Type Parameters
/// - `LANES`: Number of u64 lanes to process simultaneously for vectorised operations
///
/// # Parameters
/// - `lhs`: Left-hand side bitmask window as `(mask, offset, length)` tuple
/// - `rhs`: Right-hand side bitmask window as `(mask, offset, length)` tuple
///
/// # Returns
/// A new `Bitmask` containing bitwise AND results with proper trailing bit masking.
///
/// # Usage Example
/// ```rust,ignore
/// use simd_kernels::kernels::bitmask::simd::and_masks_simd;
///
/// // Process 8 lanes simultaneously (512 bits per instruction)
/// let result = and_masks_simd::<8>(lhs_window, rhs_window);
/// ```
#[inline(always)]
pub fn and_masks_simd<const LANES: usize>(lhs: BitmaskVT<'_>, rhs: BitmaskVT<'_>) -> Bitmask
where
{
    bitmask_binop_simd::<LANES>(lhs, rhs, LogicalOperator::And)
}

/// Performs vectorised bitwise OR operation between two bitmask windows.
///
/// High-performance SIMD implementation of logical OR using configurable lane counts for optimal
/// CPU architecture utilisation. Delegates to the core `bitmask_binop_simd` implementation with
/// the OR operator.
///
/// # Type Parameters
/// - `LANES`: Number of u64 lanes to process simultaneously for vectorised operations
///
/// # Parameters
/// - `lhs`: Left-hand side bitmask window as `(mask, offset, length)` tuple
/// - `rhs`: Right-hand side bitmask window as `(mask, offset, length)` tuple
///
/// # Returns
/// A new `Bitmask` containing bitwise OR results with proper trailing bit masking.
///
/// # Usage Example
/// ```rust,ignore
/// use simd_kernels::kernels::bitmask::simd::or_masks_simd;
///
/// // Process 16 lanes simultaneously (1024 bits per instruction)
/// let result = or_masks_simd::<16>(lhs_window, rhs_window);
/// ```
#[inline(always)]
pub fn or_masks_simd<const LANES: usize>(lhs: BitmaskVT<'_>, rhs: BitmaskVT<'_>) -> Bitmask
where
{
    bitmask_binop_simd::<LANES>(lhs, rhs, LogicalOperator::Or)
}

/// Performs vectorised bitwise XOR operation between two bitmask windows.
///
/// High-performance SIMD implementation of logical exclusive-OR using configurable lane counts
/// for optimal CPU architecture utilisation. Delegates to the core `bitmask_binop_simd`
/// implementation with the XOR operator.
///
/// # Type Parameters
/// - `LANES`: Number of u64 lanes to process simultaneously for vectorised operations
///
/// # Parameters
/// - `lhs`: Left-hand side bitmask window as `(mask, offset, length)` tuple
/// - `rhs`: Right-hand side bitmask window as `(mask, offset, length)` tuple
///
/// # Returns
/// A new `Bitmask` containing bitwise XOR results with proper trailing bit masking.
///
/// # Usage Example
/// ```rust,ignore
/// use simd_kernels::kernels::bitmask::simd::xor_masks_simd;
///
/// // Process 32 lanes simultaneously (2048 bits per instruction)
/// let result = xor_masks_simd::<32>(lhs_window, rhs_window);
/// ```
#[inline(always)]
pub fn xor_masks_simd<const LANES: usize>(lhs: BitmaskVT<'_>, rhs: BitmaskVT<'_>) -> Bitmask
where
{
    bitmask_binop_simd::<LANES>(lhs, rhs, LogicalOperator::Xor)
}

/// Performs vectorised bitwise NOT operation on a bitmask window.
///
/// High-performance SIMD implementation of logical NOT using configurable lane counts for optimal
/// CPU architecture utilisation. Delegates to the core `bitmask_unop_simd` implementation with
/// the NOT operator.
///
/// # Type Parameters
/// - `LANES`: Number of u64 lanes to process simultaneously for vectorised operations
///
/// # Parameters
/// - `src`: Source bitmask window as `(mask, offset, length)` tuple
///
/// # Returns
/// A new `Bitmask` containing bitwise NOT results with proper trailing bit masking.
///
/// # Usage Example
/// ```rust,ignore
/// use simd_kernels::kernels::bitmask::simd::not_mask_simd;
///
/// // Process 8 lanes simultaneously (512 bits per instruction)
/// let inverted = not_mask_simd::<8>(source_window);
/// ```
#[inline(always)]
pub fn not_mask_simd<const LANES: usize>(src: BitmaskVT<'_>) -> Bitmask
where
{
    bitmask_unop_simd::<LANES>(src, UnaryOperator::Not)
}

/// Bitwise "in" for boolean bitmasks: each output bit is true if lhs bit is in the set of bits in rhs.
///
/// The rhs set is taken from `popcount_mask_simd` over the rhs window, which reads only the
/// rows inside the window. Both windows may start at any bit offset.
#[inline]
pub fn in_mask_simd<const LANES: usize>(lhs: BitmaskVT<'_>, rhs: BitmaskVT<'_>) -> Bitmask
where
{
    let (lhs_mask, lhs_off, len) = lhs;
    let (rhs_mask, rhs_off, rlen) = rhs;
    debug_assert_eq!(len, rlen, "in_mask: window length mismatch");

    if len == 0 {
        return Bitmask::new_set_all(0, false);
    }

    // Check which boolean values are present in rhs. The window holds a true
    // value when its count of set bits is above zero, and a false value when
    // the count is below the window length.
    let ones = popcount_mask_simd::<LANES>((rhs_mask, rhs_off, len));
    let has_true = ones != 0;
    let has_false = ones != len;

    match (has_true, has_false) {
        // Set contains both values: every bit is a member
        (true, true) => Bitmask::new_set_all(len, true),
        // Only true in rhs: output bit is set iff lhs bit is true
        (true, false) => lhs_mask.slice_clone(lhs_off, len),
        // Only false in rhs: output bit is set iff lhs bit is false
        (false, true) => not_mask_simd::<LANES>((lhs_mask, lhs_off, len)),
        // Empty set: no bits are members
        (false, false) => Bitmask::new_set_all(len, false),
    }
}

/// Performs vectorised bitwise "not in" membership test for boolean bitmasks.
///
/// Computes the logical complement of the "in" operation where each output bit is true if the
/// corresponding lhs bit is NOT in the set of bits defined by rhs. This function delegates to
/// `in_mask_simd` followed by `not_mask_simd` for optimal performance.
///
/// # Type Parameters
/// - `LANES`: Number of u64 lanes to process simultaneously for vectorised operations
///
/// # Parameters
/// - `lhs`: Left-hand side bitmask window as `(mask, offset, length)` tuple (test values)
/// - `rhs`: Right-hand side bitmask window as `(mask, offset, length)` tuple (set definition)
///
/// # Returns
/// A new `Bitmask` where each bit is true if the corresponding lhs bit is not in the rhs set.
#[inline]
pub fn not_in_mask_simd<const LANES: usize>(lhs: BitmaskVT<'_>, rhs: BitmaskVT<'_>) -> Bitmask
where
{
    let mask = in_mask_simd::<LANES>(lhs, rhs);
    not_mask_simd::<LANES>((&mask, 0, mask.len()))
}

/// Produces a bitmask where each output bit is 1 iff the corresponding bits of `a` and `b` are equal.
#[inline]
pub fn eq_mask_simd<const LANES: usize>(a: BitmaskVT<'_>, b: BitmaskVT<'_>) -> Bitmask
where
{
    let (am, ao, len) = a;
    let (bm, bo, blen) = b;
    debug_assert_eq!(len, blen, "BitWindow length mismatch in eq_bits_mask");
    if len == 0 {
        return Bitmask::new_set_all(0, true);
    }
    if ao % 64 != 0 || bo % 64 != 0 {
        panic!(
            "eq_bits_mask: offsets must be 64-bit aligned (got a: {}, b: {})",
            ao, bo
        );
    }
    let mut out = Bitmask::new_set_all(len, false);

    let a_bytes = bitmask_window_bytes(am, ao, len);
    let b_bytes = bitmask_window_bytes(bm, bo, len);
    // Compare via u64 words for the whole-word portion that fits in the
    // tight slice, then byte-by-byte for the 0..7 leftover bytes.
    let total_bytes = a_bytes.len();
    let full_words = total_bytes / 8;
    let tail_bytes = total_bytes % 8;

    unsafe {
        let ap = a_bytes.as_ptr().cast::<u64>();
        let bp = b_bytes.as_ptr().cast::<u64>();
        let dp = out.bits.as_mut_ptr().cast::<u64>();

        #[cfg(feature = "simd")]
        {
            let mut i = 0;
            while i + LANES <= full_words {
                let sa =
                    Simd::<u64, LANES>::from_slice(std::slice::from_raw_parts(ap.add(i), LANES));
                let sb =
                    Simd::<u64, LANES>::from_slice(std::slice::from_raw_parts(bp.add(i), LANES));
                let eq = !(sa ^ sb);
                std::ptr::copy_nonoverlapping(eq.as_array().as_ptr(), dp.add(i), LANES);
                i += LANES;
            }
            for k in i..full_words {
                *dp.add(k) = !(*ap.add(k) ^ *bp.add(k));
            }
        }
        #[cfg(not(feature = "simd"))]
        {
            for k in 0..full_words {
                *dp.add(k) = !(*ap.add(k) ^ *bp.add(k));
            }
        }
    }
    // Partial-byte tail.
    {
        let base = full_words * 8;
        let dp_bytes = bitmask_window_bytes_mut(&mut out, 0, len);
        for k in 0..tail_bytes {
            dp_bytes[base + k] = !(a_bytes[base + k] ^ b_bytes[base + k]);
        }
    }
    out.mask_trailing_bits();
    out
}

/// Performs vectorised bitwise inequality comparison between two bitmask windows.
///
/// Computes the logical complement of equality where each output bit is true if the corresponding
/// bits from the two input windows are different. This function delegates to `eq_mask_simd`
/// followed by bitwise NOT for optimal performance.
///
/// # Type Parameters
/// - `LANES`: Number of u64 lanes to process simultaneously for vectorised operations
///
/// # Parameters
/// - `a`: First bitmask window as `(mask, offset, length)` tuple
/// - `b`: Second bitmask window as `(mask, offset, length)` tuple
///
/// # Returns
/// A new `Bitmask` where each bit is true if the corresponding input bits are different.
#[inline]
pub fn ne_mask_simd<const LANES: usize>(a: BitmaskVT<'_>, b: BitmaskVT<'_>) -> Bitmask
where
{
    !eq_mask_simd::<LANES>(a, b)
}

/// Tests if all corresponding bits between two bitmask windows are different.
///
/// Performs bulk inequality comparison across entire bitmask windows. Returns true only if every
/// corresponding bit pair differs between the two input windows.
///
/// # Type Parameters
/// - `LANES`: Number of u64 lanes to process simultaneously for vectorised comparison
///
/// # Parameters
/// - `a`: First bitmask window as `(mask, offset, length)` tuple
/// - `b`: Second bitmask window as `(mask, offset, length)` tuple
///
/// # Returns
/// `true` if all corresponding bits are different or the windows are empty, `false` if any bits
/// are equal.
#[inline]
pub fn all_ne_mask_simd<const LANES: usize>(a: BitmaskVT<'_>, b: BitmaskVT<'_>) -> bool
where
{
    let (am, ao, len) = a;
    let (bm, bo, blen) = b;
    debug_assert_eq!(len, blen, "BitWindow length mismatch in all_ne_mask");

    if len == 0 {
        return true;
    }

    if ao % 64 != 0 || bo % 64 != 0 {
        panic!(
            "all_ne_mask_simd: offsets must be 64-bit aligned (got a: {}, b: {})",
            ao, bo
        );
    }

    let a_bytes = bitmask_window_bytes(am, ao, len);
    let b_bytes = bitmask_window_bytes(bm, bo, len);
    let total_bytes = a_bytes.len();
    let full_words = len / 64;
    let tail_bytes = total_bytes - full_words * 8;
    let full_logical_bytes = len / 8;
    let last_bits = len & 7;

    unsafe {
        let ap = a_bytes.as_ptr().cast::<u64>();
        let bp = b_bytes.as_ptr().cast::<u64>();

        let mut i = 0;
        while i + LANES <= full_words {
            let sa = Simd::<u64, LANES>::from_slice(std::slice::from_raw_parts(ap.add(i), LANES));
            let sb = Simd::<u64, LANES>::from_slice(std::slice::from_raw_parts(bp.add(i), LANES));
            if sa != !sb {
                return false;
            }
            i += LANES;
        }
        for k in i..full_words {
            if *ap.add(k) != !*bp.add(k) {
                return false;
            }
        }
        if tail_bytes == 8 {
            let m = u64::MAX >> (64 - len % 64);
            return (*ap.add(full_words) ^ *bp.add(full_words)) & m == m;
        }
    }
    let base = full_words * 8;
    for k in 0..tail_bytes {
        let byte_index = base + k;
        let diff = a_bytes[byte_index] ^ b_bytes[byte_index];
        if byte_index < full_logical_bytes {
            if diff != 0xFF {
                return false;
            }
        } else if last_bits != 0 {
            let m = (1u8 << last_bits) - 1;
            if diff & m != m {
                return false;
            }
        }
    }
    true
}

/// Vectorised equality test across entire bitmask windows with early termination.
///
/// Performs bulk equality comparison between two bitmask windows using SIMD comparison operations.
/// Processes multiple words simultaneously and terminates early when differences are detected.
///
/// # Type Parameters
/// - `LANES`: Number of u64 lanes to process simultaneously for vectorised comparison
///
/// # Parameters
/// - `a`: First bitmask window as `(mask, offset, length)` tuple
/// - `b`: Second bitmask window as `(mask, offset, length)` tuple
///
/// # Returns
/// `true` if all corresponding bits are equal (ignoring slack bits), `false` otherwise.
#[inline]
pub fn all_eq_mask_simd<const LANES: usize>(a: BitmaskVT<'_>, b: BitmaskVT<'_>) -> bool
where
{
    let (am, ao, len) = a;
    let (bm, bo, blen) = b;
    debug_assert_eq!(len, blen, "BitWindow length mismatch in all_eq_mask");

    if len == 0 {
        return true;
    }

    if ao % 64 != 0 || bo % 64 != 0 {
        panic!(
            "all_eq_mask_simd: offsets must be 64-bit aligned (got a: {}, b: {})",
            ao, bo
        );
    }

    let a_bytes = bitmask_window_bytes(am, ao, len);
    let b_bytes = bitmask_window_bytes(bm, bo, len);
    // Whole u64 words within the window, then byte-by-byte for the
    // final partial word. The partial last logical byte is masked
    // to its valid bits so slack differences don't cause false negatives.
    let total_bytes = a_bytes.len();
    let full_words = len / 64;
    let tail_bytes = total_bytes - full_words * 8;
    let full_logical_bytes = len / 8;
    let last_bits = len & 7;

    unsafe {
        let ap = a_bytes.as_ptr().cast::<u64>();
        let bp = b_bytes.as_ptr().cast::<u64>();

        #[cfg(feature = "simd")]
        {
            use std::simd::prelude::SimdPartialEq;
            let mut i = 0;
            while i + LANES <= full_words {
                let sa =
                    Simd::<u64, LANES>::from_slice(std::slice::from_raw_parts(ap.add(i), LANES));
                let sb =
                    Simd::<u64, LANES>::from_slice(std::slice::from_raw_parts(bp.add(i), LANES));
                if !sa.simd_eq(sb).all() {
                    return false;
                }
                i += LANES;
            }
            for k in i..full_words {
                if *ap.add(k) != *bp.add(k) {
                    return false;
                }
            }
        }
        #[cfg(not(feature = "simd"))]
        {
            for k in 0..full_words {
                if *ap.add(k) != *bp.add(k) {
                    return false;
                }
            }
        }
        if tail_bytes == 8 {
            let m = u64::MAX >> (64 - len % 64);
            return (*ap.add(full_words) ^ *bp.add(full_words)) & m == 0;
        }
    }
    // Partial-byte tail: compare byte-by-byte, masking the partial
    // last logical byte to its valid bits.
    let base = full_words * 8;
    for k in 0..tail_bytes {
        let byte_index = base + k;
        let av = a_bytes[byte_index];
        let bv = b_bytes[byte_index];
        if byte_index < full_logical_bytes {
            if av != bv {
                return false;
            }
        } else if last_bits != 0 {
            let m = (1u8 << last_bits) - 1;
            if (av & m) != (bv & m) {
                return false;
            }
        }
    }
    true
}

/// Vectorised population count with SIMD reduction.
///
/// Counts set bits in a bitmask window using SIMD popcount with horizontal reduction.
///
/// When `offset` is a multiple of 64, whole words are loaded from the window.
/// Otherwise, for a window that starts at bit `s` of mask word `w0`, window
/// word `k` is formed from mask words `w0 + k` and `w0 + k + 1` as
/// `(cur >> s) | (next << (64 - s))`, using whole-word loads only. On both
/// paths the final window word is masked to the window length, which excludes
/// rows past the end of the window.
///
/// # Type Parameters
/// - `LANES`: Number of u64 lanes to process simultaneously
///
/// # Parameters
/// - `m`: Bitmask window as `(mask, offset, length)` tuple
///
/// # Returns
/// The total count of set bits in the specified window.
#[inline]
pub fn popcount_mask_simd<const LANES: usize>(m: BitmaskVT<'_>) -> usize
where
{
    let (mask, offset, len) = m;
    if len == 0 {
        return 0;
    }

    if offset % 64 != 0 {
        use std::simd::prelude::SimdUint;
        let (w0, s) = (offset / 64, (offset % 64) as u64);
        // SAFETY: Mask buffers start on a 64-byte boundary, which aligns the buffer
        // start for `u64`, and `bits.len() / 8` whole words lie inside the buffer.
        let words = unsafe {
            std::slice::from_raw_parts(mask_bits_as_words(&mask.bits), mask.bits.len() / 8)
        };
        let full_words = len / 64;
        // SIMD steps run while the following vector lies inside the buffer.
        let steps = (full_words / LANES).min(words.len().saturating_sub(w0 + LANES) / LANES);
        let mut acc = 0usize;
        let mut i = 0;
        if steps > 0 {
            let (shift, back) = (Simd::splat(s), Simd::splat(64 - s));
            let mut cur = Simd::<u64, LANES>::from_slice(&words[w0..w0 + LANES]);
            for _ in 0..steps {
                let at = w0 + i + LANES;
                let nxt = Simd::<u64, LANES>::from_slice(&words[at..at + LANES]);
                let v = (cur >> shift) | (NextWords::concat_swizzle(cur, nxt) << back);
                acc += v.count_ones().reduce_sum() as usize;
                cur = nxt;
                i += LANES;
            }
        }
        // Remaining words one at a time. Mask words that are not whole inside
        // the buffer are read with `load_word`, which reads bytes past the end
        // of the buffer as zero.
        let word = |j: usize| {
            words
                .get(j)
                .copied()
                .unwrap_or_else(|| load_word(mask, j * 64))
        };
        let mut cur = word(w0 + i);
        for k in i..full_words {
            let next = word(w0 + k + 1);
            acc += ((cur >> s) | (next << (64 - s))).count_ones() as usize;
            cur = next;
        }
        // Final window word, masked to the rows inside the window.
        let tail_bits = len % 64;
        if tail_bits != 0 {
            let next = word(w0 + full_words + 1);
            let w = (cur >> s) | (next << (64 - s));
            acc += (w & (u64::MAX >> (64 - tail_bits))).count_ones() as usize;
        }
        return acc;
    }

    let bytes = bitmask_window_bytes(mask, offset, len);
    // Whole u64 words inside the window via SIMD, scalar tail for
    // partial u64 words, then byte-by-byte for the 0..8 bytes of the
    // final partial word. The partial last logical byte is masked to its
    // valid bits so slack ones don't inflate the count.
    let total_bytes = bytes.len();
    let full_words = len / 64;
    let tail_bytes = total_bytes - full_words * 8;
    let full_logical_bytes = len / 8;
    let last_bits = len & 7;
    let mut acc = 0usize;

    unsafe {
        let words_ptr = bytes.as_ptr().cast::<u64>();

        #[cfg(feature = "simd")]
        {
            use std::simd::prelude::SimdUint;
            let mut i = 0;
            while i + LANES <= full_words {
                let v = Simd::<u64, LANES>::from_slice(std::slice::from_raw_parts(
                    words_ptr.add(i),
                    LANES,
                ));
                acc += v.count_ones().reduce_sum() as usize;
                i += LANES;
            }
            for k in i..full_words {
                acc += (*words_ptr.add(k)).count_ones() as usize;
            }
        }
        #[cfg(not(feature = "simd"))]
        {
            for k in 0..full_words {
                acc += (*words_ptr.add(k)).count_ones() as usize;
            }
        }
    }
    // Partial-byte tail.
    let base = full_words * 8;
    for k in 0..tail_bytes {
        let byte_index = base + k;
        let b = bytes[byte_index];
        if byte_index < full_logical_bytes {
            acc += b.count_ones() as usize;
        } else if last_bits != 0 {
            let m = (1u8 << last_bits) - 1;
            acc += (b & m).count_ones() as usize;
        }
    }
    acc
}

/// Returns true if all bits in the mask are set (1).
#[inline]
pub fn all_true_mask_simd<const LANES: usize>(mask: &Bitmask) -> bool
where
{
    let len = mask.len();
    if len == 0 {
        return true;
    }
    let bytes = mask.bits.as_ref();
    let total_bytes = (len + 7) / 8;
    // Whole words inside the mask, then the bytes of the final partial word.
    let full_words = len / 64;
    let tail_bytes = total_bytes - full_words * 8;
    let full_logical_bytes = len / 8;
    let last_bits = len & 7;

    let all_ones_u64 = !0u64;
    unsafe {
        let words_ptr = bytes.as_ptr().cast::<u64>();

        #[cfg(feature = "simd")]
        {
            let all_ones = Simd::<u64, LANES>::splat(all_ones_u64);
            let mut i = 0;
            while i + LANES <= full_words {
                let arr = Simd::<u64, LANES>::from_slice(std::slice::from_raw_parts(
                    words_ptr.add(i),
                    LANES,
                ));
                if arr != all_ones {
                    return false;
                }
                i += LANES;
            }
            for k in i..full_words {
                if *words_ptr.add(k) != all_ones_u64 {
                    return false;
                }
            }
        }
        #[cfg(not(feature = "simd"))]
        {
            for k in 0..full_words {
                if *words_ptr.add(k) != all_ones_u64 {
                    return false;
                }
            }
        }
    }
    // Partial-byte tail: each fully-logical byte must be 0xFF; the
    // partial last logical byte must have its valid_bits set.
    let base = full_words * 8;
    for k in 0..tail_bytes {
        let byte_index = base + k;
        let b = bytes[byte_index];
        if byte_index < full_logical_bytes {
            if b != 0xFF {
                return false;
            }
        } else if last_bits != 0 {
            let m = (1u8 << last_bits) - 1;
            if (b & m) != m {
                return false;
            }
        }
    }
    true
}

/// Returns true if all bits in the mask are set to (0).
pub fn all_false_mask_simd<const LANES: usize>(mask: &Bitmask) -> bool
where
{
    let len = mask.len();
    if len == 0 {
        return true;
    }
    let bytes = mask.bits.as_ref();
    let total_bytes = (len + 7) / 8;
    // Whole words inside the mask, then the bytes of the final partial word.
    let full_words = len / 64;
    let tail_bytes = total_bytes - full_words * 8;
    let full_logical_bytes = len / 8;
    let last_bits = len & 7;

    unsafe {
        let words_ptr = bytes.as_ptr().cast::<u64>();

        #[cfg(feature = "simd")]
        {
            let zero = Simd::<u64, LANES>::splat(0u64);
            let mut i = 0;
            while i + LANES <= full_words {
                let arr = Simd::<u64, LANES>::from_slice(std::slice::from_raw_parts(
                    words_ptr.add(i),
                    LANES,
                ));
                if arr != zero {
                    return false;
                }
                i += LANES;
            }
            for k in i..full_words {
                if *words_ptr.add(k) != 0u64 {
                    return false;
                }
            }
        }
        #[cfg(not(feature = "simd"))]
        {
            for k in 0..full_words {
                if *words_ptr.add(k) != 0u64 {
                    return false;
                }
            }
        }
    }
    // Partial-byte tail: each fully-logical byte must be 0; the partial
    // last logical byte must have its valid_bits clear.
    let base = full_words * 8;
    for k in 0..tail_bytes {
        let byte_index = base + k;
        let b = bytes[byte_index];
        if byte_index < full_logical_bytes {
            if b != 0 {
                return false;
            }
        } else if last_bits != 0 {
            let m = (1u8 << last_bits) - 1;
            if (b & m) != 0 {
                return false;
            }
        }
    }
    true
}

/// Scans the bits of the window `m` in batches of `LANES` 64-bit words,
/// returning window-relative indices where the bit equals `bit_value`.
///
/// Each batch is compared against zero with a single SIMD operation, so a
/// batch with no matches is rejected in one comparison rather than `LANES`
/// separate word checks. A batch flagged as containing a match falls back
/// to a scalar trailing-zeros scan restricted to its flagged words, so the
/// exact positions are worked out only where they exist. The words left
/// over at the end of the window, too few to fill a batch, scan
/// individually.
#[inline]
pub fn iter_window_bits_simd<const LANES: usize>(
    m: BitmaskVT<'_>,
    bit_value: bool,
) -> impl Iterator<Item = usize> + '_
where
{
    use std::simd::cmp::SimdPartialEq;

    let (mask, offset, len) = m;
    let n_words = len.div_ceil(64);
    let n_batches = n_words / LANES;

    let word_at = move |word_index: usize| {
        let bit_base = word_index * 64;
        let take = (len - bit_base).min(64);
        let mut w = load_word(mask, offset + bit_base);
        if !bit_value {
            w = !w;
        }
        if take < 64 {
            w &= u64::MAX >> (64 - take);
        }
        w
    };

    let batched = (0..n_batches).flat_map(move |bi| {
        let batch_base = bi * LANES;
        let mut words = [0u64; LANES];
        for (j, word) in words.iter_mut().enumerate() {
            *word = word_at(batch_base + j);
        }
        let hits = Simd::<u64, LANES>::from_array(words)
            .simd_ne(Simd::<u64, LANES>::splat(0))
            .to_bitmask() as u64;
        let mut pending = hits;
        std::iter::from_fn(move || {
            if pending == 0 {
                return None;
            }
            let lane = pending.trailing_zeros() as usize;
            let w = &mut words[lane];
            let tz = w.trailing_zeros() as usize;
            *w &= *w - 1;
            if *w == 0 {
                pending &= pending - 1;
            }
            Some((batch_base + lane) * 64 + tz)
        })
    });

    let tail = (n_batches * LANES..n_words).flat_map(move |wi| {
        let mut w = word_at(wi);
        let base = wi * 64;
        std::iter::from_fn(move || {
            if w == 0 {
                None
            } else {
                let tz = w.trailing_zeros() as usize;
                w &= w - 1;
                Some(base + tz)
            }
        })
    });

    batched.chain(tail)
}

/// Generates a SIMD equality mask function for a given element type and lane count.
/// Processes LANES elements per iteration, with a scalar tail for the remainder.
macro_rules! impl_simd_eq_mask {
    ($fn_name:ident, $t:ty, $lanes:expr) => {
        pub fn $fn_name(data: &[$t], field_mask: $t, target: $t) -> Bitmask {
            use std::simd::cmp::SimdPartialEq;
            use vec64::Vec64;
            let n = data.len();
            let n_bytes = (n + 7) / 8;
            let mut bytes = Vec64::<u8>::zeros(n_bytes);

            let mask_vec = Simd::<$t, $lanes>::splat(field_mask);
            let target_vec = Simd::<$t, $lanes>::splat(target);

            let chunks = n / $lanes;
            for i in 0..chunks {
                let d = Simd::<$t, $lanes>::from_slice(&data[i * $lanes..]);
                let masked = d & mask_vec;
                let cmp = masked.simd_eq(target_vec);
                let bits = cmp.to_bitmask() as u64;
                let bit_pos = i * $lanes;
                let byte_idx = bit_pos / 8;
                let bit_shift = bit_pos % 8;
                // Write result bits. For LANES >= 8 bit_shift is always 0
                // since LANES is a power of 2. For LANES < 8, sub-byte
                // results OR into position within the byte.
                let shifted = bits << bit_shift;
                for b in 0..(($lanes + 7) / 8) {
                    bytes[byte_idx + b] |= (shifted >> (b * 8)) as u8;
                }
            }

            // Scalar tail
            let start = chunks * $lanes;
            for j in start..n {
                if (data[j] & field_mask) == target {
                    bytes[j / 8] |= 1 << (j % 8);
                }
            }

            Bitmask::new(bytes, n)
        }
    };
}

impl_simd_eq_mask!(simd_eq_mask_u8, u8, W8);
impl_simd_eq_mask!(simd_eq_mask_u16, u16, W16);
impl_simd_eq_mask!(simd_eq_mask_u32, u32, W32);
impl_simd_eq_mask!(simd_eq_mask_u64, u64, W64);

#[cfg(test)]
mod tests {
    use crate::kernels::bitmask::tests::{
        sweep_all_bits, sweep_binop_into, sweep_in_mask, sweep_popcount,
        sweep_unop_into,
    };
    use crate::{Bitmask, BitmaskVT};

    use super::*;

    macro_rules! simd_bitmask_suite {
        ($mod_name:ident, $lanes:expr) => {
            mod $mod_name {
                use super::*;
                const LANES: usize = $lanes;

                fn bm(bits: &[bool]) -> Bitmask {
                    let mut m = Bitmask::new_set_all(bits.len(), false);
                    for (i, b) in bits.iter().enumerate() {
                        if *b {
                            m.set(i, true);
                        }
                    }
                    m
                }
                fn slice(mask: &Bitmask) -> BitmaskVT<'_> {
                    (mask, 0, mask.len())
                }

                #[test]
                fn test_and_masks_simd() {
                    let a = bm(&[true, false, true, false, true, true, false, false]);
                    let b = bm(&[true, true, false, false, true, false, true, false]);
                    let c = and_masks_simd::<LANES>(slice(&a), slice(&b));
                    for i in 0..a.len() {
                        assert_eq!(c.get(i), a.get(i) & b.get(i), "bit {i}");
                    }
                }

                #[test]
                fn test_or_masks_simd() {
                    let a = bm(&[true, false, true, false, true, true, false, false]);
                    let b = bm(&[true, true, false, false, true, false, true, false]);
                    let c = or_masks_simd::<LANES>(slice(&a), slice(&b));
                    for i in 0..a.len() {
                        assert_eq!(c.get(i), a.get(i) | b.get(i), "bit {i}");
                    }
                }

                #[test]
                fn test_xor_masks_simd() {
                    let a = bm(&[true, false, true, false, true, true, false, false]);
                    let b = bm(&[true, true, false, false, true, false, true, false]);
                    let c = xor_masks_simd::<LANES>(slice(&a), slice(&b));
                    for i in 0..a.len() {
                        assert_eq!(c.get(i), a.get(i) ^ b.get(i), "bit {i}");
                    }
                }

                #[test]
                fn test_not_mask_simd() {
                    let a = bm(&[true, false, true, false]);
                    let c = not_mask_simd::<LANES>(slice(&a));
                    for i in 0..a.len() {
                        assert_eq!(c.get(i), !a.get(i));
                    }
                }

                #[test]
                fn test_in_mask_simd_variants() {
                    let lhs = bm(&[true, false, true, false]);
                    // RHS = [true]: only 'true' in rhs
                    let rhs_true = bm(&[true; 4]);
                    let out = in_mask_simd::<LANES>(slice(&lhs), slice(&rhs_true));
                    for i in 0..lhs.len() {
                        assert_eq!(out.get(i), lhs.get(i), "in_mask, only true, bit {i}");
                    }
                    // RHS = [false]: only 'false' in rhs
                    let rhs_false = bm(&[false; 4]);
                    let out = in_mask_simd::<LANES>(slice(&lhs), slice(&rhs_false));
                    for i in 0..lhs.len() {
                        assert_eq!(out.get(i), !lhs.get(i), "in_mask, only false, bit {i}");
                    }
                    // RHS = [true, false]: both present
                    let rhs_both = bm(&[true, false, true, false]);
                    let out = in_mask_simd::<LANES>(slice(&lhs), slice(&rhs_both));
                    for i in 0..lhs.len() {
                        assert!(out.get(i), "in_mask, both true/false, bit {i}");
                    }
                    // RHS empty
                    let rhs_empty = bm(&[false; 0]);
                    let out = in_mask_simd::<LANES>((&lhs, 0, 0), (&rhs_empty, 0, 0));
                    assert_eq!(out.len(), 0);
                }

                #[test]
                fn test_not_in_mask_simd() {
                    let lhs = bm(&[true, false, true, false]);
                    let rhs = bm(&[true, false, true, false]);
                    let in_mask = in_mask_simd::<LANES>(slice(&lhs), slice(&rhs));
                    let not_in = not_in_mask_simd::<LANES>(slice(&lhs), slice(&rhs));
                    for i in 0..lhs.len() {
                        assert_eq!(not_in.get(i), !in_mask.get(i));
                    }
                }

                #[test]
                fn test_eq_mask_simd_and_ne_mask_simd() {
                    let a = bm(&[true, false, true, false]);
                    let b = bm(&[true, false, false, true]);
                    let eq = eq_mask_simd::<LANES>(slice(&a), slice(&b));
                    let ne = ne_mask_simd::<LANES>(slice(&a), slice(&b));
                    for i in 0..a.len() {
                        assert_eq!(eq.get(i), a.get(i) == b.get(i), "eq_mask bit {i}");
                        assert_eq!(ne.get(i), a.get(i) != b.get(i), "ne_mask bit {i}");
                    }
                }

                #[test]
                fn test_all_eq_mask_simd() {
                    let a = bm(&[true, false, true, false, true, true, false, false]);
                    let b = bm(&[true, false, true, false, true, true, false, false]);
                    assert!(all_eq_mask_simd::<LANES>(slice(&a), slice(&b)));
                    let mut b2 = b.clone();
                    b2.set(0, false);
                    assert!(!all_eq_mask_simd::<LANES>(slice(&a), slice(&b2)));
                }

                #[test]
                fn test_all_ne_mask_simd() {
                    let a = bm(&[true, false, true]);
                    let b = bm(&[false, true, false]);
                    assert!(all_ne_mask_simd::<LANES>(slice(&a), slice(&b)));
                    assert!(!all_ne_mask_simd::<LANES>(slice(&a), slice(&a)));
                }

                #[test]
                fn test_popcount_mask_simd() {
                    let a = bm(&[true, false, true, false, true, false, false, true]);
                    let pop = popcount_mask_simd::<LANES>(slice(&a));
                    assert_eq!(pop, 4);
                }

                #[test]
                fn test_binop_simd_into_window_offsets() {
                    sweep_binop_into(LANES, bitmask_binop_simd_into::<LANES>);
                }

                #[test]
                fn test_unop_simd_into_window_offsets() {
                    sweep_unop_into(LANES, bitmask_unop_simd_into::<LANES>);
                }

                #[test]
                fn test_popcount_mask_simd_window_offsets() {
                    sweep_popcount(LANES, popcount_mask_simd::<LANES>);
                }

                #[test]
                fn test_all_true_false_mask_simd_lengths() {
                    sweep_all_bits(
                        LANES,
                        all_true_mask_simd::<LANES>,
                        all_false_mask_simd::<LANES>,
                    );
                }

                #[test]
                fn test_in_mask_simd_window_offsets() {
                    sweep_in_mask(LANES, in_mask_simd::<LANES>, not_in_mask_simd::<LANES>);
                }

                #[test]
                fn test_all_true_mask_simd_and_false() {
                    let all_true = Bitmask::new_set_all(64 * LANES, true);
                    assert!(all_true_mask_simd::<LANES>(&all_true));
                    let mut not_true = all_true.clone();
                    not_true.set(3, false);
                    assert!(!all_true_mask_simd::<LANES>(&not_true));
                }

                #[test]
                fn test_all_false_mask_simd() {
                    let all_true = Bitmask::new_set_all(64 * LANES, true);
                    assert!(!all_false_mask_simd::<LANES>(&all_true));
                    let all_false = Bitmask::new_set_all(64 * LANES, false);
                    assert!(all_false_mask_simd::<LANES>(&all_false));
                }

                #[test]
                fn test_iter_window_bits_simd() {
                    // Spans several full LANES batches plus a tail of words too few
                    // to fill a batch, so both scan paths run.
                    let n = 64 * LANES * 2 + 37;
                    let bits: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
                    let mask = bm(&bits);

                    let set: Vec<usize> = iter_window_bits_simd::<LANES>(slice(&mask), true).collect();
                    let expected_set: Vec<usize> = (0..n).filter(|&i| bits[i]).collect();
                    assert_eq!(set, expected_set);

                    let cleared: Vec<usize> =
                        iter_window_bits_simd::<LANES>(slice(&mask), false).collect();
                    let expected_cleared: Vec<usize> = (0..n).filter(|&i| !bits[i]).collect();
                    assert_eq!(cleared, expected_cleared);

                    // A bit-unaligned window offset crosses word boundaries within
                    // every batch, exercising load_word's shift-combine path.
                    let offset = 13;
                    let len = n - offset - 5;
                    let windowed: Vec<usize> =
                        iter_window_bits_simd::<LANES>((&mask, offset, len), true).collect();
                    let expected_windowed: Vec<usize> =
                        (0..len).filter(|&i| bits[offset + i]).collect();
                    assert_eq!(windowed, expected_windowed);
                }
            }
        };
    }

    include!(concat!(env!("OUT_DIR"), "/simd_lanes.rs"));

    simd_bitmask_suite!(simd_bitmask_w8, W8);
    simd_bitmask_suite!(simd_bitmask_w16, W16);
    simd_bitmask_suite!(simd_bitmask_w32, W32);
    simd_bitmask_suite!(simd_bitmask_w64, W64);

    #[test]
    fn simd_eq_mask_matches_scalar_comparison() {
        // Lengths cover an empty input, a tail without a full batch, and full batches with a tail.
        for n in [0usize, 5, 64, 203] {
            let expected: Vec<bool> = (0..n).map(|i| i % 7 == 3).collect();
            let expected = Bitmask::from_bools(&expected);

            let v8: Vec<u8> = (0..n).map(|i| (i % 7) as u8 | 0xF0).collect();
            let v16: Vec<u16> = (0..n).map(|i| (i % 7) as u16 | 0xF0).collect();
            let v32: Vec<u32> = (0..n).map(|i| (i % 7) as u32 | 0xF0).collect();
            let v64: Vec<u64> = (0..n).map(|i| (i % 7) as u64 | 0xF0).collect();

            assert_eq!(simd_eq_mask_u8(&v8, 0x0F, 3), expected, "u8, len {n}");
            assert_eq!(simd_eq_mask_u16(&v16, 0x0F, 3), expected, "u16, len {n}");
            assert_eq!(simd_eq_mask_u32(&v32, 0x0F, 3), expected, "u32, len {n}");
            assert_eq!(simd_eq_mask_u64(&v64, 0x0F, 3), expected, "u64, len {n}");
        }
    }
}
