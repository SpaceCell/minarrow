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

//! # **SIMD Substring Search Kernel**
//!
//! Packed-pair substring search using `std::simd`.
//!
//! Each step loads `LANES` haystack bytes at the candidate positions and `LANES` bytes
//! at the same positions shifted by the rare-byte offset. Both are compared with the
//! corresponding needle byte, and the two lane masks are combined. Set bits in the
//! combined mask are candidate positions, which are verified with a slice comparison
//! in position order. Positions that do not fit a full lane load are searched with
//! `find_substring_std`.

use core::simd::Simd;
use std::simd::cmp::SimdPartialEq;

use crate::kernels::substring::std::find_substring_std;

/// Returns the byte position of the first occurrence of `needle` in `haystack`.
///
/// `LANES` is the number of candidate positions tested per step, normally `W8`, and
/// must not exceed 64. `rare_idx` is the needle offset of the second prefilter byte.
/// Single-byte needles are found with a lane comparison on that byte, and an empty
/// needle matches at position 0.
#[inline]
pub fn find_substring_simd<const LANES: usize>(
    haystack: &[u8],
    needle: &[u8],
    rare_idx: usize,
) -> Option<usize> {
    let m = needle.len();
    let n = haystack.len();
    if m == 0 {
        return Some(0);
    }
    if m > n {
        return None;
    }
    let first = Simd::<u8, LANES>::splat(needle[0]);

    if m == 1 {
        let mut i = 0;
        while i + LANES <= n {
            let block = Simd::<u8, LANES>::from_slice(&haystack[i..i + LANES]);
            let bits = block.simd_eq(first).to_bitmask();
            if bits != 0 {
                return Some(i + bits.trailing_zeros() as usize);
            }
            i += LANES;
        }
        return find_substring_std(&haystack[i..], needle, 0).map(|p| i + p);
    }

    debug_assert!(rare_idx >= 1 && rare_idx < m);
    let rare = Simd::<u8, LANES>::splat(needle[rare_idx]);
    let mut i = 0;
    // Full steps need both lane loads in bounds. Candidates whose needle runs past the
    // haystack end are rejected by the length check before verification.
    while i + rare_idx + LANES <= n {
        let first_block = Simd::<u8, LANES>::from_slice(&haystack[i..i + LANES]);
        let rare_block =
            Simd::<u8, LANES>::from_slice(&haystack[i + rare_idx..i + rare_idx + LANES]);
        let mut bits = (first_block.simd_eq(first) & rare_block.simd_eq(rare)).to_bitmask();
        while bits != 0 {
            let p = i + bits.trailing_zeros() as usize;
            if p + m <= n && &haystack[p..p + m] == needle {
                return Some(p);
            }
            bits &= bits - 1;
        }
        i += LANES;
    }
    find_substring_std(&haystack[i..], needle, rare_idx).map(|p| i + p)
}
