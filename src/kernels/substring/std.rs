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

//! # **Scalar Substring Search Kernel**
//!
//! Scalar implementation of the packed-pair substring search. Used when the `simd`
//! feature is disabled, and for the final partial lane of the SIMD search.

/// Returns the byte position of the first occurrence of `needle` in `haystack`.
///
/// Each position is tested on the needle's first byte and on the byte at `rare_idx`,
/// and positions that pass both are verified with a slice comparison. Single-byte
/// needles are tested on their one byte, and an empty needle matches at position 0.
#[inline]
pub fn find_substring_std(haystack: &[u8], needle: &[u8], rare_idx: usize) -> Option<usize> {
    let m = needle.len();
    let n = haystack.len();
    if m == 0 {
        return Some(0);
    }
    if m > n {
        return None;
    }
    let first = needle[0];
    if m == 1 {
        return haystack.iter().position(|&b| b == first);
    }
    debug_assert!(rare_idx >= 1 && rare_idx < m);
    let rare = needle[rare_idx];
    (0..=n - m).find(|&p| {
        haystack[p] == first && haystack[p + rare_idx] == rare && &haystack[p..p + m] == needle
    })
}
