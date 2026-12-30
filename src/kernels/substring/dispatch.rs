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

//! # **Substring Search Dispatch**
//!
//! Selects the SIMD or scalar substring search kernel at compile time, based on the
//! `simd` feature.

include!(concat!(env!("OUT_DIR"), "/simd_lanes.rs"));

#[cfg(feature = "simd")]
use crate::kernels::substring::simd::find_substring_simd;
#[cfg(not(feature = "simd"))]
use crate::kernels::substring::std::find_substring_std;

/// Returns the byte position of the first occurrence of `needle` in `haystack`.
///
/// `rare_idx` is the needle offset of the second prefilter byte, as returned by
/// `rare_byte_index`. Computing it once per needle allows repeated searches for the
/// same needle to reuse it.
///
/// ## Behaviour
/// - An empty needle matches at position 0.
/// - Needles longer than the haystack produce `None`.
/// - With the `simd` feature, the search runs over `W8` lanes, and otherwise over
///   single bytes.
#[inline(always)]
pub fn find_substring(haystack: &[u8], needle: &[u8], rare_idx: usize) -> Option<usize> {
    #[cfg(feature = "simd")]
    {
        find_substring_simd::<W8>(haystack, needle, rare_idx)
    }
    #[cfg(not(feature = "simd"))]
    {
        find_substring_std(haystack, needle, rare_idx)
    }
}
