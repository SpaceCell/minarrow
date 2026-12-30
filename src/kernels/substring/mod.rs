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

//! # **Substring Search Kernels**
//!
//! Byte-level substring search for the string kernels, used by `contains_str` and
//! `contains_dict` in `kernels::string` to search a window's data buffer for one pattern.
//!
//! ## Structure
//! - `mod.rs`: rare-byte selection for the packed-pair prefilter, and the unit tests
//! - `dispatch.rs`: `find_substring`, which selects the SIMD or scalar kernel at compile time
//! - `simd.rs`: the `std::simd` packed-pair kernel, compiled with the `simd` feature
//! - `std.rs`: the scalar kernel, also used for the tail of the SIMD search
//!
//! ## Context
//! The search uses a packed-pair prefilter. Each candidate position is tested on two
//! needle bytes: the first byte, and a second byte at its own offset, chosen by
//! `rare_byte_index` as the byte least likely to occur in typical data. Positions that
//! pass both tests are verified with a slice comparison. With the `simd` feature, both
//! tests run across `W8` lanes of the haystack at a time and their masks are combined
//! before any verification.
//!
//! ## Details
//! - Single-byte needles are found with a lane comparison on that byte.
//! - An empty needle matches at position 0.
//! - Positions are byte offsets. For valid UTF-8 haystacks and needles, every match
//!   starts and ends on a character boundary.

pub mod dispatch;
#[cfg(feature = "simd")]
pub mod simd;
pub mod std;

/// Returns the expected frequency tier of a byte in typical text and numeric data.
///
/// Lower tiers are rarer:
/// - 3: space, `0`, `1` and the most frequent English lower-case letters, `e t a o i n s r h l`
/// - 2: the remaining lower-case letters and digits, and `.`, `,`, `-`, `/` and `:`
/// - 1: upper-case letters and the remaining printable ASCII punctuation
/// - 0: ASCII control bytes and all bytes from `0x80`, which only occur in multi-byte
///   UTF-8 characters
#[inline]
const fn byte_frequency_tier(b: u8) -> u8 {
    match b {
        b' ' | b'0' | b'1' | b'e' | b't' | b'a' | b'o' | b'i' | b'n' | b's' | b'r' | b'h'
        | b'l' => 3,
        b'a'..=b'z' | b'0'..=b'9' | b'.' | b',' | b'-' | b'/' | b':' => 2,
        b'!'..=b'~' => 1,
        _ => 0,
    }
}

/// Returns the needle offset of the second byte tested by the packed-pair prefilter.
///
/// The byte is chosen from offsets `1..needle.len()` as the one in the lowest
/// `byte_frequency_tier`. Ties go to the larger offset. Needles shorter than two bytes
/// return 0 and are searched on their first byte only.
pub fn rare_byte_index(needle: &[u8]) -> usize {
    let mut best = 0;
    let mut best_tier = u8::MAX;
    for (i, &b) in needle.iter().enumerate().skip(1) {
        let tier = byte_frequency_tier(b);
        if tier <= best_tier {
            best = i;
            best_tier = tier;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    include!(concat!(env!("OUT_DIR"), "/simd_lanes.rs"));

    use super::dispatch::find_substring;
    #[cfg(feature = "simd")]
    use super::simd::find_substring_simd;
    use super::std::find_substring_std;
    use super::{byte_frequency_tier, rare_byte_index};

    type SearchKernel = fn(&[u8], &[u8], usize) -> Option<usize>;

    /// The dispatched search, the scalar kernel and, under `simd`, the SIMD kernel at
    /// several lane widths.
    fn search_kernels() -> Vec<(&'static str, SearchKernel)> {
        let mut kernels: Vec<(&'static str, SearchKernel)> =
            vec![("dispatch", find_substring), ("std", find_substring_std)];
        #[cfg(feature = "simd")]
        kernels.extend([
            ("simd8", find_substring_simd::<8> as SearchKernel),
            ("simd16", find_substring_simd::<16>),
            ("simd32", find_substring_simd::<32>),
            ("simd64", find_substring_simd::<64>),
        ]);
        kernels
    }

    fn reference(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        if needle.is_empty() {
            return Some(0);
        }
        haystack.windows(needle.len()).position(|w| w == needle)
    }

    fn assert_kernels_match(haystack: &[u8], needle: &[u8]) {
        let rare_idx = rare_byte_index(needle);
        let expected = reference(haystack, needle);
        for (name, kernel) in search_kernels() {
            assert_eq!(
                kernel(haystack, needle, rare_idx),
                expected,
                "{name}: needle {:?} in haystack of length {}",
                String::from_utf8_lossy(needle),
                haystack.len()
            );
        }
    }

    #[test]
    fn rare_byte_rule() {
        assert!(byte_frequency_tier(b'e') > byte_frequency_tier(b'q'));
        assert!(byte_frequency_tier(b'q') > byte_frequency_tier(b'Q'));
        assert!(byte_frequency_tier(b'Q') > byte_frequency_tier(0xC3));
        assert_eq!(rare_byte_index(b""), 0);
        assert_eq!(rare_byte_index(b"x"), 0);
        // '3' is in tier 2 and '0' in tier 3.
        assert_eq!(rare_byte_index(b"203"), 2);
        // 'I' is upper case, and position 0 is never chosen.
        assert_eq!(rare_byte_index(b"Item"), 3);
        assert_eq!(rare_byte_index(b"aXe"), 1);
        // The multi-byte 'é' outranks ASCII letters.
        assert_eq!(rare_byte_index("caf\u{e9}s".as_bytes()), 4);
        // Ties go to the larger offset.
        assert_eq!(rare_byte_index(b"abcd"), 3);
    }

    #[test]
    fn empty_and_oversized_needles() {
        for (name, kernel) in search_kernels() {
            assert_eq!(kernel(b"", b"", 0), Some(0), "{name}");
            assert_eq!(kernel(b"abc", b"", 0), Some(0), "{name}");
            assert_eq!(kernel(b"", b"a", 0), None, "{name}");
            assert_eq!(kernel(b"ab", b"abc", 2), None, "{name}");
        }
    }

    #[test]
    fn lane_boundaries_and_tails() {
        let lane_widths = [W8, 8, 16, 32, 64];
        let needles: [&[u8]; 5] = [
            b"x",
            b"xy",
            b"203",
            b"Item-2034",
            "\u{e9}t\u{e9}".as_bytes(),
        ];
        for &lanes in &lane_widths {
            for &len in &[0, lanes - 1, lanes, lanes + 1, 3 * lanes + lanes / 2 + 1] {
                for needle in needles {
                    // Filler bytes share the needle's alphabet, without forming the needle.
                    let filler: Vec<u8> = (0..len).map(|i| b"0129ab"[i % 6]).collect();
                    assert_kernels_match(&filler, needle);
                    let final_lane_start = len - len % lanes.max(1);
                    let positions = [
                        0,
                        lanes - 1,
                        lanes,
                        final_lane_start + 1,
                        len.saturating_sub(needle.len()),
                    ];
                    for &pos in &positions {
                        if pos + needle.len() > len {
                            continue;
                        }
                        let mut haystack = filler.clone();
                        haystack[pos..pos + needle.len()].copy_from_slice(needle);
                        assert_kernels_match(&haystack, needle);
                        // A second occurrence later in the haystack does not change the result.
                        if pos + 2 * needle.len() <= len {
                            haystack[len - needle.len()..].copy_from_slice(needle);
                            assert_kernels_match(&haystack, needle);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn prefilter_candidates_without_match() {
        // Every third position passes both prefilter tests for "axb", and the slice
        // comparison rejects all of them except the inserted occurrence.
        assert_eq!(rare_byte_index(b"axb"), 2);
        let haystack: Vec<u8> = b"aab".iter().cycle().take(201).copied().collect();
        assert_kernels_match(&haystack, b"axb");
        let mut matched = haystack.clone();
        matched[150..153].copy_from_slice(b"axb");
        assert_kernels_match(&matched, b"axb");
    }

    #[test]
    fn matches_scalar_reference() {
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let alphabet = b"ab02 \xc3\xa9";
        for _ in 0..3_000 {
            let len = (next() % 300) as usize;
            let haystack: Vec<u8> = (0..len)
                .map(|_| alphabet[(next() % alphabet.len() as u64) as usize])
                .collect();
            let needle_len = 1 + (next() % 6) as usize;
            let needle: Vec<u8> = if len >= needle_len && next() % 2 == 0 {
                let start = (next() % (len - needle_len + 1) as u64) as usize;
                haystack[start..start + needle_len].to_vec()
            } else {
                (0..needle_len)
                    .map(|_| alphabet[(next() % alphabet.len() as u64) as usize])
                    .collect()
            };
            assert_kernels_match(&haystack, &needle);
        }
    }
}
