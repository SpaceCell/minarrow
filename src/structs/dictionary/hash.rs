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

//! # String hash
//!
//! Seeded hash of a dictionary string.
//!
//! The result depends only on the text, the seeds and the byte order of the
//! processor.
//!
//! ## Changes
//! - Only the version without AES instructions is included.
//! - Strings are always hashed with the steps of `AHasherStr`.
//! - The seeds come from the standard library.
//!
//! Adapted from `ahash` 0.8.12, `src/fallback_hash.rs` and `src/operations.rs`.
//! Copyright (c) 2018 Tom Kaitchuck, used under the Apache License, Version 2.0.

use std::hash::{BuildHasher, RandomState as StdRandomState};
use std::mem::offset_of;

/// Seeds of the string hash.
#[repr(C)]
pub(super) struct RandomState {
    k0: u64,
    k1: u64,
    k2: u64,
    k3: u64,
}

// Compile-time checks for the C-ABI compatible layout.
const _: () = {
    assert!(size_of::<RandomState>() == 32);
    assert!(offset_of!(RandomState, k0) == 0);
    assert!(offset_of!(RandomState, k1) == 8);
    assert!(offset_of!(RandomState, k2) == 16);
    assert!(offset_of!(RandomState, k3) == 24);
};

impl RandomState {
    /// Creates a state with random seeds, from the same source as the standard
    /// library's hash maps.
    pub(super) fn new() -> Self {
        let random = StdRandomState::new();
        let [k0, k1, k2, k3] = [0u64, 1, 2, 3].map(|i| random.hash_one(i));
        Self { k0, k1, k2, k3 }
    }

    /// Calculates the hash of a string.
    #[inline(always)]
    pub(super) fn hash_one(&self, s: &str) -> u64 {
        let mut hasher = AHasher {
            buffer: self.k1,
            pad: self.k0,
            extra_keys: [self.k2, self.k3],
        };
        hasher.write_str(s.as_bytes());
        hasher.finish()
    }
}

const ROT: u32 = 23; //17

///This constant comes from Kunth's prng (Empirically it works better than those from splitmix32).
const MULTIPLE: u64 = 6364136223846793005;

#[inline(always)]
const fn folded_multiply(s: u64, by: u64) -> u64 {
    let result = (s as u128).wrapping_mul(by as u128);
    ((result & 0xffff_ffff_ffff_ffff) as u64) ^ ((result >> 64) as u64)
}

/// Reads 8 bytes from position `at`.
#[inline(always)]
fn read_u64(data: &[u8], at: usize) -> u64 {
    u64::from_ne_bytes(data[at..at + 8].try_into().unwrap())
}

/// Reads 4 bytes from position `at`.
#[inline(always)]
fn read_u32(data: &[u8], at: usize) -> u32 {
    u32::from_ne_bytes(data[at..at + 4].try_into().unwrap())
}

/// Given a small (less than 8 byte slice) returns the same data stored in two u32s.
/// (order of and non-duplication of bytes is NOT guaranteed)
#[inline(always)]
fn read_small(data: &[u8]) -> [u64; 2] {
    debug_assert!(data.len() <= 8);
    if data.len() >= 2 {
        if data.len() >= 4 {
            //len 4-8
            [read_u32(data, 0) as u64, read_u32(data, data.len() - 4) as u64]
        } else {
            //len 2-3
            [
                u16::from_ne_bytes([data[0], data[1]]) as u64,
                data[data.len() - 1] as u64,
            ]
        }
    } else if !data.is_empty() {
        [data[0] as u64, data[0] as u64]
    } else {
        [0, 0]
    }
}

/// State of the hash while it reads a string.
struct AHasher {
    buffer: u64,
    pad: u64,
    extra_keys: [u64; 2],
}

impl AHasher {
    /// This function performs an update using a "folded multiply".
    /// It takes in 128 bits of data. Both halves must be masked.
    ///
    /// This makes it impossible for an attacker to place a single bit difference between
    /// two blocks so as to cancel each other.
    ///
    /// However this is not sufficient. to prevent (a,b) from hashing the same as (b,a) the buffer itself must
    /// be updated between calls in a way that does not commute. To achieve this XOR and Rotate are used.
    /// Add followed by xor is not the same as xor followed by add, and rotate ensures that the same out bits
    /// can't be changed by the same set of input bits. To cancel this sequence with subsequent input would require
    /// knowing the keys.
    #[inline(always)]
    fn large_update(&mut self, block: [u64; 2]) {
        let combined = folded_multiply(block[0] ^ self.extra_keys[0], block[1] ^ self.extra_keys[1]);
        self.buffer = (self.buffer.wrapping_add(self.pad) ^ combined).rotate_left(ROT);
    }

    /// Reads a string of more than 8 bytes.
    #[inline]
    fn write(&mut self, input: &[u8]) {
        let mut data = input;
        let length = data.len() as u64;
        //Needs to be an add rather than an xor because otherwise it could be canceled with carefully formed input.
        self.buffer = self.buffer.wrapping_add(length).wrapping_mul(MULTIPLE);
        if data.len() > 16 {
            let tail = data.len() - 16;
            self.large_update([read_u64(data, tail), read_u64(data, tail + 8)]);
            while data.len() > 16 {
                let (block, rest) = data.split_at(16);
                self.large_update([read_u64(block, 0), read_u64(block, 8)]);
                data = rest;
            }
        } else {
            self.large_update([read_u64(data, 0), read_u64(data, data.len() - 8)]);
        }
    }

    /// Reads a string, which is the only input to the hash.
    #[inline]
    fn write_str(&mut self, bytes: &[u8]) {
        if bytes.len() > 8 {
            self.write(bytes)
        } else {
            let value = read_small(bytes);
            self.buffer = folded_multiply(value[0] ^ self.buffer, value[1] ^ self.extra_keys[1]);
            self.pad = self.pad.wrapping_add(bytes.len() as u64);
        }
    }

    #[inline]
    fn finish(&self) -> u64 {
        let rot = (self.buffer & 63) as u32;
        folded_multiply(self.buffer, self.pad).rotate_left(rot)
    }
}

#[cfg(test)]
mod tests {
    use super::RandomState;

    fn hash(seeds: [u64; 4], s: &str) -> u64 {
        let [k0, k1, k2, k3] = seeds;
        RandomState { k0, k1, k2, k3 }.hash_one(s)
    }

    // The expected values come from `ahash` 0.8.12, built without AES instructions.
    #[cfg(target_endian = "little")]
    #[test]
    fn hash_matches_the_ahash_crate() {
        let text = "The quick brown fox jumps over the lazy dog";
        let expected: [(usize, u64); 15] = [
            (0, 0xffffffffffffffff),
            (1, 0xb9f12f9650cea505),
            (2, 0xa1488aacd2101223),
            (3, 0x376adaaeb7bfb6ae),
            (4, 0x2806acf8c568fa00),
            (7, 0xb2d88df469e446de),
            (8, 0x289743d2fac2ec7e),
            (9, 0x24d0baf441dd5562),
            (15, 0x85f848671f769155),
            (16, 0xfd5446e4a9b1bdf3),
            (17, 0xf80c182742a99a83),
            (31, 0x6f983d99f351c398),
            (32, 0xc8a9b95e2ed29679),
            (33, 0x13141c01a4587b7a),
            (43, 0x2ab6f414fcc80906),
        ];
        for (len, hash) in expected {
            let seeds = [0x0123_4567_89ab_cdef, 2, 3, u64::MAX];
            assert_eq!(self::hash(seeds, &text[..len]), hash, "length {len}");
        }
    }

    #[test]
    fn hash_depends_on_the_text_and_every_seed() {
        for s in ["", "a", "ab", "abcd", "abcdefgh", "abcdefghi", "a string of more than 16 bytes"] {
            let seeds = [1, 2, 3, 4];
            assert_eq!(hash(seeds, s), hash(seeds, s));
            assert_ne!(hash(seeds, s), hash(seeds, &format!("{s}!")));
            for i in 0..4 {
                let mut other = seeds;
                other[i] = 99;
                // The third seed is only used for text of more than 8 bytes.
                assert_eq!(hash(seeds, s) == hash(other, s), i == 2 && s.len() <= 8, "{s} {i}");
            }
        }
    }
}
