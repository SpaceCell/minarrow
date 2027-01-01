// Copyright 2025-2027 Peter G. Bower. All Rights Reserved.

//! # String hash
//!
//! Seeded hash of a string, for `Dictionary` and `Cube`.
//!
//! The result depends only on the text, the seeds and the byte order of the
//! processor. It is the same for every compiler, target feature and release, which
//! allows programs to share a dictionary or a cube.
//!
//! Adapted from `ahash` 0.8.12: the non-AES version in `src/fallback_hash.rs` and
//! `src/operations.rs`, with the steps of its `AHasherStr`, which hashes a single
//! string. Copyright (c) 2018 Tom Kaitchuck, used under the Apache License,
//! Version 2.0.

#[cfg(feature = "shared_dict")]
use std::hash::{BuildHasher, RandomState as StdRandomState};

/// Seeds of the string hash.
#[repr(C)]
pub(super) struct RandomState {
    k0: u64,
    k1: u64,
    k2: u64,
    k3: u64,
}

const _: () = assert!(size_of::<RandomState>() == 32);

impl RandomState {
    /// Fixed seeds, for hashes that must be the same in every program.
    ///
    /// The values are the first 256 bits of the fractional part of pi.
    #[cfg(feature = "cube")]
    pub(super) const FIXED: Self = Self::with_seeds([
        0x243f_6a88_85a3_08d3,
        0x1319_8a2e_0370_7344,
        0xa409_3822_299f_31d0,
        0x082e_fa98_ec4e_6c89,
    ]);

    /// Creates a state with random seeds, from the same source as the standard
    /// library's hash maps.
    #[cfg(feature = "shared_dict")]
    pub(super) fn new() -> Self {
        let random = StdRandomState::new();
        Self::with_seeds([0u64, 1, 2, 3].map(|i| random.hash_one(i)))
    }

    /// Creates a state with the given seeds.
    pub(super) const fn with_seeds([k0, k1, k2, k3]: [u64; 4]) -> Self {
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

#[cfg(all(test, feature = "fast_hash", feature = "simd", any(miri, not(target_feature = "aes"))))]
mod tests {
    use super::RandomState;

    // `ahash` selects its AES algorithm when the target has AES. It uses the steps
    // for a single string when it is built with a nightly compiler, for a `String`
    // passed by value.
    #[test]
    fn hash_matches_the_ahash_crate() {
        // `RandomState::with_seeds` combines its arguments with these constants.
        const PI2: [u64; 4] = [
            0x4528_21e6_38d0_1377,
            0xbe54_66cf_34e9_0c6c,
            0xc0ac_29b7_c97c_50dd,
            0x3f84_d5b5_b547_0917,
        ];
        let text: String = (0..200u8).map(|i| (b' ' + i % 95) as char).collect();
        for seeds in [[0; 4], [1, 2, 3, 4], [u64::MAX, 0, 0x0123_4567_89ab_cdef, 5]] {
            let [k0, k1, k2, k3] = seeds;
            let expected = ahash::RandomState::with_seeds(
                k0 ^ PI2[0],
                k1 ^ PI2[1],
                k2 ^ PI2[2],
                k3 ^ PI2[3],
            );
            for len in 0..=text.len() {
                let hash = RandomState::with_seeds(seeds).hash_one(&text[..len]);
                assert_eq!(hash, expected.hash_one(text[..len].to_owned()), "length {len}");
            }
        }
    }
}

#[cfg(all(test, feature = "cube", target_endian = "little"))]
mod fixed_tests {
    use super::RandomState;

    // Protects the hash in the layout of `Cube` against accidental changes.
    #[test]
    fn fixed_hashes_do_not_change() {
        for (name, hash) in [
            ("", 0xc1e8_b2c2_d2b5_2d32),
            ("price", 0x1cab_d2d5_30e8_b202),
            ("café", 0xa433_78d6_6764_9f45),
            ("2027-01-01", 0xf831_ed86_8b94_6af0),
            ("a name that is longer than sixteen bytes", 0x4e9f_ea80_05fb_270a),
        ] {
            assert_eq!(RandomState::FIXED.hash_one(name), hash, "{name}");
        }
    }
}
