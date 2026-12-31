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

//! # **I128 Module** - *Compact 128-bit Integer Storage*
//!
//! Provides the `I128` type, which `Scalar` uses to store 128-bit decimal values inline.

use std::fmt::{Debug, Formatter, Result as FmtResult};

/// A 128-bit integer that aligns to 8 bytes.
///
/// An `i128` aligns to 16 bytes on most platforms, which would increase the size of
/// every `Scalar`, including those that store small values. `I128` avoids this, and
/// otherwise compares, hashes and prints like an `i128`.
///
/// Convert from an `i128` with `into()`, and read the value back through `get()`.
#[repr(C, packed(8))]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct I128(i128);

impl I128 {
    /// Returns the value as an `i128`.
    #[inline]
    pub const fn get(self) -> i128 {
        self.0
    }
}

impl From<i128> for I128 {
    #[inline]
    fn from(value: i128) -> Self {
        I128(value)
    }
}

impl Debug for I128 {
    #[inline]
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        Debug::fmt(&self.get(), f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::{DefaultHasher, Hash, Hasher};

    const VALUES: [i128; 7] = [i128::MIN, -(1 << 64), -1, 0, 1, 1 << 64, i128::MAX];

    fn hash_of<T: Hash>(value: T) -> u64 {
        let mut hasher = DefaultHasher::new();
        value.hash(&mut hasher);
        hasher.finish()
    }

    #[test]
    fn test_i128_behaves_like_the_primitive() {
        for a in VALUES {
            assert_eq!(I128::from(a).get(), a);
            assert_eq!(hash_of(I128::from(a)), hash_of(a));
            assert_eq!(format!("{:?}", I128::from(a)), format!("{a:?}"));
            assert_eq!(format!("{:>45?}", I128::from(a)), format!("{a:>45?}"));
            for b in VALUES {
                assert_eq!(I128::from(a) == I128::from(b), a == b);
                assert_eq!(I128::from(a).cmp(&I128::from(b)), a.cmp(&b));
                assert_eq!(I128::from(a).partial_cmp(&I128::from(b)), a.partial_cmp(&b));
            }
        }
    }

    #[test]
    fn test_i128_size_and_alignment() {
        assert_eq!((size_of::<I128>(), align_of::<I128>()), (16, 8));
    }
}
