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

//! Basic string operations for arithmetic module

use crate::enums::error::KernelError;
use crate::kernels::bitmask::merge_bitmasks_to_new;
use crate::traits::type_unions::Integer;
use crate::{MaskedArray, StringArray, Vec64};
use num_traits::NumCast;

/// Generic string concatenation for both String32 and String64 arrays
///
/// Rows are null when either input is null.
pub fn apply_str_str<T: Integer>(
    lhs: &std::sync::Arc<StringArray<T>>,
    rhs: &std::sync::Arc<StringArray<T>>,
) -> Result<StringArray<T>, KernelError> {
    if lhs.len() != rhs.len() {
        return Err(KernelError::LengthMismatch(format!(
            "String concatenation length mismatch: {} vs {}",
            lhs.len(),
            rhs.len()
        )));
    }

    let mut result_data = Vec64::new();
    let mut result_offsets = Vec64::with_capacity(lhs.len() + 1);
    result_offsets.push(NumCast::from(0).unwrap());

    for i in 0..lhs.len() {
        // Add both strings to result data, unless either is null
        if let (Some(left_str), Some(right_str)) = (lhs.get_str(i), rhs.get_str(i)) {
            result_data.extend_from_slice(left_str.as_bytes());
            result_data.extend_from_slice(right_str.as_bytes());
        }
        result_offsets.push(T::try_from_usize(result_data.len())?);
    }

    let null_mask = merge_bitmasks_to_new(
        lhs.null_mask().map(|m| (m, 0, lhs.len())),
        rhs.null_mask().map(|m| (m, 0, rhs.len())),
    );
    Ok(StringArray::from_parts(result_offsets, result_data, null_mask))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{arr_str32, arr_str32_opt};

    #[test]
    fn null_in_either_input_is_null() {
        let lhs = arr_str32_opt!(Some("a"), None::<&str>, Some("c"), None::<&str>).str().str32();
        let rhs = arr_str32_opt!(Some("x"), Some("y"), None::<&str>, None::<&str>).str().str32();
        let joined = apply_str_str(&lhs, &rhs).unwrap();
        let expected = arr_str32_opt!(Some("ax"), None::<&str>, None::<&str>, None::<&str>);
        assert_eq!(joined, *expected.str().str32());
        assert_eq!(joined.null_count(), 3);
    }

    #[test]
    fn null_in_one_input_only() {
        let nulls = arr_str32_opt!(Some("a"), None::<&str>).str().str32();
        let full = arr_str32!("x", "y").str().str32();
        for (lhs, rhs, first) in [(&nulls, &full, "ax"), (&full, &nulls, "xa")] {
            let joined = apply_str_str(lhs, rhs).unwrap();
            assert_eq!(joined.get_str(0), Some(first));
            assert_eq!(joined.get_str(1), None);
        }
    }

    #[test]
    fn inputs_without_nulls_have_no_null_mask() {
        let lhs = arr_str32!("a", "", "東").str().str32();
        let rhs = arr_str32!("x", "", "京").str().str32();
        let joined = apply_str_str(&lhs, &rhs).unwrap();
        assert_eq!(joined, *arr_str32!("ax", "", "東京").str().str32());
        assert!(joined.null_mask().is_none());
    }

    #[test]
    fn different_lengths_return_an_error() {
        let lhs = arr_str32!("a", "b").str().str32();
        let rhs = arr_str32!("x", "y", "z").str().str32();
        assert!(matches!(apply_str_str(&lhs, &rhs), Err(KernelError::LengthMismatch(_))));
    }

    #[test]
    fn text_beyond_the_offset_type_returns_an_error() {
        let text = "a".repeat(100);
        let array = std::sync::Arc::new(StringArray::<u8>::from_slice(&[text.as_str(), text.as_str()]));
        assert!(apply_str_str(&array, &array).is_err());
    }
}
