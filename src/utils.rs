// Copyright 2025 Peter Garfield Bower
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

//! # **Utilities** - *Internal Helper Utilities*
//!
//! A small collection of internal utilities that support validation, parsing, and text conversion
//! elsewhere within the crate.

#[cfg(feature = "fast_hash")]
use ahash::AHashSet as HashSet;
#[cfg(not(feature = "fast_hash"))]
use std::collections::HashSet;
use std::simd::{Mask, MaskElement};
use std::{fmt::Display, sync::Arc};

use crate::enums::error::KernelError;
#[cfg(feature = "chunked")]
use crate::enums::error::MinarrowError;
#[cfg(feature = "chunked")]
use crate::structs::field_array::create_field_for_array;
use crate::traits::masked_array::MaskedArray;
#[cfg(feature = "chunked")]
use crate::{Array, FieldArray, SuperArray};
use crate::{
    Bitmask, CategoricalArray, Float, FloatArray, Integer, IntegerArray, StringArray, TextArray,
};

#[inline(always)]
pub fn validate_null_mask_len(data_len: usize, null_mask: &Option<Bitmask>) {
    if let Some(mask) = null_mask {
        #[cfg(feature = "lbuffer")]
        if mask.is_lbuffer_backed() {
            return;
        }
        assert_eq!(
            mask.len(),
            data_len,
            "Validation Error: Null mask length ({}) does not match data length ({})",
            mask.len(),
            data_len
        );
    }
}

/// Parses a string into a timestamp in milliseconds since the Unix epoch.
/// Returns `Some(i64)` on success, or `None` if the string could not be parsed.
///
/// Attempts common ISO8601/RFC3339 and custom date/time formats if the `time`
/// feature is enabled.
pub fn parse_datetime_str(s: &str) -> Option<i64> {
    // Empty string is always None/null
    if s.is_empty() {
        return None;
    }

    #[cfg(feature = "datetime_ops")]
    {
        use std::sync::LazyLock;
        use time::{
            Date, OffsetDateTime, PrimitiveDateTime, Time,
            format_description::{
                self, BorrowedFormatItem,
                well_known::{Iso8601, Rfc3339},
            },
        };

        // The format descriptions are parsed on first use.
        static DATE_TIME_FORMAT: LazyLock<Vec<BorrowedFormatItem<'static>>> = LazyLock::new(|| {
            format_description::parse_borrowed::<1>("[year]-[month]-[day] [hour]:[minute]:[second]")
                .expect("the date-time format description is valid")
        });
        static DATE_FORMAT: LazyLock<Vec<BorrowedFormatItem<'static>>> = LazyLock::new(|| {
            format_description::parse_borrowed::<1>("[year]-[month]-[day]")
                .expect("the date format description is valid")
        });
        static TIME_FORMAT: LazyLock<Vec<BorrowedFormatItem<'static>>> = LazyLock::new(|| {
            format_description::parse_borrowed::<1>("[hour]:[minute]:[second]")
                .expect("the time format description is valid")
        });

        // Try to parse as RFC3339/ISO8601 string (with timezone)
        if let Ok(dt) = OffsetDateTime::parse(s, &Rfc3339) {
            return Some(dt.unix_timestamp() * 1_000 + (dt.nanosecond() / 1_000_000) as i64);
        }

        // Try ISO8601 format
        if let Ok(dt) = OffsetDateTime::parse(s, &Iso8601::DEFAULT) {
            return Some(dt.unix_timestamp() * 1_000 + (dt.nanosecond() / 1_000_000) as i64);
        }

        // Try parsing as full date-time (no timezone) "%Y-%m-%d %H:%M:%S"
        if let Ok(dt) = PrimitiveDateTime::parse(s, DATE_TIME_FORMAT.as_slice()) {
            let dt_utc = dt.assume_utc();
            return Some(
                dt_utc.unix_timestamp() * 1_000 + (dt_utc.nanosecond() / 1_000_000) as i64,
            );
        }

        // Try parsing as date only "%Y-%m-%d"
        if let Ok(date) = Date::parse(s, DATE_FORMAT.as_slice()) {
            if let Ok(dt) = date.with_hms(0, 0, 0) {
                let dt_utc = dt.assume_utc();
                return Some(dt_utc.unix_timestamp() * 1_000);
            }
        }

        // Try parsing as time only "%H:%M:%S", on 1970-01-01. The fixed date
        // gives the same result on every run, independent of the clock.
        if let Ok(time) = Time::parse(s, TIME_FORMAT.as_slice()) {
            let dt_utc = OffsetDateTime::UNIX_EPOCH.replace_time(time);
            return Some(
                dt_utc.unix_timestamp() * 1_000 + (dt_utc.nanosecond() / 1_000_000) as i64,
            );
        }
    }

    // Fallback: parse as i64 integer (milliseconds since epoch)
    if let Ok(ms) = s.parse::<i64>() {
        return Some(ms);
    }

    None
}

/// Converts an integer array to a String32 TextArray, preserving nulls.
pub fn int_to_text_array<T: Display + Integer>(arr: &Arc<IntegerArray<T>>) -> TextArray {
    let mut strings: Vec<String> = Vec::with_capacity(arr.len());
    for i in 0..arr.len() {
        if arr.is_null(i) {
            strings.push(String::new()); // This "" keeps the correct length
        } else {
            strings.push(format!("{}", arr.data[i]));
        }
    }
    let refs: Vec<&str> = strings.iter().map(String::as_str).collect();
    let string_array = StringArray::<u32>::from_vec(refs, arr.null_mask.clone());
    TextArray::String32(Arc::new(string_array))
}

/// Converts a float array to a String32 TextArray, preserving nulls.
pub fn float_to_text_array<T: Display + Float>(arr: &Arc<FloatArray<T>>) -> TextArray {
    let mut strings: Vec<String> = Vec::with_capacity(arr.len());
    for i in 0..arr.len() {
        if arr.is_null(i) {
            strings.push(String::new()); // This "" keeps the correct length
        } else {
            strings.push(format!("{}", arr.data[i]));
        }
    }
    let refs: Vec<&str> = strings.iter().map(String::as_str).collect();
    let string_array = StringArray::<u32>::from_vec(refs, arr.null_mask.clone());
    TextArray::String32(Arc::new(string_array))
}

/// Validates that two lengths are equal for binary kernel operations.
///
/// Critical validation function ensuring input arrays have matching lengths before performing
/// binary operations like comparisons, arithmetic, or logical operations. Prevents undefined
/// behaviour and provides clear error diagnostics when length mismatches occur.
///
/// # Parameters
/// - `label`: Descriptive context label for error reporting (e.g., "compare numeric")
/// - `a`: Length of the first input array or data structure
/// - `b`: Length of the second input array or data structure
///
/// # Returns
/// `Ok(())` if lengths are equal, otherwise `KernelError::LengthMismatch` with diagnostic details.
#[inline(always)]
pub fn confirm_equal_len(label: &str, a: usize, b: usize) -> Result<(), KernelError> {
    if a != b {
        return Err(KernelError::LengthMismatch(format!(
            "{}: length mismatch (lhs: {}, rhs: {})",
            label, a, b
        )));
    }
    Ok(())
}

/// Round `byte_count` up to the next 64-byte boundary.
///
/// Useful for pre-calculating buffer sizes that must honour SIMD or
/// Arena alignment requirements.
#[inline(always)]
pub fn align64(byte_count: usize) -> usize {
    (byte_count + 63) & !63
}

/// SIMD Alignment check. Returns true if the slice is properly
/// 64-byte aligned for SIMD operations, false otherwise.
#[inline(always)]
pub fn is_simd_aligned<T>(slice: &[T]) -> bool {
    if slice.is_empty() {
        true
    } else {
        (slice.as_ptr() as usize) % 64 == 0
    }
}

/// Creates a SIMD mask from a bitmask window for vectorised conditional operations.
///
/// Converts a contiguous section of a bitmask into a SIMD mask.
/// The resulting mask can be used to selectively enable/disable SIMD lanes during
/// computation, providing efficient support for sparse or conditional operations.
///
/// # Type Parameters
/// - `T`: Mask element type implementing `MaskElement` (typically i8, i16, i32, or i64)
/// - `N`: Number of SIMD lanes, must match the SIMD vector width for the target operation
///
/// # Parameters
/// - `mask`: Source bitmask containing null mask information
/// - `offset`: Starting bit offset within the bitmask
/// - `len`: Maximum number of bits to consider (bounds checking)
///
/// # Returns
/// A `Mask<T, N>` where each lane corresponds to the null mask bit of the corresponding input element.
/// Lanes beyond `len` or beyond the end of the bitmask are set to false for safety.
///
/// # Usage Example
/// ```rust,ignore
/// use simd_kernels::utils::simd_mask;
///
/// // Create 8-lane mask for conditional SIMD operations  
/// let mask: Mask<i32, 8> = simd_mask(&bitmask, 0, 64);
/// let result = simd_vector.select(mask, default_vector);
/// ```
#[inline(always)]
pub fn simd_mask<T: MaskElement, const N: usize>(
    mask: &Bitmask,
    offset: usize,
    len: usize,
) -> Mask<T, N>
where
{
    // Extract the packed bits covering this SIMD chunk from the bitmask.
    // The bitmask is LSB-ordered which matches Mask::from_bitmask convention.
    let word_idx = offset / 64;
    let bit_shift = offset % 64;
    let straddles = bit_shift + N > 64;
    // Use whole words when every word that the chunk covers is within the mask
    let raw = if (offset + N - 1) | 63 < mask.len() {
        // SAFETY: the words read are within the mask. The loads are unaligned
        // because borrowed masks can start at any byte address.
        unsafe {
            let ptr = mask.bits.as_ptr().cast::<u64>().add(word_idx);
            let raw = u64::from_le(ptr.read_unaligned()) >> bit_shift;
            // If the chunk straddles a word boundary, pull in bits from the next word
            if straddles {
                raw | (u64::from_le(ptr.add(1).read_unaligned()) << (64 - bit_shift))
            } else {
                raw
            }
        }
    } else if N <= 8 && offset % 8 + N <= 8 && offset < mask.len() {
        // SAFETY: the chunk lies within one byte, which belongs to the mask.
        (unsafe { mask.get_unchecked_byte(offset / 8) } >> (offset % 8)) as u64
    } else {
        load_final_mask_bits(mask, offset, N)
    };

    // Zero out lanes that are beyond the array length
    let remaining = if offset < len { len - offset } else { 0 };
    let raw = if remaining < N && remaining < 64 {
        raw & ((1u64 << remaining) - 1)
    } else {
        raw
    };

    Mask::from_bitmask(raw)
}

/// Writes a SIMD mask's packed bits directly into the output bitmask at the given offset.
/// This is the write-side complement to `simd_mask`, avoiding per-lane `set_unchecked` calls.
/// Lanes beyond the end of the bitmask are not written.
#[inline(always)]
pub fn write_simd_mask_bits<T: MaskElement, const N: usize>(
    out_mask: &mut Bitmask,
    offset: usize,
    m: Mask<T, N>,
) {
    let mbits = m.to_bitmask();
    let word_idx = offset / 64;
    let bit_shift = offset % 64;
    let straddles = bit_shift + N > 64;
    let lane_mask = if N >= 64 { !0u64 } else { (1u64 << N) - 1 };

    // Use whole words when every word that the chunk covers is within the mask
    if (offset + N - 1) | 63 < out_mask.len() {
        // SAFETY: the words written are within the mask. The access is unaligned
        // because borrowed masks can start at any byte address.
        unsafe {
            // Read-modify-write the target word
            let ptr = out_mask.bits.as_mut_ptr().cast::<u64>().add(word_idx);
            let existing = u64::from_le(ptr.read_unaligned());
            // Clear the N bits at bit_shift, then OR in the new bits
            let cleared = existing & !(lane_mask << bit_shift);
            ptr.write_unaligned((cleared | (mbits << bit_shift)).to_le());

            // If the chunk straddles a word boundary, write the overflow to the next word
            if straddles {
                let written = 64 - bit_shift;
                let next = ptr.add(1);
                let cleared_next = u64::from_le(next.read_unaligned()) & !(lane_mask >> written);
                next.write_unaligned((cleared_next | (mbits >> written)).to_le());
            }
        }
    } else if N <= 8 && offset % 8 + N <= 8 && offset < out_mask.len() {
        // SAFETY: the chunk lies within one byte, which belongs to the mask.
        let byte = unsafe { out_mask.bits.get_unchecked_mut(offset / 8) };
        *byte = (*byte & !((lane_mask as u8) << (offset % 8))) | ((mbits as u8) << (offset % 8));
    } else {
        write_final_mask_bits(out_mask, offset, N, mbits);
    }
}

/// Loads up to `n_bits` (at most 64) starting at bit `offset`, for chunks that
/// reach the final partial word of a bitmask.
///
/// Only bytes that belong to the mask are read, and bits past them are zero.
#[cold]
#[inline(never)]
fn load_final_mask_bits(mask: &Bitmask, offset: usize, n_bits: usize) -> u64 {
    let first = offset / 8;
    let end = ((offset + n_bits + 7) / 8).min((mask.len() + 7) / 8);
    let mut bits = 0u128;
    for byte_idx in first..end {
        // SAFETY: byte_idx is below the number of bytes the mask occupies.
        let byte = unsafe { mask.get_unchecked_byte(byte_idx) };
        bits |= (byte as u128) << ((byte_idx - first) * 8);
    }
    (bits >> (offset % 8)) as u64
}

/// Writes the low `n_bits` (at most 64) of `bits` starting at bit `offset`, for
/// chunks that reach the final partial word of a bitmask.
///
/// Only bytes that belong to the mask are written.
#[cold]
#[inline(never)]
fn write_final_mask_bits(out_mask: &mut Bitmask, offset: usize, n_bits: usize, bits: u64) {
    let first = offset / 8;
    let end = ((offset + n_bits + 7) / 8).min((out_mask.len() + 7) / 8);
    let clear = ((1u128 << n_bits) - 1) << (offset % 8);
    let bits = (bits as u128) << (offset % 8);
    for byte_idx in first..end {
        let shift = (byte_idx - first) * 8;
        // SAFETY: byte_idx is below the number of bytes the mask occupies.
        let byte = unsafe { out_mask.bits.get_unchecked_mut(byte_idx) };
        *byte = (*byte & !((clear >> shift) as u8)) | (bits >> shift) as u8;
    }
}

/// Confirms that a null mask covers every row of the data.
///
/// Kernels call this before reading or writing masks without bounds checks.
/// Masks longer than the data are valid.
///
/// # Returns
/// `Ok(())` if the mask is absent or has at least `data_len` bits, otherwise
/// `KernelError::LengthMismatch`.
#[inline(always)]
pub fn confirm_mask_covers(
    label: &str,
    data_len: usize,
    mask: Option<&Bitmask>,
) -> Result<(), KernelError> {
    if let Some(m) = mask
        && m.len() < data_len
    {
        return Err(KernelError::LengthMismatch(format!(
            "{}: null mask is shorter than the data (mask: {}, data: {})",
            label,
            m.len(),
            data_len
        )));
    }
    Ok(())
}

/// Checks the mask capacity is large enough
/// Used so we can avoid bounds checks in the hot loop
#[inline(always)]
pub fn confirm_mask_capacity(cmp_len: usize, mask: Option<&Bitmask>) -> Result<(), KernelError> {
    if let Some(m) = mask {
        confirm_capacity("mask (Bitmask)", m.capacity(), cmp_len)?;
    }
    Ok(())
}

/// Validates that actual capacity matches expected capacity for kernel operations.
///
/// Validation function used throughout the kernel library to ensure data structure
/// capacities are correct before performing operations. Prevents buffer overruns and ensures
/// memory safety by catching capacity mismatches early with descriptive error messages.
///
/// # Parameters
/// - `label`: Descriptive label for the validation context (used in error messages)
/// - `actual`: The actual capacity of the data structure being validated
/// - `expected`: The expected capacity required for the operation
///
/// # Returns
/// `Ok(())` if capacities match, otherwise `KernelError::InvalidArguments` with detailed message.
///
/// # Error Conditions
/// Returns `KernelError::InvalidArguments` when `actual != expected`, providing a clear
/// error message indicating the mismatch and context.
#[inline(always)]
pub fn confirm_capacity(label: &str, actual: usize, expected: usize) -> Result<(), KernelError> {
    if actual != expected {
        return Err(KernelError::InvalidArguments(format!(
            "{}: capacity mismatch (expected {}, got {})",
            label, expected, actual
        )));
    }
    Ok(())
}

/// Estimate cardinality ratio on a sample from a CategoricalArray.
/// Used to quickly figure out the optimal strategy when comparing
/// StringArray and CategoricalArrays.
#[inline(always)]
pub fn estimate_categorical_cardinality(cat: &CategoricalArray<u32>, sample_size: usize) -> f64 {
    let len = cat.data.len();
    if len == 0 {
        return 0.0;
    }
    let mut seen = HashSet::with_capacity(sample_size.min(len));
    let step = (len / sample_size.max(1)).max(1);
    for i in (0..len).step_by(step) {
        let s = unsafe { cat.get_str_unchecked(i) };
        seen.insert(s);
        if seen.len() >= sample_size {
            break;
        }
    }
    (seen.len() as f64) / (sample_size.min(len) as f64)
}

/// Estimate cardinality ratio on a sample from a StringArray.
/// Used to quickly figure out the optimal strategy when comparing
/// StringArray and CategoricalArrays.
#[inline(always)]
pub fn estimate_string_cardinality<T: Integer>(arr: &StringArray<T>, sample_size: usize) -> f64 {
    let len = arr.len();
    if len == 0 {
        return 0.0;
    }
    let mut seen = HashSet::with_capacity(sample_size.min(len));
    let step = (len / sample_size.max(1)).max(1);
    for i in (0..len).step_by(step) {
        let s = unsafe { arr.get_str_unchecked(i) };
        seen.insert(s);
        if seen.len() >= sample_size {
            break;
        }
    }
    (seen.len() as f64) / (sample_size.min(len) as f64)
}

#[cfg(feature = "chunked")]
/// Helper function to handle mask union between Array and SuperArray
fn union_array_superarray_masks(
    array: &Array,
    super_array: &SuperArray,
) -> Result<Option<Bitmask>, MinarrowError> {
    let array_mask = array.null_mask();
    let super_array_masks: Vec<Option<&Bitmask>> = super_array
        .chunks()
        .iter()
        .map(|chunk| chunk.null_mask())
        .collect();

    let super_array_concatenated_mask = if super_array_masks
        .iter()
        .any(|m: &Option<&Bitmask>| m.is_some())
    {
        let mut concatenated_bits = Vec::new();
        for (chunk, mask_opt) in super_array.chunks().iter().zip(super_array_masks.iter()) {
            if let Some(mask) = mask_opt {
                concatenated_bits.extend((0..mask.len()).map(|i| mask.get(i)));
            } else {
                concatenated_bits.extend(std::iter::repeat(true).take(chunk.len()));
            }
        }
        Some(Bitmask::from_bools(&concatenated_bits))
    } else {
        None
    };

    match (array_mask, super_array_concatenated_mask) {
        (Some(arr_mask), Some(super_mask)) => {
            if arr_mask.len() == super_mask.len() {
                Ok(Some(arr_mask.union(&super_mask)))
            } else {
                Err(MinarrowError::ShapeError {
                    message: format!(
                        "Mask lengths must match for union: {} vs {}",
                        arr_mask.len(),
                        super_mask.len()
                    ),
                })
            }
        }
        (Some(mask), None) => Ok(Some(mask.clone())),
        (None, Some(mask)) => Ok(Some(mask)),
        (None, None) => Ok(None),
    }
}

#[cfg(feature = "chunked")]
/// Helper function to create aligned chunks from Array to match SuperArray chunk structure
pub fn create_aligned_chunks_from_array(
    array: Array,
    super_array: &SuperArray,
    field_name: &str,
) -> Result<SuperArray, MinarrowError> {
    // Check total lengths match
    if array.len() != super_array.len() {
        return Err(MinarrowError::ShapeError {
            message: format!(
                "Array and SuperArray must have same total length for broadcasting: {} vs {}",
                array.len(),
                super_array.len()
            ),
        });
    }

    // Union the masks
    let full_mask = union_array_superarray_masks(&array, super_array)?;

    // Extract chunk lengths from SuperArray
    let chunk_lengths: Vec<usize> = super_array
        .chunks()
        .iter()
        .map(|chunk| chunk.len())
        .collect();

    // Create aligned chunks from Array using view function
    let mut start = 0;
    let mut mask_start = 0;
    let chunks: Result<Vec<_>, _> = chunk_lengths
        .iter()
        .map(|&chunk_len| {
            let end = start + chunk_len;
            if end > array.len() {
                return Err(MinarrowError::ShapeError {
                    message: format!(
                        "Chunk alignment failed: index {} out of bounds for length {}",
                        end,
                        array.len()
                    ),
                });
            }
            let view = array.view(start, chunk_len);
            let mut array_chunk = view.array.slice_clone(view.offset, view.len());

            // Apply portion of full_mask to this chunk
            if let Some(ref mask) = full_mask {
                let mask_end = mask_start + chunk_len;
                let chunk_mask_bits: Vec<bool> =
                    (mask_start..mask_end).map(|i| mask.get(i)).collect();
                let chunk_mask = Bitmask::from_bools(&chunk_mask_bits);
                array_chunk.set_null_mask(chunk_mask);
                mask_start = mask_end;
            }

            start = end;
            let first_super_chunk = &super_array.chunks()[0];
            let field =
                create_field_for_array(field_name, &array_chunk, Some(first_super_chunk), None);
            Ok(FieldArray::new(field, array_chunk))
        })
        .collect();

    Ok(SuperArray::from_chunks(chunks?))
}

#[cfg(all(test, feature = "datetime_ops"))]
mod datetime_text_tests {
    use super::parse_datetime_str;

    // Milliseconds since the epoch of 2026-01-01 09:30:00 UTC and of that day at midnight.
    const INSTANT_MS: i64 = 1_767_259_800_000;
    const MIDNIGHT_MS: i64 = 1_767_225_600_000;

    #[test]
    fn test_rfc3339_and_iso8601_text_parses() {
        assert_eq!(parse_datetime_str("2026-01-01T09:30:00Z"), Some(INSTANT_MS));
        assert_eq!(parse_datetime_str("2026-01-01T19:30:00+10:00"), Some(INSTANT_MS));
        assert_eq!(parse_datetime_str("2026-01-01T09:30:00.123Z"), Some(INSTANT_MS + 123));
    }

    #[test]
    fn test_date_time_text_without_time_zone_parses_as_utc() {
        assert_eq!(parse_datetime_str("2026-01-01 09:30:00"), Some(INSTANT_MS));
    }

    #[test]
    fn test_date_text_parses_as_midnight_utc() {
        assert_eq!(parse_datetime_str("2026-01-01"), Some(MIDNIGHT_MS));
    }

    #[test]
    fn test_time_text_parses_as_that_time_on_1970_01_01() {
        // 09:30:00 is 34,200,000 ms into the first day of the epoch.
        assert_eq!(parse_datetime_str("09:30:00"), Some(34_200_000));
        assert_eq!(parse_datetime_str("00:00:00"), Some(0));
        assert_eq!(parse_datetime_str("23:59:59"), Some(86_399_000));
    }

    #[test]
    fn test_integer_text_parses_as_milliseconds() {
        assert_eq!(parse_datetime_str("1767259800000"), Some(INSTANT_MS));
        assert_eq!(parse_datetime_str(""), None);
        assert_eq!(parse_datetime_str("not a date"), None);
    }
}

#[cfg(test)]
mod simd_mask_tests {
    use std::simd::Mask;

    use super::{simd_mask, write_simd_mask_bits};
    use crate::Bitmask;

    /// Chunks at every bit offset are read and written correctly, including
    /// those that straddle two words or extend past the end of the bitmask.
    #[test]
    fn test_chunks_at_every_offset_match_bit_access() {
        for len in [1usize, 7, 8, 9, 63, 64, 65, 72, 127, 128, 130] {
            let valid: Vec<bool> = (0..len).map(|i| i % 3 == 0).collect();
            let mask = Bitmask::from_bools(&valid);
            for offset in 0..len + 70 {
                let lanes: Mask<i8, 16> = simd_mask(&mask, offset, len);
                let mut out = Bitmask::new_set_all(len, true);
                write_simd_mask_bits(&mut out, offset, lanes);
                for lane in 0..16 {
                    let expected = offset + lane < len && valid[offset + lane];
                    assert_eq!(lanes.test(lane), expected, "len {len}, offset {offset}");
                }
                for i in 0..len {
                    let expected = if (offset..offset + 16).contains(&i) { valid[i] } else { true };
                    assert_eq!(out.get(i), expected, "len {len}, offset {offset}, bit {i}");
                }
            }
        }
    }
}
