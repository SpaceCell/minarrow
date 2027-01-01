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

//! # **Utf8 Module** - *Text with a Fixed Layout*
//!
//! Provides the `Utf8` type for storing text in types that are shared across
//! a C ABI boundary, where the layout of `String` is not guaranteed.
//!
//! Text enters as a `String` or `&str`, which ensures that it is always valid UTF-8.
//! Conversion to and from `String` hands over the existing allocation. To edit the
//! text, consider converting to a `String` and back.
//!
//! ## Memory
//! The text is allocated by the global allocator, as it is for `String`. Programs
//! that free each other's text must therefore share an allocator.
//!
//! # Example
//! ```rust,ignore
//! use crate::structs::utf8::Utf8;
//!
//! let name = Utf8::from("price");
//! assert_eq!(name, "price");
//! assert!(name.starts_with("pr"));
//!
//! // Converts back to a `String` without copying
//! let mut text = String::from(name);
//! text.push_str("_usd");
//! assert_eq!(text, "price_usd");
//! ```

use std::borrow::Borrow;
use std::cmp::Ordering;
use std::fmt::{Debug, Display, Formatter, Result as FmtResult};
use std::hash::{Hash, Hasher};
use std::iter::FusedIterator;
use std::mem::{ManuallyDrop, offset_of, take};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::slice::{Iter, from_raw_parts, from_raw_parts_mut};
use std::str::{from_utf8_unchecked, from_utf8_unchecked_mut};

#[cfg(not(feature = "shared_dict"))]
use ::vec64::Vec64;

/// UTF-8 text, equivalent to a `String`.
///
/// `Utf8` resolves to a standard `&str` through all normal operations using
/// `Deref`, and converts to and from `String` without copying. All functions in
/// Minarrow also receive and return `String` and `&str`, to avoid being irritating.
///
/// `Utf8` is used because Rust does not guarantee the layout order of `String`
/// across compiler versions, and Minarrow targets a stable C ABI to ensure
/// consistent compatibility.
#[repr(C)]
pub struct Utf8 {
    ptr: NonNull<u8>,
    len: usize,
    cap: usize,
}

// Compile-time checks for the size and field positions that C programs rely on.
const _: () = {
    assert!(size_of::<Utf8>() == 3 * size_of::<usize>());
    assert!(align_of::<Utf8>() == align_of::<usize>());
    assert!(offset_of!(Utf8, ptr) == 0);
    assert!(offset_of!(Utf8, len) == size_of::<usize>());
    assert!(offset_of!(Utf8, cap) == 2 * size_of::<usize>());

    // `None` is stored as a zero pointer, which leaves the size unchanged.
    assert!(size_of::<Option<Utf8>>() == size_of::<Utf8>());
    assert!(align_of::<Option<Utf8>>() == align_of::<Utf8>());
};

impl Utf8 {
    /// Returns the text as a `&str`.
    #[inline]
    pub fn as_str(&self) -> &str {
        self
    }

    /// Returns a copy of the text as a `String`.
    #[inline]
    pub fn clone(&self) -> String {
        String::from(&**self)
    }

    /// Returns a copy of the text as a `Utf8`.
    #[inline]
    pub fn clone_utf8(&self) -> Utf8 {
        Utf8::from(&**self)
    }

    /// Returns the number of bytes allocated for the text.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Converts a list of strings within its own allocation, without copying the text.
    #[cfg(not(feature = "shared_dict"))]
    pub(crate) fn from_strings(values: Vec64<String>) -> Vec64<Utf8> {
        const {
            assert!(size_of::<String>() == size_of::<Utf8>());
            assert!(align_of::<String>() == align_of::<Utf8>());
        }
        let mut values = ManuallyDrop::new(values);
        let (len, cap) = (values.len(), values.capacity());
        let strings = values.as_mut_ptr();
        let converted = strings.cast::<Utf8>();
        // SAFETY: Both types have the same size and alignment, therefore `Utf8` fits in
        // the place of the `String` that was read from it. Converting does not panic,
        // and the allocation then belongs to the returned `Vec64`.
        unsafe {
            for i in 0..len {
                converted.add(i).write(Utf8::from(strings.add(i).read()));
            }
            Vec64::from_raw_parts(converted, len, cap)
        }
    }
}

impl From<String> for Utf8 {
    #[inline]
    fn from(text: String) -> Self {
        let (ptr, len, cap) = text.into_raw_parts();
        Utf8 {
            // SAFETY: The pointer of a `String` is never null, including when
            // nothing is allocated.
            ptr: unsafe { NonNull::new_unchecked(ptr) },
            len,
            cap,
        }
    }
}

impl From<Utf8> for String {
    #[inline]
    fn from(text: Utf8) -> Self {
        // Ownership of the allocation moves to the `String`, therefore `Utf8` must
        // not free it.
        let text = ManuallyDrop::new(text);
        // SAFETY: The three parts came from a `String` and have not changed since.
        unsafe { String::from_raw_parts(text.ptr.as_ptr(), text.len, text.cap) }
    }
}

impl From<&str> for Utf8 {
    // Inline into every caller, as the text otherwise returns through memory, which
    // slows down the move into a `Scalar`.
    #[inline(always)]
    fn from(text: &str) -> Self {
        Utf8::from(String::from(text))
    }
}

impl Drop for Utf8 {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: The three parts came from a `String` and have not changed since.
        // `Utf8` owns the allocation, and it is not accessed again after this.
        drop(unsafe { String::from_raw_parts(self.ptr.as_ptr(), self.len, self.cap) });
    }
}

impl Deref for Utf8 {
    type Target = str;

    #[inline]
    fn deref(&self) -> &str {
        // SAFETY: `ptr` and `len` came from a `String`, which guarantees `len`
        // initialised bytes of valid UTF-8. They stay allocated and unchanged for
        // the lifetime of the borrow.
        unsafe { from_utf8_unchecked(from_raw_parts(self.ptr.as_ptr(), self.len)) }
    }
}

impl DerefMut for Utf8 {
    #[inline]
    fn deref_mut(&mut self) -> &mut str {
        // SAFETY: As for `deref`. `&mut self` is the only access to the text, and
        // the methods of `&mut str` keep it valid UTF-8 of the same length.
        unsafe { from_utf8_unchecked_mut(from_raw_parts_mut(self.ptr.as_ptr(), self.len)) }
    }
}

// SAFETY: `Utf8` is the only owner of its allocation, as `String` is.
unsafe impl Send for Utf8 {}
// SAFETY: Shared references only allow the text to be read.
unsafe impl Sync for Utf8 {}

impl Clone for Utf8 {
    #[inline]
    fn clone(&self) -> Self {
        self.clone_utf8()
    }
}

impl Default for Utf8 {
    /// Returns empty text, without allocating.
    #[inline]
    fn default() -> Self {
        Utf8::from(String::new())
    }
}

impl PartialEq for Utf8 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl Eq for Utf8 {}

impl PartialEq<str> for Utf8 {
    #[inline]
    fn eq(&self, other: &str) -> bool {
        **self == *other
    }
}

impl PartialEq<&str> for Utf8 {
    #[inline]
    fn eq(&self, other: &&str) -> bool {
        **self == **other
    }
}

impl PartialEq<Utf8> for str {
    #[inline]
    fn eq(&self, other: &Utf8) -> bool {
        *self == **other
    }
}

impl PartialEq<Utf8> for &str {
    #[inline]
    fn eq(&self, other: &Utf8) -> bool {
        **self == **other
    }
}

impl PartialEq<String> for Utf8 {
    #[inline]
    fn eq(&self, other: &String) -> bool {
        **self == **other
    }
}

impl PartialEq<Utf8> for String {
    #[inline]
    fn eq(&self, other: &Utf8) -> bool {
        **self == **other
    }
}

impl PartialOrd for Utf8 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Utf8 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        (**self).cmp(&**other)
    }
}

// Hashing, equality and ordering must match `str`, as `Borrow<str>` allows a
// `&str` to look up a `Utf8` key.
impl Hash for Utf8 {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        (**self).hash(state)
    }
}

impl Borrow<str> for Utf8 {
    #[inline]
    fn borrow(&self) -> &str {
        self
    }
}

impl Display for Utf8 {
    #[inline]
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        Display::fmt(&**self, f)
    }
}

impl Debug for Utf8 {
    #[inline]
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        Debug::fmt(&**self, f)
    }
}

impl Utf8 {
    /// Iterates over the values as `String`s for editing, without copying the text.
    pub(crate) fn strings_mut(
        values: &mut [Utf8],
    ) -> impl DoubleEndedIterator<Item = impl DerefMut<Target = String> + Display + Debug>
    + ExactSizeIterator {
        values.iter_mut().map(|slot| StringMut {
            text: String::from(take(slot)),
            slot,
        })
    }
}

/// `String` for editing a `Utf8`, which receives the text on drop.
struct StringMut<'a> {
    text: String,
    slot: &'a mut Utf8,
}

impl Deref for StringMut<'_> {
    type Target = String;

    #[inline]
    fn deref(&self) -> &String {
        &self.text
    }
}

impl DerefMut for StringMut<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut String {
        &mut self.text
    }
}

impl Drop for StringMut<'_> {
    #[inline]
    fn drop(&mut self) {
        *self.slot = Utf8::from(take(&mut self.text));
    }
}

impl Display for StringMut<'_> {
    #[inline]
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        Display::fmt(&self.text, f)
    }
}

impl Debug for StringMut<'_> {
    #[inline]
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        Debug::fmt(&self.text, f)
    }
}

/// List of strings
///
/// `Utf8s` is in place to ensure a stable C ABI, as Rust does not guarantee the
/// layout of `String`. In practice it behaves as a list of strings. Regular
/// `String` and `&str` values are accessible through its standard methods, such
/// as `to_vec` and `iter`.
#[repr(transparent)]
pub struct Utf8s([Utf8]);

impl Utf8s {
    /// Views a slice of `Utf8` values as `Utf8s`.
    #[inline]
    pub(crate) fn from_slice(values: &[Utf8]) -> &Self {
        // SAFETY: `Utf8s` is a transparent wrapper of `[Utf8]`.
        unsafe { &*(values as *const [Utf8] as *const Self) }
    }

    /// Returns an iterator over the strings.
    #[inline]
    pub fn iter(&self) -> Utf8sIter<'_> {
        Utf8sIter(self.0.iter())
    }

    /// Returns a copy of the strings as a `Vec<String>`.
    #[inline]
    pub fn to_vec(&self) -> Vec<String> {
        self.iter().cloned().collect()
    }

    /// Returns true if the list contains the given text.
    #[inline]
    pub fn contains<S: ?Sized>(&self, text: &S) -> bool
    where
        Utf8: PartialEq<S>,
    {
        self.0.iter().any(|value| value == text)
    }
}

impl Deref for Utf8s {
    type Target = [Utf8];

    #[inline]
    fn deref(&self) -> &[Utf8] {
        &self.0
    }
}

impl<'a> IntoIterator for &'a Utf8s {
    type Item = &'a Utf8;
    type IntoIter = Utf8sIter<'a>;

    #[inline]
    fn into_iter(self) -> Utf8sIter<'a> {
        self.iter()
    }
}

impl PartialEq for Utf8s {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl Eq for Utf8s {}

impl<S> PartialEq<[S]> for Utf8s
where
    Utf8: PartialEq<S>,
{
    #[inline]
    fn eq(&self, other: &[S]) -> bool {
        self.0 == *other
    }
}

impl<S, const N: usize> PartialEq<[S; N]> for Utf8s
where
    Utf8: PartialEq<S>,
{
    #[inline]
    fn eq(&self, other: &[S; N]) -> bool {
        self.0 == other[..]
    }
}

impl<S, const N: usize> PartialEq<[S; N]> for &Utf8s
where
    Utf8: PartialEq<S>,
{
    #[inline]
    fn eq(&self, other: &[S; N]) -> bool {
        self.0 == other[..]
    }
}

impl<S> PartialEq<Vec<S>> for Utf8s
where
    Utf8: PartialEq<S>,
{
    #[inline]
    fn eq(&self, other: &Vec<S>) -> bool {
        self.0 == other[..]
    }
}

impl<S> PartialEq<Vec<S>> for &Utf8s
where
    Utf8: PartialEq<S>,
{
    #[inline]
    fn eq(&self, other: &Vec<S>) -> bool {
        self.0 == other[..]
    }
}

impl Debug for Utf8s {
    #[inline]
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        Debug::fmt(&self.0, f)
    }
}

/// Iterator over the strings of a [`Utf8s`].
#[derive(Clone, Debug)]
pub struct Utf8sIter<'a>(Iter<'a, Utf8>);

impl<'a> Utf8sIter<'a> {
    /// Copies the strings, returning each one as a `String`.
    #[inline]
    pub fn cloned(self) -> impl DoubleEndedIterator<Item = String> + ExactSizeIterator + 'a {
        self.0.map(Utf8::clone)
    }
}

impl<'a> Iterator for Utf8sIter<'a> {
    type Item = &'a Utf8;

    #[inline]
    fn next(&mut self) -> Option<&'a Utf8> {
        self.0.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }

    #[inline]
    fn nth(&mut self, n: usize) -> Option<&'a Utf8> {
        self.0.nth(n)
    }

    #[inline]
    fn fold<B, F: FnMut(B, &'a Utf8) -> B>(self, init: B, f: F) -> B {
        self.0.fold(init, f)
    }
}

impl DoubleEndedIterator for Utf8sIter<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.0.next_back()
    }
}

impl ExactSizeIterator for Utf8sIter<'_> {}

impl FusedIterator for Utf8sIter<'_> {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::hash_map::DefaultHasher;
    use std::collections::{BTreeMap, HashMap};
    use std::ptr::from_ref;
    use std::thread;

    // Includes multi-byte characters and a zero byte.
    const MIXED: &str = "naïve 東京 🦀\0end";

    fn hash_of<T: Hash + ?Sized>(value: &T) -> u64 {
        let mut hasher = DefaultHasher::new();
        value.hash(&mut hasher);
        hasher.finish()
    }

    /// Converts to `Utf8` and back, checking that all three parts are unchanged.
    fn check_round_trip(text: String) {
        let expected = text.as_str().to_owned();
        let (ptr, len, cap) = (text.as_ptr(), text.len(), text.capacity());

        let utf8 = Utf8::from(text);
        assert_eq!(utf8.as_ptr(), ptr);
        assert_eq!((utf8.len, utf8.cap), (len, cap));
        assert_eq!(utf8, expected.as_str());

        let back = String::from(utf8);
        assert_eq!(back.as_ptr(), ptr);
        assert_eq!((back.len(), back.capacity()), (len, cap));
        assert_eq!(back, expected);
    }

    #[test]
    fn test_utf8_round_trip_keeps_pointer() {
        check_round_trip(String::from("price"));
        check_round_trip(String::from(MIXED));
    }

    #[test]
    fn test_utf8_round_trip_empty() {
        check_round_trip(String::new());
    }

    #[test]
    fn test_utf8_round_trip_unused_capacity() {
        let mut text = String::with_capacity(64);
        text.push_str("price");
        assert!(text.capacity() > text.len());
        check_round_trip(text);

        // Empty text with an allocation
        check_round_trip(String::with_capacity(64));
    }

    #[test]
    fn test_utf8_round_trip_then_edit() {
        let mut text = String::from(Utf8::from("price"));
        text.push_str("_usd");
        assert_eq!(Utf8::from(text), "price_usd");
    }

    #[test]
    fn test_utf8_from_str_copies() {
        let source = String::from(MIXED);
        let utf8 = Utf8::from(source.as_str());
        assert_ne!(utf8.as_ptr(), source.as_ptr());
        drop(source);
        assert_eq!(utf8, MIXED);
    }

    #[test]
    fn test_utf8_capacity_matches_string() {
        let mut text = String::with_capacity(64);
        text.push_str("price");
        let capacity = text.capacity();
        assert_eq!(Utf8::from(text).capacity(), capacity);
        assert_eq!(Utf8::default().capacity(), 0);
    }

    #[test]
    fn test_utf8_empty_does_not_allocate() {
        assert_eq!(Utf8::default().cap, 0);
        assert_eq!(Utf8::from("").cap, 0);
        assert_eq!(Utf8::default().clone_utf8().cap, 0);
        assert_eq!(Utf8::default(), "");
    }

    #[test]
    fn test_utf8_clone_returns_string() {
        let utf8 = Utf8::from(MIXED);
        let copy: String = utf8.clone();
        assert_ne!(copy.as_ptr(), utf8.as_ptr());
        assert_eq!(copy, MIXED);
    }

    #[test]
    fn test_utf8_clone_utf8() {
        let utf8 = Utf8::from(MIXED);
        let copy: Utf8 = utf8.clone_utf8();
        assert_ne!(copy.as_ptr(), utf8.as_ptr());
        drop(utf8);
        assert_eq!(copy, MIXED);
    }

    #[test]
    fn test_utf8_clone_inside_struct_and_generic() {
        #[derive(Clone, Debug, PartialEq)]
        struct Named {
            name: Utf8,
            alias: Option<Utf8>,
        }

        fn generic_clone<T: Clone>(value: &T) -> T {
            value.clone()
        }

        let named = Named {
            name: Utf8::from("price"),
            alias: Some(Utf8::from("px")),
        };
        let copy = named.clone();
        assert_eq!(copy, named);
        assert_ne!(copy.name.as_ptr(), named.name.as_ptr());
        drop(named);
        assert_eq!(copy.name, "price");

        let generic: Utf8 = generic_clone(&copy.name);
        assert_eq!(generic, copy.name);
    }

    #[test]
    fn test_utf8_deref_and_formatting() {
        let utf8 = Utf8::from(MIXED);
        assert_eq!(utf8.len(), MIXED.len());
        assert_eq!(utf8.chars().count(), MIXED.chars().count());
        assert_eq!(format!("{utf8}"), format!("{MIXED}"));
        assert_eq!(format!("{utf8:?}"), format!("{MIXED:?}"));
        assert_eq!(format!("{:>8}|", Utf8::from("px")), "      px|");
    }

    #[test]
    fn test_utf8_comparison_matches_str() {
        let values = ["", "a", "ab", "b", "é", MIXED];
        for a in values {
            for b in values {
                let (x, y) = (Utf8::from(a), Utf8::from(b));
                assert_eq!(x == y, a == b);
                assert_eq!(x == *b, a == b);
                assert_eq!(x == b, a == b);
                assert_eq!(*a == y, a == b);
                assert_eq!(a == y, a == b);
                assert_eq!(x.cmp(&y), a.cmp(b));
                assert_eq!(x.partial_cmp(&y), a.partial_cmp(b));
            }
            assert_eq!(hash_of(&Utf8::from(a)), hash_of(a));
        }
    }

    #[test]
    fn test_utf8_map_lookup_by_str() {
        let hashed = HashMap::from([(Utf8::from("price"), 1), (Utf8::from(MIXED), 2)]);
        assert_eq!(hashed.get("price"), Some(&1));
        assert_eq!(hashed.get(MIXED), Some(&2));
        assert_eq!(hashed.get("volume"), None);

        let sorted = BTreeMap::from([(Utf8::from("price"), 1), (Utf8::from(MIXED), 2)]);
        assert_eq!(sorted.get("price"), Some(&1));
        assert_eq!(sorted.get(MIXED), Some(&2));
        assert_eq!(sorted.get("volume"), None);
    }

    #[test]
    fn test_utf8_as_str_and_string_comparison() {
        let utf8 = Utf8::from(MIXED);
        assert_eq!(utf8.as_str(), MIXED);
        assert_eq!(utf8, MIXED.to_string());
        assert_eq!(MIXED.to_string(), utf8);
        assert_ne!(utf8, "other".to_string());
    }

    #[test]
    fn test_utf8_edit_in_place() {
        let mut names = vec![Utf8::from("price"), Utf8::from(MIXED), Utf8::default()];
        let ptr = names[0].as_ptr();
        for name in names.iter_mut() {
            name.make_ascii_uppercase();
        }
        assert_eq!(names[0], "PRICE");
        assert_eq!(names[1], MIXED.to_ascii_uppercase());
        assert_eq!(names[2], "");
        assert_eq!(names[0].as_ptr(), ptr);
    }

    #[test]
    fn test_utf8_send_and_sync() {
        let utf8 = Utf8::from(MIXED);
        thread::scope(|s| {
            s.spawn(|| assert_eq!(utf8, MIXED));
            assert_eq!(utf8, MIXED);
        });
        let moved = thread::spawn(move || utf8).join().unwrap();
        assert_eq!(moved, MIXED);
    }

    #[test]
    fn test_utf8_option_none_is_zero_pointer() {
        fn first_field(value: &Option<Utf8>) -> usize {
            // SAFETY: `Option<Utf8>` is at least one pointer in size and alignment.
            // Only the first field is read, as the length and capacity of `None`
            // may be uninitialised.
            unsafe { from_ref(value).cast::<*const u8>().read() }.addr()
        }

        assert_eq!(size_of::<Option<Utf8>>(), size_of::<Utf8>());
        assert_eq!(align_of::<Option<Utf8>>(), align_of::<Utf8>());
        assert_eq!(first_field(&None), 0);

        for text in ["", "price", MIXED] {
            let utf8 = Utf8::from(text);
            let ptr = utf8.as_ptr().addr();
            assert_ne!(ptr, 0);
            assert_eq!(first_field(&Some(utf8)), ptr);
        }
    }
}

/// End-to-end tests for reading a Rust `Utf8` from C
#[cfg(all(feature = "c_ffi_tests", test))]
mod c_tests {
    use std::os::raw::c_int;
    use std::sync::Barrier;
    use std::thread;

    use super::Utf8;

    // Includes multi-byte characters and a zero byte.
    const MIXED: &str = "naïve 東京 🦀\0end";

    #[link(name = "cinspect_utf8", kind = "static")]
    unsafe extern "C" {
        fn c_utf8_check(
            text: *const Utf8,
            rust_size: usize,
            expected: *const u8,
            expected_len: usize,
            expected_cap: usize,
        ) -> c_int;
    }

    fn c_reads(text: &Utf8, expected: &str, expected_cap: usize) -> bool {
        // SAFETY: Both pointers are valid for the duration of the call, and C only
        // reads through them.
        let ok = unsafe {
            c_utf8_check(
                text,
                size_of::<Utf8>(),
                expected.as_ptr(),
                expected.len(),
                expected_cap,
            )
        };
        ok == 1
    }

    #[test]
    fn c_reads_text_length_and_capacity() {
        let mut text = String::with_capacity(64);
        text.push_str(MIXED);
        let cap = text.capacity();
        let utf8 = Utf8::from(text);

        // The borrow from Rust stays in use across the C call.
        let borrowed: &str = &utf8;
        assert!(c_reads(&utf8, MIXED, cap));
        assert_eq!(borrowed, MIXED);

        // Different text of the same length
        let other = "x".repeat(MIXED.len());
        assert!(!c_reads(&utf8, &other, cap));
    }

    #[test]
    fn c_reads_empty_text() {
        assert!(c_reads(&Utf8::default(), "", 0));
    }

    #[test]
    fn c_reads_while_rust_reads() {
        let text = String::from(MIXED);
        let cap = text.capacity();
        let utf8 = Utf8::from(text);
        let start = Barrier::new(2);

        thread::scope(|s| {
            s.spawn(|| {
                start.wait();
                for _ in 0..10_000 {
                    assert!(c_reads(&utf8, MIXED, cap));
                }
            });
            start.wait();
            for _ in 0..10_000 {
                assert_eq!(utf8, MIXED);
            }
        });
    }
}
