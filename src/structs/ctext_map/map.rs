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

//! # Map
//!
//! The public `CTextMap` type and its iterator.
//!
//! Lifted from the Rust standard library, `alloc/src/collections/btree/map.rs` in
//! `nightly-2026-10-04`. Copyright (c) The Rust Project Contributors, used under the
//! MIT licence, which is reproduced in `NOTICE`. The changes are listed in
//! [`ctext_map`](super).

use std::collections::BTreeMap;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::hash::{Hash, Hasher};
use std::iter::FusedIterator;
use std::mem::{ManuallyDrop, forget, offset_of, replace};
use std::ptr::{self, NonNull};

use crate::Utf8;

use super::borrow::DormantMutRef;
use super::navigate::LazyLeafRange;
use super::node::ForceResult::*;
use super::node::{self, Handle, LeafNode, NodeRef, Root, marker};
use super::search::SearchResult::*;

mod entry;

use Entry::*;
use entry::{Entry, OccupiedEntry, VacantEntry};

/// Minimum number of elements in a node that is not a root.
/// We might temporarily have fewer elements during methods.
pub(super) const MIN_LEN: usize = node::MIN_LEN_AFTER_SPLIT;

// A tree in a `BTreeMap` is a tree in the `node` module with additional invariants:
// - Keys must appear in ascending order (according to the key's type).
// - Every non-leaf node contains at least 1 element (has at least 2 children).
// - Every non-root node contains at least MIN_LEN elements.
//
// An empty map is represented either by the absence of a root node or by a
// root node that is an empty leaf.

/// # CTextMap
///
/// Ordered map of text keys to text values with a C-ABI compatible layout.
///
/// Equivalent to a `BTreeMap<String, String>`, with [`Utf8`] keys and values. Minarrow
/// uses it for metadata on fields, tables and schemas.
///
/// ## Behaviour
/// - Entries are ordered by the bytes of their keys, as they are for `String`.
/// - Creating an empty map does not allocate.
/// - `String` keys and values are stored without copying the text. This also applies to
///   the conversions to and from `BTreeMap<String, String>`.
///
/// # Example
/// ```rust
/// use minarrow::CTextMap;
///
/// let mut metadata = CTextMap::new();
/// metadata.insert("unit", "USD");
/// metadata.insert("source", "exchange");
///
/// // Inserting an existing key returns the previous value
/// assert_eq!(metadata.insert("unit", "AUD").as_deref(), Some("USD"));
/// assert_eq!(metadata.get("unit"), Some("AUD"));
///
/// // Iterates in key order
/// let keys: Vec<&str> = metadata.iter().map(|(key, _)| key).collect();
/// assert_eq!(keys, ["source", "unit"]);
///
/// assert_eq!(metadata.remove("unit").as_deref(), Some("AUD"));
/// assert_eq!(metadata.len(), 1);
/// ```
#[repr(C)]
pub struct CTextMap {
    root: Option<NonNull<LeafNode>>,
    height: usize,
    length: usize,
}

// Compile-time checks for the C-ABI compatible layout.
const _: () = {
    assert!(size_of::<CTextMap>() == 3 * size_of::<usize>());
    assert!(align_of::<CTextMap>() == align_of::<usize>());
    assert!(offset_of!(CTextMap, root) == 0);
    assert!(offset_of!(CTextMap, height) == size_of::<usize>());
    assert!(offset_of!(CTextMap, length) == 2 * size_of::<usize>());
};

// SAFETY: The map is the only owner of its nodes and of the text inside them, and
// `Utf8` can be sent to another thread.
unsafe impl Send for CTextMap {}
// SAFETY: Shared references to the map only allow the nodes and text to be read.
unsafe impl Sync for CTextMap {}

impl CTextMap {
    /// Makes a new, empty `CTextMap`.
    ///
    /// Does not allocate anything on its own.
    #[inline]
    #[must_use]
    pub const fn new() -> CTextMap {
        CTextMap { root: None, height: 0, length: 0 }
    }

    /// Clears the map, removing all elements.
    pub fn clear(&mut self) {
        drop(CTextMap {
            root: self.root.take(),
            height: replace(&mut self.height, 0),
            length: replace(&mut self.length, 0),
        });
    }

    /// Returns the value corresponding to the key.
    pub fn get(&self, key: &str) -> Option<&str> {
        let root_node = self.root_node()?;
        match root_node.search_tree(key) {
            Found(handle) => Some(handle.into_kv().1.as_str()),
            GoDown(_) => None,
        }
    }

    /// Inserts a key-value pair into the map.
    ///
    /// If the map did not have this key present, `None` is returned.
    ///
    /// If the map did have this key present, the value is updated, and the old
    /// value is returned.
    #[inline]
    pub fn insert(&mut self, key: impl Into<String>, value: impl Into<String>) -> Option<String> {
        self.insert_utf8(Utf8::from(key.into()), Utf8::from(value.into()))
    }

    // Separate from `insert` to avoid compiling the insertion code for every type of text.
    fn insert_utf8(&mut self, key: Utf8, value: Utf8) -> Option<String> {
        match self.entry(key) {
            Occupied(mut entry) => Some(String::from(entry.insert(value))),
            Vacant(entry) => {
                entry.insert(value);
                None
            }
        }
    }

    /// Removes a key from the map, returning the value at the key if the key
    /// was previously in the map.
    pub fn remove(&mut self, key: &str) -> Option<String> {
        let (map, dormant_map) = DormantMutRef::new(self);
        let root_node = map.root_node_mut()?;
        match root_node.search_tree(key) {
            Found(handle) => {
                Some(String::from(OccupiedEntry { handle, dormant_map }.remove_kv().1))
            }
            GoDown(_) => None,
        }
    }

    /// Gets an iterator over the entries of the map, sorted by key.
    pub fn iter(&self) -> Iter<'_> {
        if let Some(root) = self.root_node() {
            Iter { range: root.full_range(), length: self.length }
        } else {
            Iter { range: LazyLeafRange::none(), length: 0 }
        }
    }

    /// Returns the number of elements in the map.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.length
    }

    /// Returns `true` if the map contains no elements.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Gets the given key's corresponding entry in the map for in-place manipulation.
    fn entry(&mut self, key: Utf8) -> Entry<'_> {
        let (map, dormant_map) = DormantMutRef::new(self);
        match map.root_node_mut() {
            None => Vacant(VacantEntry { key, handle: None, dormant_map }),
            Some(root) => match root.search_tree(&key) {
                Found(handle) => Occupied(OccupiedEntry { handle, dormant_map }),
                GoDown(handle) => {
                    Vacant(VacantEntry { key, handle: Some(handle), dormant_map })
                }
            },
        }
    }

    /// Gets an owning iterator over the entries of the map, sorted by key.
    fn into_iter(self) -> IntoIter {
        let mut me = ManuallyDrop::new(self);
        if let Some(root) = me.take_root() {
            let full_range = root.into_dying().full_range();

            IntoIter { range: full_range, length: me.length }
        } else {
            IntoIter { range: LazyLeafRange::none(), length: 0 }
        }
    }

    /// Borrows the root node, or returns `None` when nothing is allocated.
    fn root_node(&self) -> Option<NodeRef<marker::Immut<'_>, marker::LeafOrInternal>> {
        // SAFETY: `root` and `height` describe a valid tree that the map owns, and it
        // cannot change while `self` is borrowed.
        self.root.map(|node| unsafe { NodeRef::from_raw_parts(node, self.height) })
    }

    /// Mutably borrows the root node, or returns `None` when nothing is allocated.
    fn root_node_mut(&mut self) -> Option<NodeRef<marker::Mut<'_>, marker::LeafOrInternal>> {
        // SAFETY: `root` and `height` describe a valid tree that the map owns, and
        // `self` is borrowed uniquely for as long as the reference is in use.
        self.root.map(|node| unsafe { NodeRef::from_raw_parts(node, self.height) })
    }

    /// Moves the root node out of the map, leaving `length` unchanged.
    fn take_root(&mut self) -> Option<Root> {
        // SAFETY: `root` and `height` describe a valid tree. The map no longer refers
        // to it afterwards, which makes the returned `Root` its only owner.
        self.root.take().map(|node| unsafe { NodeRef::from_raw_parts(node, self.height) })
    }

    /// Stores a root node in the map, which must not have one already.
    fn set_root(&mut self, root: Root) {
        debug_assert!(self.root.is_none());
        let (node, height) = root.into_raw_parts();
        self.root = Some(node);
        self.height = height;
    }
}

impl Drop for CTextMap {
    fn drop(&mut self) {
        // Skip `into_iter` for an empty map: `dying_next` is too costly to inline, so the
        // empty drop isn't optimised away (see #161375).
        if self.root.is_some() {
            // SAFETY: `self` is not used after this and none of its fields are dropped again:
            // `root` has no drop glue.
            drop(unsafe { ptr::read(self) }.into_iter())
        }
    }
}

impl Clone for CTextMap {
    fn clone(&self) -> CTextMap {
        fn clone_subtree(
            node: NodeRef<marker::Immut<'_>, marker::LeafOrInternal>,
        ) -> CTextMap {
            match node.force() {
                Leaf(leaf) => {
                    let mut out_tree = CTextMap::new();

                    {
                        let mut root = Root::new();
                        let mut out_node = match root.borrow_mut().force() {
                            Leaf(leaf) => leaf,
                            Internal(_) => unreachable!(),
                        };

                        let mut in_edge = leaf.first_edge();
                        while let Ok(kv) = in_edge.right_kv() {
                            let (k, v) = kv.into_kv();
                            in_edge = kv.right_edge();

                            out_node.push(k.clone_utf8(), v.clone_utf8());
                            out_tree.length += 1;
                        }

                        out_tree.set_root(root);
                    }

                    out_tree
                }
                Internal(internal) => {
                    let mut out_tree = clone_subtree(internal.first_edge().descend());

                    {
                        let mut out_root = out_tree.take_root().unwrap();
                        let mut out_node = out_root.push_internal_level();
                        let mut in_edge = internal.first_edge();
                        while let Ok(kv) = in_edge.right_kv() {
                            let (k, v) = kv.into_kv();
                            in_edge = kv.right_edge();

                            let k = k.clone_utf8();
                            let v = v.clone_utf8();
                            let mut subtree = clone_subtree(in_edge.descend());

                            // We can't destructure subtree directly
                            // because BTreeMap implements Drop
                            let (subroot, sublength) = (subtree.take_root(), subtree.length);

                            out_node.push(k, v, subroot.unwrap_or_else(Root::new));
                            out_tree.length += 1 + sublength;
                        }

                        out_tree.set_root(out_root);
                    }

                    out_tree
                }
            }
        }

        if self.is_empty() {
            CTextMap::new()
        } else {
            clone_subtree(self.root_node().unwrap()) // unwrap succeeds because not empty
        }
    }
}

impl Default for CTextMap {
    /// Creates an empty `CTextMap`.
    fn default() -> CTextMap {
        CTextMap::new()
    }
}

impl PartialEq for CTextMap {
    fn eq(&self, other: &CTextMap) -> bool {
        self.len() == other.len() && self.iter().zip(other).all(|(a, b)| a == b)
    }
}

impl Eq for CTextMap {}

impl Hash for CTextMap {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_usize(self.len());
        for elt in self {
            elt.hash(state);
        }
    }
}

impl Debug for CTextMap {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl From<BTreeMap<String, String>> for CTextMap {
    /// Moves the text of every entry into a `CTextMap` without copying it.
    fn from(map: BTreeMap<String, String>) -> Self {
        let mut out = CTextMap::new();
        for (key, value) in map {
            out.insert_utf8(Utf8::from(key), Utf8::from(value));
        }
        out
    }
}

impl From<CTextMap> for BTreeMap<String, String> {
    /// Moves the text of every entry into a `BTreeMap` without copying it.
    fn from(map: CTextMap) -> Self {
        map.into_iter().map(|(key, value)| (String::from(key), String::from(value))).collect()
    }
}

/// An iterator over the entries of a `CTextMap`, in key order.
///
/// This `struct` is created by the [`iter`](CTextMap::iter) method on [`CTextMap`].
#[must_use = "iterators are lazy and do nothing unless consumed"]
pub struct Iter<'a> {
    range: LazyLeafRange<marker::Immut<'a>>,
    length: usize,
}

impl<'a> IntoIterator for &'a CTextMap {
    type Item = (&'a str, &'a str);
    type IntoIter = Iter<'a>;

    fn into_iter(self) -> Iter<'a> {
        self.iter()
    }
}

impl<'a> Iterator for Iter<'a> {
    type Item = (&'a str, &'a str);

    fn next(&mut self) -> Option<(&'a str, &'a str)> {
        if self.length == 0 {
            None
        } else {
            self.length -= 1;
            // SAFETY: Ensured by check.
            let (key, value) = unsafe { self.range.next_unchecked() };
            Some((key.as_str(), value.as_str()))
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.length, Some(self.length))
    }
}

impl FusedIterator for Iter<'_> {}

impl ExactSizeIterator for Iter<'_> {
    fn len(&self) -> usize {
        self.length
    }
}

/// An owning iterator over the entries of a `CTextMap`, sorted by key.
struct IntoIter {
    range: LazyLeafRange<marker::Dying>,
    length: usize,
}

impl Drop for IntoIter {
    fn drop(&mut self) {
        struct DropGuard<'a>(&'a mut IntoIter);

        impl<'a> Drop for DropGuard<'a> {
            fn drop(&mut self) {
                // Continue the same loop we perform below. This only runs when unwinding, so we
                // don't have to care about panics this time (they'll abort).
                while let Some(kv) = self.0.dying_next() {
                    // SAFETY: we consume the dying handle immediately.
                    unsafe { kv.drop_key_val() };
                }
            }
        }

        while let Some(kv) = self.dying_next() {
            let guard = DropGuard(self);
            // SAFETY: we don't touch the tree before consuming the dying handle.
            unsafe { kv.drop_key_val() };
            forget(guard);
        }
    }
}

impl IntoIter {
    /// Core of a `next` method returning a dying KV handle,
    /// invalidated by further calls to this function and some others.
    // Inlined to avoid a function call for every entry when a map is dropped.
    #[inline(always)]
    fn dying_next(
        &mut self,
    ) -> Option<Handle<NodeRef<marker::Dying, marker::LeafOrInternal>, marker::KV>> {
        if self.length == 0 {
            self.range.deallocating_end();
            None
        } else {
            self.length -= 1;
            // ignore-tidy-undocumented-unsafe
            Some(unsafe { self.range.deallocating_next_unchecked() })
        }
    }
}

impl Iterator for IntoIter {
    type Item = (Utf8, Utf8);

    fn next(&mut self) -> Option<(Utf8, Utf8)> {
        // SAFETY: we consume the dying handle immediately.
        self.dying_next().map(unsafe { |kv| kv.into_key_val() })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.length, Some(self.length))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::hash_map::DefaultHasher;
    use std::thread;

    // Entries needed for the tree to grow a level, when keys are inserted in order.
    const MIN_INSERTS_HEIGHT_1: usize = node::CAPACITY + 1;
    const MIN_INSERTS_HEIGHT_2: usize = 89;

    impl CTextMap {
        /// Checks that the tree is valid and its keys are in order.
        fn check(&self) {
            if let Some(root) = self.root_node() {
                assert!(root.ascend().is_err());
                let min_len = if self.height > 0 { 1 } else { 0 };
                assert_eq!(root.check_nodes(min_len), self.length);
            } else {
                assert_eq!(self.length, 0);
            }
            assert_eq!(self.iter().count(), self.length);
            assert!(self.iter().is_sorted_by(|a, b| a.0 < b.0));
        }
    }

    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    fn key(i: usize) -> String {
        format!("key_{i:05}")
    }

    fn ascending(n: usize) -> CTextMap {
        let mut map = CTextMap::new();
        for i in 0..n {
            assert_eq!(map.insert(key(i), i.to_string()), None);
        }
        map
    }

    fn assert_same(map: &CTextMap, expected: &BTreeMap<String, String>) {
        map.check();
        assert_eq!(map.len(), expected.len());
        assert_eq!(map.is_empty(), expected.is_empty());
        assert!(map.iter().eq(expected.iter().map(|(k, v)| (k.as_str(), v.as_str()))));
    }

    fn hash_of<T: Hash>(value: &T) -> u64 {
        let mut hasher = DefaultHasher::new();
        value.hash(&mut hasher);
        hasher.finish()
    }

    /// Applies the same random inserts and removals to both maps, and compares the results.
    fn random_operations(
        map: &mut CTextMap,
        expected: &mut BTreeMap<String, String>,
        state: &mut u64,
        n_keys: u64,
        n_operations: usize,
        insert_percent: u64,
    ) {
        for step in 0..n_operations {
            let k = format!("{}", xorshift(state) % n_keys);
            if xorshift(state) % 100 < insert_percent {
                let v = format!("value_{step}");
                assert_eq!(map.insert(k.as_str(), v.as_str()), expected.insert(k, v));
            } else {
                assert_eq!(map.remove(&k), expected.remove(&k));
            }
            let k = format!("{}", xorshift(state) % n_keys);
            assert_eq!(map.get(&k), expected.get(&k).map(String::as_str));
            assert_eq!(map.len(), expected.len());
            if step % 64 == 0 {
                assert_same(map, expected);
            }
        }
        assert_same(map, expected);
    }

    #[test]
    fn test_ctext_map_random_operations_match_btree_map() {
        for (seed, n_keys) in [(1, 4), (2, 12), (3, 40), (4, 300), (5, 5_000)] {
            let mut state = 0x9E37_79B9_7F4A_7C15 ^ seed;
            let (mut map, mut expected) = (CTextMap::new(), BTreeMap::new());
            let n = 4 * n_keys as usize + 500;
            let mut tallest = 0;
            for insert_percent in [90, 50, 10, 70, 0] {
                random_operations(
                    &mut map, &mut expected, &mut state, n_keys, n, insert_percent,
                );
                tallest = tallest.max(map.height);
            }
            if n_keys == 5_000 {
                assert!(tallest >= 3, "only {} levels", tallest + 1);
            }
        }
    }

    #[test]
    fn test_ctext_map_levels() {
        for (n, height) in [
            (1, 0),
            (MIN_INSERTS_HEIGHT_1 - 1, 0),
            (MIN_INSERTS_HEIGHT_1, 1),
            (MIN_INSERTS_HEIGHT_2 - 1, 1),
            (MIN_INSERTS_HEIGHT_2, 2),
        ] {
            let map = ascending(n);
            map.check();
            assert_eq!((map.len(), map.height), (n, height));
        }
    }

    #[test]
    fn test_ctext_map_remove_all_in_each_order() {
        let n = 1_000;
        let mut shuffled: Vec<usize> = (0..n).collect();
        let mut state = 0x1234_5678_9ABC_DEF1;
        for i in (1..n).rev() {
            shuffled.swap(i, (xorshift(&mut state) % (i as u64 + 1)) as usize);
        }
        let orders: [Vec<usize>; 3] = [(0..n).collect(), (0..n).rev().collect(), shuffled];

        for insert_order in &orders {
            for remove_order in &orders {
                let mut map = CTextMap::new();
                for &i in insert_order {
                    map.insert(key(i), i.to_string());
                }
                map.check();
                for &i in remove_order {
                    assert_eq!(map.remove(&key(i)), Some(i.to_string()));
                    assert_eq!(map.get(&key(i)), None);
                    if i % 16 == 0 {
                        map.check();
                    }
                }
                map.check();
                assert!(map.is_empty());
                assert_eq!(map.height, 0);

                // The emptied map can still be used
                assert_eq!(map.insert("unit", "AUD"), None);
                assert_eq!(map.get("unit"), Some("AUD"));
            }
        }
    }

    #[test]
    fn test_ctext_map_insert_replaces_value() {
        let mut map = CTextMap::new();
        assert_eq!(map.insert("unit", "USD"), None);
        assert_eq!(map.insert("unit", String::from("AUD")), Some("USD".to_string()));
        assert_eq!(map.get("unit"), Some("AUD"));
        assert_eq!(map.len(), 1);

        // Replace values throughout a larger tree
        let mut map = ascending(500);
        for i in 0..500 {
            assert_eq!(map.insert(key(i), "new"), Some(i.to_string()));
        }
        map.check();
        assert_eq!(map.len(), 500);
        assert!(map.iter().all(|(_, v)| v == "new"));
    }

    #[test]
    fn test_ctext_map_empty() {
        let mut map = CTextMap::default();
        assert!(map.root.is_none());
        assert!(map.is_empty());
        assert_eq!(map.get("unit"), None);
        assert_eq!(map.remove("unit"), None);
        assert_eq!(map.iter().next(), None);
        assert!(map.root.is_none());
        assert!(map.clone().root.is_none());
        assert!(CTextMap::from(BTreeMap::new()).root.is_none());
        assert_eq!(map, CTextMap::new());

        // Removing the last entry keeps the root node, but cloning an empty map does not allocate
        map.insert("unit", "AUD");
        map.remove("unit");
        assert!(map.root.is_some());
        assert!(map.clone().root.is_none());
        assert_eq!(map, CTextMap::new());
    }

    #[test]
    fn test_ctext_map_clear() {
        let mut map = CTextMap::new();
        map.clear();
        assert!(map.root.is_none());

        for n in [1, 12, 1_000] {
            let mut map = ascending(n);
            map.clear();
            map.check();
            assert!(map.root.is_none());
            assert_eq!((map.height, map.len()), (0, 0));
            assert_eq!(map, CTextMap::new());
            assert_eq!(map.get(&key(0)), None);

            // The cleared map can still be used
            for i in 0..n {
                assert_eq!(map.insert(key(i), i.to_string()), None);
            }
            map.check();
            assert_eq!(map, ascending(n));
        }
    }

    #[test]
    fn test_ctext_map_keys_ordered_by_bytes() {
        let keys = ["é", "", "b", "a\0", "Z", "ab", "🦀", "a", "東京"];
        let mut map = CTextMap::new();
        let mut expected = BTreeMap::new();
        for k in keys {
            map.insert(k, k);
            expected.insert(k.to_string(), k.to_string());
        }
        assert_same(&map, &expected);
        for k in keys {
            assert_eq!(map.get(k), Some(k));
        }
    }

    #[test]
    fn test_ctext_map_clone_is_independent() {
        for n in [1, 11, 12, 89, 2_000] {
            let map = ascending(n);
            let mut copy = map.clone();
            copy.check();
            assert_eq!(copy, map);
            assert!(copy.iter().zip(&map).all(|(a, b)| a.0.as_ptr() != b.0.as_ptr()));

            copy.insert(key(0), "changed");
            assert_eq!(map.get(&key(0)), Some("0"));
            assert_ne!(copy, map);
            drop(map);
            copy.check();
            assert_eq!(copy.len(), n);
        }
    }

    #[test]
    fn test_ctext_map_equality_and_hash() {
        // Equality depends on the entries, and not on how the tree was built
        let map = ascending(200);
        let mut other = CTextMap::new();
        for i in (0..400).rev() {
            other.insert(key(i), i.to_string());
        }
        for i in 200..400 {
            other.remove(&key(i));
        }
        assert_eq!(map, other);
        assert_eq!(hash_of(&map), hash_of(&other));

        let sorted: BTreeMap<String, String> = map.clone().into();
        assert_eq!(hash_of(&map), hash_of(&sorted));
        assert_eq!(format!("{map:?}"), format!("{sorted:?}"));

        other.insert(key(0), "other");
        assert_ne!(map, other);
        other.remove(&key(0));
        assert_ne!(map, other);
    }

    #[test]
    fn test_ctext_map_conversion_moves_text() {
        fn pointers<'a>(
            entries: impl Iterator<Item = (&'a str, &'a str)>,
        ) -> Vec<(*const u8, *const u8)> {
            entries.map(|(k, v)| (k.as_ptr(), v.as_ptr())).collect()
        }

        for n in [0, 1, 12, 1_000] {
            let source: BTreeMap<String, String> =
                (0..n).map(|i| (key(i), i.to_string())).collect();
            let expected = source.clone();
            let before = pointers(source.iter().map(|(k, v)| (k.as_str(), v.as_str())));

            let map = CTextMap::from(source);
            assert_same(&map, &expected);
            assert_eq!(pointers(map.iter()), before);

            let back = BTreeMap::from(map);
            assert_eq!(back, expected);
            assert_eq!(pointers(back.iter().map(|(k, v)| (k.as_str(), v.as_str()))), before);
        }
    }

    #[test]
    fn test_ctext_map_iterator_length() {
        let map = ascending(100);
        let mut iter = map.iter();
        for remaining in (0..100).rev() {
            assert!(iter.next().is_some());
            assert_eq!(iter.len(), remaining);
            assert_eq!(iter.size_hint(), (remaining, Some(remaining)));
        }
        assert_eq!(iter.next(), None);
        assert_eq!(iter.next(), None);
    }

    #[test]
    fn test_ctext_map_partly_consumed_into_iter() {
        for taken in [0, 1, 50, 150, 200] {
            let mut iter = ascending(200).into_iter();
            for i in 0..taken {
                assert_eq!(iter.next().unwrap().0, key(i));
            }
            drop(iter);
        }
    }

    #[test]
    fn test_ctext_map_send_and_sync() {
        let map = ascending(300);
        thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| assert_eq!(map.iter().count(), 300));
            }
        });
        let mut moved = thread::spawn(move || map).join().unwrap();
        assert_eq!(moved.remove(&key(7)), Some("7".to_string()));
        moved.check();
    }
}
