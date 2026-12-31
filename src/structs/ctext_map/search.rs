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

//! # Key search
//!
//! Finds the entry for a key, or the position where the key belongs.
//!
//! Lifted from the Rust standard library, `alloc/src/collections/btree/search.rs` in
//! `nightly-2026-10-04`. Copyright (c) The Rust Project Contributors, used under the
//! MIT licence, which is reproduced in `NOTICE`. The changes are listed in
//! [`ctext_map`](super).

use std::cmp::Ordering;

use SearchResult::*;

use super::node::ForceResult::*;
use super::node::{Handle, NodeRef, marker};

pub(super) enum SearchResult<BorrowType, FoundType, GoDownType> {
    Found(Handle<NodeRef<BorrowType, FoundType>, marker::KV>),
    GoDown(Handle<NodeRef<BorrowType, GoDownType>, marker::Edge>),
}

pub(super) enum IndexResult {
    KV(usize),
    Edge(usize),
}

impl<BorrowType: marker::BorrowType> NodeRef<BorrowType, marker::LeafOrInternal> {
    /// Looks up a given key in a (sub)tree headed by the node, recursively.
    /// Returns a `Found` with the handle of the matching KV, if any. Otherwise,
    /// returns a `GoDown` with the handle of the leaf edge where the key belongs.
    ///
    /// The result is meaningful only if the tree is ordered by key, like the tree
    /// in a `BTreeMap` is.
    pub(super) fn search_tree(
        mut self,
        key: &str,
    ) -> SearchResult<BorrowType, marker::LeafOrInternal, marker::Leaf> {
        loop {
            self = match self.search_node(key) {
                Found(handle) => return Found(handle),
                GoDown(handle) => match handle.force() {
                    Leaf(leaf) => return GoDown(leaf),
                    Internal(internal) => internal.descend(),
                },
            }
        }
    }
}

impl<BorrowType, Type> NodeRef<BorrowType, Type> {
    /// Looks up a given key in the node, without recursion.
    /// Returns a `Found` with the handle of the matching KV, if any. Otherwise,
    /// returns a `GoDown` with the handle of the edge where the key might be found
    /// (if the node is internal) or where the key can be inserted.
    ///
    /// The result is meaningful only if the tree is ordered by key, like the tree
    /// in a `BTreeMap` is.
    pub(super) fn search_node(
        self,
        key: &str,
    ) -> SearchResult<BorrowType, Type, Type> {
        // ignore-tidy-undocumented-unsafe
        match unsafe { self.find_key_index(key, 0) } {
            // ignore-tidy-undocumented-unsafe
            IndexResult::KV(idx) => Found(unsafe { Handle::new_kv(self, idx) }),
            // ignore-tidy-undocumented-unsafe
            IndexResult::Edge(idx) => GoDown(unsafe { Handle::new_edge(self, idx) }),
        }
    }

    /// Returns either the KV index in the node at which the key (or an equivalent)
    /// exists, or the edge index where the key belongs, starting from a particular index.
    ///
    /// The result is meaningful only if the tree is ordered by key, like the tree
    /// in a `BTreeMap` is.
    ///
    /// # Safety
    /// `start_index` must be a valid edge index for the node.
    unsafe fn find_key_index(&self, key: &str, start_index: usize) -> IndexResult {
        let node = self.reborrow();
        let keys = node.keys();
        debug_assert!(start_index <= keys.len());
        // ignore-tidy-undocumented-unsafe
        for (offset, k) in unsafe { keys.get_unchecked(start_index..) }.iter().enumerate() {
            match key.cmp(k.as_str()) {
                Ordering::Greater => {}
                Ordering::Equal => return IndexResult::KV(start_index + offset),
                Ordering::Less => return IndexResult::Edge(start_index + offset),
            }
        }
        IndexResult::Edge(keys.len())
    }

}
