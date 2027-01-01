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

//! # Navigation
//!
//! Moves between the entries of the tree in key order, and frees nodes along the way
//! when the map is consumed.
//!
//! Lifted from the Rust standard library, `alloc/src/collections/btree/navigate.rs` in
//! `nightly-2026-10-04`. Copyright (c) The Rust Project Contributors, used under the
//! MIT licence, which is reproduced in `NOTICE`. The changes are listed in
//! [`ctext_map`](super).

use std::{hint, ptr};

use crate::structs::utf8::Utf8;

use super::node::ForceResult::*;
use super::node::{Handle, NodeRef, marker};

enum LazyLeafHandle<BorrowType> {
    Root(NodeRef<BorrowType, marker::LeafOrInternal>), // not yet descended
    Edge(Handle<NodeRef<BorrowType, marker::Leaf>, marker::Edge>),
}

pub(super) struct LazyLeafRange<BorrowType> {
    front: Option<LazyLeafHandle<BorrowType>>,
}

impl<BorrowType> LazyLeafRange<BorrowType> {
    pub(super) fn none() -> Self {
        LazyLeafRange { front: None }
    }
}

impl<'a> LazyLeafRange<marker::Immut<'a>> {
    #[inline]
    pub(super) unsafe fn next_unchecked(&mut self) -> (&'a Utf8, &'a Utf8) {
        // SAFETY: Upheld by caller.
        unsafe { self.init_front().unwrap().next_unchecked() }
    }
}

impl LazyLeafRange<marker::Dying> {
    fn take_front(
        &mut self,
    ) -> Option<Handle<NodeRef<marker::Dying, marker::Leaf>, marker::Edge>> {
        match self.front.take()? {
            LazyLeafHandle::Root(root) => Some(root.first_leaf_edge()),
            LazyLeafHandle::Edge(edge) => Some(edge),
        }
    }

    #[inline]
    pub(super) unsafe fn deallocating_next_unchecked(
        &mut self,
    ) -> Handle<NodeRef<marker::Dying, marker::LeafOrInternal>, marker::KV> {
        debug_assert!(self.front.is_some());
        let front = self.init_front().unwrap();
        // ignore-tidy-undocumented-unsafe
        unsafe { front.deallocating_next_unchecked() }
    }

    #[inline]
    pub(super) fn deallocating_end(&mut self) {
        if let Some(front) = self.take_front() {
            front.deallocating_end()
        }
    }
}

impl<BorrowType: marker::BorrowType> LazyLeafRange<BorrowType> {
    fn init_front(
        &mut self,
    ) -> Option<&mut Handle<NodeRef<BorrowType, marker::Leaf>, marker::Edge>> {
        if let Some(LazyLeafHandle::Root(root)) = &self.front {
            // ignore-tidy-undocumented-unsafe
            self.front = Some(LazyLeafHandle::Edge(unsafe { ptr::read(root) }.first_leaf_edge()));
        }
        match &mut self.front {
            None => None,
            Some(LazyLeafHandle::Edge(edge)) => Some(edge),
            // SAFETY: the code above would have replaced it.
            Some(LazyLeafHandle::Root(_)) => unsafe { hint::unreachable_unchecked() },
        }
    }
}

impl<BorrowType: marker::BorrowType> NodeRef<BorrowType, marker::LeafOrInternal> {
    /// Returns the range over an entire tree, starting before its first entry.
    pub(super) fn full_range(self) -> LazyLeafRange<BorrowType> {
        LazyLeafRange { front: Some(LazyLeafHandle::Root(self)) }
    }
}

impl<BorrowType: marker::BorrowType> Handle<NodeRef<BorrowType, marker::Leaf>, marker::Edge> {
    /// Given a leaf edge handle, returns [`Result::Ok`] with a handle to the neighboring KV
    /// on the right side, which is either in the same leaf node or in an ancestor node.
    /// If the leaf edge is the last one in the tree, returns [`Result::Err`] with the root node.
    pub(super) fn next_kv(
        self,
    ) -> Result<
        Handle<NodeRef<BorrowType, marker::LeafOrInternal>, marker::KV>,
        NodeRef<BorrowType, marker::LeafOrInternal>,
    > {
        let mut edge = self.forget_node_type();
        loop {
            edge = match edge.right_kv() {
                Ok(kv) => return Ok(kv),
                Err(last_edge) => match last_edge.into_node().ascend() {
                    Ok(parent_edge) => parent_edge.forget_node_type(),
                    Err(root) => return Err(root),
                },
            }
        }
    }
}

impl Handle<NodeRef<marker::Dying, marker::Leaf>, marker::Edge> {
    /// Given a leaf edge handle into a dying tree, returns the next leaf edge
    /// on the right side, and the key-value pair in between, if they exist.
    ///
    /// If the given edge is the last one in a leaf, this method deallocates
    /// the leaf, as well as any ancestor nodes whose last edge was reached.
    /// This implies that if no more key-value pair follows, the entire tree
    /// will have been deallocated and there is nothing left to return.
    ///
    /// # Safety
    /// - The given edge must not have been previously returned by counterpart
    ///   `deallocating_next_back`.
    /// - The returned KV handle is only valid to access the key and value,
    ///   and only valid until the next call to a `deallocating_` method.
    unsafe fn deallocating_next(
        self,
    ) -> Option<(Self, Handle<NodeRef<marker::Dying, marker::LeafOrInternal>, marker::KV>)> {
        let mut edge = self.forget_node_type();
        loop {
            edge = match edge.right_kv() {
                // ignore-tidy-undocumented-unsafe
                Ok(kv) => return Some((unsafe { ptr::read(&kv) }.next_leaf_edge(), kv)),
                Err(last_edge) => {
                    // ignore-tidy-undocumented-unsafe
                    match unsafe { last_edge.into_node().deallocate_and_ascend() } {
                        Some(parent_edge) => parent_edge.forget_node_type(),
                        None => return None,
                    }
                }
            }
        }
    }

    /// Deallocates a pile of nodes from the leaf up to the root.
    /// This is the only way to deallocate the remainder of a tree after
    /// `deallocating_next` and `deallocating_next_back` have been nibbling at
    /// both sides of the tree, and have hit the same edge. As it is intended
    /// only to be called when all keys and values have been returned,
    /// no cleanup is done on any of the keys or values.
    fn deallocating_end(self) {
        let mut edge = self.forget_node_type();
        while let Some(parent_edge) =
            // ignore-tidy-undocumented-unsafe
            unsafe { edge.into_node().deallocate_and_ascend() }
        {
            edge = parent_edge.forget_node_type();
        }
    }
}

impl<'a> Handle<NodeRef<marker::Immut<'a>, marker::Leaf>, marker::Edge> {
    /// Moves the leaf edge handle to the next leaf edge and returns references to the
    /// key and value in between.
    ///
    /// # Safety
    /// There must be another KV in the direction travelled.
    unsafe fn next_unchecked(&mut self) -> (&'a Utf8, &'a Utf8) {
        super::mem::replace(self, |leaf_edge| {
            let kv = leaf_edge.next_kv().ok().unwrap();
            (kv.next_leaf_edge(), kv.into_kv())
        })
    }
}

impl Handle<NodeRef<marker::Dying, marker::Leaf>, marker::Edge> {
    /// Moves the leaf edge handle to the next leaf edge and returns the key and value
    /// in between, deallocating any node left behind while leaving the corresponding
    /// edge in its parent node dangling.
    ///
    /// # Safety
    /// - There must be another KV in the direction travelled.
    /// - That KV was not previously returned by counterpart
    ///   `deallocating_next_back_unchecked` on any copy of the handles
    ///   being used to traverse the tree.
    ///
    /// The only safe way to proceed with the updated handle is to compare it, drop it,
    /// or call this method or counterpart `deallocating_next_back_unchecked` again.
    unsafe fn deallocating_next_unchecked(
        &mut self,
    ) -> Handle<NodeRef<marker::Dying, marker::LeafOrInternal>, marker::KV> {
        // ignore-tidy-undocumented-unsafe
        super::mem::replace(self, |leaf_edge| unsafe {
            leaf_edge.deallocating_next().unwrap()
        })
    }
}

impl<BorrowType: marker::BorrowType> NodeRef<BorrowType, marker::LeafOrInternal> {
    /// Returns the leftmost leaf edge in or underneath a node - in other words, the edge
    /// you need first when navigating forward (or last when navigating backward).
    #[inline]
    pub(super) fn first_leaf_edge(self) -> Handle<NodeRef<BorrowType, marker::Leaf>, marker::Edge> {
        let mut node = self;
        loop {
            match node.force() {
                Leaf(leaf) => return leaf.first_edge(),
                Internal(internal) => node = internal.first_edge().descend(),
            }
        }
    }

    /// Returns the rightmost leaf edge in or underneath a node - in other words, the edge
    /// you need last when navigating forward (or first when navigating backward).
    #[inline]
    pub(super) fn last_leaf_edge(self) -> Handle<NodeRef<BorrowType, marker::Leaf>, marker::Edge> {
        let mut node = self;
        loop {
            match node.force() {
                Leaf(leaf) => return leaf.last_edge(),
                Internal(internal) => node = internal.last_edge().descend(),
            }
        }
    }
}

impl<BorrowType: marker::BorrowType>
    Handle<NodeRef<BorrowType, marker::LeafOrInternal>, marker::KV>
{
    /// Returns the leaf edge closest to a KV for forward navigation.
    pub(super) fn next_leaf_edge(self) -> Handle<NodeRef<BorrowType, marker::Leaf>, marker::Edge> {
        match self.force() {
            Leaf(leaf_kv) => leaf_kv.right_edge(),
            Internal(internal_kv) => {
                let next_internal_edge = internal_kv.right_edge();
                next_internal_edge.descend().first_leaf_edge()
            }
        }
    }
}
