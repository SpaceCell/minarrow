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

//! # Entries
//!
//! Position of a key in the map, through which entries are inserted, replaced and
//! removed.
//!
//! Lifted from the Rust standard library, `alloc/src/collections/btree/map/entry.rs` in
//! `nightly-2026-10-04`. Copyright (c) The Rust Project Contributors, used under the
//! MIT licence, which is reproduced in `NOTICE`. The changes are listed in
//! [`ctext_map`](super::super).

use std::mem;

use crate::structs::utf8::Utf8;

use super::super::borrow::DormantMutRef;
use super::super::node::{Handle, NodeRef, marker};
use super::CTextMap;

/// A view into a single entry in a map, which may either be vacant or occupied.
pub(super) enum Entry<'a> {
    /// A vacant entry.
    Vacant(VacantEntry<'a>),

    /// An occupied entry.
    Occupied(OccupiedEntry<'a>),
}

/// A view into a vacant entry in a `CTextMap`.
/// It is part of the [`Entry`] enum.
pub(super) struct VacantEntry<'a> {
    pub(super) key: Utf8,
    /// `None` for a (empty) map without root
    pub(super) handle: Option<Handle<NodeRef<marker::Mut<'a>, marker::Leaf>, marker::Edge>>,
    pub(super) dormant_map: DormantMutRef<'a, CTextMap>,
}

/// A view into an occupied entry in a `CTextMap`.
/// It is part of the [`Entry`] enum.
pub(super) struct OccupiedEntry<'a> {
    pub(super) handle: Handle<NodeRef<marker::Mut<'a>, marker::LeafOrInternal>, marker::KV>,
    pub(super) dormant_map: DormantMutRef<'a, CTextMap>,
}

impl<'a> VacantEntry<'a> {
    /// Sets the value of the entry with the `VacantEntry`'s key.
    pub(super) fn insert(mut self, value: Utf8) {
        match self.handle {
            None => {
                // SAFETY: There is no tree yet so no reference to it exists.
                let map = unsafe { self.dormant_map.reborrow() };
                let mut root = NodeRef::new_leaf();
                root.borrow_mut().push(self.key, value);
                map.set_root(root.forget_type());
            }
            Some(handle) => {
                handle.insert_recursing(self.key, value, |ins| {
                    drop(ins.left);
                    // SAFETY: Pushing a new root node doesn't invalidate
                    // handles to existing nodes.
                    let map = unsafe { self.dormant_map.reborrow() };
                    let mut root = map.take_root().unwrap(); // same as ins.left
                    root.push_internal_level().push(ins.kv.0, ins.kv.1, ins.right);
                    map.set_root(root);
                });
            }
        }

        // SAFETY: modifying the length doesn't invalidate handles to existing nodes.
        unsafe { self.dormant_map.reborrow().length += 1 };
    }
}

impl<'a> OccupiedEntry<'a> {
    /// Gets a mutable reference to the value in the entry.
    fn get_mut(&mut self) -> &mut Utf8 {
        self.handle.kv_mut().1
    }

    /// Sets the value of the entry with the `OccupiedEntry`'s key,
    /// and returns the entry's old value.
    pub(super) fn insert(&mut self, value: Utf8) -> Utf8 {
        mem::replace(self.get_mut(), value)
    }

    // Body of `remove_entry`, probably separate because the name reflects the returned pair.
    pub(super) fn remove_kv(self) -> (Utf8, Utf8) {
        let mut emptied_internal_root = false;
        let (old_kv, _) = self.handle.remove_kv_tracking(|| emptied_internal_root = true);
        // SAFETY: we consumed the intermediate root borrow, `self.handle`.
        let map = unsafe { self.dormant_map.awaken() };
        map.length -= 1;
        if emptied_internal_root {
            let mut root = map.take_root().unwrap();
            root.pop_internal_level();
            map.set_root(root);
        }
        old_kv
    }
}
