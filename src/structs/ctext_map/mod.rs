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

//! # **CTextMap Module** - *Ordered Text Map with a C-ABI Compatible Layout*
//!
//! Provides the `CTextMap` type, an ordered map of text keys to text values with a C-ABI
//! compatible layout. Minarrow uses it for the metadata of fields, tables and schemas.
//!
//! `CTextMap` is the standard library's `BTreeMap`, lifted into Minarrow and limited to
//! [`Utf8`](crate::Utf8) keys and values. The standard library can change its node
//! layout and balancing rules in any release, whereas here they are fixed.
//!
//! ## Structure
//! - `map.rs`: the public `CTextMap` type and its iterator
//! - `map/entry.rs`: insertion, replacement and removal at a position in the map
//! - `node.rs`: node layout, splitting, merging and rebalancing
//! - `navigate.rs`: iteration in key order, and freeing of nodes
//! - `search.rs`: key lookup
//! - `remove.rs` and `fix.rs`: removal, and restoring the minimum node size after it
//! - `borrow.rs` and `mem.rs`: borrowing utilities
//!
//! ## Layout guarantee
//! Nodes store up to 11 entries, and every node except the root stores at least 5. All
//! leaves are at the same depth, which is the `height` of the map. These rules are fixed
//! along with the field positions, which allows separately compiled programs to modify
//! the same map when they share an allocator. Changing any of them is a breaking change
//! to the layout.
//!
//! ## Origin
//! Lifted from `library/alloc/src/collections/btree` in the Rust standard library, as
//! distributed with the `nightly-2026-10-04` toolchain:
//! `rustc 1.101.0-nightly (db8f076d2 2026-10-03)`. The files keep their original names
//! to allow comparison with later releases.
//!
//! Copyright (c) The Rust Project Contributors, used under the MIT licence, which is
//! reproduced in `NOTICE`.
//!
//! ## Changes to the original
//! The search, insertion, splitting, merging and removal logic is unchanged, and the
//! original comments are kept where their code remains. Some of them refer to parts of
//! `BTreeMap` that are not included, such as `ValMut` and `deallocating_next_back`.
//!
//! *Layout*
//! - `#[repr(C)]` is added to the map and to `LeafNode`.
//! - The map stores the pointer and height of its root in separate fields, in place of
//!   `Option<Root>`. `NodeRef::from_raw_parts`, `Root::into_raw_parts` and the
//!   `root_node`, `root_node_mut`, `take_root` and `set_root` methods convert between
//!   the two. Code that adds or removes a tree level takes the root out of the map and
//!   stores it again afterwards. `clear` also resets the height.
//! - `Send` and `Sync` are implemented for the map, as its root field is now a pointer.
//!
//! *Types*
//! - Keys and values are `Utf8`, and the `K` and `V` parameters are removed. Lookup
//!   receives a `&str`, in place of a borrowed form of `K`.
//! - `get`, `insert`, `remove` and `iter` use `&str` and `String` in their signatures.
//! - Cloning calls `Utf8::clone_utf8`.
//!
//! *Nightly features*
//! - The allocator parameter is removed. Nodes are allocated with `Box` and freed with
//!   `std::alloc::dealloc`.
//! - `process::abort` replaces `intrinsics::abort_immediate`.
//! - `Hash` calls `write_usize` for the length, which is the default behaviour of
//!   `write_length_prefix`.
//! - `TrustedLen`, `extend_one`, `const` trait implementations, `may_dangle` and the
//!   stability attributes are removed.
//!
//! *Removed*
//! - `BTreeSet`.
//! - Methods that metadata does not use, which leaves `new`, `clear`, `get`, `insert`,
//!   `remove`, `iter`, `len` and `is_empty`. The entry types are private.
//! - Code that only those methods used: `append.rs`, `merge_iter.rs`, `split.rs`,
//!   `set_val.rs`, `dedup_sorted_iter.rs`, range and bound searches, cursors, mutable
//!   and reverse iteration, and the repair of whole tree borders.
//! - `VacantEntry::insert_entry` is reduced to `insert`, and no longer returns the
//!   occupied entry.
//!
//! *Added*
//! - `#[inline(always)]` on `IntoIter::dying_next`, to avoid a function call for every
//!   entry when a map is dropped.
//! - Conversion to and from `BTreeMap<String, String>`.
//! - Compile-time checks on the size and field positions of the map and its nodes.

mod borrow;
mod fix;
mod map;
mod mem;
mod navigate;
mod node;
mod remove;
mod search;

pub use map::{CTextMap, Iter};
