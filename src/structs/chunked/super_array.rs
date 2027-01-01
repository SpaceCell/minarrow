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

//! # **SuperArray** - *Holds multiple arrays for chunked data partitioning, streaming + fast memIO*
//!
//! Contains SuperArray, a higher-order container representing a logical column split into
//! multiple immutable `Array` chunks with optional shared field metadata.
//!
//! ## Overview
//! - Equivalent to Apache Arrow's `ChunkedArray`.
//! - Stores an ordered list of `Array` segments with shared field metadata.
//! - Chunk lengths may vary.
//! - A solid fit for append-only patterns, partitioned storage, and streaming data ingestion.
//!
//! ## Field Metadata
//! - Field metadata is stored once at the SuperArray level, not per-chunk.
//! - Use `from_arrays()` when the chunks have no field metadata, for example when
//!   batches from a raw stream are combined.
//! - Use `from_arrays_with_field()` when field metadata is required
//!
//! ## Mixed chunk types (`allow_mixed_array_batches` feature)
//! By default, all chunks in a `SuperArray` must have the same `ArrowType`.
//! The `allow_mixed_array_batches` feature permits different chunk types when
//! no `Field` is attached.
//!
//! A `Field` defines the type of every chunk and therefore always requires
//! type uniformity, regardless of this feature. Attaching a field to mixed
//! chunks is rejected.
//!
//! With `allow_mixed_array_batches` enabled, [`check_type_uniformity`] reports
//! whether all chunks have the same `ArrowType`. Operations that require a
//! uniform type, including consolidation, rechunking, FFI export, and field
//! attachment, can use this check before proceeding.
//!
//! Field-based constructors and `push_field_array` also provide `try_*`
//! variants that return `Result` when runtime data may not match the required
//! type.
//!
//! Mixed cases cannot be used in `SuperTable` and are rejected at the boundary
//! as it would violate contractual `Field`-based guarantees. Hence, these are
//! intended for transient workloads only.
//!
//! ## Apache Arrow / Polars bridges (`cast_arrow` / `cast_polars` features)
//! - `to_apache_arrow()` exports each chunk as an arrow-rs `ArrayRef`.
//! - `to_polars()` builds a polars `Series` whose internal chunks mirror the SuperArray.
//! - `from_apache_arrow(name, &[ArrayRef])` and `from_polars(&Series)`
//!   recover dtype + field metadata across chunks.
//! - Each panicking method has a `try_*` sibling returning `Result<_, MinarrowError>`.
//! - `&Series` can be converted via `(&series).into()` for ergonomic call sites.

use std::fmt::{Display, Formatter};
use std::iter::FromIterator;
use std::sync::Arc;

use ::vec64::CVec;
#[cfg(feature = "views")]
use crate::ArrayV;
#[cfg(feature = "views")]
use crate::SuperArrayV;
use crate::enums::{error::MinarrowError, shape_dim::ShapeDim};
use crate::ffi::arrow_dtype::ArrowType;
#[cfg(feature = "shared_dict")]
use crate::structs::dictionary::CategoryManagerT;
#[cfg(feature = "size")]
use crate::traits::byte_size::ByteSize;
use crate::traits::consolidate::Consolidate;
use crate::traits::{concatenate::Concatenate, print::nested_text, shape::Shape};
use crate::{Array, Field, FieldArray};

/// Strategy for rechunking arrays and tables.
///
/// Defines how to redistribute data across chunks/batches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RechunkStrategy {
    /// Rechunk into uniform chunks of the specified element/row count.
    Count(usize),
    /// Rechunk targeting a specific memory size per chunk in bytes.
    #[cfg(feature = "size")]
    Memory(usize),
    /// Rechunk using a default size of 8192 elements/rows.
    Auto,
}

/// # SuperArray
///
/// Higher-order container for multiple immutable `Array` chunks with optional shared field metadata.
///
/// ## Description
/// - Stores an ordered sequence of `Array` chunks with a single optional `Field` for all.
/// - Equivalent to Apache Arrow's `ChunkedArray` when sent over FFI, where it is treated
///   as a single logical column.
/// - It can also serve as an unbounded or continuously growing
///   collection of segments, making it useful for streaming ingestion and partitioned storage.
/// - Chunk lengths may vary without restriction.
///
/// ## Field Metadata
/// - Field metadata is stored once at the SuperArray level.
/// - Field may be `None` for chunks without field metadata, for example batches
///   combined from a raw stream.
/// - Use `field()` to access metadata optionally, `field_ref()` when metadata is required.
///
/// ## Example
/// ```ignore
/// // From raw arrays without field metadata
/// let sa = SuperArray::from_arrays(vec![arr1, arr2]);
/// assert!(sa.field().is_none());
///
/// // From arrays with field metadata
/// let sa = SuperArray::from_arrays_with_field(
///     vec![arr1, arr2],
///     Field::new("col", ArrowType::Int32, false, None)
/// );
/// assert_eq!(sa.field().unwrap().name, "col");
///
/// // From FieldArrays (extracts field from first)
/// let sa = SuperArray::from_field_array_chunks(vec![fa1, fa2]);
/// assert_eq!(sa.field().unwrap().name, fa1.field.name);
/// ```
#[derive(Clone, Debug)]
pub struct SuperArray {
    /// The underlying array chunks.
    pub chunks: Vec<Array>,
    /// Optional field metadata, shared by all chunks.
    pub field: Option<Arc<Field>>,
    /// Optional null counts per chunk. If present, must have same length as `chunks`.
    pub null_counts: Option<CVec<usize>>,
    /// Shared category dictionary for this column when its type is
    /// categorical and the `shared_dict` feature is on. Sibling chunks
    /// pushed into the same `SuperArray` all share this manager's
    /// dictionary, so codes are mutually meaningful across them. New
    /// values arrive via `push(chunk)`.
    #[cfg(feature = "shared_dict")]
    pub(crate) category_manager: Option<CategoryManagerT>,
}

impl PartialEq for SuperArray {
    /// Equality compares chunk data, field metadata, and null counts. The
    /// `category_manager` is derived from `chunks` and not compared.
    fn eq(&self, other: &Self) -> bool {
        self.chunks == other.chunks
            && self.field == other.field
            && self.null_counts == other.null_counts
    }
}

impl SuperArray {
    // Constructors

    /// Constructs an empty SuperArray with no field metadata.
    #[inline]
    pub fn new() -> Self {
        Self {
            chunks: Vec::new(),
            field: None,
            null_counts: None,
            #[cfg(feature = "shared_dict")]
            category_manager: None,
        }
    }

    /// Constructs a SuperArray from raw `Array` chunks without field metadata.
    ///
    /// Use this for streaming consolidation patterns where field metadata is not needed.
    ///
    /// # Panics
    /// Panics if chunks have mismatched types, unless the
    /// `allow_mixed_array_batches` feature is on.
    pub fn from_arrays(chunks: Vec<Array>) -> Self {
        #[cfg(not(feature = "allow_mixed_array_batches"))]
        if chunks.len() > 1 {
            let dtype = chunks[0].arrow_type();
            for (i, chunk) in chunks.iter().enumerate().skip(1) {
                assert_eq!(
                    chunk.arrow_type(),
                    dtype,
                    "Chunk {i} ArrowType mismatch (expected {:?}, got {:?})",
                    dtype,
                    chunk.arrow_type()
                );
            }
        }
        #[cfg_attr(not(feature = "shared_dict"), allow(unused_mut))]
        let mut sa = Self {
            chunks,
            field: None,
            null_counts: None,
            #[cfg(feature = "shared_dict")]
            category_manager: None,
        };
        #[cfg(feature = "shared_dict")]
        sa.rebuild_category_manager();
        sa
    }

    /// Constructs a SuperArray from raw `Array` chunks with field metadata.
    ///
    /// The field metadata applies to all chunks (they represent the same logical column).
    ///
    /// # Panics
    /// Panics if any chunk does not match the field type. A `Field` present
    /// on a SuperArray always describes every chunk, so this holds with the
    /// `allow_mixed_array_batches` feature on as well. Mixed chunks belong
    /// in the field-free constructors, and `try_from_arrays_with_field` is
    /// the fallible equivalent.
    pub fn from_arrays_with_field(chunks: Vec<Array>, field: impl Into<Arc<Field>>) -> Self {
        match Self::try_from_arrays_with_field(chunks, field) {
            Ok(sa) => sa,
            Err(e) => panic!("{e}"),
        }
    }

    /// Fallible form of `from_arrays_with_field`.
    ///
    /// Returns an error instead of panicking when a chunk does not match the
    /// field type. This is appropriate for callers assembling from runtime data, where a
    /// mismatch is an expected condition rather than a programming defect.
    pub fn try_from_arrays_with_field(
        chunks: Vec<Array>,
        field: impl Into<Arc<Field>>,
    ) -> Result<Self, MinarrowError> {
        let field = field.into();

        for (i, chunk) in chunks.iter().enumerate() {
            if chunk.arrow_type() != field.dtype {
                return Err(MinarrowError::IncompatibleTypeError {
                    from: "Array",
                    to: "SuperArray",
                    message: Some(format!(
                        "Chunk {i} ArrowType mismatch (expected {:?}, got {:?})",
                        field.dtype,
                        chunk.arrow_type()
                    )),
                });
            }
        }

        #[cfg_attr(not(feature = "shared_dict"), allow(unused_mut))]
        let mut sa = Self {
            chunks,
            field: Some(field),
            null_counts: None,
            #[cfg(feature = "shared_dict")]
            category_manager: None,
        };
        #[cfg(feature = "shared_dict")]
        sa.rebuild_category_manager();
        Ok(sa)
    }

    /// Constructs a SuperArray from raw `Array` chunks with null counts.
    ///
    /// # Panics
    /// 1. If null_counts length does not match chunks length.
    /// 2. On mismatched chunk types, unless the `allow_mixed_array_batches`feature is on.
    pub fn from_arrays_nc(chunks: Vec<Array>, null_counts: Vec<usize>) -> Self {
        assert_eq!(
            chunks.len(),
            null_counts.len(),
            "null_counts length ({}) must match chunks length ({})",
            null_counts.len(),
            chunks.len()
        );

        #[cfg(not(feature = "allow_mixed_array_batches"))]
        if chunks.len() > 1 {
            let dtype = chunks[0].arrow_type();
            for (i, chunk) in chunks.iter().enumerate().skip(1) {
                assert_eq!(
                    chunk.arrow_type(),
                    dtype,
                    "Chunk {i} ArrowType mismatch (expected {:?}, got {:?})",
                    dtype,
                    chunk.arrow_type()
                );
            }
        }

        #[cfg_attr(not(feature = "shared_dict"), allow(unused_mut))]
        let mut sa = Self {
            chunks,
            field: None,
            null_counts: Some(null_counts.into()),
            #[cfg(feature = "shared_dict")]
            category_manager: None,
        };
        #[cfg(feature = "shared_dict")]
        sa.rebuild_category_manager();
        sa
    }

    /// Constructs a SuperArray from `FieldArray` chunks.
    ///
    /// Extracts field metadata and null counts from the chunks.
    ///
    /// ## Panics
    /// Panics if chunks is empty, or on a type, nullability, or field name
    /// mismatch between chunks. Every `FieldArray` carries a `Field`, and a
    /// `Field` present on a SuperArray always describes every chunk, so these
    /// checks hold with the `allow_mixed_array_batches` feature on as well.
    /// `try_from_field_array_chunks` is the fallible equivalent.
    pub fn from_field_array_chunks(chunks: Vec<FieldArray>) -> Self {
        match Self::try_from_field_array_chunks(chunks) {
            Ok(sa) => sa,
            Err(e) => panic!("{e}"),
        }
    }

    /// Fallible form of `from_field_array_chunks`.
    ///
    /// Returns an error instead of panicking when the chunk list is empty or
    /// when the chunks' fields disagree on type, nullability, or name. This
    /// suits callers assembling from runtime data, where a mismatch is an
    /// expected condition rather than a programming defect.
    pub fn try_from_field_array_chunks(chunks: Vec<FieldArray>) -> Result<Self, MinarrowError> {
        if chunks.is_empty() {
            return Err(MinarrowError::ShapeError {
                message: "from_field_array_chunks: input chunks cannot be empty".to_string(),
            });
        }

        let field = chunks[0].field.clone();

        for (i, fa) in chunks.iter().enumerate().skip(1) {
            if fa.field.dtype != field.dtype {
                return Err(MinarrowError::IncompatibleTypeError {
                    from: "FieldArray",
                    to: "SuperArray",
                    message: Some(format!(
                        "Chunk {i} ArrowType mismatch (expected {:?}, got {:?})",
                        field.dtype, fa.field.dtype
                    )),
                });
            }
            if fa.field.nullable != field.nullable {
                return Err(MinarrowError::IncompatibleTypeError {
                    from: "FieldArray",
                    to: "SuperArray",
                    message: Some(format!("Chunk {i} nullability mismatch")),
                });
            }
            if fa.field.name != field.name {
                return Err(MinarrowError::IncompatibleTypeError {
                    from: "FieldArray",
                    to: "SuperArray",
                    message: Some(format!(
                        "Chunk {i} field name mismatch (expected '{}', got '{}')",
                        field.name, fa.field.name
                    )),
                });
            }
        }

        let null_counts = chunks.iter().map(|fa| fa.null_count).collect();
        let arrays = chunks.into_iter().map(|fa| fa.array).collect();

        #[cfg_attr(not(feature = "shared_dict"), allow(unused_mut))]
        let mut sa = Self {
            chunks: arrays,
            field: Some(field),
            null_counts: Some(null_counts),
            #[cfg(feature = "shared_dict")]
            category_manager: None,
        };
        #[cfg(feature = "shared_dict")]
        sa.rebuild_category_manager();
        Ok(sa)
    }

    /// Construct from `Vec<FieldArray>`.
    ///
    /// Alias for `from_field_array_chunks`.
    pub fn from_chunks(chunks: Vec<FieldArray>) -> Self {
        Self::from_field_array_chunks(chunks)
    }

    /// Materialises a `SuperArray` from an existing slice of `ArrayView` tuples,
    /// using the provided field metadata (applied to all slices).
    ///
    /// ## Panics
    /// Panics if the slice list is empty, or if any slice's type or
    /// nullability does not match the provided field. A `Field` present on a
    /// SuperArray always describes every chunk, so these checks hold with the
    /// `allow_mixed_array_batches` feature on as well. `try_from_slices` is
    /// the fallible equivalent.
    #[cfg(feature = "views")]
    pub fn from_slices(slices: &[ArrayV], field: Arc<Field>) -> Self {
        match Self::try_from_slices(slices, field) {
            Ok(sa) => sa,
            Err(e) => panic!("{e}"),
        }
    }

    /// Fallible form of `from_slices`.
    ///
    /// Returns an error instead of panicking when the slice list is empty or
    /// when a slice's type or nullability does not match the provided field.
    /// This is appropriate for callers assembling from runtime data, where a mismatch is
    /// an expected condition rather than a programming defect.
    #[cfg(feature = "views")]
    pub fn try_from_slices(slices: &[ArrayV], field: Arc<Field>) -> Result<Self, MinarrowError> {
        if slices.is_empty() {
            return Err(MinarrowError::ShapeError {
                message: "from_slices requires non-empty slice".to_string(),
            });
        }

        let mut arrays = Vec::with_capacity(slices.len());
        for (i, view) in slices.iter().enumerate() {
            if view.array.arrow_type() != field.dtype {
                return Err(MinarrowError::IncompatibleTypeError {
                    from: "ArrayV",
                    to: "SuperArray",
                    message: Some(format!("Slice {i} ArrowType does not match field")),
                });
            }
            if view.array.is_nullable() != field.nullable {
                return Err(MinarrowError::IncompatibleTypeError {
                    from: "ArrayV",
                    to: "SuperArray",
                    message: Some(format!("Slice {i} nullability does not match field")),
                });
            }
            arrays.push(view.array.slice_clone(view.offset, view.len()));
        }
        let null_counts = slices.iter().map(|view| view.null_count()).collect();

        #[cfg_attr(not(feature = "shared_dict"), allow(unused_mut))]
        let mut sa = Self {
            chunks: arrays,
            field: Some(field),
            null_counts: Some(null_counts),
            #[cfg(feature = "shared_dict")]
            category_manager: None,
        };
        #[cfg(feature = "shared_dict")]
        sa.rebuild_category_manager();
        Ok(sa)
    }

    /// Returns a zero-copy view of this chunked array over the window `[offset..offset+len)`.
    ///
    /// If the chunks are fragmented in memory, access patterns may result in
    /// degraded cache locality and reduced SIMD optimisation.
    ///
    /// ## Behaviour
    /// Has field: The view receives this SuperArray's field
    /// No field:  The view has no field.
    #[cfg(feature = "views")]
    pub fn slice(&self, offset: usize, len: usize) -> SuperArrayV {
        assert!(offset + len <= self.len(), "slice out of bounds");
        let field = self.field.clone();

        let mut remaining = len;
        let mut off = offset;
        let mut slices = Vec::new();

        for chunk in &self.chunks {
            let this_len = chunk.len();
            if off >= this_len {
                off -= this_len;
                continue;
            }

            let take = remaining.min(this_len - off);
            slices.push(ArrayV::new(chunk.clone(), off, take));
            remaining -= take;

            if remaining == 0 {
                break;
            }
            off = 0;
        }

        SuperArrayV { slices, len, field }
    }

    // Metadata

    /// Returns the field metadata if present.
    #[inline]
    pub fn field(&self) -> Option<&Field> {
        self.field.as_deref()
    }

    /// Returns the field metadata, panicking if not present.
    ///
    /// Use this when field metadata is required (e.g., for schema operations).
    #[inline]
    pub fn field_ref(&self) -> &Field {
        self.field
            .as_ref()
            .expect("field_ref() called but SuperArray has no field metadata")
    }

    /// Returns `true` if this SuperArray has field metadata.
    #[inline]
    pub fn has_field(&self) -> bool {
        self.field.is_some()
    }

    /// Returns the Arc-wrapped field if present.
    #[inline]
    pub fn field_arc(&self) -> Option<&Arc<Field>> {
        self.field.as_ref()
    }

    /// Returns the Arrow physical type from the first chunk.
    ///
    /// Falls back to field metadata if no chunks present.
    ///
    /// # Panics
    /// Panics if both chunks and field are empty/None.
    #[inline]
    pub fn arrow_type(&self) -> ArrowType {
        if let Some(chunk) = self.chunks.first() {
            chunk.arrow_type()
        } else if let Some(ref field) = self.field {
            field.dtype.clone()
        } else {
            panic!("arrow_type() called on empty SuperArray with no field")
        }
    }

    /// Returns the nullability flag.
    ///
    /// # Panics
    /// Panics if field metadata is not present.
    #[inline]
    pub fn is_nullable(&self) -> bool {
        self.field_ref().nullable
    }

    /// Returns the number of logical chunks.
    #[inline]
    pub fn n_chunks(&self) -> usize {
        self.chunks.len()
    }

    /// Returns total logical length (sum of all chunk lengths).
    pub fn len(&self) -> usize {
        self.chunks.iter().map(|c| c.len()).sum()
    }

    /// Returns true if the array has no chunks or all chunks are empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n_chunks() == 0 || self.len() == 0
    }

    // Chunk Access

    /// Returns a reference to a specific chunk, if it exists.
    #[inline]
    pub fn chunk(&self, idx: usize) -> Option<&Array> {
        self.chunks.get(idx)
    }

    /// Returns the null count for a specific chunk, if available.
    #[inline]
    pub fn chunk_null_count(&self, idx: usize) -> Option<usize> {
        self.null_counts
            .as_ref()
            .and_then(|nc| nc.get(idx).copied())
    }

    // Mutation

    /// Appends a raw array chunk.
    ///
    /// If null counts are being tracked, the null count is computed from the
    /// array's null_mask. If you already know the null count, use
    /// `push_with_null_count()` to avoid recomputation.
    ///
    /// # Panics
    /// - Panics if the chunk type does not match a `Field` held by this SuperArray
    /// - SuperArrays without a Field additionally panic on a mismatch with the
    ///   existing chunks, unless the `allow_mixed_array_batches` feature is activated.
    pub fn push(&mut self, chunk: Array) {
        if let Some(ref field) = self.field {
            assert_eq!(
                chunk.arrow_type(),
                field.dtype,
                "Chunk ArrowType mismatch with field"
            );
        } else {
            #[cfg(not(feature = "allow_mixed_array_batches"))]
            if let Some(first) = self.chunks.first() {
                assert_eq!(
                    chunk.arrow_type(),
                    first.arrow_type(),
                    "Chunk ArrowType mismatch"
                );
            }
        }
        // If tracking null counts, compute from the array's null_mask
        if let Some(ref mut nc) = self.null_counts {
            nc.push(chunk.null_count());
        }
        #[cfg_attr(not(feature = "shared_dict"), allow(unused_mut))]
        let mut chunk = chunk;
        #[cfg(feature = "shared_dict")]
        CategoryManagerT::add_remap_cats(&mut self.category_manager, std::iter::once(&mut chunk));
        self.chunks.push(chunk);
    }

    /// Appends a raw array chunk with its null count.
    ///
    /// When the null count is already known this is slightly faster than `push`
    ///
    /// # Panics
    /// Panics if the chunk type does not match a `Field` this SuperArray
    /// carries. A field-free SuperArray additionally panics on a mismatch
    /// with the existing chunks, unless the `allow_mixed_array_batches`
    /// feature is on.
    pub fn push_with_null_count(&mut self, chunk: Array, null_count: usize) {
        if let Some(ref field) = self.field {
            assert_eq!(
                chunk.arrow_type(),
                field.dtype,
                "Chunk ArrowType mismatch with field"
            );
        } else {
            #[cfg(not(feature = "allow_mixed_array_batches"))]
            if let Some(first) = self.chunks.first() {
                assert_eq!(
                    chunk.arrow_type(),
                    first.arrow_type(),
                    "Chunk ArrowType mismatch"
                );
            }
        }
        #[cfg_attr(not(feature = "shared_dict"), allow(unused_mut))]
        let mut chunk = chunk;
        #[cfg(feature = "shared_dict")]
        CategoryManagerT::add_remap_cats(&mut self.category_manager, std::iter::once(&mut chunk));
        self.chunks.push(chunk);
        self.null_counts.get_or_insert_default().push(null_count);
    }

    /// Validates and appends a FieldArray chunk.
    ///
    /// If this SuperArray has no field metadata yet, it will be set from the chunk.
    ///
    /// # Panics
    /// Panics if the chunk does not match the expected type, nullability, or
    /// field name. The first push onto a SuperArray without a Field attaches the
    /// chunk's field, so every existing chunk must already match that type.
    /// SuperArray fields always describe every chunk, so these checks hold
    /// with the `allow_mixed_array_batches` feature on as well.
    /// `try_push_field_array` is the fallible equivalent.
    pub fn push_field_array(&mut self, chunk: FieldArray) {
        if let Err(e) = self.try_push_field_array(chunk) {
            panic!("{e}");
        }
    }

    /// Fallible form of `push_field_array`.
    ///
    /// Returns an error instead of panicking when the chunk does not match
    /// the SuperArray's field. On a SuperArray without a Field, it also returns an
    /// error when the existing chunks do not all match the chunk's type, as
    /// attaching the chunk's field would misdescribe them.
    ///
    /// This can suit callers appending runtime data, where mismatches are expected conditions
    /// as opposed to programming defects.
    pub fn try_push_field_array(&mut self, chunk: FieldArray) -> Result<(), MinarrowError> {
        if let Some(ref field) = self.field {
            if chunk.field.dtype != field.dtype {
                return Err(MinarrowError::IncompatibleTypeError {
                    from: "FieldArray",
                    to: "SuperArray",
                    message: Some("Chunk ArrowType mismatch".to_string()),
                });
            }
            if chunk.field.nullable != field.nullable {
                return Err(MinarrowError::IncompatibleTypeError {
                    from: "FieldArray",
                    to: "SuperArray",
                    message: Some("Chunk nullability mismatch".to_string()),
                });
            }
            if chunk.field.name != field.name {
                return Err(MinarrowError::IncompatibleTypeError {
                    from: "FieldArray",
                    to: "SuperArray",
                    message: Some("Chunk field name mismatch".to_string()),
                });
            }
        } else {
            for (i, existing) in self.chunks.iter().enumerate() {
                if existing.arrow_type() != chunk.field.dtype {
                    return Err(MinarrowError::IncompatibleTypeError {
                        from: "FieldArray",
                        to: "SuperArray",
                        message: Some(format!(
                            "Chunk {i} ArrowType mismatch: a field cannot attach to a \
                             SuperArray whose chunks are not uniformly of its type"
                        )),
                    });
                }
            }
        }

        // Set field from first push if not already set
        if self.field.is_none() {
            self.field = Some(chunk.field.clone());
        }

        #[cfg_attr(not(feature = "shared_dict"), allow(unused_mut))]
        let mut array = chunk.array;
        #[cfg(feature = "shared_dict")]
        CategoryManagerT::add_remap_cats(&mut self.category_manager, std::iter::once(&mut array));
        self.chunks.push(array);
        self.null_counts.get_or_insert_default().push(chunk.null_count);
        Ok(())
    }

    /// Inserts rows from another SuperArray (or Array) at the specified index.
    ///
    /// This is an **O(n)** operation where n is the number of elements in the chunk
    /// containing the insertion point.
    ///
    /// # Arguments
    /// * `index` - Global row position before which to insert (0 = prepend, len() = append)
    /// * `other` - SuperArray or Array to insert (via `Into<SuperArray>`)
    ///
    /// # Requirements
    /// - Array types must match
    /// - `index` must be <= `self.len()`
    ///
    /// # Strategy
    /// Finds the chunk containing the insertion point and inserts all of `other`'s data
    /// into that chunk. This may cause the target chunk to grow significantly.
    ///
    /// # Errors
    /// - `IndexError` if index > len()
    /// - Type mismatch if array types don't match
    pub fn insert_rows(
        &mut self,
        index: usize,
        other: impl Into<SuperArray>,
    ) -> Result<(), MinarrowError> {
        #[cfg_attr(not(feature = "shared_dict"), allow(unused_mut))]
        let mut other = other.into();
        let total_len = self.len();

        // Validate index
        if index > total_len {
            return Err(MinarrowError::IndexError(format!(
                "Index {} out of bounds for SuperArray of length {}",
                index, total_len
            )));
        }

        // If other is empty, nothing to do
        if other.is_empty() {
            return Ok(());
        }

        // Validate type match
        if !self.chunks.is_empty() && !other.chunks.is_empty() {
            let self_type = self.chunks[0].arrow_type();
            let other_type = other.chunks[0].arrow_type();

            if self_type != other_type {
                return Err(MinarrowError::IncompatibleTypeError {
                    from: "SuperArray",
                    to: "SuperArray",
                    message: Some(format!(
                        "Type mismatch: {:?} vs {:?}",
                        self_type, other_type
                    )),
                });
            }
        }

        // Handle empty self - just take other's data
        if self.chunks.is_empty() {
            self.chunks = other.chunks;
            self.field = other.field;
            self.null_counts = other.null_counts;
            #[cfg(feature = "shared_dict")]
            self.rebuild_category_manager();
            return Ok(());
        }

        // Find which chunk contains the insertion index
        let mut cumulative = 0;
        let mut chunk_idx = None;
        for (i, chunk) in self.chunks.iter().enumerate() {
            let chunk_len = chunk.len();

            // Check if index falls within this chunk or at its boundary
            if index <= cumulative + chunk_len {
                chunk_idx = Some((i, index - cumulative));
                break;
            }

            cumulative += chunk_len;
        }

        let (target_idx, local_index) = chunk_idx.ok_or_else(|| {
            MinarrowError::IndexError(format!("Failed to find chunk for index {}", index))
        })?;

        let target_chunk_len = self.chunks[target_idx].len();

        // Get field for split operations (required by Array::split)
        let field = self.field.clone().unwrap_or_else(|| {
            Arc::new(Field::new(
                "data",
                self.chunks[0].arrow_type(),
                self.chunks[0].is_nullable(),
                None,
            ))
        });

        // Move the inserted chunks onto the existing dictionary.
        #[cfg(feature = "shared_dict")]
        CategoryManagerT::add_remap_cats(&mut self.category_manager, other.chunks.iter_mut());

        // Handle edge cases: prepend or append to a chunk without splitting
        if local_index == 0 {
            // Insert before target chunk
            let mut new_chunks = Vec::with_capacity(self.chunks.len() + other.chunks.len());
            new_chunks.extend(self.chunks.drain(0..target_idx));
            new_chunks.extend(other.chunks.into_iter());
            new_chunks.extend(self.chunks.drain(..));
            self.chunks = new_chunks;
            // Note: null_counts tracking is invalidated by this operation
            self.null_counts = None;
        } else if local_index == target_chunk_len {
            // Insert after target chunk
            let mut new_chunks = Vec::with_capacity(self.chunks.len() + other.chunks.len());
            new_chunks.extend(self.chunks.drain(0..=target_idx));
            new_chunks.extend(other.chunks.into_iter());
            new_chunks.extend(self.chunks.drain(..));
            self.chunks = new_chunks;
            // Note: null_counts tracking is invalidated by this operation
            self.null_counts = None;
        } else {
            // Split the target chunk at the insertion point
            let target_chunk = self.chunks.remove(target_idx);
            let split_result = target_chunk.split(local_index, &field)?;
            let split_arrays: Vec<Array> = split_result.chunks;

            // Build new chunk list: left chunk + other's chunks + right chunk
            let mut new_chunks = Vec::with_capacity(self.chunks.len() + other.chunks.len() + 2);

            // Add chunks before target
            new_chunks.extend(self.chunks.drain(0..target_idx));

            // Add left half of split
            new_chunks.push(split_arrays[0].clone());

            // Add other's chunks
            new_chunks.extend(other.chunks.into_iter());

            // Add right half of split
            new_chunks.push(split_arrays[1].clone());

            // Add remaining chunks after target
            new_chunks.extend(self.chunks.drain(..));

            self.chunks = new_chunks;
            // Note: null_counts tracking is invalidated by this operation
            self.null_counts = None;
        }

        Ok(())
    }

    /// Rechunks the array according to the specified strategy.
    ///
    /// Redistributes data across chunks using an efficient incremental approach
    /// that avoids full materialisation:
    /// - `Count(n)`: Creates chunks of `n` elements. The last chunk may be smaller.
    /// - `Auto`: Uses a default size of 8192 elements
    /// - `Memory(bytes)`: Targets a specific memory size per chunk
    ///
    /// # Arguments
    /// * `strategy` - The rechunking strategy to use
    ///
    /// # Errors
    /// - Returns `IndexError` if `Count(0)` is specified
    /// - Returns `IndexError` if memory-based calculation results in 0 chunk size
    /// - Returns an error if the chunks cannot be joined
    ///
    /// The array is left unchanged when an error is returned.
    ///
    /// # Example
    /// ```ignore
    /// // Rechunk into 1024-element chunks
    /// array.rechunk(RechunkStrategy::Count(1024))?;
    ///
    /// // Rechunk with default size
    /// array.rechunk(RechunkStrategy::Auto)?;
    ///
    /// // Target 64KB per chunk
    /// array.rechunk(RechunkStrategy::Memory(65536))?;
    /// ```
    pub fn rechunk(&mut self, strategy: RechunkStrategy) -> Result<(), MinarrowError> {
        // Keep the original chunks when a join can fail, to restore them on an error. This is
        // skipped otherwise, because it makes joins and splits copy.
        let original = self.rechunk_can_fail().then(|| self.clone());
        let result = self.rechunk_in_place(strategy);
        if let (Err(_), Some(original)) = (&result, original) {
            *self = original;
        }
        result
    }

    /// Returns true if the chunks have different types or dictionaries, which can make
    /// joining them return an error.
    fn rechunk_can_fail(&self) -> bool {
        let Some(first) = self.chunks.first() else {
            return false;
        };
        #[cfg(feature = "shared_dict")]
        let manager = CategoryManagerT::install_from(&mut first.clone());
        #[cfg(feature = "shared_dict")]
        if manager.is_some_and(|m| !self.chunks.iter().all(|chunk| m.shares_with(chunk))) {
            return true;
        }
        self.chunks.iter().any(|chunk| chunk.arrow_type() != first.arrow_type())
    }

    /// Rechunks without restoring the original chunks on an error.
    fn rechunk_in_place(&mut self, strategy: RechunkStrategy) -> Result<(), MinarrowError> {
        if self.chunks.is_empty() || self.len() == 0 {
            return Ok(());
        }

        // Determine chunk size based on strategy
        let chunk_size = match strategy {
            RechunkStrategy::Count(size) => {
                if size == 0 {
                    return Err(MinarrowError::IndexError(
                        "Count chunk size must be greater than 0".to_string(),
                    ));
                }
                size
            }
            RechunkStrategy::Auto => 8192,
            #[cfg(feature = "size")]
            RechunkStrategy::Memory(bytes_per_chunk) => {
                let total_bytes = self.est_bytes();
                let total_len = self.len();

                if total_bytes == 0 {
                    return Err(MinarrowError::IndexError(
                        "Cannot rechunk: array has 0 estimated bytes".to_string(),
                    ));
                }

                ((bytes_per_chunk * total_len) / total_bytes).max(1)
            }
        };

        // Fast path: single chunk already at target size
        if self.chunks.len() == 1 && self.chunks[0].len() == chunk_size {
            return Ok(());
        }

        // Get or create field for split operations
        let field = self.field.clone().unwrap_or_else(|| {
            Arc::new(Field::new(
                "data",
                self.chunks[0].arrow_type(),
                self.chunks[0].is_nullable(),
                None,
            ))
        });

        let mut new_chunks: Vec<Array> = Vec::new();
        let mut accumulator: Option<Array> = None;

        // Process each existing chunk
        for chunk in self.chunks.drain(..) {
            let mut remaining = chunk;

            while remaining.len() > 0 {
                if let Some(ref mut acc) = accumulator {
                    let acc_len = acc.len();
                    let needed = chunk_size - acc_len;

                    if remaining.len() <= needed {
                        // Entire remaining chunk fits in accumulator
                        *acc = acc.clone().concat(remaining)?;

                        // If accumulator is now full, emit it
                        if acc.len() == chunk_size {
                            new_chunks.push(accumulator.take().unwrap());
                        }
                        break; // consumed remaining
                    } else {
                        // Split remaining chunk to complete accumulator
                        let split_result = remaining.split(needed, &field)?;
                        let parts = split_result.chunks;
                        let to_add = parts[0].clone();
                        remaining = parts[1].clone();

                        // Complete and emit the accumulator
                        *acc = acc.clone().concat(to_add)?;
                        new_chunks.push(accumulator.take().unwrap());
                    }
                } else {
                    // No accumulator - start processing remaining
                    if remaining.len() == chunk_size {
                        // Exact fit - use remaining as-is
                        new_chunks.push(remaining);
                        break;
                    } else if remaining.len() > chunk_size {
                        // Split off one chunk_size portion
                        let split_result = remaining.split(chunk_size, &field)?;
                        let parts = split_result.chunks;
                        new_chunks.push(parts[0].clone());
                        remaining = parts[1].clone();
                    } else {
                        // Remaining becomes new accumulator
                        accumulator = Some(remaining);
                        break;
                    }
                }
            }
        }

        // Emit any remaining accumulator as final chunk
        if let Some(final_chunk) = accumulator {
            new_chunks.push(final_chunk);
        }

        self.chunks = new_chunks;
        // Null counts are invalidated by rechunking
        self.null_counts = None;
        Ok(())
    }

    /// Rechunks only the first `up_to_index` elements, leaving the rest untouched.
    ///
    /// This is useful for streaming scenarios where new data is being appended
    /// and you want to rechunk stable data while leaving recent additions alone.
    ///
    /// # Arguments
    /// * `up_to_index` - Rechunk only elements before this index
    /// * `strategy` - The rechunking strategy to use
    ///
    /// # Errors
    /// - Returns `IndexError` if `up_to_index` is greater than array length
    /// - Returns same errors as `rechunk()` for invalid strategies
    ///
    /// The array is left unchanged when an error is returned.
    ///
    /// # Example
    /// ```ignore
    /// // Rechunk first 1000 elements, leave the rest untouched
    /// array.rechunk_to(1000, RechunkStrategy::Count(512))?;
    /// ```
    pub fn rechunk_to(
        &mut self,
        up_to_index: usize,
        strategy: RechunkStrategy,
    ) -> Result<(), MinarrowError> {
        // Invalid strategies are only found once the chunks have been divided.
        let can_fail = strategy == RechunkStrategy::Count(0) || self.rechunk_can_fail();
        let original = can_fail.then(|| self.clone());
        let result = self.rechunk_to_in_place(up_to_index, strategy);
        if let (Err(_), Some(original)) = (&result, original) {
            *self = original;
        }
        result
    }

    /// Rechunks up to `up_to_index` without restoring the original chunks on an error.
    fn rechunk_to_in_place(
        &mut self,
        up_to_index: usize,
        strategy: RechunkStrategy,
    ) -> Result<(), MinarrowError> {
        let total_len = self.len();

        if up_to_index > total_len {
            return Err(MinarrowError::IndexError(format!(
                "rechunk_to index {} out of bounds for array of length {}",
                up_to_index, total_len
            )));
        }

        if up_to_index == 0 || self.chunks.is_empty() {
            return Ok(());
        }

        if up_to_index == total_len {
            // Rechunk everything
            return self.rechunk(strategy);
        }

        // Get or create field for split operations
        let field = self.field.clone().unwrap_or_else(|| {
            Arc::new(Field::new(
                "data",
                self.chunks[0].arrow_type(),
                self.chunks[0].is_nullable(),
                None,
            ))
        });

        // Find which chunks contain the data up to up_to_index
        let mut current_offset = 0;
        let mut split_point = 0;

        for (i, chunk) in self.chunks.iter().enumerate() {
            let chunk_end = current_offset + chunk.len();
            if chunk_end > up_to_index {
                split_point = i;
                break;
            }
            current_offset = chunk_end;
        }

        // Extract chunks to rechunk and chunks to keep
        let mut to_rechunk: Vec<Array> = self.chunks.drain(..=split_point).collect();
        let keep_chunks: Vec<Array> = self.chunks.drain(..).collect();

        // If the split chunk needs to be divided
        if current_offset < up_to_index {
            let split_chunk = to_rechunk.pop().unwrap();
            let split_at = up_to_index - current_offset;

            let split_result = split_chunk.split(split_at, &field)?;
            let parts = split_result.chunks;
            to_rechunk.push(parts[0].clone());
            self.chunks.push(parts[1].clone());
        }

        // Rechunk the selected portion
        self.chunks.extend(keep_chunks);
        let mut temp = SuperArray::from_arrays(to_rechunk);
        temp.field = self.field.clone();
        temp.rechunk(strategy)?;

        // Reconstruct rechunked portion + untouched portion
        let mut result = temp.chunks;
        result.extend(self.chunks.drain(..));
        self.chunks = result;
        // Null counts are invalidated
        self.null_counts = None;

        Ok(())
    }

    /// Consumes the SuperArray and returns the underlying chunks.
    #[inline]
    pub fn into_chunks(self) -> Vec<Array> {
        self.chunks
    }

    /// Returns a reference to the underlying chunks.
    #[inline]
    pub fn chunks(&self) -> &[Array] {
        &self.chunks
    }

    /// Reports whether all chunks have the same `ArrowType`.
    ///
    /// The `allow_mixed_array_batches` feature relaxes the homogeneity checks
    /// at construction and on push, so separately typed chunks can be stored
    /// in one column. Callers that require a uniform type (e.g. consolidation,
    /// rechunking, FFI export) can check this method before proceeding.
    ///
    /// Returns `true` for an empty SuperArray.
    #[cfg(feature = "allow_mixed_array_batches")]
    pub fn check_type_uniformity(&self) -> bool {
        let mut chunks = self.chunks.iter();
        let Some(first) = chunks.next() else {
            return true;
        };
        let dtype = first.arrow_type();
        chunks.all(|chunk| chunk.arrow_type() == dtype)
    }

    /// Resolves every chunk to the container's target dtype.
    ///
    /// ## Behaviour
    /// - The target dtype is the Field when present. Without a Field, the
    ///   target starts at the first chunk's type and widens through
    ///   `ArrowType::upcast` with each later chunk that shares a common type
    ///   with it. Chunks with no common type keep the target unchanged and
    ///   become null when converted.
    /// - The result keeps the SuperArray's field, or remains without a Field.
    /// - For example, Int64 and Float64 chunks resolve to Float64, and
    ///   Float64, String and Int64 chunks resolve to Float64 with the
    ///   string values null.
    /// - Chunks that already match the target pass through without penalty.
    /// - The conversion per chunk delegates to `Array::check_unify_batch_dtype`.
    /// - Categorical dictionaries are merged across the resolved chunks
    ///   via `rebuild_category_manager` when the `shared_dict` feature is on.
    #[cfg(all(feature = "allow_mixed_array_batches", feature = "views"))]
    pub fn resolve_batches(self) -> SuperArray {
        if self.chunks.is_empty() {
            return self;
        }

        // Target dtype is the Field when present, otherwise the first chunk's
        // type widened by the later chunks that share a common type with it.
        let dtype = match self.field.as_ref() {
            Some(field) => field.dtype.clone(),
            None => self.chunks[1..].iter().fold(self.chunks[0].arrow_type(), |dtype, chunk| {
                dtype.upcast(&chunk.arrow_type()).unwrap_or(dtype)
            }),
        };

        // Fast path - all chunks already match the target.
        if self.chunks.iter().all(|chunk| chunk.arrow_type() == dtype) {
            return self;
        }

        // Convert each chunk through check_unify_batch_dtype.
        let field = self.field;
        let chunks: Vec<Array> = self
            .chunks
            .into_iter()
            .map(|chunk| Array::check_unify_batch_dtype(chunk, &dtype))
            .collect();

        #[cfg_attr(not(feature = "shared_dict"), allow(unused_mut))]
        let mut sa = SuperArray {
            chunks,
            field,
            null_counts: None,
            #[cfg(feature = "shared_dict")]
            category_manager: None,
        };
        #[cfg(feature = "shared_dict")]
        sa.rebuild_category_manager();
        sa
    }

    /// Borrow the column's `CategoryManagerT`, or `None` if the column
    /// is not categorical or no chunks have been pushed yet.
    ///
    /// This accessor is for sharing-association: two `CategoricalArray`s
    /// whose dictionaries point at the same `Arc<DictionaryInner>` (check
    /// via `Dictionary::shares_with`) are in the same sharing group.
    /// New values arrive through `push(chunk)`, not through this borrow.
    #[cfg(feature = "shared_dict")]
    #[inline]
    pub fn category_manager(&self) -> Option<&CategoryManagerT> {
        self.category_manager.as_ref()
    }

    /// Rebuild `category_manager` from the current `chunks`. Used by
    /// constructors that take a `Vec<Array>` upfront and need to set up
    /// the manager afterwards. The first chunk's dictionary is taken as
    /// the starting state; subsequent chunks' dictionaries are folded in
    /// by the same logic as `push`.
    #[cfg(feature = "shared_dict")]
    pub(crate) fn rebuild_category_manager(&mut self) {
        self.category_manager = None;
        if self.chunks.is_empty() {
            return;
        }
        let mut chunks = std::mem::take(&mut self.chunks);
        CategoryManagerT::add_remap_cats(&mut self.category_manager, chunks.iter_mut());
        self.chunks = chunks;
    }
}

impl Default for SuperArray {
    fn default() -> Self {
        Self::new()
    }
}

// Vec<Array> -> SuperArray
//
// Multiple chunks without field metadata
impl From<Vec<FieldArray>> for SuperArray {
    fn from(arrays: Vec<FieldArray>) -> Self {
        SuperArray::from_field_array_chunks(arrays)
    }
}

// Vec<Array> -> SuperArray
//
// Multiple chunks without field metadata - Catch all case
impl FromIterator<FieldArray> for SuperArray {
    fn from_iter<T: IntoIterator<Item = FieldArray>>(iter: T) -> Self {
        let chunks: Vec<FieldArray> = iter.into_iter().collect();
        Self::from_field_array_chunks(chunks)
    }
}

// FieldArray -> SuperArray
// Single chunk with field metadata
impl From<FieldArray> for SuperArray {
    fn from(fa: FieldArray) -> Self {
        SuperArray::from_field_array_chunks(vec![fa])
    }
}

// Array -> SuperArray
//
// Single chunk without field metadata
impl From<Array> for SuperArray {
    fn from(array: Array) -> Self {
        #[cfg_attr(not(feature = "shared_dict"), allow(unused_mut))]
        let mut sa = SuperArray {
            chunks: vec![array],
            field: None,
            null_counts: None,
            #[cfg(feature = "shared_dict")]
            category_manager: None,
        };
        #[cfg(feature = "shared_dict")]
        sa.rebuild_category_manager();
        sa
    }
}

// Vec<Array> -> SuperArray
//
// Multiple chunks without field metadata
impl From<Vec<Array>> for SuperArray {
    fn from(arrays: Vec<Array>) -> Self {
        SuperArray::from_arrays(arrays)
    }
}

// Vec<Array> -> SuperArray
//
// Catch all iterator
impl FromIterator<Array> for SuperArray {
    fn from_iter<T: IntoIterator<Item = Array>>(iter: T) -> Self {
        let chunks: Vec<Array> = iter.into_iter().collect();
        Self::from_arrays(chunks)
    }
}

/// Consolidates all chunks into a single contiguous `ArrayV`.
///
/// Empty SuperArrays produce a zero-row array of the Field dtype
/// when a Field is present, or `Array::Null` otherwise.
#[cfg(feature = "views")]
impl From<SuperArray> for ArrayV {
    fn from(sa: SuperArray) -> Self {
        #[cfg(feature = "allow_mixed_array_batches")]
        let sa = sa.resolve_batches();
        ArrayV::from(sa.consolidate())
    }
}

impl Shape for SuperArray {
    fn shape(&self) -> ShapeDim {
        ShapeDim::Rank1(self.len())
    }
}

impl Consolidate for SuperArray {
    type Output = Array;

    /// Consolidates all chunks into a single contiguous `Array`.
    ///
    /// Materialises all rows from all chunks into one contiguous buffer.
    /// Use this when you need contiguous memory for operations or
    /// APIs that require single buffers.
    ///
    /// When the `arena` feature is enabled, all buffers are written
    /// into a single allocation then sliced into typed views. The
    /// resulting buffers are SharedBuffer-backed; mutations trigger
    /// copy-on-write.
    ///
    /// Without the `arena` feature, falls back to concat fold.
    ///
    /// A zero-chunk SuperArray consolidates to a zero-row Array of the
    /// declared field's dtype, or `Array::Null` when no field is set.
    ///
    /// # Panics
    /// Panics under `shared_dict` when the combined categorical values do not
    /// fit the first chunk's dictionary.
    fn consolidate(self) -> Array {
        if self.chunks.is_empty() {
            return match self.field.as_ref() {
                Some(f) => Array::from_arrow_dtype(&f.dtype),
                None => Array::Null,
            };
        }
        // Merge chunks with different dictionaries through `concat`, because the arena copies
        // codes without remapping them.
        #[cfg(all(feature = "arena", feature = "shared_dict"))]
        if CategoryManagerT::install_from(&mut self.chunks[0].clone())
            .is_some_and(|m| !self.chunks.iter().all(|chunk| m.shares_with(chunk)))
        {
            return self.consolidate_concat();
        }
        #[cfg(feature = "arena")]
        {
            self.consolidate_arena()
        }
        #[cfg(not(feature = "arena"))]
        {
            self.consolidate_concat()
        }
    }
}

impl SuperArray {
    /// Concat-based consolidation: folds chunks via `Array::concat`. The
    /// zero-chunk path is handled at the trait wrapper above.
    #[cfg_attr(feature = "arena", allow(dead_code))]
    fn consolidate_concat(self) -> Array {
        self.chunks
            .into_iter()
            .reduce(|acc, arr| acc.concat(arr).expect("Failed to concatenate arrays"))
            .expect("Expected at least one array")
    }

    /// Arena-based consolidation: writes all buffers into a single
    /// allocation, then slices typed views from the frozen SharedBuffer.
    /// The zero-chunk path is handled at the trait wrapper above.
    #[cfg(feature = "arena")]
    fn consolidate_arena(self) -> Array {
        if self.chunks.len() == 1 {
            return self.chunks.into_iter().next().unwrap();
        }

        let dtype = self.chunks[0].arrow_type();
        let refs: Vec<&Array> = self.chunks.iter().collect();
        crate::structs::arena::consolidate_array_arena(&refs, &dtype)
    }
}

impl Concatenate for SuperArray {
    /// Concatenates two SuperArrays by appending all chunks from `other` to `self`.
    ///
    /// # Returns
    /// A new SuperArray containing all chunks from `self` followed by all chunks from `other`
    ///
    /// # Behaviour
    /// - Chunks of one type keep the field of `self`, or of `other` when
    ///   `self` has none.
    /// - Chunks of different types are held without a field under the
    ///   `allow_mixed_array_batches` feature.
    ///
    /// # Errors
    /// - `IncompatibleTypeError` if array types don't match, without the
    ///   `allow_mixed_array_batches` feature
    fn concat(self, other: Self) -> Result<Self, MinarrowError> {
        // If both are empty, return empty
        if self.chunks.is_empty() && other.chunks.is_empty() {
            return Ok(SuperArray::new());
        }

        // If one is empty, return the other
        if self.chunks.is_empty() {
            return Ok(other);
        }
        if other.chunks.is_empty() {
            return Ok(self);
        }

        // Validate types match
        let self_type = self.chunks[0].arrow_type();
        let mismatch = self
            .chunks
            .iter()
            .chain(other.chunks.iter())
            .map(|chunk| chunk.arrow_type())
            .find(|chunk_type| *chunk_type != self_type);

        #[cfg(not(feature = "allow_mixed_array_batches"))]
        if let Some(other_type) = mismatch {
            return Err(MinarrowError::IncompatibleTypeError {
                from: "SuperArray",
                to: "SuperArray",
                message: Some(format!(
                    "Type mismatch: {:?} vs {:?}",
                    self_type, other_type
                )),
            });
        }

        // Concatenate chunks
        let mut result_chunks = self.chunks;
        result_chunks.extend(other.chunks);

        // Merge null counts if both have them
        let null_counts = match (self.null_counts, other.null_counts) {
            (Some(mut self_nc), Some(other_nc)) => {
                self_nc.extend(other_nc);
                Some(self_nc)
            }
            _ => None,
        };

        #[cfg_attr(not(feature = "shared_dict"), allow(unused_mut))]
        let mut sa = SuperArray {
            chunks: result_chunks,
            field: match mismatch {
                Some(_) => None,
                None => self.field.or(other.field),
            },
            null_counts,
            #[cfg(feature = "shared_dict")]
            category_manager: None,
        };
        #[cfg(feature = "shared_dict")]
        sa.rebuild_category_manager();
        Ok(sa)
    }
}

// ===========================================================
// Apache Arrow / Polars bridges for SuperArray
// ===========================================================

impl SuperArray {
    /// Export each chunk as an arrow-rs `ArrayRef`. The resulting `Vec` has the
    /// same length as `self.n_chunks()`. Field metadata travels with each chunk
    /// when the SuperArray was built with one.
    ///
    /// Panics on FFI failure. For a fallible variant, see
    /// [`SuperArray::try_to_apache_arrow`].
    #[cfg(feature = "cast_arrow")]
    #[inline]
    pub fn to_apache_arrow(&self) -> Vec<arrow::array::ArrayRef> {
        self.try_to_apache_arrow()
            .expect("SuperArray::to_apache_arrow failed")
    }

    /// Fallible variant of [`SuperArray::to_apache_arrow`].
    #[cfg(feature = "cast_arrow")]
    pub fn try_to_apache_arrow(&self) -> Result<Vec<arrow::array::ArrayRef>, MinarrowError> {
        let mut out = Vec::with_capacity(self.chunks.len());
        // When a field is present, use it so logical types (Timestamp/Time/etc)
        // are preserved across chunks. Otherwise derive per chunk from shape.
        match self.field.as_deref() {
            Some(field) => {
                for chunk in &self.chunks {
                    out.push(crate::ffi::arrow_rs::export(
                        Arc::new(chunk.clone()),
                        crate::ffi::schema::Schema::from(vec![field.clone()]),
                    )?);
                }
            }
            None => {
                for chunk in &self.chunks {
                    out.push(chunk.try_to_apache_arrow("")?);
                }
            }
        }
        Ok(out)
    }

    /// Build a polars `Series` whose internal arrow chunks mirror the
    /// SuperArray's chunks. Requires a stored field for the name.
    ///
    /// Panics on FFI failure or missing field metadata. For a fallible variant,
    /// see [`SuperArray::try_to_polars`].
    #[cfg(feature = "cast_polars")]
    #[inline]
    pub fn to_polars(&self) -> polars_core::prelude::Series {
        self.try_to_polars().expect("SuperArray::to_polars failed")
    }

    /// Fallible variant of [`SuperArray::to_polars`].
    #[cfg(feature = "cast_polars")]
    pub fn try_to_polars(&self) -> Result<polars_core::prelude::Series, MinarrowError> {
        let field = self
            .field
            .as_deref()
            .ok_or_else(|| MinarrowError::TypeError {
                from: "SuperArray",
                to: "polars::Series",
                message: Some(
                    "SuperArray has no field metadata; assign one before exporting".into(),
                ),
            })?;
        let schema = crate::ffi::schema::Schema::from(vec![field.clone()]);

        if self.chunks.is_empty() {
            // Build an empty Series with the right dtype via an empty chunk.
            return crate::ffi::polars::export(Arc::new(Array::Null), &field.name, schema);
        }

        // Build a Series per chunk, then concatenate via polars to preserve chunks.
        let mut iter = self.chunks.iter();
        let first = crate::ffi::polars::export(
            Arc::new(iter.next().unwrap().clone()),
            &field.name,
            schema.clone(),
        )?;
        let mut acc = first;
        for chunk in iter {
            let s =
                crate::ffi::polars::export(Arc::new(chunk.clone()), &field.name, schema.clone())?;
            acc.append(&s)?;
        }
        Ok(acc)
    }

    /// Build a `SuperArray` from arrow-rs chunks sharing a single column name.
    ///
    /// The schema of each chunk must match. Dtype, nullability, and any custom
    /// metadata are recovered from the first chunk.
    ///
    /// Panics on FFI failure. For a fallible variant, see
    /// [`SuperArray::try_from_apache_arrow`].
    #[cfg(feature = "cast_arrow")]
    #[inline]
    pub fn from_apache_arrow(
        name: impl Into<String>,
        chunks: &[arrow::array::ArrayRef],
    ) -> SuperArray {
        Self::try_from_apache_arrow(name, chunks).expect("SuperArray::from_apache_arrow failed")
    }

    /// Fallible variant of [`SuperArray::from_apache_arrow`].
    #[cfg(feature = "cast_arrow")]
    pub fn try_from_apache_arrow(
        name: impl Into<String>,
        chunks: &[arrow::array::ArrayRef],
    ) -> Result<SuperArray, MinarrowError> {
        let name: String = name.into();
        if chunks.is_empty() {
            return Ok(SuperArray::new());
        }
        let mut field_arrays = Vec::with_capacity(chunks.len());
        for c in chunks {
            field_arrays.push(FieldArray::try_from_apache_arrow(name.clone(), c)?);
        }
        Ok(SuperArray::from_field_array_chunks(field_arrays))
    }

    /// Build a `SuperArray` from a Polars `Series`, preserving the Series'
    /// internal chunk boundaries.
    ///
    /// ## Performance note
    /// Polars data is typically 8-byte aligned (per the Arrow spec default),
    /// while Minarrow uses 64-byte aligned `Vec64<T>` buffers for SIMD.
    /// Most of the time this results in a memory copy per chunk to realign
    /// on import, unless the source data happens to be pre-aligned to 64
    /// bytes. The FFI hand-off itself is pointer-level zero-copy; the
    /// realignment is done by `Buffer::from_shared` when the source isn't
    /// 64-byte aligned. No consolidation copy is performed - chunk
    /// boundaries are preserved as-is.
    ///
    /// Panics on FFI failure. For a fallible variant, see
    /// [`SuperArray::try_from_polars`].
    #[cfg(feature = "cast_polars")]
    #[inline]
    pub fn from_polars(s: &polars_core::prelude::Series) -> SuperArray {
        Self::try_from_polars(s).expect("SuperArray::from_polars failed")
    }

    /// Fallible variant of [`SuperArray::from_polars`].
    #[cfg(feature = "cast_polars")]
    pub fn try_from_polars(s: &polars_core::prelude::Series) -> Result<SuperArray, MinarrowError> {
        use polars_core::prelude::CompatLevel;
        let n = s.n_chunks();
        if n == 0 {
            return Ok(SuperArray::new());
        }
        let name = s.name().as_str().to_string();
        let nullable = s.null_count() > 0;

        let mut field_arrays = Vec::with_capacity(n);
        for i in 0..n {
            let arr2 = s.to_arrow(i, CompatLevel::oldest());
            let (array_arc, field) = crate::ffi::polars::import_chunk(&name, nullable, arr2)?;
            let array = Arc::try_unwrap(array_arc).unwrap_or_else(|arc| (*arc).clone());
            field_arrays.push(FieldArray::new(field, array));
        }
        Ok(SuperArray::from_field_array_chunks(field_arrays))
    }
}

#[cfg(feature = "cast_polars")]
impl From<&polars_core::prelude::Series> for SuperArray {
    fn from(s: &polars_core::prelude::Series) -> Self {
        SuperArray::from_polars(s)
    }
}

impl Display for SuperArray {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let name = self
            .field
            .as_ref()
            .map(|f| f.name.as_str())
            .unwrap_or("<unnamed>");
        let dtype = if let Some(chunk) = self.chunks.first() {
            format!("{}", chunk.arrow_type())
        } else if let Some(ref field) = self.field {
            format!("{}", field.dtype)
        } else {
            "<empty>".to_string()
        };

        writeln!(
            f,
            "SuperArray \"{}\" [{} rows, {} chunks] (dtype: {})",
            name,
            self.len(),
            self.n_chunks(),
            dtype
        )?;

        for (i, chunk) in self.chunks.iter().enumerate() {
            let null_count = self
                .null_counts
                .as_ref()
                .and_then(|nc| nc.get(i).copied())
                .map(|n| n.to_string())
                .unwrap_or_else(|| "?".to_string());
            writeln!(
                f,
                "  ├─ Chunk {i}: {} rows, nulls: {}",
                chunk.len(),
                null_count
            )?;
            let indent = "    │ ";
            for line in nested_text(f, chunk).lines() {
                writeln!(f, "{indent}{line}")?;
            }
        }

        Ok(())
    }
}

impl TryFrom<SuperArray> for Array {
    type Error = MinarrowError;

    /// Rejoins the chunks into one array.
    fn try_from(mut value: SuperArray) -> Result<Self, Self::Error> {
        let len = value.len();
        if len == 0 {
            return Ok(Array::default());
        }
        value.rechunk(RechunkStrategy::Count(len))?;
        match value.into_chunks().into_iter().next() {
            Some(array) => Ok(array),
            None => Ok(Array::default()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "views")]
    use crate::NumericArray;
    use crate::ffi::arrow_dtype::ArrowType;
    use crate::{Array, Field, Vec64, fa_i32};

    #[allow(dead_code)]
    fn field(name: &str, dtype: ArrowType, nullable: bool) -> Field {
        Field {
            name: name.to_string(),
            dtype,
            nullable,
            metadata: Default::default(),
        }
    }

    fn int_array(data: &[i32]) -> Array {
        Array::from_int32(crate::IntegerArray::<i32> {
            data: Vec64::from_slice(data).into(),
            null_mask: None,
        })
    }

    #[test]
    fn test_new_and_push_array() {
        let mut ca = SuperArray::new();
        assert_eq!(ca.n_chunks(), 0);
        ca.push(int_array(&[1, 2, 3]));
        assert_eq!(ca.n_chunks(), 1);
        assert_eq!(ca.len(), 3);
        ca.push(int_array(&[4, 5]));
        assert_eq!(ca.n_chunks(), 2);
        assert_eq!(ca.len(), 5);
    }

    #[test]
    fn test_new_and_push_field_array() {
        let mut ca = SuperArray::new();
        assert_eq!(ca.n_chunks(), 0);
        ca.push_field_array(fa_i32!("a", 1, 2, 3));
        assert_eq!(ca.n_chunks(), 1);
        assert_eq!(ca.len(), 3);
        assert!(ca.field().is_some());
        ca.push_field_array(fa_i32!("a", 4, 5));
        assert_eq!(ca.n_chunks(), 2);
        assert_eq!(ca.len(), 5);
    }

    #[cfg(not(feature = "allow_mixed_array_batches"))]
    #[test]
    #[should_panic(expected = "Chunk ArrowType mismatch")]
    fn test_type_mismatch() {
        let mut ca = SuperArray::new();
        ca.push(int_array(&[1, 2, 3]));
        let wrong = Array::from_float64(crate::FloatArray::<f64> {
            data: Vec64::from_slice(&[1.0, 2.0]).into(),
            null_mask: None,
        });
        ca.push(wrong);
    }

    /// Without `allow_mixed_array_batches`, `from_arrays` rejects a chunk list
    /// whose types differ.
    #[cfg(not(feature = "allow_mixed_array_batches"))]
    #[test]
    #[should_panic(expected = "Chunk 1 ArrowType mismatch")]
    fn test_from_arrays_mixed_types_panic() {
        use crate::{arr_f64, arr_u64};

        let _ = SuperArray::from_arrays(vec![arr_u64![1u64, 2, 3], arr_f64![4.0, 5.0]]);
    }

    /// With `allow_mixed_array_batches`, `from_arrays` accepts chunks of
    /// separate types and the logical length is still the sum of the chunk
    /// lengths.
    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    fn test_from_arrays_mixed_types() {
        use crate::{arr_f64, arr_str32, arr_u64};

        let sa = SuperArray::from_arrays(vec![
            arr_u64![1u64, 2, 3],
            arr_str32!["a", "b"],
            arr_f64![4.0, 5.0, 6.0, 7.0],
        ]);

        assert_eq!(sa.n_chunks(), 3);
        assert_eq!(sa.len(), 9);
        assert_eq!(sa.chunks[0].arrow_type(), ArrowType::UInt64);
        assert_eq!(sa.chunks[1].arrow_type(), ArrowType::String);
        assert_eq!(sa.chunks[2].arrow_type(), ArrowType::Float64);
    }

    /// SuperArrays without a Field resolve to the first chunk's type widened
    /// by the later chunks that share a common type with it. Chunks with no
    /// common type become null.
    #[cfg(all(feature = "allow_mixed_array_batches", feature = "views"))]
    #[test]
    fn test_resolve_batches_widens_to_the_common_type() {
        use crate::{arr_f64, arr_i64, arr_str32, Consolidate, MaskedArray, NumericArray};

        let sa = SuperArray::from_arrays(vec![
            arr_i64![1, 2],
            arr_str32!["x", "y"],
            arr_f64![0.5, 1.5],
        ]);
        let resolved = sa.resolve_batches();
        assert!(resolved.field().is_none(), "the SuperArray remains without a Field");
        let Array::NumericArray(NumericArray::Float64(f)) = resolved.consolidate() else {
            panic!("expected Float64");
        };
        let values: Vec<Option<f64>> = (0..f.len()).map(|i| f.get(i)).collect();
        assert_eq!(values, vec![Some(1.0), Some(2.0), None, None, Some(0.5), Some(1.5)]);
    }

    /// With `allow_mixed_array_batches`, `push` accepts a chunk whose type
    /// differs from the chunks already held.
    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    fn test_push_mixed_types() {
        use crate::arr_f64;

        let mut sa = SuperArray::new();
        sa.push(int_array(&[1, 2, 3]));
        sa.push(arr_f64![4.0, 5.0]);

        assert_eq!(sa.n_chunks(), 2);
        assert_eq!(sa.len(), 5);
    }

    /// - `Field` holding constructor rejects mixed chunks with the feature
    /// on. 
    /// - Presents field instance describes every chunk.
    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    #[should_panic(expected = "ArrowType mismatch")]
    fn test_from_arrays_with_field_mixed_types_panics() {
        use crate::{arr_f64, arr_u64};

        let field = Field::new("x", ArrowType::UInt64, false, None);
        let _ = SuperArray::from_arrays_with_field(
            vec![arr_u64![1u64, 2, 3], arr_f64![4.0, 5.0]],
            field,
        );
    }

    /// A push onto a `Field`-holding SuperArray rejects a mismatched chunk
    /// with the feature on.
    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    #[should_panic(expected = "Chunk ArrowType mismatch with field")]
    fn test_push_against_field_mixed_types_panics() {
        use crate::{arr_f64, arr_u64};

        let field = Field::new("x", ArrowType::UInt64, false, None);
        let mut sa = SuperArray::from_arrays_with_field(vec![arr_u64![1u64, 2, 3]], field);
        sa.push(arr_f64![4.0, 5.0]);
    }

    /// Attaching a field to a mixed field-free SuperArray is rejected with
    /// the feature on: the first `push_field_array` validates every existing
    /// chunk against the incoming field's type.
    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    #[should_panic(expected = "a field cannot attach")]
    fn test_push_field_array_onto_mixed_panics() {
        use crate::{arr_f64, arr_u64, fa_u64};

        let mut sa = SuperArray::from_arrays(vec![arr_u64![1u64, 2, 3], arr_f64![4.0, 5.0]]);
        sa.push_field_array(fa_u64!("x", 6u64, 7));
    }

    /// The `try_*` constructor forms return `Err` on the conditions their
    /// panicking counterparts reject, and `Ok` on valid input.
    #[test]
    fn test_try_constructor_forms() {
        use crate::{arr_f64, arr_u64, fa_u64};

        let field = Field::new("x", ArrowType::UInt64, false, None);
        assert!(
            SuperArray::try_from_arrays_with_field(vec![arr_u64![1u64, 2]], field.clone()).is_ok()
        );
        assert!(
            SuperArray::try_from_arrays_with_field(vec![arr_f64![1.0, 2.0]], field.clone())
                .is_err()
        );

        assert!(SuperArray::try_from_field_array_chunks(vec![]).is_err());
        assert!(
            SuperArray::try_from_field_array_chunks(vec![fa_u64!("x", 1u64, 2)]).is_ok()
        );

        let mut sa = SuperArray::try_from_arrays_with_field(vec![arr_u64![1u64, 2]], field).unwrap();
        assert!(sa.try_push_field_array(fa_u64!("x", 3u64, 4)).is_ok());
        assert!(sa
            .try_push_field_array(crate::fa_f64!("x", 5.0, 6.0))
            .is_err());
        assert_eq!(sa.n_chunks(), 2);
    }

    /// `try_from_slices` returns `Err` on an empty slice list or a slice
    /// whose type does not match the field, and `Ok` on valid input.
    #[cfg(feature = "views")]
    #[test]
    fn test_try_from_slices() {
        use crate::{arr_f64, arr_u64, ArrayV};

        let field = Arc::new(Field::new("x", ArrowType::UInt64, false, None));
        assert!(SuperArray::try_from_slices(&[], field.clone()).is_err());

        let ok = ArrayV::new(arr_u64![1u64, 2, 3], 0, 3);
        assert!(SuperArray::try_from_slices(&[ok], field.clone()).is_ok());

        let wrong = ArrayV::new(arr_f64![1.0, 2.0], 0, 2);
        assert!(SuperArray::try_from_slices(&[wrong], field).is_err());
    }

    /// `check_type_uniformity` returns `true` for uniform chunks and
    /// empty SuperArrays, and `false` when chunk types differ.
    #[cfg(feature = "allow_mixed_array_batches")]
    #[test]
    fn test_check_type_uniformity() {
        use crate::arr_f64;

        assert!(SuperArray::new().check_type_uniformity());

        let uniform = SuperArray::from_arrays(vec![int_array(&[1, 2]), int_array(&[3])]);
        assert!(uniform.check_type_uniformity());

        let single = SuperArray::from_arrays(vec![int_array(&[1, 2])]);
        assert!(single.check_type_uniformity());

        let mixed = SuperArray::from_arrays(vec![int_array(&[1, 2]), arr_f64![3.0, 4.0]]);
        assert!(!mixed.check_type_uniformity());
    }

    #[test]
    #[should_panic(expected = "Chunk field name mismatch")]
    fn test_name_mismatch() {
        let mut ca = SuperArray::new();
        ca.push_field_array(fa_i32!("a", 1, 2, 3));
        ca.push_field_array(fa_i32!("b", 4, 5)); // wrong name
    }

    #[test]
    fn test_from_field_array_chunks() {
        let c1 = fa_i32!("a", 1, 2, 3);
        let c2 = fa_i32!("a", 4);
        let ca = SuperArray::from_field_array_chunks(vec![c1.clone(), c2.clone()]);
        assert_eq!(ca.n_chunks(), 2);
        assert_eq!(ca.len(), 4);
        assert_eq!(ca.field().unwrap().name, "a");
    }

    #[test]
    fn test_from_arrays() {
        let a1 = int_array(&[1, 2, 3]);
        let a2 = int_array(&[4, 5]);
        let ca = SuperArray::from_arrays(vec![a1, a2]);
        assert_eq!(ca.n_chunks(), 2);
        assert_eq!(ca.len(), 5);
        assert!(ca.field().is_none());
    }

    #[test]
    #[should_panic(expected = "from_field_array_chunks: input chunks cannot be empty")]
    fn test_from_field_array_chunks_empty() {
        let _ = SuperArray::from_field_array_chunks(Vec::new());
    }

    #[cfg(feature = "views")]
    #[test]
    fn test_slice_and_materialise() {
        use crate::NumericArray;

        let c1 = fa_i32!("a", 10, 20, 30);
        let c2 = fa_i32!("a", 40, 50);
        let ca = SuperArray::from_field_array_chunks(vec![c1.clone(), c2.clone()]);
        let sl = ca.slice(2, 3);
        assert_eq!(sl.len, 3);
        let arr = sl.consolidate();
        if let Array::NumericArray(NumericArray::Int32(ia)) = arr {
            assert_eq!(&*ia.data, &[30, 40, 50]);
        } else {
            panic!("Expected Int32");
        }
    }

    #[cfg(feature = "views")]
    #[test]
    fn test_from_slices() {
        let c1 = fa_i32!("a", 10, 20, 30);
        let c2 = fa_i32!("a", 40, 50);
        let ca = SuperArray::from_field_array_chunks(vec![c1.clone(), c2.clone()]);

        let sl = ca.slice(1, 4);
        let slices = &sl.slices;
        let field = c1.field.clone();
        let ca2 = SuperArray::from_slices(slices, field);
        assert_eq!(ca2.n_chunks(), 2);
        assert_eq!(ca2.len(), 4);
    }

    #[test]
    fn test_is_empty_and_default() {
        let ca = SuperArray::default();
        assert!(ca.is_empty());
        let ca2 = SuperArray::from_chunks(vec![fa_i32!("a", 1)]);
        assert!(!ca2.is_empty());
    }

    #[test]
    fn test_metadata_accessors() {
        let ca = SuperArray::from_chunks(vec![fa_i32!("z", 1, 2, 3, 4)]);
        assert_eq!(ca.arrow_type(), ArrowType::Int32);
        assert!(!ca.is_nullable());
        assert_eq!(ca.field().unwrap().name, "z");
        assert_eq!(ca.chunks().len(), 1);
    }

    #[cfg(feature = "views")]
    #[test]
    fn test_insert_rows_into_first_chunk() {
        let mut ca = SuperArray::from_chunks(vec![fa_i32!("a", 1, 2, 3), fa_i32!("a", 4, 5)]);

        let other = SuperArray::from_arrays(vec![int_array(&[99, 88])]);

        ca.insert_rows(1, other).unwrap();

        assert_eq!(ca.len(), 7);
        assert_eq!(ca.n_chunks(), 4);

        let result = ca.consolidate();
        if let Array::NumericArray(NumericArray::Int32(ia)) = result {
            assert_eq!(&*ia.data, &[1, 99, 88, 2, 3, 4, 5]);
        } else {
            panic!("Expected Int32");
        }
    }

    #[cfg(feature = "views")]
    #[test]
    fn test_insert_rows_into_second_chunk() {
        let mut ca = SuperArray::from_chunks(vec![fa_i32!("a", 1, 2), fa_i32!("a", 3, 4, 5)]);

        let other = SuperArray::from_arrays(vec![int_array(&[99])]);

        ca.insert_rows(3, other).unwrap();

        assert_eq!(ca.len(), 6);
        assert_eq!(ca.n_chunks(), 4);

        let result = ca.consolidate();
        if let Array::NumericArray(NumericArray::Int32(ia)) = result {
            assert_eq!(&*ia.data, &[1, 2, 3, 99, 4, 5]);
        } else {
            panic!("Expected Int32");
        }
    }

    #[cfg(feature = "views")]
    #[test]
    fn test_insert_rows_prepend() {
        let mut ca = SuperArray::from_chunks(vec![fa_i32!("a", 1, 2, 3)]);

        let other = SuperArray::from_arrays(vec![int_array(&[99])]);

        ca.insert_rows(0, other).unwrap();

        assert_eq!(ca.len(), 4);

        let result = ca.consolidate();
        if let Array::NumericArray(NumericArray::Int32(ia)) = result {
            assert_eq!(&*ia.data, &[99, 1, 2, 3]);
        } else {
            panic!("Expected Int32");
        }
    }

    #[cfg(feature = "views")]
    #[test]
    fn test_insert_rows_append() {
        let mut ca = SuperArray::from_chunks(vec![fa_i32!("a", 1, 2, 3)]);

        let other = SuperArray::from_arrays(vec![int_array(&[99])]);

        ca.insert_rows(3, other).unwrap();

        assert_eq!(ca.len(), 4);

        let result = ca.consolidate();
        if let Array::NumericArray(NumericArray::Int32(ia)) = result {
            assert_eq!(&*ia.data, &[1, 2, 3, 99]);
        } else {
            panic!("Expected Int32");
        }
    }

    #[test]
    fn test_insert_rows_type_mismatch() {
        let mut ca = SuperArray::from_arrays(vec![int_array(&[1, 2, 3])]);

        let wrong_type = Array::from_float64(crate::FloatArray::<f64> {
            data: Vec64::from_slice(&[99.0]).into(),
            null_mask: None,
        });
        let other = SuperArray::from_arrays(vec![wrong_type]);

        let result = ca.insert_rows(0, other);
        assert!(result.is_err());
    }

    #[test]
    fn test_insert_rows_out_of_bounds() {
        let mut ca = SuperArray::from_arrays(vec![int_array(&[1, 2, 3])]);
        let other = SuperArray::from_arrays(vec![int_array(&[99])]);

        let result = ca.insert_rows(10, other);
        assert!(result.is_err());
    }

    // Tests that inserted chunks return the right strings and share the dictionary,
    // wherever they are inserted.
    #[cfg(feature = "shared_dict")]
    #[test]
    fn test_insert_rows_moves_chunks_onto_the_shared_dictionary() {
        use crate::arr_cat32_opt;

        let rows = [Some("a"), None, Some("b"), Some("c"), None, Some("a")];
        let inserted = [Some("x"), None, Some("a"), Some("y"), None];
        let mut actual = Vec::new();
        let mut expected = Vec::new();
        for index in [0, 1, 3, 4, 6] {
            let mut sa = SuperArray::from_arrays(vec![
                arr_cat32_opt!(Some("a"), None::<&str>, Some("b")),
                arr_cat32_opt!(Some("c"), None::<&str>, Some("a")),
            ]);
            let other = SuperArray::from_arrays(vec![
                arr_cat32_opt!(Some("x"), None::<&str>, Some("a")),
                arr_cat32_opt!(Some("y"), None::<&str>),
            ]);
            sa.insert_rows(index, other).unwrap();

            let manager = sa.category_manager().unwrap();
            let shared = sa.chunks.iter().all(|c| manager.shares_with(c));
            let column = sa.consolidate().str().cat32();
            let strings: Vec<_> = (0..column.len())
                .map(|i| column.get_str(i).map(str::to_string))
                .collect();
            actual.push((index, shared, strings));

            let mut want = rows.map(|s| s.map(str::to_string)).to_vec();
            want.splice(index..index, inserted.map(|s| s.map(str::to_string)));
            expected.push((index, true, want));
        }
        assert_eq!(actual, expected);
    }

    // Tests that an empty array shares the dictionary of its first insert with later chunks.
    #[cfg(feature = "shared_dict")]
    #[test]
    fn test_insert_rows_into_an_empty_array_shares_later_chunks() {
        use crate::arr_cat32_opt;

        let mut sa = SuperArray::new();
        sa.insert_rows(0, arr_cat32_opt!(Some("a"), None::<&str>, Some("b"))).unwrap();
        sa.push(arr_cat32_opt!(Some("x"), None::<&str>));
        sa.insert_rows(5, arr_cat32_opt!(None::<&str>, Some("b"))).unwrap();

        let column = sa.clone().consolidate().str().cat32();
        let strings: Vec<_> = (0..column.len()).map(|i| column.get_str(i)).collect();
        assert_eq!(
            strings,
            [Some("a"), None, Some("b"), Some("x"), None, None, Some("b")]
        );
        let manager = sa.category_manager().unwrap();
        assert!(sa.chunks.iter().all(|c| manager.shares_with(c)));
    }

    // Tests that an insert does not change the dictionary or codes of existing chunks.
    #[cfg(feature = "shared_dict")]
    #[test]
    fn test_insert_rows_keeps_the_dictionary_and_codes_of_existing_chunks() {
        use crate::arr_cat32;

        let mut sa = SuperArray::from_arrays(vec![arr_cat32!("a", "b", "c")]);
        let existing = sa.chunks[0].clone();
        sa.insert_rows(0, arr_cat32!("x", "c")).unwrap();
        assert!(existing.ptr_eq(&sa.chunks[1]));

        let dictionary = existing.str().cat32().dictionary.clone();
        let Some(CategoryManagerT::U32(shared)) = sa.category_manager() else {
            panic!("Expected a u32 category manager");
        };
        assert!(shared.shares_with(&dictionary));
        assert_eq!(dictionary.values(), &["a", "b", "c", "x"]);

        // Insert inside the existing chunk, which splits it.
        sa.insert_rows(3, arr_cat32!("y", "a")).unwrap();
        let codes: Vec<Vec<u32>> = sa
            .chunks
            .iter()
            .map(|c| c.str().cat32().indices().to_vec())
            .collect();
        assert_eq!(codes, [vec![3, 2], vec![0], vec![4, 0], vec![1, 2]]);
    }

    // Tests that rejected inserts do not change the dictionary.
    #[cfg(feature = "shared_dict")]
    #[test]
    fn test_insert_rows_error_leaves_the_dictionary_unchanged() {
        use crate::arr_cat32;

        let mut sa = SuperArray::from_arrays(vec![arr_cat32!("a", "b")]);
        let before = sa.clone();
        assert!(sa.insert_rows(3, arr_cat32!("x", "y")).is_err());
        assert!(sa.insert_rows(0, int_array(&[1])).is_err());
        assert_eq!(sa, before);
        assert_eq!(sa.category_manager().unwrap().len(), 2);
    }

    #[test]
    fn test_rechunk_uniform() {
        let mut ca = SuperArray::from_chunks(vec![
            fa_i32!("a", 1, 2, 3),
            fa_i32!("a", 4, 5),
            fa_i32!("a", 6, 7, 8, 9),
        ]);

        ca.rechunk(RechunkStrategy::Count(3)).unwrap();

        assert_eq!(ca.n_chunks(), 3);
        assert_eq!(ca.len(), 9);
        assert_eq!(ca.chunks[0].len(), 3);
        assert_eq!(ca.chunks[1].len(), 3);
        assert_eq!(ca.chunks[2].len(), 3);

        let result = ca.consolidate();
        if let Array::NumericArray(NumericArray::Int32(ia)) = result {
            assert_eq!(&*ia.data, &[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        } else {
            panic!("Expected Int32");
        }
    }

    #[test]
    fn test_rechunk_auto() {
        let mut ca = SuperArray::from_chunks(vec![fa_i32!("a", 1, 2, 3), fa_i32!("a", 4, 5)]);

        ca.rechunk(RechunkStrategy::Auto).unwrap();

        assert_eq!(ca.n_chunks(), 1);
        assert_eq!(ca.len(), 5);
    }

    #[test]
    #[cfg(feature = "size")]
    fn test_rechunk_by_memory() {
        let mut ca = SuperArray::from_chunks(vec![
            fa_i32!("a", 1, 2, 3, 4, 5, 6, 7, 8),
            fa_i32!("a", 9, 10, 11, 12),
        ]);

        // i32 is 4 bytes, so 16 bytes = 4 elements
        ca.rechunk(RechunkStrategy::Memory(16)).unwrap();

        assert_eq!(ca.len(), 12);
        assert!(ca.n_chunks() >= 3);

        let result = ca.consolidate();
        if let Array::NumericArray(NumericArray::Int32(ia)) = result {
            assert_eq!(&*ia.data, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        } else {
            panic!("Expected Int32");
        }
    }

    #[test]
    fn rechunked_shared_null_masks_merge() {
        use crate::arr_i32_opt;
        use crate::kernels::bitmask::merge_bitmasks_to_new;

        // Row 520 is on a byte boundary of the mask, but not on a 64-byte boundary
        let rows = (0..1024).map(|i| (i % 3 != 0).then_some(i));
        let array = arr_i32_opt!(rows.collect::<Vec64<_>>());
        let mut chunks = SuperArray::from_arrays(vec![array.clone().into_shared()]);
        chunks.rechunk(RechunkStrategy::Count(520)).unwrap();

        let mask = chunks.chunks()[1].null_mask().unwrap();
        let merged = merge_bitmasks_to_new(Some((mask, 0, 504)), Some((mask, 0, 504)));
        assert_eq!(merged.as_ref(), array.slice_clone(520, 504).null_mask());
    }

    #[test]
    fn test_rechunk_uniform_zero_error() {
        let mut ca = SuperArray::from_chunks(vec![fa_i32!("a", 1, 2, 3)]);

        let result = ca.rechunk(RechunkStrategy::Count(0));
        assert!(result.is_err());
    }

    // Tests that an overflow panics instead of returning the wrong strings.
    #[cfg(feature = "shared_dict")]
    #[test]
    #[should_panic(expected = "Failed to concatenate arrays: DictionaryOverflow")]
    fn test_consolidate_panics_when_the_dictionary_overflows() {
        use crate::{CategoricalArray, Dictionary, arr_cat32};

        let dictionary: Dictionary<u32> = Dictionary::with_capacity(2);
        let codes = ["a", "b"].map(|s| dictionary.add_cat(s).unwrap());
        let codes = CategoricalArray::new_existing_dict(Vec64::from_slice(&codes), dictionary, None);
        let mut sa = SuperArray::from_arrays(vec![Array::from_categorical32(codes)]);
        sa.insert_rows(2, arr_cat32!("x", "y")).unwrap();
        sa.consolidate();
    }

    // Tests that values are merged into the first chunk's dictionary when they fit.
    #[cfg(feature = "shared_dict")]
    #[test]
    fn test_consolidate_merges_onto_a_first_chunk_with_room() {
        use crate::{CategoricalArray, Dictionary, arr_cat32};

        let dictionary: Dictionary<u32> = Dictionary::with_capacity(2);
        let codes = ["a", "b"].map(|s| dictionary.add_cat(s).unwrap());
        let codes = CategoricalArray::new_existing_dict(Vec64::from_slice(&codes), dictionary, None);
        let mut sa = SuperArray::from_arrays(vec![Array::from_categorical32(codes)]);
        sa.insert_rows(0, arr_cat32!("x", "y")).unwrap();
        let column = sa.consolidate().str().cat32();
        let strings: Vec<_> = (0..4).map(|i| column.get_str(i).unwrap()).collect();
        assert_eq!(strings, ["x", "y", "a", "b"]);
    }

    // Tests that chunks added through the public field are merged.
    #[cfg(feature = "shared_dict")]
    #[test]
    fn test_consolidate_merges_a_chunk_on_another_dictionary() {
        use crate::arr_cat32;

        let mut sa = SuperArray::from_arrays(vec![arr_cat32!("a", "b")]);
        sa.chunks.push(arr_cat32!("x", "b"));
        let manager = sa.category_manager().unwrap().clone();
        let array = sa.consolidate();
        let column = array.str().cat32();
        let strings: Vec<_> = (0..4).map(|i| column.get_str(i).unwrap()).collect();
        assert_eq!(strings, ["a", "b", "x", "b"]);
        assert!(manager.shares_with(&array));
    }

    // Tests that the chunks are kept when rechunking returns an error.
    #[test]
    fn test_rechunk_error_leaves_the_array_unchanged() {
        let mut sa = SuperArray::from_arrays(vec![int_array(&[1, 2, 3]), int_array(&[4, 5])]);
        let before = sa.clone();
        assert!(sa.rechunk_to(2, RechunkStrategy::Count(0)).is_err());
        assert_eq!(sa, before);

        sa.chunks.push(crate::arr_f64!(6.0, 7.0));
        let before = sa.clone();
        assert!(sa.rechunk(RechunkStrategy::Count(6)).is_err());
        assert_eq!(sa, before);
    }

    // Tests that the chunks are kept when rechunking overflows the dictionary.
    #[cfg(feature = "shared_dict")]
    #[test]
    fn test_rechunk_overflow_leaves_the_array_unchanged() {
        use crate::{CategoricalArray, Dictionary, arr_cat32};

        let dictionary: Dictionary<u32> = Dictionary::with_capacity(2);
        let codes = ["a", "b"].map(|s| dictionary.add_cat(s).unwrap());
        let codes = CategoricalArray::new_existing_dict(Vec64::from_slice(&codes), dictionary, None);
        let mut sa = SuperArray::from_arrays(vec![
            Array::from_categorical32(codes),
            arr_cat32!("x", "y", "z"),
        ]);
        let before = sa.clone();
        assert_eq!(
            sa.rechunk(RechunkStrategy::Count(5)),
            Err(MinarrowError::DictionaryOverflow)
        );
        assert_eq!(sa, before);
        assert_eq!(
            sa.rechunk_to(4, RechunkStrategy::Count(4)),
            Err(MinarrowError::DictionaryOverflow)
        );
        assert_eq!(sa, before);
    }

    #[test]
    fn test_rechunk_empty_array() {
        let mut ca = SuperArray::new();
        ca.rechunk(RechunkStrategy::Auto).unwrap();
        assert_eq!(ca.n_chunks(), 0);
    }

    #[test]
    fn test_rechunk_preserves_data_order() {
        let mut ca = SuperArray::from_chunks(vec![
            fa_i32!("a", 10, 20),
            fa_i32!("a", 30),
            fa_i32!("a", 40, 50, 60),
        ]);

        ca.rechunk(RechunkStrategy::Count(2)).unwrap();

        let result = ca.consolidate();
        if let Array::NumericArray(NumericArray::Int32(ia)) = result {
            assert_eq!(&*ia.data, &[10, 20, 30, 40, 50, 60]);
        } else {
            panic!("Expected Int32");
        }
    }

    /// Pushing categorical chunks into a SuperArray installs the shared
    /// dictionary on the first push and merges subsequent chunks into
    /// it. Every chunk holds a clone of the same `Dictionary` handle
    /// (Arc-shared), so a `shares_with` check is true across them, and
    /// growth observed at any one chunk is immediately visible at all
    /// others (single atomic store).
    #[cfg(all(
        feature = "shared_dict"
    ))]
    #[test]
    fn test_shared_dict_add_across_pushes() {
        use crate::TextArray;
        use crate::arr_cat32;

        let chunk1: Array = arr_cat32!("a", "b", "a");
        let chunk2: Array = arr_cat32!("b", "c", "a");

        let mut sa = SuperArray::new();
        sa.push(chunk1);
        sa.push(chunk2);

        let d0 = match &sa.chunks[0] {
            Array::TextArray(TextArray::Categorical32(a)) => a.dictionary.clone(),
            _ => panic!("expected Categorical32"),
        };
        let d1 = match &sa.chunks[1] {
            Array::TextArray(TextArray::Categorical32(a)) => a.dictionary.clone(),
            _ => panic!("expected Categorical32"),
        };
        // Both chunks hold a clone of the same `Dictionary` handle - the
        // single atomic store backing the sharing group.
        assert!(d0.shares_with(&d1));
        // Every chunk observes the union of all interned strings,
        // including those added after its own push.
        assert_eq!(d0.values(), &["a", "b", "c"]);
        assert_eq!(d1.values(), &["a", "b", "c"]);

        let chunk3: Array = arr_cat32!("a", "b");
        sa.push(chunk3);
        let d2 = match &sa.chunks[2] {
            Array::TextArray(TextArray::Categorical32(a)) => a.dictionary.clone(),
            _ => panic!("expected Categorical32"),
        };
        assert!(d0.shares_with(&d2));
        assert_eq!(d2.values(), &["a", "b", "c"]);

        // category_manager returns Some; interning known values is idempotent.
        let dispatch = sa.category_manager().expect("dispatch present after push");
        match dispatch {
            CategoryManagerT::U32(d) => {
                assert_eq!(d.add_cat("a"), Ok(0));
                assert_eq!(d.add_cat("b"), Ok(1));
                assert_eq!(d.add_cat("c"), Ok(2));
            }
            _ => panic!("expected U32 dispatch"),
        }
    }

    #[cfg(feature = "decimal")]
    mod decimal_super_array_tests {
        use super::*;
        use crate::ffi::arrow_dtype::ArrowType;

        fn decimal_array(vals: &[i32], precision: u8, scale: i8) -> Array {
            Array::from_decimal32(crate::DecimalArray::from_slice(vals, precision, scale))
        }

        fn decimal_fa(name: &str, vals: &[i32], precision: u8, scale: i8) -> FieldArray {
            let arr = decimal_array(vals, precision, scale);
            let field = Field::new(name, ArrowType::Decimal32(precision, scale), false, None);
            FieldArray::new(field, arr)
        }

        #[test]
        fn push_and_type_validation() {
            let mut sa = SuperArray::new();
            sa.push(decimal_array(&[10, 20, 30], 10, 2));
            assert_eq!(sa.n_chunks(), 1);
            assert_eq!(sa.len(), 3);
            sa.push(decimal_array(&[40, 50], 10, 2));
            assert_eq!(sa.n_chunks(), 2);
            assert_eq!(sa.len(), 5);
        }

        #[cfg(not(feature = "allow_mixed_array_batches"))]
        #[test]
        #[should_panic(expected = "Chunk ArrowType mismatch")]
        fn push_mismatched_scale_panics() {
            let mut sa = SuperArray::new();
            sa.push(decimal_array(&[10], 10, 2));
            sa.push(decimal_array(&[20], 10, 3)); // different scale
        }

        #[test]
        fn consolidate_decimal_chunks() {
            let fa1 = decimal_fa("d", &[10, 20], 10, 2);
            let fa2 = decimal_fa("d", &[30, 40, 50], 10, 2);
            let sa = SuperArray::from_chunks(vec![fa1, fa2]);

            let result = sa.consolidate();
            assert_eq!(result.len(), 5);
            if let Array::NumericArray(NumericArray::Decimal32(dec)) = result {
                assert_eq!(dec.data.as_slice(), &[10, 20, 30, 40, 50]);
                assert_eq!(dec.precision, 10);
                assert_eq!(dec.scale, 2);
            } else {
                panic!("Expected Decimal32 Array");
            }
        }

        #[cfg(feature = "views")]
        #[test]
        fn slice_and_consolidate() {
            let fa1 = decimal_fa("d", &[10, 20, 30], 10, 2);
            let fa2 = decimal_fa("d", &[40, 50], 10, 2);
            let sa = SuperArray::from_chunks(vec![fa1, fa2]);
            let view = sa.slice(2, 3); // [30, 40, 50]
            let result = view.consolidate();

            assert_eq!(result.len(), 3);
            if let Array::NumericArray(NumericArray::Decimal32(dec)) = result {
                assert_eq!(dec.data.as_slice(), &[30, 40, 50]);
                assert_eq!(dec.precision, 10);
                assert_eq!(dec.scale, 2);
            } else {
                panic!("Expected Decimal32 Array");
            }
        }

        #[test]
        fn concat_super_arrays() {
            let sa1 = SuperArray::from_arrays(vec![decimal_array(&[10, 20], 10, 2)]);
            let sa2 = SuperArray::from_arrays(vec![decimal_array(&[30], 10, 2)]);
            let result = sa1.concat(sa2).unwrap();
            assert_eq!(result.n_chunks(), 2);
            assert_eq!(result.len(), 3);
        }

        #[cfg(feature = "allow_mixed_array_batches")]
        #[test]
        fn concat_mismatched_types_holds_them_without_a_field() {
            let sa1 = SuperArray::from_arrays(vec![decimal_array(&[10], 10, 2)]);
            let sa2 = SuperArray::from_arrays(vec![int_array(&[20])]);
            let result = sa1.concat(sa2).unwrap();
            assert_eq!(result.n_chunks(), 2);
            assert!(result.field.is_none());
        }

        #[cfg(not(feature = "allow_mixed_array_batches"))]
        #[test]
        fn concat_mismatched_type_errors() {
            let sa1 = SuperArray::from_arrays(vec![decimal_array(&[10], 10, 2)]);
            let sa2 = SuperArray::from_arrays(vec![int_array(&[20])]);
            let result = sa1.concat(sa2);
            assert!(result.is_err());
        }
    }
}
