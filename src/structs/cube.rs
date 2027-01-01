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

//! # **Cube Module** - *3D Type for Advanced Analysis*
//!
//! An optional collection type that groups multiple [`Table`]s into a logical 3rd dimension
//! (e.g., **time snapshots** or a **category** axis). Gated behind the `cube` feature.
//!
//! ## Purpose
//! - Compare tables at the same schema/grain without aggregating away detail.
//! - Organise sequences of tables for sliding windows, diffs, or rollups.
//!
//! ## Behaviour
//! - All tables must share the **same schema** (names and Arrow dtypes).
//! - `n_rows` is tracked per table; helpers to add/remove tables/columns.
//! - Zero-copy windowing via views when `views` feature is enabled.
//! - Optional parallel iteration with `parallel_proc`.
//! - Despite the name, rows do not have to be equal between each table
//!
//! ## Interop
//! - Uses the project’s [`Table`], [`FieldArray`], and (optionally) [`TableV`] / `CubeV`.
//! - Arrow interop is inherited from the underlying arrays/fields.
//!
//! ## Status
//! Feature-gated and **WIP/unstable**. APIs may evolve.

use std::collections::{BTreeMap, HashMap};
use std::fmt::{self, Debug, Display, Formatter};
use std::hash::Hash;
use std::mem::{offset_of, replace};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(feature = "parallel_proc")]
use rayon::iter::{IntoParallelRefIterator, IntoParallelRefMutIterator};

use self::hash::RandomState;
use super::field_array::FieldArray;
use super::utf8::Utf8;
use ::vec64::CVec;
#[cfg(feature = "views")]
use crate::TableV;
#[cfg(feature = "views")]
use crate::aliases::CubeV;
use crate::enums::{error::MinarrowError, shape_dim::ShapeDim};
use crate::ffi::arrow_dtype::ArrowType;
use crate::traits::{concatenate::Concatenate, print::nested_text, shape::Shape};
use crate::{Field, Table};

// String hash of `Dictionary`, used with fixed seeds in `INDEX_HASHER`.
#[allow(dead_code)]
#[path = "dictionary/hash.rs"]
mod hash;

// Global counter for unnamed cube instances
static UNNAMED_COUNTER: AtomicUsize = AtomicUsize::new(1);

/// Hash function for finding tables by name in `Cube::index`.
///
/// Uses fixed seeds, as programs that share a `Cube` must calculate the same hash for the
/// same name. The values are the first 256 bits of the fractional part of pi.
const INDEX_HASHER: RandomState = RandomState::with_seeds([
    0x243f_6a88_85a3_08d3,
    0x1319_8a2e_0370_7344,
    0xa409_3822_299f_31d0,
    0x082e_fa98_ec4e_6c89,
]);

/// # Cube - 3D Type for Advanced Analysis Use Cases
///
/// Holds a vector of tables unified by some value, often `Time`,
/// for special indexing. Useful for data analysis.
///
/// ## Purpose
/// Useful when the tables represent discrete time snapshots,
/// or a category dimension. This enables comparing data without losing
/// the underlying grain through aggregation, whilst still supporting that.
///
/// ## Description
/// **This is an optional extra enabled by the `cube` feature,
/// and is not part of the *`Apache Arrow`* framework**.
///
/// ### Under Development
/// ⚠️ **Unstable API and WIP: expect future development. Breaking changes will be minimised,
/// but avoid using this in production unless you are ready to wear API adjustments**.
///
/// The memory layout may also change in any release, including its C-ABI compatible layout.
/// Programs that share a `Cube` must be built with the same version of Minarrow.
#[repr(C, align(64))]
#[derive(Default, Clone)]
pub struct Cube {
    /// Table entries forming the cube (rectangular prism)
    pub tables: CVec<Arc<Table>>,

    /// Cube name
    name: Utf8,
    // Third-dimensional index column names
    // It's a vec, as there are cases where one will
    // want to compound the index using time.
    third_dim_index: Option<CVec<Utf8>>,
    // O(1) lookup from group key to position in the tables vec.
    // Maintained alongside tables for fast group resolution across batches.
    //
    // Entries combine two numbers:
    // - Upper 32 bits: upper half of the table name's hash
    // - Lower 32 bits: table position plus one
    //
    // Unused entries are zero, and collisions are resolved by using the next free entry.
    index: CVec<u64>,
}

// Compile-time checks for the C-ABI compatible layout.
const _: () = {
    assert!(offset_of!(Cube, tables) == 0);
    assert!(offset_of!(Cube, name) == 3 * size_of::<usize>());
    assert!(offset_of!(Cube, third_dim_index) == 6 * size_of::<usize>());
    assert!(offset_of!(Cube, index) == 9 * size_of::<usize>());
    // `None` is stored as a zero pointer, which leaves the size unchanged.
    assert!(size_of::<Option<CVec<Utf8>>>() == size_of::<CVec<Utf8>>());
    assert!(size_of::<Cube>() == (12 * size_of::<usize>()).next_multiple_of(64));
    assert!(align_of::<Cube>() == 64);
};

impl Cube {
    /// Constructs a new Cube with a specified name and its tables. Builds the index
    /// automatically from table names.
    /// If the name is empty or whitespace, a unique default name is assigned.
    /// If no tables are provided, the Cube will be empty.
    ///
    /// `third_dim_index` specifies which column names form the third-dimension index.
    ///
    /// # Panics
    /// Panics if a table does not contain every column in `third_dim_index`. For index
    /// columns that are not in the tables, consider
    /// [`set_third_dim_index`](Self::set_third_dim_index).
    pub fn new(
        name: impl Into<String>,
        tables: Vec<Table>,
        third_dim_index: Option<Vec<String>>,
    ) -> Self {
        let name = name.into();
        let name = if name.trim().is_empty() {
            let id = UNNAMED_COUNTER.fetch_add(1, Ordering::Relaxed);
            format!("UnnamedCube{}", id)
        } else {
            name
        };

        let mut cube = Self::default();
        cube.set_name(name);
        cube.tables = tables.into_iter().map(Arc::new).collect();
        if let Some(cols) = third_dim_index {
            cube.set_third_dim_index(cols);
        }
        cube.rebuild_index();
        cube.validate_third_dim_index();
        cube
    }

    /// Constructs a Cube in the same way as [`new`](Self::new), returning an error when an
    /// index column is missing.
    ///
    /// # Errors
    /// Returns `MinarrowError::ShapeError` if a table does not contain every column in
    /// `third_dim_index`.
    pub fn try_new(
        name: impl Into<String>,
        tables: Vec<Table>,
        third_dim_index: Option<Vec<String>>,
    ) -> Result<Self, MinarrowError> {
        let mut cube = Self::new(name, tables, None);
        if let Some(col) = third_dim_index.iter().flatten().find(|col| !cube.has_col(col)) {
            return Err(MinarrowError::ShapeError {
                message: format!("index column '{col}' not found in cube '{}'", cube.name),
            });
        }
        if let Some(cols) = third_dim_index {
            cube.set_third_dim_index(cols);
        }
        Ok(cube)
    }

    /// Splits a table into one table per distinct value of a column, which
    /// becomes the cube's third dimension.
    ///
    /// The column is read in order and each value not seen before opens a
    /// table, so the tables come back in the order their values first appear.
    /// Each takes its value as its name, and the column is dropped from it,
    /// since it held that one value repeated down every row.
    pub fn from_table(
        table: &Table,
        col: &str,
        name: impl Into<String>,
    ) -> Result<Self, MinarrowError> {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::Hasher;

        let col_idx = table
            .col_name_index(col)
            .ok_or_else(|| MinarrowError::ShapeError {
                message: format!("Cube::from_table: column '{col}' not found"),
            })?;
        let values = &table.cols[col_idx].array;

        // The rows of each table are gathered before any is built, so a row is
        // visited once.
        let mut buckets: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut rows: Vec<Vec<usize>> = Vec::new();
        for row in 0..table.n_rows {
            let mut hasher = DefaultHasher::new();
            values.hash_element_at(row, &mut hasher);
            let candidates = buckets.entry(hasher.finish()).or_default();
            let known = candidates
                .iter()
                .copied()
                .find(|&at| values.value_eq(row, values, rows[at][0]));
            match known {
                Some(at) => rows[at].push(row),
                None => {
                    candidates.push(rows.len());
                    rows.push(vec![row]);
                }
            }
        }

        // The name each group resolves on is built once per group, from its
        // first row.
        let mut tables = Vec::with_capacity(rows.len());
        for group_rows in &rows {
            let value = values
                .get_scalar(group_rows[0])
                .map(|v| v.to_string())
                .unwrap_or_default();
            let mut entry = table.gather_rows(group_rows);
            entry.remove_col(col);
            entry.set_name(value);
            tables.push(entry);
        }

        // Set the index column separately, as `new` requires it to be in the tables.
        let mut cube = Self::new(name, tables, None);
        cube.set_third_dim_index(vec![col]);
        Ok(cube)
    }

    /// Constructs a new, empty Cube with a globally unique name.
    pub fn new_empty() -> Self {
        let id = UNNAMED_COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!("UnnamedCube{}", id);
        let mut cube = Self::default();
        cube.set_name(name);
        cube
    }

    /// Returns the name.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Sets the name.
    #[inline]
    pub fn set_name(&mut self, name: impl Into<String>) {
        self.name = Utf8::from(name.into());
    }

    /// Adds a table to the cube, keyed by the table's name.
    pub fn add_table(&mut self, table: Table) {
        if !self.tables.is_empty() {
            let existing_fields: HashMap<String, ArrowType> = self.tables[0]
                .cols()
                .iter()
                .map(|col| (col.field.name().to_string(), col.field.dtype.clone()))
                .collect();

            for col in table.cols() {
                let field = &col.field;
                match existing_fields.get(field.name()) {
                    Some(existing_dtype) => assert_eq!(
                        existing_dtype, &field.dtype,
                        "Error: Schema mismatch between existing and new tables for Cube."
                    ),
                    None => panic!(
                        "New table has field '{}' with datatype '{}' not present in existing tables.",
                        field.name(), field.dtype
                    ),
                }
            }
        }

        let idx = self.tables.len();
        self.tables.push(Arc::new(table));
        self.index_table(idx);
    }

    /// Gets the schemea from the first table as representative
    /// of the rest
    pub fn schema(&self) -> Vec<Arc<Field>> {
        self.tables[0].schema()
    }

    /// Returns the number of tables.
    pub fn n_tables(&self) -> usize {
        self.tables.len()
    }

    /// Returns the number of tables.
    ///
    /// Alias for n_tables
    pub fn len(&self) -> usize {
        self.n_tables()
    }

    /// Returns the number of rows per table
    pub fn n_rows(&self) -> Vec<usize> {
        self.tables.iter().map(|t| t.n_rows()).collect()
    }

    /// Returns the number of columns.
    pub fn n_cols(&self) -> usize {
        self.tables[0].n_cols()
    }

    /// Returns true if the cube is empty (no tables, no columns or no rows).
    pub fn is_empty(&self) -> bool {
        self.n_tables() == 0 || self.n_cols() == 0 || self.tables.iter().all(|t| t.n_rows() == 0)
    }

    /// Returns a reference to a table by index.
    pub fn table(&self, idx: usize) -> Option<&Arc<Table>> {
        self.tables.get(idx)
    }

    /// Returns a mutable reference to a table by index (copy-on-write via Arc::make_mut).
    pub fn table_mut(&mut self, idx: usize) -> Option<&mut Table> {
        self.tables.get_mut(idx).map(|arc| Arc::make_mut(arc))
    }

    /// Returns the names of all tables in the cube.
    pub fn table_names(&self) -> Vec<&str> {
        self.tables.iter().map(|t| t.name()).collect()
    }

    /// Returns the index of a table by name.
    pub fn table_index(&self, name: &str) -> Option<usize> {
        self.tables.iter().position(|t| t.name() == name)
    }

    /// Checks if a table with the given name exists.
    pub fn has_table(&self, name: &str) -> bool {
        self.table_index(name).is_some()
    }

    /// Removes a table by index.
    pub fn remove_table_at(&mut self, idx: usize) -> bool {
        if idx < self.tables.len() {
            let name = self.tables[idx].name();
            let slot = self.find_slot(INDEX_HASHER.hash_one(name) >> 32, name);
            if let Some(mut slot) = slot.filter(|&slot| self.index[slot] != 0) {
                self.index[slot] = 0;
                // Move later entries back into the gap, as searches stop at an empty slot.
                let mask = self.index.len() - 1;
                let mut next = (slot + 1) & mask;
                while self.index[next] != 0 {
                    let first = (self.index[next] >> 32) as usize;
                    if slot.wrapping_sub(first) & mask < next.wrapping_sub(first) & mask {
                        self.index.swap(slot, next);
                        slot = next;
                    }
                    next = (next + 1) & mask;
                }
            }
            self.tables.remove(idx);
            // Rebuild resolver indices for entries after the removed position
            for entry in self.index.iter_mut() {
                *entry -= (*entry as u32 as usize > idx + 1) as u64;
            }
            true
        } else {
            false
        }
    }

    /// Removes a table by name.
    pub fn remove_table(&mut self, name: &str) -> bool {
        if let Some(idx) = self.resolve(name) {
            self.remove_table_at(idx)
        } else {
            false
        }
    }

    /// Clears all tables.
    pub fn clear(&mut self) {
        self.tables.clear();
        self.index.fill(0);
        self.third_dim_index = None;
    }

    /// Returns an immutable reference to all tables.
    pub fn tables(&self) -> &[Arc<Table>] {
        &self.tables
    }

    /// Returns a mutable reference to all tables.
    pub fn tables_mut(&mut self) -> &mut [Arc<Table>] {
        &mut self.tables
    }

    /// Returns an iterator over all tables.
    #[inline]
    pub fn iter_tables(&self) -> std::slice::Iter<'_, Arc<Table>> {
        self.tables.iter()
    }
    #[inline]
    pub fn iter_tables_mut(&mut self) -> std::slice::IterMut<'_, Arc<Table>> {
        self.tables.iter_mut()
    }

    /// Returns the list of column names (from the first table).
    pub fn col_names(&self) -> Vec<&str> {
        if self.tables.is_empty() {
            Vec::new()
        } else {
            self.tables[0].col_names()
        }
    }

    /// Returns the index of a column by name (from the first table).
    pub fn col_name_index(&self, name: &str) -> Option<usize> {
        if self.tables.is_empty() {
            None
        } else {
            self.tables[0].col_name_index(name)
        }
    }

    /// Returns true if the cube has a column of the given name (in all tables).
    pub fn has_col(&self, name: &str) -> bool {
        self.tables.iter().all(|t| t.has_col(name))
    }

    /// Returns all columns (FieldArrays) with the given index across all tables.
    pub fn col_ix(&self, idx: usize) -> Option<Vec<&FieldArray>> {
        if self.tables.is_empty() || idx >= self.n_cols() {
            None
        } else {
            Some(
                self.tables
                    .iter()
                    .filter_map(|t| t.cols().get(idx))
                    .collect(),
            )
        }
    }

    /// Returns all columns (FieldArrays) with the given name across all tables.
    pub fn col_by_name(&self, name: &str) -> Option<Vec<&FieldArray>> {
        if !self.has_col(name) {
            None
        } else {
            Some(
                self.tables
                    .iter()
                    .filter_map(|t| t.col_name_index(name).and_then(|idx| t.cols().get(idx)))
                    .collect(),
            )
        }
    }

    /// Returns all columns for all tables as Vec<Vec<&FieldArray>>.
    pub fn col_vec(&self) -> Vec<Vec<&FieldArray>> {
        self.tables
            .iter()
            .map(|t| t.cols().iter().collect())
            .collect()
    }

    /// Removes a column by name from all tables. Returns true if removed from all.
    pub fn remove_col(&mut self, name: &str) -> bool {
        let mut all_removed = true;
        for t in &mut self.tables {
            if !Arc::make_mut(t).remove_col(name) {
                all_removed = false;
            }
        }
        all_removed
    }

    /// Removes a column by index from all tables. Returns true if removed from all.
    pub fn remove_col_at(&mut self, idx: usize) -> bool {
        let mut all_removed = true;
        for t in &mut self.tables {
            if !Arc::make_mut(t).remove_col_at(idx) {
                all_removed = false;
            }
        }
        all_removed
    }

    /// Resolve a group key to its table position.
    pub fn resolve(&self, key: &str) -> Option<usize> {
        let slot = self.find_slot(INDEX_HASHER.hash_one(key) >> 32, key)?;
        (self.index[slot] as u32 as usize).checked_sub(1)
    }

    /// Rebuild the index from the current tables vec.
    ///
    /// Required after changing the names or positions of tables through the `tables`
    /// field, `tables_mut`, `iter_tables_mut` or `table_mut`.
    pub fn rebuild_index(&mut self) {
        self.index.fill(0);
        for i in 0..self.tables.len() {
            self.index_table(i);
        }
    }

    /// Returns the slots to search for a hash, in order.
    #[inline]
    fn slots(&self, hash: u64) -> impl Iterator<Item = usize> + use<> {
        let n_slots = self.index.len();
        (0..n_slots).map(move |i| (hash as usize).wrapping_add(i) & (n_slots - 1))
    }

    /// Finds the slot for a table name.
    ///
    /// Returns the first empty slot if the name is not in the index, or `None` if there are
    /// no empty slots either.
    #[inline]
    fn find_slot(&self, hash: u64, name: &str) -> Option<usize> {
        self.slots(hash).find(|&slot| {
            let entry = self.index[slot];
            entry == 0
                || entry >> 32 == hash
                    && self
                        .tables
                        .get(entry as u32 as usize - 1)
                        .is_some_and(|t| t.name() == name)
        })
    }

    /// Adds the table at `idx` to the index, replacing any earlier table with the same name.
    fn index_table(&mut self, idx: usize) {
        let position = u32::try_from(idx + 1).expect("too many tables for a Cube");
        let name = self.tables[idx].name();
        let hash = INDEX_HASHER.hash_one(name) >> 32;
        let mut slot = self.find_slot(hash, name);
        // Grow the index when it is more than 40% full, to keep searches short.
        if slot.is_none() || 2 * self.index.len() < 5 * self.tables.len() {
            let n_slots = (5 * self.tables.len()).div_ceil(2).max(self.index.len() + 1).max(8);
            let index = vec![0; n_slots.next_power_of_two()].into();
            for entry in replace(&mut self.index, index) {
                if entry != 0 {
                    let empty = self.slots(entry >> 32).find(|&slot| self.index[slot] == 0);
                    self.index[empty.unwrap()] = entry;
                }
            }
            slot = self.find_slot(hash, self.tables[idx].name());
        }
        self.index[slot.unwrap()] = hash << 32 | position as u64;
    }

    /// Returns an iterator over the specified column across all tables.
    #[inline]
    pub fn iter_cols(&self, col_idx: usize) -> Option<impl Iterator<Item = &FieldArray>> {
        if col_idx < self.n_cols() {
            Some(
                self.tables
                    .iter()
                    .filter_map(move |t| t.cols().get(col_idx)),
            )
        } else {
            None
        }
    }

    /// Returns an iterator over the named column across all tables.
    #[inline]
    pub fn iter_cols_by_name<'a>(
        &'a self,
        name: &'a str,
    ) -> Option<impl Iterator<Item = &'a FieldArray> + 'a> {
        if self.has_col(name) {
            Some(
                self.tables
                    .iter()
                    .filter_map(move |t| t.col_name_index(name).and_then(|idx| t.cols().get(idx))),
            )
        } else {
            None
        }
    }

    /// Sets the third dimensional index
    pub fn set_third_dim_index<S: Into<String>>(&mut self, cols: Vec<S>) {
        self.third_dim_index = Some(cols.into_iter().map(|s| Utf8::from(s.into())).collect());
    }

    /// Retrieves the third dimensional index
    pub fn third_dim_index(&self) -> Option<Vec<&str>> {
        self.third_dim_index.as_ref().map(|cols| cols.iter().map(Utf8::as_str).collect())
    }

    /// Confirms that the third dimension index exists in the schema
    fn validate_third_dim_index(&self) {
        if let Some(ref indices) = self.third_dim_index {
            for col_name in indices {
                assert!(
                    self.has_col(col_name),
                    "Index column '{}' not found in all tables",
                    col_name
                );
            }
        }
    }

    /// Returns a new owned Cube containing rows `[offset, offset+len)` for all tables.
    #[cfg(feature = "views")]
    pub fn slice_clone(&self, offset: usize, len: usize) -> Self {
        assert!(!self.tables.is_empty(), "No tables to slice");
        for t in &self.tables {
            assert!(
                offset + len <= t.n_rows(),
                "slice window out of bounds for one or more tables"
            );
        }
        let tables = self.tables.iter().map(|t| t.slice_clone(offset, len)).collect();
        let name = format!("{}[{}, {})", self.name, offset, offset + len);
        let mut cube = Cube::new(name, tables, None);
        cube.third_dim_index = self.third_dim_index.clone();
        cube
    }

    /// Returns a zero-copy view over rows `[offset, offset+len)` for all tables.
    #[cfg(feature = "views")]
    pub fn slice(&self, offset: usize, len: usize) -> CubeV {
        assert!(!self.tables.is_empty(), "No tables to slice");
        for t in &self.tables {
            assert!(
                offset + len <= t.n_rows(),
                "slice window out of bounds for one or more tables"
            );
        }
        self.tables
            .iter()
            .map(|t| TableV::from_table((**t).clone(), offset, len))
            .collect()
    }

    /// Returns a parallel iterator over all tables.
    #[cfg(feature = "parallel_proc")]
    #[inline]
    pub fn par_iter_tables(&self) -> rayon::slice::Iter<'_, Arc<Table>> {
        self.tables.par_iter()
    }

    /// Returns a parallel mutable iterator over all tables.
    #[cfg(feature = "parallel_proc")]
    #[inline]
    pub fn par_iter_tables_mut(&mut self) -> rayon::slice::IterMut<'_, Arc<Table>> {
        self.tables.par_iter_mut()
    }
}

impl PartialEq for Cube {
    /// Equality compares the tables, name, third-dimension index and lookup index.
    ///
    /// The order of slots in the lookup index is ignored, as it depends on the order in
    /// which tables were added and removed.
    fn eq(&self, other: &Self) -> bool {
        let n_entries = |cube: &Cube| cube.index.iter().filter(|&&entry| entry != 0).count();
        self.tables == other.tables
            && self.name == other.name
            && self.third_dim_index == other.third_dim_index
            && n_entries(self) == n_entries(other)
            && self.index.iter().filter(|&&entry| entry != 0).all(|&entry| {
                other
                    .slots(entry >> 32)
                    .map(|slot| other.index[slot])
                    .take_while(|&found| found != 0)
                    .any(|found| found == entry)
            })
    }
}

impl Debug for Cube {
    /// Formats the index as `resolver`, a map from table name to position.
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let resolver: BTreeMap<&str, usize> = self
            .tables
            .iter()
            .enumerate()
            .filter(|(i, t)| self.resolve(t.name()) == Some(*i))
            .map(|(i, t)| (t.name(), i))
            .collect();
        f.debug_struct("Cube")
            .field("tables", &self.tables)
            .field("name", &self.name)
            .field("third_dim_index", &self.third_dim_index)
            .field("resolver", &resolver)
            .finish()
    }
}

impl<'a> IntoIterator for &'a Cube {
    type Item = &'a Arc<Table>;
    type IntoIter = std::slice::Iter<'a, Arc<Table>>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.tables.iter()
    }
}

impl<'a> IntoIterator for &'a mut Cube {
    type Item = &'a mut Arc<Table>;
    type IntoIter = std::slice::IterMut<'a, Arc<Table>>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.tables.iter_mut()
    }
}

impl IntoIterator for Cube {
    type Item = Arc<Table>;
    type IntoIter = <Vec<Arc<Table>> as IntoIterator>::IntoIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.tables.into_iter()
    }
}

impl Shape for Cube {
    fn shape(&self) -> ShapeDim {
        ShapeDim::Collection(self.tables.iter().map(|t| t.shape()).collect())
    }
}

impl Display for Cube {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        if self.tables.is_empty() {
            return writeln!(f, "Cube \"{}\" [0 tables]", self.name);
        }
        let index = match &self.third_dim_index {
            Some(cols) => cols.join(", "),
            None => String::from("none"),
        };
        writeln!(
            f,
            "Cube \"{}\" [{} tables, {} cols] (index: {})",
            self.name, self.n_tables(), self.n_cols(), index
        )?;
        for (i, table) in self.tables.iter().enumerate() {
            writeln!(f, "  ├─ Table {i}: \"{}\" [{} rows]", table.name(), table.n_rows)?;
            let indent = "    │ ";
            for line in nested_text(f, table).lines() {
                writeln!(f, "{indent}{line}")?;
            }
        }
        Ok(())
    }
}

impl Concatenate for Cube {
    /// Concatenates two cubes by appending all tables from `other` to `self`.
    ///
    /// # Requirements
    /// - Both cubes must have the same schema (column names and types)
    ///
    /// # Returns
    /// A new Cube containing all tables from `self` followed by all tables from `other`
    ///
    /// # Errors
    /// - `IncompatibleTypeError` if schemas don't match
    fn concat(self, other: Self) -> Result<Self, MinarrowError> {
        // If both cubes are empty, return empty cube
        if self.tables.is_empty() && other.tables.is_empty() {
            return Ok(Cube::new(
                format!("{}+{}", self.name, other.name),
                Vec::new(),
                None,
            ));
        }

        // If one is empty, return the other
        if self.tables.is_empty() {
            let mut result = other;
            result.set_name(format!("{}+{}", self.name, result.name));
            return Ok(result);
        }
        if other.tables.is_empty() {
            let mut result = self;
            result.set_name(format!("{}+{}", result.name, other.name));
            return Ok(result);
        }

        // Validate schemas match between first tables
        let self_schema: HashMap<String, ArrowType> = self.tables[0]
            .cols()
            .iter()
            .map(|col| (col.field.name().to_string(), col.field.dtype.clone()))
            .collect();

        let other_schema: HashMap<String, ArrowType> = other.tables[0]
            .cols()
            .iter()
            .map(|col| (col.field.name().to_string(), col.field.dtype.clone()))
            .collect();

        // Check column count
        if self_schema.len() != other_schema.len() {
            return Err(MinarrowError::IncompatibleTypeError {
                from: "Cube",
                to: "Cube",
                message: Some(format!(
                    "Cannot concatenate cubes with different column counts: {} vs {}",
                    self_schema.len(),
                    other_schema.len()
                )),
            });
        }

        // Check schema compatibility
        for (col_name, col_type) in &self_schema {
            match other_schema.get(col_name) {
                Some(other_type) if other_type == col_type => {}
                Some(other_type) => {
                    return Err(MinarrowError::IncompatibleTypeError {
                        from: "Cube",
                        to: "Cube",
                        message: Some(format!(
                            "Column '{}' type mismatch: {:?} vs {:?}",
                            col_name, col_type, other_type
                        )),
                    });
                }
                None => {
                    return Err(MinarrowError::IncompatibleTypeError {
                        from: "Cube",
                        to: "Cube",
                        message: Some(format!(
                            "Column '{}' present in first cube but not in second",
                            col_name
                        )),
                    });
                }
            }
        }

        // Concatenate tables
        let mut result_tables = self.tables;
        result_tables.extend(other.tables);
        let mut result = Cube {
            tables: result_tables,
            third_dim_index: self.third_dim_index.clone(),
            ..Default::default()
        };
        result.set_name(format!("{}+{}", self.name, other.name));
        result.rebuild_index();

        Ok(result)
    }
}

// ColumnSelection for Cube - selects columns from each sub-table,
// always preserving third_dim_index columns since they are structural.
#[cfg(all(feature = "views", feature = "select"))]
impl crate::traits::selection::ColumnSelection for Cube {
    type View = Cube;
    type ColumnView = Vec<crate::ArrayV>;
    type ColumnOwned = Arc<Table>;

    fn c<S: crate::traits::selection::FieldSelector>(&self, selection: S) -> Cube {
        if self.tables.is_empty() {
            return self.clone();
        }

        let fields = self.schema();
        let mut indices = selection.resolve_fields(&fields);

        // Always preserve third_dim_index columns - they are structural, not data
        if let Some(ref keys) = self.third_dim_index {
            for key_name in keys {
                if let Some(idx) = self.col_name_index(key_name) {
                    if !indices.contains(&idx) {
                        indices.push(idx);
                    }
                }
            }
        }
        indices.sort();
        indices.dedup();

        // If selecting all columns, return a clone without rebuilding
        if indices.len() == fields.len() {
            return self.clone();
        }

        // Build new Cube with only selected columns from each sub-table
        let tables = self
            .tables
            .iter()
            .map(|t| {
                let cols: Vec<FieldArray> = indices
                    .iter()
                    .filter_map(|&i| t.cols().get(i).cloned())
                    .collect();
                Arc::new(Table::new(t.name().to_string(), Some(cols)))
            })
            .collect();

        let mut cube = Cube {
            tables,
            third_dim_index: self.third_dim_index.clone(),
            ..Default::default()
        };
        cube.set_name(self.name());
        cube.rebuild_index();
        cube
    }

    fn get(&self, field: &str) -> Option<Arc<Table>> {
        let idx = self.resolve(field)?;
        self.tables.get(idx).cloned()
    }

    fn col_ix(&self, idx: usize) -> Option<Self::ColumnView> {
        if self.tables.is_empty() || idx >= self.n_cols() {
            return None;
        }
        Some(
            self.tables
                .iter()
                .filter_map(|t| {
                    let fa = t.cols().get(idx)?;
                    Some(crate::ArrayV::new(fa.array.clone(), 0, fa.len()))
                })
                .collect(),
        )
    }

    fn col_vec(&self) -> Vec<Self::ColumnView> {
        if self.tables.is_empty() {
            return Vec::new();
        }
        (0..self.n_cols())
            .filter_map(|i| {
                // Use ColumnSelection::col_ix, not the inherent method
                crate::traits::selection::ColumnSelection::col_ix(self, i)
            })
            .collect()
    }

    fn get_cols(&self) -> Vec<Arc<Field>> {
        if self.tables.is_empty() {
            Vec::new()
        } else {
            self.schema()
        }
    }
}

// ************************************
// Entry points into a Cube
// ************************************
//
// A single table, a table collection, or a name-to-table map can be converted
// to a cube with `.into()`. Each table name becomes its resolver key, preserving
// the names used for the cube's third dimension.

impl From<Table> for Cube {
    /// Converts one table to a single-table cube.
    ///
    /// The table name is also used as the cube name and resolver key.
    fn from(table: Table) -> Self {
        let name = table.name().to_string();
        Cube::new(name, vec![table], None)
    }
}

impl From<Arc<Table>> for Cube {
    /// Converts one shared table to a single-table cube.
    ///
    /// The table is cloned only if the `Arc` has other references.
    fn from(table: Arc<Table>) -> Self {
        Cube::from(Arc::try_unwrap(table).unwrap_or_else(|arc| (*arc).clone()))
    }
}

#[cfg(feature = "views")]
impl From<TableV> for Cube {
    /// Materialises the table view and converts it to a single-table cube.
    fn from(table: TableV) -> Self {
        Cube::from(Table::from(table))
    }
}

impl From<Vec<Table>> for Cube {
    /// Converts tables to a cube in input order.
    ///
    /// Each table retains its name for resolver lookup. The cube receives a
    /// generated name.
    fn from(tables: Vec<Table>) -> Self {
        let id = UNNAMED_COUNTER.fetch_add(1, Ordering::Relaxed);
        Cube::new(format!("UnnamedCube{}", id), tables, None)
    }
}

impl From<Vec<Arc<Table>>> for Cube {
    /// Converts shared tables to a cube in input order.
    ///
    /// Each table is cloned only if its `Arc` has other references.
    fn from(tables: Vec<Arc<Table>>) -> Self {
        let tables: Vec<Table> = tables
            .into_iter()
            .map(|t| Arc::try_unwrap(t).unwrap_or_else(|arc| (*arc).clone()))
            .collect();
        Cube::from(tables)
    }
}

#[cfg(feature = "views")]
impl From<Vec<TableV>> for Cube {
    /// Materialises the table views and converts them to a cube in input order.
    fn from(tables: Vec<TableV>) -> Self {
        Cube::from(tables.into_iter().map(Table::from).collect::<Vec<Table>>())
    }
}

#[cfg(feature = "chunked")]
impl From<crate::SuperTable> for Cube {
    /// Converts the batches of a chunked table to the cube's third dimension.
    ///
    /// Batch order and the chunked table name are preserved. Conversion through
    /// `From<Cube> for SuperTable` and back preserves the same tables in the
    /// same order.
    fn from(table: crate::SuperTable) -> Self {
        let name = table.name().to_string();
        let tables: Vec<Table> = table
            .batches
            .into_iter()
            .map(|t| Arc::try_unwrap(t).unwrap_or_else(|arc| (*arc).clone()))
            .collect();
        Cube::new(name, tables, None)
    }
}

impl<S: Into<String> + Ord> From<BTreeMap<S, Table>> for Cube {
    /// Converts a name-to-table map to a cube in key order.
    ///
    /// Each map key replaces the corresponding table name and becomes its
    /// resolver key.
    fn from(sheets: BTreeMap<S, Table>) -> Self {
        let tables: Vec<Table> = sheets
            .into_iter()
            .map(|(key, mut table)| {
                table.set_name(key.into());
                table
            })
            .collect();
        let id = UNNAMED_COUNTER.fetch_add(1, Ordering::Relaxed);
        Cube::new(format!("UnnamedCube{}", id), tables, None)
    }
}

impl<S: Into<String> + Eq + Hash + Ord> From<HashMap<S, Table>> for Cube {
    /// Converts a name-to-table map to a cube in sorted key order.
    ///
    /// Sorting provides deterministic ordering for the cube's third dimension.
    fn from(sheets: HashMap<S, Table>) -> Self {
        Cube::from(sheets.into_iter().collect::<BTreeMap<S, Table>>())
    }
}
impl TryFrom<Cube> for Table {
    type Error = MinarrowError;

    /// Joins the cube's tables end to end into one table.
    ///
    /// A cube stacks tables that share a schema, so the flattened form is
    /// those tables concatenated by rows. An empty cube yields the
    /// typed-empty table.
    fn try_from(value: Cube) -> Result<Self, Self::Error> {
        let tables: Vec<Table> = value
            .tables
            .into_iter()
            .map(|t| Arc::try_unwrap(t).unwrap_or_else(|arc| (*arc).clone()))
            .collect();
        Table::try_from(tables)
    }
}

#[cfg(feature = "chunked")]
impl From<Cube> for crate::SuperTable {
    /// Presents the cube's tables as the batches of a chunked table,
    /// keeping the cube's name.
    fn from(value: Cube) -> Self {
        crate::SuperTable::from_batches(Vec::from(value.tables), Some(value.name.into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structs::field_array::field_array;
    use crate::traits::masked_array::MaskedArray;
    use crate::traits::selection::ColumnSelection;
    use crate::{Array, BooleanArray, IntegerArray, NumericArray, fa_i64, tbl};

    fn build_test_table(name: &str, vals: &[i32], bools: &[bool]) -> Table {
        let mut int_arr = IntegerArray::<i32>::default();
        for v in vals {
            int_arr.push(*v);
        }
        let mut bool_arr = BooleanArray::default();
        for b in bools {
            bool_arr.push(*b);
        }
        let mut t = Table::new(name.to_string(), None);
        t.add_col(field_array("ints", Array::from_int32(int_arr)));
        t.add_col(field_array("bools", Array::from_bool(bool_arr)));
        t
    }

    #[test]
    fn test_new_cube_empty() {
        let c = Cube::new_empty();
        assert_eq!(c.n_tables(), 0);
        assert_eq!(c.n_rows().len(), 0);
        assert!(c.is_empty());
        assert!(c.tables().is_empty());
    }

    #[test]
    fn test_add_and_get_tables_and_columns() {
        let mut c = Cube::new_empty();
        let t1 = build_test_table("t1", &[1, 2], &[true, false]);
        let t2 = build_test_table("t2", &[3, 4], &[false, true]);

        c.add_table(t1.clone());
        c.add_table(t2.clone());

        assert_eq!(c.n_tables(), 2);
        assert_eq!(c.n_rows(), vec![2, 2]);
        assert!(!c.is_empty());

        // Table access
        assert_eq!(c.table_names(), vec!["t1", "t2"]);
        assert!(c.has_table("t1"));
        assert!(!c.has_table("notthere"));
        assert_eq!(c.table_index("t2"), Some(1));
        assert_eq!(c.table(0).unwrap().name(), "t1");
        assert_eq!(c.table(1).unwrap().name(), "t2");

        // Column access across tables
        assert_eq!(c.n_cols(), 2);
        assert_eq!(c.col_names(), vec!["ints", "bools"]);
        assert!(c.has_col("ints"));
        assert!(!c.has_col("nonexistent"));

        let cols_by_idx = c.col_ix(0).unwrap();
        assert_eq!(cols_by_idx.len(), 2);
        assert_eq!(cols_by_idx[0].field.name(), "ints");
        assert_eq!(cols_by_idx[1].field.name(), "ints");

        let cols_by_name = c.col_by_name("bools").unwrap();
        assert_eq!(cols_by_name.len(), 2);
        assert_eq!(cols_by_name[0].field.name(), "bools");

        // Iterating columns across tables
        let mut seen: Vec<i32> = Vec::new();
        for col in c.iter_cols_by_name("ints").unwrap() {
            match &col.array {
                Array::NumericArray(NumericArray::Int32(arr)) => seen.push(arr.get(0).unwrap()),
                _ => panic!("Type mismatch"),
            }
        }
        assert_eq!(seen, vec![1, 3]);
    }

    #[test]
    #[should_panic]
    fn test_add_table_schema_mismatch_panics() {
        let mut c = Cube::new_empty();
        let mut t1 = Table::new("t1", None);
        let mut arr = IntegerArray::<i32>::default();
        arr.push(1);
        t1.add_col(field_array("ints", Array::from_int32(arr)));
        c.add_table(t1);

        let mut t2 = Table::new("t2", None);
        let mut arr2 = IntegerArray::<i32>::default();
        arr2.push(2);
        t2.add_col(field_array("other", Array::from_int32(arr2))); // Different column name
        c.add_table(t2); // Should panic
    }

    #[test]
    fn test_remove_table_by_index_and_name() {
        let mut c = Cube::new_empty();
        let t1 = build_test_table("t1", &[1, 2], &[true, false]);
        let t2 = build_test_table("t2", &[3, 4], &[false, true]);
        c.add_table(t1.clone());
        c.add_table(t2.clone());

        assert!(c.remove_table("t1"));
        assert_eq!(c.n_tables(), 1);
        assert!(!c.has_table("t1"));

        assert!(c.remove_table_at(0));
        assert_eq!(c.n_tables(), 0);

        // Remove non-existent
        assert!(!c.remove_table("not_there"));
        assert!(!c.remove_table_at(5));
    }

    #[test]
    fn test_remove_and_clear_column_across_tables() {
        let mut c = Cube::new_empty();
        let t1 = build_test_table("t1", &[1, 2], &[true, false]);
        let t2 = build_test_table("t2", &[3, 4], &[false, true]);
        c.add_table(t1.clone());
        c.add_table(t2.clone());

        // Remove by name
        assert!(c.remove_col("ints"));
        assert!(!c.has_col("ints"));
        assert_eq!(c.n_cols(), 1);

        // Remove by index
        assert!(c.remove_col_at(0));
        assert_eq!(c.n_cols(), 0);

        // Remove non-existent column
        assert!(!c.remove_col("doesnotexist"));
        assert!(!c.remove_col_at(10));
    }

    #[test]
    fn test_clear_cube() {
        let mut c = Cube::new_empty();
        let t = build_test_table("t1", &[1, 2, 3], &[true, false, true]);
        c.add_table(t);
        assert!(!c.is_empty());
        c.clear();
        assert!(c.is_empty());
        assert_eq!(c.n_tables(), 0);
        assert_eq!(c.n_rows().len(), 0);
    }

    #[test]
    fn test_iter_tables_and_into_iter() {
        let mut c = Cube::new_empty();
        let t1 = build_test_table("t1", &[1], &[true]);
        let t2 = build_test_table("t2", &[2], &[false]);
        c.add_table(t1.clone());
        c.add_table(t2.clone());

        let names: Vec<_> = c.iter_tables().map(|t| t.name()).collect();
        assert_eq!(names, ["t1", "t2"]);

        let names2: Vec<_> = (&c).into_iter().map(|t| t.name()).collect();
        assert_eq!(names2, ["t1", "t2"]);
    }

    #[test]
    fn test_col_vec_method_and_schema() {
        let mut c = Cube::new_empty();
        let t1 = build_test_table("t1", &[1, 2], &[true, false]);
        let t2 = build_test_table("t2", &[3, 4], &[false, true]);
        c.add_table(t1);
        c.add_table(t2);

        let cols = c.col_vec();
        assert_eq!(cols.len(), 2); // Two tables
        assert_eq!(cols[0].len(), 2); // Each has two columns

        let schema = c.schema();
        assert_eq!(schema[0].name(), "ints");
        assert_eq!(schema[1].name(), "bools");
    }

    #[test]
    fn test_iter_cols_and_col_variants() {
        let mut c = Cube::new_empty();
        let t1 = build_test_table("t1", &[1, 2], &[true, false]);
        let t2 = build_test_table("t2", &[3, 4], &[false, true]);
        c.add_table(t1.clone());
        c.add_table(t2.clone());

        // By index
        let ints: Vec<i32> = c
            .iter_cols(0)
            .unwrap()
            .map(|col| match &col.array {
                Array::NumericArray(NumericArray::Int32(arr)) => arr.get(1).unwrap(),
                _ => panic!("Type mismatch"),
            })
            .collect();
        assert_eq!(ints, vec![2, 4]);

        // By name
        let bools: Vec<bool> = c
            .iter_cols_by_name("bools")
            .unwrap()
            .map(|col| match &col.array {
                Array::BooleanArray(arr) => arr.get(0).unwrap(),
                _ => panic!("Type mismatch"),
            })
            .collect();
        assert_eq!(bools, vec![true, false]);
    }

    // Add test for new() if implemented
    #[test]
    fn test_cube_new_named() {
        let mut int_arr = IntegerArray::<i32>::default();
        int_arr.push(42);
        let mut bool_arr = BooleanArray::default();
        bool_arr.push(true);
        let cols = vec![
            field_array("x", Array::from_int32(int_arr)),
            field_array("flag", Array::from_bool(bool_arr)),
        ];
        let table = Table::new("single".to_string(), Some(cols.clone()));
        let mut cube = Cube::new("test", vec![table], None);
        cube.set_third_dim_index(vec!["timestamp"]);
        assert_eq!(cube.n_tables(), 1);
        assert_eq!(cube.n_cols(), 2);
        assert_eq!(cube.name(), "test");
        assert_eq!(cube.third_dim_index().unwrap(), &["timestamp"]);
    }

    #[cfg(feature = "views")]
    #[test]
    fn test_cube_slice_and_slice_clone() {
        use crate::structs::field_array::field_array;
        use crate::{Array, BooleanArray, IntegerArray};

        let mut col1 = IntegerArray::<i32>::default();
        col1.push(1);
        col1.push(2);
        col1.push(3);
        let mut col2 = BooleanArray::default();
        col2.push(true);
        col2.push(false);
        col2.push(true);

        let mut t1 = Table::new("snap1", None);
        t1.add_col(field_array("ints", Array::from_int32(col1)));
        t1.add_col(field_array("bools", Array::from_bool(col2)));

        let mut t2 = Table::new("snap2", None);
        let mut col3 = IntegerArray::<i32>::default();
        col3.push(11);
        col3.push(12);
        col3.push(13);
        let mut col4 = BooleanArray::default();
        col4.push(false);
        col4.push(true);
        col4.push(false);
        t2.add_col(field_array("ints", Array::from_int32(col3)));
        t2.add_col(field_array("bools", Array::from_bool(col4)));

        let mut cube = Cube::new_empty();
        cube.add_table(t1);
        cube.add_table(t2);

        let view = cube.slice(1, 2); // Vec<TableView<'_>>
        assert_eq!(view.len(), 2); // Two tables
        assert_eq!(view[0].n_rows(), 2); // First table window length is 2
        assert_eq!(view[1].n_rows(), 2); // Second table window length is 2

        assert_eq!(view[0].col("bools").col_ix(0).unwrap().len(), 2); // arrayview length is 2
        assert_eq!(view[1].col("bools").col_ix(0).unwrap().len(), 2); // arrayview length is 2
    }

    #[cfg(feature = "parallel_proc")]
    #[test]
    fn test_cube_par_iter_tables() {
        use rayon::prelude::*;
        let mut cube = Cube::new_empty();
        let t1 = build_test_table("a", &[1, 2], &[true, false]);
        let t2 = build_test_table("b", &[3, 4], &[false, true]);
        cube.add_table(t1);
        cube.add_table(t2);

        let mut names: Vec<&str> = cube.par_iter_tables().map(|t| t.name()).collect();
        names.sort_unstable();
        assert_eq!(names, vec!["a", "b"]);
    }

    /// Splitting on a column turns it into the third dimension: one table per
    /// distinct value, in first-seen order, and the column itself gone.
    #[test]
    fn from_table_splits_on_a_column() {
        let table = build_test_table("t", &[2, 1, 2, 3, 1], &[true, false, true, false, true]);
        let cube = Cube::from_table(&table, "ints", "grouped").unwrap();

        assert_eq!(cube.n_tables(), 3);
        assert_eq!(cube.n_rows(), vec![2, 2, 1]);

        // The column is the third dimension, and each table is one of its
        // distinct values.
        assert_eq!(cube.third_dim_index().unwrap(), &["ints"]);
        assert_eq!(cube.table_names(), vec!["2", "1", "3"]);

        // It is gone from the tables, and only it.
        assert_eq!(cube.col_names(), vec!["bools"]);

        // The resolver reaches a table by its value without walking the index.
        assert_eq!(cube.resolve("2"), Some(0));
        assert_eq!(cube.resolve("3"), Some(2));
        assert_eq!(cube.resolve("9"), None);
        assert_eq!(cube.tables[cube.resolve("1").unwrap()].n_rows, 2);
    }

    /// A single table produces a single-table cube with the same name and resolver
    /// key.
    #[test]
    fn from_one_table() {
        let cube = Cube::from(build_test_table("prices", &[1, 2], &[true, false]));

        assert_eq!(cube.n_tables(), 1);
        assert_eq!(cube.name(), "prices");
        assert_eq!(cube.resolve("prices"), Some(0));
    }

    /// Vector conversion preserves input order and table names.
    #[test]
    fn from_vec_of_tables() {
        let cube = Cube::from(vec![
            build_test_table("a", &[1], &[true]),
            build_test_table("b", &[2, 3], &[true, false]),
        ]);

        assert_eq!(cube.table_names(), vec!["a", "b"]);
        assert_eq!(cube.n_rows(), vec![1, 2]);
        assert_eq!(cube.resolve("b"), Some(1));
    }

    /// Map conversion uses sorted keys as table names and resolver keys.
    #[test]
    fn from_map_names_tables_by_key_in_key_order() {
        let mut sheets = HashMap::new();
        sheets.insert("Q2", build_test_table("ignored", &[3], &[true]));
        sheets.insert("Q1", build_test_table("also_ignored", &[1, 2], &[true, false]));

        let cube = Cube::from(sheets);

        assert_eq!(cube.table_names(), vec!["Q1", "Q2"]);
        assert_eq!(cube.n_rows(), vec![2, 1]);
        assert_eq!(cube.resolve("Q2"), Some(1));
    }

    /// Conversion between `Cube` and `SuperTable` preserves the cube name, table
    /// names, table order, and row counts.
    #[cfg(feature = "chunked")]
    #[test]
    fn super_table_round_trips_through_cube() {
        let original = Cube::new(
            "batches",
            vec![
                build_test_table("a", &[1], &[true]),
                build_test_table("b", &[2, 3], &[true, false]),
            ],
            None,
        );

        let round_tripped = Cube::from(crate::SuperTable::from(original.clone()));

        assert_eq!(round_tripped.name(), "batches");
        assert_eq!(round_tripped.table_names(), original.table_names());
        assert_eq!(round_tripped.n_rows(), original.n_rows());
    }

    #[test]
    fn try_new_matches_new() {
        use crate::fa_str32;

        let tables = vec![tbl!("t", fa_i64!("id", 1, 2), fa_str32!("name", "a", "b"))];
        let index = Some(vec!["id".to_string(), "name".to_string()]);
        let cube = Cube::try_new("cube", tables.clone(), index.clone()).unwrap();
        assert_eq!(cube, Cube::new("cube", tables, index.clone()));
        // Index columns are not checked without tables
        assert_eq!(
            Cube::try_new("cube", vec![], index.clone()).unwrap(),
            Cube::new("cube", vec![], index)
        );
    }

    #[test]
    fn try_new_rejects_missing_index_columns() {
        let index = Some(vec!["id".to_string(), "date".to_string()]);
        assert_eq!(
            Cube::try_new("cube", vec![tbl!("t", fa_i64!("id", 1, 2))], index).unwrap_err(),
            MinarrowError::ShapeError {
                message: "index column 'date' not found in cube 'cube'".to_string(),
            }
        );
    }

    #[test]
    #[should_panic(expected = "Index column 'date' not found in all tables")]
    fn new_rejects_missing_index_columns() {
        Cube::new("cube", vec![tbl!("t", fa_i64!("id", 1))], Some(vec!["date".to_string()]));
    }

    #[test]
    fn new_replaces_empty_names() {
        for name in ["", "  "] {
            let cube = Cube::new(name, vec![tbl!("t", fa_i64!("id", 1))], None);
            assert!(cube.name().starts_with("UnnamedCube"), "{}", cube.name());
        }
    }

    // Protects the hash in the layout of `Cube` against accidental changes.
    #[cfg(target_endian = "little")]
    #[test]
    fn table_name_hashes_are_fixed() {
        for (name, hash) in [
            ("", 0xc1e8_b2c2_d2b5_2d32),
            ("BTC", 0x4218_c5a4_de98_dc6b),
            ("東京", 0x7915_5f2b_2946_f6dc),
            ("2027-01-01", 0xf831_ed86_8b94_6af0),
            ("a name that is longer than sixteen bytes", 0x4e9f_ea80_05fb_270a),
        ] {
            assert_eq!(INDEX_HASHER.hash_one(name), hash, "{name}");
        }
    }

    #[test]
    fn resolve_finds_tables_by_name() {
        let mut cube = Cube::new_empty();
        assert_eq!(cube.resolve("table_0"), None);
        for i in 0..1000 {
            cube.add_table(tbl!(format!("table_{i}"), fa_i64!("id", i)));
        }
        for i in 0..1000 {
            assert_eq!(cube.resolve(&format!("table_{i}")), Some(i as usize));
        }
        assert_eq!(cube.resolve("table_1000"), None);
        assert_eq!(cube.resolve(""), None);
        assert_eq!(cube.clone().resolve("table_500"), Some(500));
    }

    #[test]
    fn resolve_returns_the_last_of_duplicate_names() {
        let tables = ["a", "b", "a"].map(|name| tbl!(name, fa_i64!("id", 1)));
        let mut cube = Cube::new("cube", tables.to_vec(), None);
        assert_eq!(cube.resolve("a"), Some(2));
        assert_eq!(cube.table_index("a"), Some(0));

        cube.add_table(tbl!("b", fa_i64!("id", 2)));
        assert_eq!(cube.resolve("b"), Some(3));

        let joined = cube.clone().concat(cube).unwrap();
        assert_eq!(joined.resolve("a"), Some(6));
        assert_eq!(joined.resolve("b"), Some(7));
    }

    #[test]
    fn remove_table_updates_later_positions() {
        let mut cube = Cube::new_empty();
        for i in 0..100 {
            cube.add_table(tbl!(format!("table_{i}"), fa_i64!("id", i)));
        }
        let mut names: Vec<String> = (0..100).map(|i| format!("table_{i}")).collect();
        for step in 0..100 {
            let idx = step * 7 % names.len();
            let name = names.remove(idx);
            if step % 2 == 0 {
                assert!(cube.remove_table(&name));
            } else {
                assert!(cube.remove_table_at(idx));
            }
            assert_eq!(cube.resolve(&name), None);
            for (i, name) in names.iter().enumerate() {
                assert_eq!(cube.resolve(name), Some(i));
            }
        }
    }

    // Removing a table also hides others with the same name until `rebuild_index`.
    #[test]
    fn remove_table_with_duplicate_names() {
        let tables = ["a", "b", "a"].map(|name| tbl!(name, fa_i64!("id", 1)));
        let mut by_name = Cube::new("cube", tables.to_vec(), None);
        let mut by_position = by_name.clone();

        assert!(by_name.remove_table("a"));
        assert_eq!(by_name.table_names(), ["a", "b"]);
        assert_eq!(by_name.resolve("a"), None);
        assert_eq!(by_name.resolve("b"), Some(1));
        assert!(!by_name.remove_table("a"));
        for i in 0..50 {
            by_name.add_table(tbl!(format!("table_{i}"), fa_i64!("id", i)));
            assert_eq!(by_name.resolve("a"), None);
        }
        by_name.rebuild_index();
        assert_eq!(by_name.resolve("a"), Some(0));

        assert!(by_position.remove_table_at(0));
        assert_eq!(by_position.table_names(), ["b", "a"]);
        assert_eq!(by_position.resolve("a"), None);
        assert_eq!(by_position.resolve("b"), Some(0));
    }

    #[test]
    fn rebuild_index_after_changing_tables() {
        let tables = ["a", "b"].map(|name| tbl!(name, fa_i64!("id", 1)));
        let mut cube = Cube::new("cube", tables.to_vec(), None);

        cube.tables.push(Arc::new(tbl!("c", fa_i64!("id", 2))));
        assert_eq!(cube.resolve("c"), None);
        cube.table_mut(0).unwrap().set_name("z");
        assert_eq!(cube.resolve("z"), None);
        cube.tables.swap(1, 2);

        cube.rebuild_index();
        assert_eq!(cube.resolve("a"), None);
        assert_eq!(cube.resolve("z"), Some(0));
        assert_eq!(cube.resolve("c"), Some(1));
        assert_eq!(cube.resolve("b"), Some(2));
    }

    #[test]
    fn add_table_after_clearing_the_tables() {
        let mut cube = Cube::new_empty();
        for round in 0..20 {
            cube.tables.clear();
            for i in 0..3 {
                cube.add_table(tbl!(format!("{round}_{i}"), fa_i64!("id", i)));
            }
            for i in 0..3 {
                assert_eq!(cube.resolve(&format!("{round}_{i}")), Some(i as usize));
            }
            assert_eq!(cube.resolve("missing"), None);
        }

        cube.clear();
        assert_eq!(cube.resolve("19_0"), None);
        cube.add_table(tbl!("a", fa_i64!("id", 1)));
        assert_eq!(cube.resolve("a"), Some(0));
    }

    #[test]
    fn equality_compares_the_index() {
        let tables = ["a", "b", "c"].map(|name| tbl!(name, fa_i64!("id", 1)));
        let cube = Cube::new("cube", tables.to_vec(), None);

        // Same tables after the index has grown
        let mut grown = cube.clone();
        for i in 0..50 {
            grown.add_table(tbl!(format!("table_{i}"), fa_i64!("id", i)));
        }
        assert_ne!(cube, grown);
        while grown.n_tables() > 3 {
            grown.remove_table_at(3);
        }
        assert_eq!(cube, grown);
        assert_eq!(grown, cube);

        // The index is out of date until it is rebuilt
        let mut pushed = Cube::new("cube", tables[..2].to_vec(), None);
        pushed.tables.push(Arc::new(tables[2].clone()));
        assert_ne!(cube, pushed);
        pushed.rebuild_index();
        assert_eq!(cube, pushed);

        pushed.set_name("renamed");
        assert_eq!(pushed.name(), "renamed");
        assert_ne!(cube, pushed);
    }

    #[test]
    fn debug_includes_the_index() {
        let mut cube = Cube::new("cube", vec![], None);
        cube.set_third_dim_index(vec!["time"]);
        assert_eq!(
            format!("{cube:?}"),
            r#"Cube { tables: [], name: "cube", third_dim_index: Some(["time"]), resolver: {} }"#
        );
        for name in ["a", "b", "a"] {
            cube.add_table(tbl!(name, fa_i64!("id", 1)));
        }
        let debug = format!("{cube:?}");
        assert!(debug.ends_with(r#"resolver: {"a": 2, "b": 1} }"#), "{debug}");
    }

    #[test]
    fn set_third_dim_index_replaces_the_columns() {
        let mut cube = Cube::new("cube", vec![tbl!("t", fa_i64!("id", 1))], None);
        assert_eq!(cube.third_dim_index(), None);
        cube.set_third_dim_index(vec!["id", "time"]);
        assert_eq!(cube.third_dim_index().unwrap(), &["id", "time"]);
    }
}
