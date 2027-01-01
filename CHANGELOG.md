# Changelog

All notable changes to **minarrow** are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

# Minarrow Rust

## Unreleased

## Added
* Added `arr_dt32_opt!`, `arr_dt64_opt!`, `fa_dt32_opt!` and `fa_dt64_opt!`, and null mask support in the existing datetime macros
* Added `try_new` constructors to the array, view, `Bitmask`, `XArray` and `Cube` types, which return an error on invalid input
* Minarrow now builds on stable Rust from version 1.100
* Added `Utf8`, which holds the same text as a `String` with a fixed C layout, and converts to and from `String` without copying. Whilst this looks painful on paper, ergonomically it provides penalty free access to `&str` and `String` (via ownership) outside of its storage on the actual object.
* Added `CTMap`, an ordered map of text keys to text values for metadata, with a C-ABI compatible layout. It converts to and from `BTreeMap<String, String>` without copying the text.
* `ArrayV`, `NumericArrayV`, `TextArrayV`, `TemporalArrayV`, `BooleanArrayV` and `BitmaskV` now have a fixed C field order. The views that cache a null count store it as an atomic number, which is interpreted as `-1` from C until it is counted. This change also reduces the size of `BooleanArrayV` from 40 to 32 bytes.
* `IntegerArray` and `DecimalArray` now have a fixed C layout, consistent with the other array types. Their size and alignment are unchanged.
* The internal function table of `SharedBuffer` now has a C-ABI compatible layout.
* `Buffer` now has a C-ABI compatible layout, with the pointer and length of its elements in the same position for owned and shared memory. The sizes of `Buffer`, `Bitmask` and the array types are unchanged.

## Optimisations
* `Bitmask::window_bytes` performance enhancements leveraging adjacency.
* Faster arithmetic on arrays with nulls for integer add, subtract and multiply, float add, subtract, multiply and divide, and fused multiply-add. `all_eq` is also faster without the `simd` feature.

## Bugfixes
* `SharedBuffer::into_vec` and `into_vec64` now return only the sliced bytes
* `FieldArray::refresh_null_count`, and with it `FieldArray::with_array_mut` and the concatenation methods, marks a non-nullable field nullable once its array holds nulls. Arrays that gain nulls through `with_array_mut` now keep their null masks when written to Arrow IPC or Parquet.
* `Table::new` and `Table::n_rows` ignore `Array::Null` columns when counting rows.
* `ArrayV::new` and `ArrayV::new_nc` now accept any window over `Array::Null`.
* Fixed the C data interface release for schemas, empty arrays and categorical dictionaries
* Masked arithmetic and bitwise kernels tail
* `all_eq` compares bitmasks correctly at every length
* `Bitmask` equality and `resize` ignore leftover bits past the end of the mask
* Windowed datetime and dictionary arithmetic reads null masks from the window's own rows
* Dictionary string arithmetic with nulls returns the correct row count
* `CategoricalArray::insert_rows` fixed to accept null rows with categorical codes
* `NumericArrayV`, `TextArrayV`, `TemporalArrayV` and `BooleanArrayV` equality ignores the cached null count, consistent with `ArrayV`. Previously, views of the same data could compare unequal depending on whether their null counts were cached.
* `SuperTable::insert_rows` and `SuperArray::insert_rows` now move inserted batches onto the existing shared dictionary. Previously, consolidating after the insert could return the wrong strings with `shared_dict`.
* `SuperTable::insert_rows` no longer loses a batch when a column cannot be split at the insertion point, such as `Array::Null`. The table is left unchanged when it returns an error.
* `Vec<Table>::consolidate` now returns the right strings for tables with different dictionaries under `shared_dict`
* `Vec<Table>`, `SuperTable`, `SuperArray` and `SuperTableV` now panic on `consolidate` when their categorical values do not fit one dictionary. Previously, this could return the wrong strings with `shared_dict`.
* `Dictionary::add_remap_cat` now adds none of the values when they do not all fit, instead of leaving some of them in the dictionary
* `Dictionary::detach_to_owned` and `CategoricalArray::values_iter_mut` now support dictionaries with more than 1,048,576 values
* `rechunk` and `rechunk_to` on `SuperTable` and `SuperArray` now keep the data when they return an error
* `Dictionary::lookup` and `Dictionary::add_cat` now find strings that were edited through `try_values_iter_mut`. Previously, they returned the code of the old text, and added the new text again.

## Breaking
* As part of a repository cleanup to restore compilation times, improve maintainability and keep the repo focused (i.e., removing experimental layers that aren't really appropriate for the generalised Arrow spec), Value and broadcasting have been removed from Minarrow. If this causes you or your organisation any particular issues, please file an issue or reach out directly.
* `SharedBuffer` can no longer be iterated by value, as it included a memory copy due to the ownership lifecycle. Consider `&buffer` which iterates by reference instead.
* `all_ne` now correctly returns `true` only when every bit differs, as documented
* Added a length check to `Bitmask::new`. This panics when the length is larger than the buffer. `try_new` variants can avoid this using `Result` if preferred.
* `arr_dt32!`, `arr_dt64!`, `fa_dt32!` and `fa_dt64!` now support multiple input collection variants, consistent with the other macros 
* Removes `Duration32`, as the Arrow spec durations are always 64-bit. Also completes time unit support for `Duration64`.
* `Array`, `NumericArray`, `TextArray`, `TemporalArray`, `ArrowType`, `Dt`, `CategoricalIndexType`, `TimeUnit`, `IntervalUnit` and `Scalar` now have fixed variant numbers and a C-ABI compatible layout. The number of a variant is also the same with any features enabled.
* The timezone in `Dt::Timestamp` now has a C-ABI compatible layout. `Some("UTC".into())` works as before, and a `String` now needs `.into()`. `ArrowType` increases from 32 to 48 bytes with the `datetime` feature.
* The text in `Scalar::String32` and `Scalar::String64` now has a C-ABI compatible layout, and `Scalar::Decimal128` includes an `I128`, which caps the enum memory. `Scalar::String32("abc".into())` works as before. A `String` or an `i128` now needs `.into()`, and `get()` reads the `i128` back.
* The `simd` feature requires nightly, and given the crate now runs on stable `features = ["simd"]` is no longer enabled by default.

## 0.20.0 - 2026-12-20

This release predominantly consists of hardening and improvements from continued use of the library.

It is recommended for all users to upgrade.

## Added
* `Bitmask::window_bytes` yields the bytes of a bit window of a bit-packed buffer, with the window's first bit at bit zero. Windows that start within a byte are shifted as the bytes are yielded, with no intermediate buffer.
* `Value::variant_name` returns the name of a value's variant, such as `"Table"`, as reported via the `from` field of conversion errors.
* `Table::into_shared` and `Array::into_shared` convert owned buffers to shared storage. Conversion reuses existing allocations for uniquely referenced arrays and clones arrays with owned buffers when other strong references exist. With the `views` feature, slices can reuse shared column buffers. String offsets are copied and rebased, and Boolean values and null masks are copied when a slice starts within a byte.
* Row selection accepts a range paired with a step, following Python's `start:stop:step`. `r((.., 2))` selects every second row and `r((.., -1))` reverses the rows.
* `DataSelector::resolve_positions` lets selectors specify the order in which rows are gathered. The default uses the selection mask.
* Row selection supports negative `i32` indices and range bounds. `r(-1)` selects the last row, `r(-3..)` the last three rows and `r(..-1)` all but the last row.
* Substring search for string and categorical windows through `kernels::string::{contains_str, contains_dict}`. Both kernels support case-insensitive matching, return `false` for null rows and match every non-null row when the pattern is empty.
* The `time_zones` feature converts timestamps that have a time zone through the IANA Time Zone Database, including daylight saving and historical transitions. Display, component extraction, truncation and month arithmetic use the wall time of the zone, and stored values remain UTC. The database adds about 440 KB to a release binary.
* `TimePeriod::Quarter` truncates and steps by calendar quarter, with the label `"quarter"`.
* `DatetimeOps::truncate_week` truncates to the start of the week in local time. Weeks start on Monday by default, or on a given `Weekday`. `add_days_into` and `truncate_week_into` write into buffers the caller provides.
* `decimal_binary_into` runs decimal arithmetic into value and null mask buffers the caller provides.
* `Matrix::fill` builds a matrix with every element set to one value.
* `Dictionary::with_capacity` creates dictionaries larger than the default capacity.
* `Array::set_range` sets every element of a range to one scalar value. `CategoricalArray::compact_dict` reduces a dictionary to the values its codes use.
* `TryFrom<Table>` is implemented for `FieldArray` (one-column tables) and for `Scalar` (one-cell tables, under `scalar_type`). Single-element array views and 1 × 1 table views also convert to `Scalar`.
* Field and column selection accept arrays by value, such as `["a", "b"]` and `[0, 2]`.
* Super Array `From` trait and concatenation efficiency improvements.
* The alternate format flag (`{:#}`) displays every row and element instead of a preview.

## Bugfixes
* `ArrayV` equality involving cached nulls. Identical windows previously compared unequal when (only) one had computed its cached null count.
* `Bitmask::extend` length handling has been corrected for appended bits, which applies to null masks in `SuperArrayV` consolidation.
* Arithmetic on `Table`, `TableV`, `SuperArray` and `SuperArrayV` now produces fields typed by their result arrays. The fields previously kept the left input's type, which mislabelled promoted columns, for example `Int32` plus `Float64`.
* `TryFrom<Value>` for `Array` and `ArrayV` now resolves `SuperArrayView` chunks to the field type, or to the resolved common type without a field, when `allow_mixed_array_batches` is enabled. Mixed chunk types previously caused a panic.
* The `Display` output of `Table`, `TableV`, `SuperArray`, `FieldArray` and `DatetimeArray` now writes column types and time units through their `Display` implementations. They were previously written through `Debug`, and therefore builds that compile `Debug` formatting as empty, such as with `-Zfmt-debug=none`, printed headers without their types. Temporal column types in table headers now read as their `Display` form - for example `Timestamp(Milliseconds)`.
* Time-only text such as `"09:30:00"` now parses as that time on 1970-01-01 rather than on the current date, so the result no longer depends on when it is parsed.
* Adding days to zoned timestamps keeps the local time of day across daylight saving transitions.
* Categorical gather under `shared_dict` keeps the source's dictionary and codes.
* `set_str` on string and categorical arrays, and shared dictionary code remapping, copy shared buffers before writing to them. Shared buffers include decoded IPC buffers.
* Bitmask windows share bytes only when they start on a 64-byte boundary, which the bitmask kernels require. Other windows are copied.

## Optimisations
* `TryFrom<Value> for ArrayV` from one-column `TableV` values and for views inside `BoxValue` and `ArcValue` are now zero-copy.
* Categorical gather, scatter and shared dictionary remapping avoid per-element dispatch, and codes are remapped only when the dictionary changes.
* Mixed tables and table views consolidate into one table in a single pass.
* Arena consolidation keeps the shared dictionary of categorical columns under `shared_dict` instead of copying it.
* Slices of arrays with shared buffers are zero-copy windows where alignment allows, and adjacent windows join without allocating.
* `Bitmask` appends copy whole bytes or words instead of single bits.

## Breaking

* `SuperArrayV::field` is now `Option<Arc<Field>>`, matching `SuperArray`.
* `SuperArray::resolve_batches` and `SuperArrayV::resolve_batches` without a field now resolve to the first chunk's type widened through `ArrowType::upcast` by the later chunks that share a common type with it. For example, Int64 and Float64 chunks resolve to Float64.
   Note: They previously resolved to the first chunk's type, which narrowed later chunks and biased type discovery..
* `Array::check_unify_batch_dtype` receives the target `ArrowType` instead of `Field`.

* DateTime type annotation ownership:
    - has been moved off `Field` in the first instance back to the source `DatetimeArray` so that it is self-describing.
    - `Dt` consolidates the temporal Arrow types: `Date32`, `Date64`, `Time32`, `Time64`, `Duration32`, `Duration64`, `Timestamp` and `Interval`.
    - `DatetimeArray` holds its temporal type in `dtype: Dt`, replacing the more limited `time_unit` field.
    - The `arr_dt32!`, `arr_dt64!`, `fa_dt32!` and `fa_dt64!` macros received a `Dt` argument in place of a `TimeUnit`.
* Time zone conversion has moved to the new `time_zones` feature. `TimezoneInfo` and `lookup_timezone` are removed. Without `time_zones`, timestamps with a time zone are printed and computed in UTC.
* `DatetimeOps` has a new required method, `truncate_week`, and `TimePeriod` has a new variant, `Quarter`. Custom `DatetimeOps` implementations and exhaustive matches on `TimePeriod` need updating.

## 0.19.0 - 2026-10-27

## Added
* `Array::scatter_indices`, the write counterpart to `gather_indices`.
* `adjacent_window` and `ptr_eq`, joining consecutive windows of one parent without copying.
* `gather_rows_mask` on `Matrix` and `MatrixV`.
* `Value::arrow_type`.
* `DataSelector::to_owned`, and `DataSelector` for `Box<dyn DataSelector>`.
* `logical_bytes` for `Matrix`, `NdArray`, `SuperNdArray`, `XArray` and their views.

## Optimisations
* Word-level `Bitmask` copy and append, and `Array::bool` packing.
* Integer arithmetic for datetime period flooring.
* Faster string to categorical interning.

## Bugfixes
* Several bitmask kernels have been corrected to accept input windows at any bit offset.
* Scalar to scalar broadcasting arithmetic now correctly reflects the underlying `ArithmeticOperator`.
* Fixed a regression on word-based mask bug-fixes for lengths ending part-way through a word affecting all-true and all-false masks.
* Fixed a bug in table column order selections.

## Breaking
* `default_categorical_8` now includes `Categorical32` with `Categorical8`. Previously this feature gated out `Categorical32` completely. Note: This change is only breaking for users who previously had the `default_categorical_8` feature activated for 256 maximum categories at a lower memory footprint.
* Column selection views have been optimised to replace expensive gathering with optimised Bitmask processing. As a result, `DataSelector::resolve_indices` has been replaced by `resolve_mask`, returning a `Bitmask`, and `resolve_range`.
* `Matrix::extract_rows` is renamed `gather_rows`.

## Maintenance
* Upgraded vec64 to 0.5.4.

## 0.18.3 - 2026-10-01 Nightly Compatibility Release

## Added
* `arrow_type` on `NumericArray`, `TextArray` and `TemporalArray`.
* `Value::fields`, returning the fields that describe a value's columns.
* `PyInput` and `From` implementations in minarrow-py.

## Maintenance
* Compatibility with the 2026-09-30 Rust nightly, which moves the unstable allocator surface to `allocator_ext`. Requires that nightly or later.
* Upgraded vec64 to 0.5.3.

## 0.18.2 Minor Enhancements Release

## Added

* From<Arc<Value>> for `Value` and `as_any_mut` for `CustomValue`
* Multi-type validators `resolve_batches` and `confirm_batch_dtype` for `SuperArray` when the `allow_mixed_array_batches` is on.

## Optimisations
* Improved zero init for `Matrix` supporting fast initialisation.

## Bugfixes
* Fixed `SuperArrayV::slice` returning the parent array length instead of the windowed slice portion.

## Security Enhancements
* Added Validation of `offset+len` bounds in string kernels and `Buffer::from_shared_column`. *Thank you `ksj1230` for the PR.*

## 0.18.1 - 2026-09-10 HotFix
- This is a hot-fix release, as Decimal required a small change to ensure that precision is correctly self-describing on `Scalar`.
- It additionally includes:
   1. A CI feature flag adjustment for minarrow-py
   2. A minor adjustment to avoid `Bitmask::fill` panicking on an `UnsafeMut` window edge case.

## 0.18.0 - 2026-09-09

### Added

* Typed, row-wise accessors (e.g., `.get_u64(i)`) on `ArrayView` including hot path variants that skip bounds checks.
* **Decimal array support** behind the `decimal` feature flag.
  * Added `DecimalArray<T>` for Decimal32, Decimal64, and Decimal128.
  * Supports configurable precision and scale.
  * Integrates with `NumericArray`, `Array`, `Scalar`, and `Value`, views and chunked arrays.
  * FFI import/export, Arrow and Polars conversion.
  * Arithmetic, comparisons, type conversion, and broadcasting.
  * Scale-aware display formatting.
  Note: All decimal-specific functionality is gated with `#[cfg(feature = "decimal")]`.
* `MatrixV`, a row-window view over `Matrix`, including `Value` integration.
* `Cube` conversion entry points for `Value` and `Vec<Table>`.
* `Scalar::arrow_type()` for mapping scalar values to `ArrowType`.
* `From<isize>` and `From<usize>` implementations for `Scalar` and `Value`.
* One-element `From` implementations for primitive numeric types on `Array` and `ArrayV`.
* `TryFrom<Vec<Value>>` for `Value`, with mixed-variant collections rejected.
* Fallible `try_from_arrays_with_field`, `try_from_field_array_chunks`,
  `try_from_slices`, and `try_push_field_array` on `SuperArray`, returning
  `Result` where the existing forms panic.
* Support for **Mixed-type SuperArray chunks** behind the `allow_mixed_array_batches` feature flag. This feature is intended for transient workloads. Therefore, it:
  * Relaxes the `ArrowType` homogeneity checks on the `SuperArray` constructors
    and push methods so that separately typed chunks can be stored in one column.
  * Adds `SuperArray::check_type_uniformity()`, gated to the same feature,
    reporting whether all chunks have the same `ArrowType`.
  * Ensures that a `Field`, when present, still guarantees that describes every chunk. Attaching a field to non-uniform chunks is rejected. Hence, it is not possible to create
  a `SuperTable` with mixed `SuperArray`s either, as that would be contractually incorrect.
* With the feature off, behaviour is unchanged.
* `fa_dt32!` and `fa_dt64!` macros for building a named `FieldArray` of datetimes.
* KernelError::Overflow(String) enum error type.

### Fixed

* `Bitmask` shared storage is materialised before mutation to prevent writes through aliased storage.
* `Matrix` behaviour for scalar and `Value` integration.
* Null-mask propagation during broadcasting for all array types.

### Changed
* Updated the `vec64` dependency for compatibility with the nightly allocator API.

### Breaking changes:

* `Matrix::data` is no longer a public field. It is now `Arc<Buffer<f64>>` internally,
  with access through `Matrix::as_slice` and `Matrix::as_mut_slice`.
* `KernelError::Overflow` is a new variant, so exhaustive matches on `KernelError`
  require an arm for it.
* With the `decimal` feature enabled, `NumericArray`, `Scalar` and `ArrowType` each
  gain `Decimal32`, `Decimal64` and `Decimal128` variants, requiring new match arms.
* With the `matrix` and `views` features enabled, `Value` gains a `MatrixView` variant,
  requiring a new match arm.
* `TryFrom<Value>` for `Array`, `Table` and `SuperTable` rejects a `VecValue` holding
  more than one `Value` variant, returning `MinarrowError::TypeError`. Collections such
  as `Array` alongside `FieldArray` previously converted element-wise and concatenated.
  Uniform collections are unaffected.

## 0.17.0 - 2026-08-15

This release:
    - Corrects integer arithmetic rounding semantics for scalar
    - Adds `Display` for all public types
    - Includes a broad set of API additions and performance improvements.

### Numerical result changes

Several arithmetic corrections in this release produce different results for
integer inputs compared to 0.16.x. The affected operations are listed below so
that users can validate downstream expectations.

**Please consider the below carefully before upgrading:**

- **Integer array division now floors toward negative infinity.** Previously the
SIMD and scalar kernel paths used Rust's truncating `/` (toward zero). Both
`Divide` and `FloorDiv` now floor consistently, matching Python and NumPy
semantics. For example, `-7 / 2` at the array kernel level was `-3` and is now
`-4`. Unsigned integer division is unaffected.

- **Scalar integer division returns `Scalar::Float64`.** `Scalar::Int64(-7) /
Scalar::Int64(2)` was `Scalar::Int64(-3)` and is now `Scalar::Float64(-3.5)`.
Division by zero follows IEEE 754 (Inf/NaN) instead of panicking.

- **Integer power with an out-of-range exponent.** Previously an exponent that
did not fit `u32` was silently treated as 0, returning 1. The kernel now panics
for dense arrays and nullifies the lane for masked arrays. Integer power
overflow wraps consistently with add/subtract/multiply.

### Added
- `Display` implementation for `Value` and every constituent type that
  previously lacked one: `Matrix`, `NdArray`, `NdArrayV`, `SuperNdArray`,
  `SuperNdArrayV`, `SuperArrayV`, `SuperTableV`, `XArray` and `Cube`. Each
  type's output matches the register of the existing `Table` display, with
  `MAX_PREVIEW` truncation for large data.
- `Bitmask` iteration kernels (`iter_window_bits`) with a SIMD fast path on
  x86-64. `Bitmask::iter_set()` and `iter_cleared()` now run in
  O(matching_bits) rather than O(total_bits).
- `BitmaskV` gains `get_unchecked` and now derives `Copy`.
- `as_tuple_ref()` on `BooleanArrayV`, `TextArrayV` and `TemporalArrayV` for
  borrow-only access without `Arc::clone`.
- `TemporalArray::time_unit()` and `TemporalArrayV::time_unit()` returning the
  backing `TimeUnit`.
- `TryFrom<Vec<Array>> for Array` for end-to-end concatenation.
- `TryFrom<Array> for Scalar` for single-element extraction.
- `Array::set_range(range, scalar)` and `Array::set(idx, Scalar::Null)` for
  in-place range fills and null masking.
- Broadened `TryFrom<Value>` and `From` impls across `BoxValue`, `ArcValue`,
  `SuperArray`, `SuperNdArray`, `SuperTable`, `NdArrayV`, `Cube` and their view
  counterparts. Wrapped values now unwrap transparently.
- `ArrowType::minarrow_category_label()` returning high-level type categories.
- `CategoricalIndexType::arrow_index_name()` for the Arrow index type string.
- `Cube::from_table(table, col, name)` for splitting a table into a cube along
  a column's distinct values.

### Changed
- `ArrayV::gather_indices` rewritten for throughput: single variant match per
  gather, bulk null mask transfer, x86-64 prefetch hints, and `TableV` gather
  now delegates per-column to avoid duplicated per-type logic.
- `Cube::from_table` grouping uses hash-based value equality via
  `hash_element_at` and `value_eq` instead of per-row string allocation.
- `cube` feature now implies `views`, `select` and `hash`.
- `Cube` has had various semantic improvements to its operation.
- `libc` dependency is now optional, gated behind the `memfd` feature.
- `log` dependency is now optional, included in default features. When disabled,
  `warn!` falls back to `eprintln!`.
- `vec64` dependency bumped to 0.5.0 for Rust nightly compatibility.
- `cast_polars` feature now depends on `polars-core` instead of the umbrella
  `polars` crate. This improves compile times when the polars (FFI bridge)
  feature is on and avoids `quick-xml` security advisories (RUSTSEC-2026-0194, RUSTSEC-2026-0195)
  that were getting pulled in transitively.
- Bumped `arrow` / `arrow-schema` from 58.x to 59.2.0 and `polars-core` /
  `polars-arrow` from 0.53.0 to 0.55.2. Trimmed back Arrow feature flags.
- `cargo update` across all transitive dependencies.

### Fixed
- `Value::len()` for `ArrayView` variants now returns the view length instead
  of the backing array length.
- `NumericArrayV::guarantee_f64()` returns a windowed `BitmaskV` aligned with
  the data slice, fixing misaligned null masks on non-zero-offset views.
- Schema-level metadata preserved during arena-based table consolidation when
  the `table_metadata` feature is enabled.

## 0.16.2 - 2026-07-23

### Added
- Added `ByteSize::logical_bytes` for logical byte size accounting.
- Table::get_views_for_target_batch_size for easier Table -> wire batching.
- Producer-driven record batch stream export for FFI.

### Bug fix
- `TextArrayV` conversions from `Vec64<String>`, `Vec<String>` and `&[&str]` now build a `String32` variant when the `large_string` feature is off.

## 0.16.0 - 2026-07-16

This version completes Python ecosystem compatibility with DLPack support for landing data (or `ChunkedNdArray`) data in Rust
and bridging to Python for AI/ML and back.

Moving forward we will aim to minimise breaking changes and stabilise to a 1.0 version in the coming month(s). Additionally, include a `Stable` Rust build.

The new `NdArray`, `XArray` and `SuperNdArray` may however see breaking changes before then until they have had time for production use.

Please report any known bugs and/or feature requests through GitHub Issues, or if necessary discreetly through the contact for on `SpaceCell.com`,
where any bugs or reasonable feature requests may be requested anonymously / treated confidentially.
`
### Added

**NdArray, XArray and DLPack Feature**:
- `NdArray` n-dimensional contiguous array (`ndarray` feature) over `Buffer<T>`,
  generic over f32/f64, with NaN null semantics, `NdArrayV` zero-copy views,
  transpose and axis permutation, and Table/Matrix/Array interop.
- `SuperNdArray` chunked n-dimensional array with `SuperNdArrayV`
  chunk-spanning views and rechunking.
- `XArray` labelled n-dimensional array (`xarray` feature) with named
  dimensions, coordinate selection via `at`/`between`/`nearest`, and owned,
  view, or chunked storage behind one type.
- DLPack tensor interchange (`dlpack` feature) over the legacy and 1.x
  versioned ABIs for zero-copy sharing with PyTorch, JAX, and TensorFlow.
- `AxisSelection` trait for `.s()` axis slicing, with `NdArrayVT`,
  `SuperNdArrayVT`, and `XArrayVT` view tuple aliases.
- Broadcast kernels for `NdArray`, `SuperNdArray`, and `XArray`, plus
  `Value` variants, conversions, and concatenation for the new types.
- `NdArray` in minarrow-py with the DLPack protocol - `__dlpack__`,
  `from_dlpack`, and named bridges to NumPy, PyTorch, JAX, TensorFlow,
  and CuPy.
- `PyNdArray` in minarrow-pyo3 (`ndarray` feature) for Rust extensions
  bridging tensors to Python, with the DLPack capsule glue hosted in
  its `ffi::dlpack` and shared by minarrow-py.

**Minor Feature Additions**
- At `value_at` to `Array` and `ArrayV` for (opt-in) normalised equality checking.
- Added bitmask-driven gather to Array, Table and their view variants.
- Added default SIMD chipset behaviour.
- Added bitwise kernels.
- Added default display trait impl to `Scalar`.
- Added `NdArray` n-dimensional array with views and chunked variants.
- Added `XArray` labelled n-dimensional array.
- Added axis selection, broadcasting, and `Value` support for the n-dimensional types.
- Added DLPack FFI for zero-copy PyTorch, JAX, and TensorFlow interchange, with `NdArray` in minarrow-py and minarrow-pyo3.
- Added `get`, `get_unchecked`, `get_str` and `get_str_unchecked` methods to `Array`
- Added bitmask gather to Array, Table and their view variants.

### Bugfixes
- Fixed a kernel branching issue in the arithmetic SIMD paths.
- Fixed out-of-range categorical codes to resolve to the empty string.
- Fixed `StringArray` length reporting the byte length when `MaskedArray` was not imported.
- Fixed null handling bug on String and Categorical set_str method.

### Modified
- Bumped pyo3 to 0.29.

- Normalised `hash_element_at` so NaN maps to a dummy/sentinel value
- Added `value_eq` method to `Array` and `ArrayV` where NaN == NaN, -0.0 == 0.0, Null == Null etc.
- Normalised equality checking for `Scalar` -0.0 == 0.0 and NaN == NaN.
Note: the above three only affect users opting into the methods and/or `Scalar` abstraction.
For users wanting IEEE compatibility for floats using `myarr.clone().num().f64()` gets to a `FloatArray` zero-copy.

## [0.15.0] - 2026-06-30

### Added
- `_into` Datetime kernel variants for efficient non-allocations.
- `_into` Bitmask kernel variants for efficient non-allocations.
- `UnsafeMut` utility `Buffer` for handling cross-thread bitpacked writes.

### Changed
- Improved `name` construction ergonomics.

## [0.14.0] - 2026-06-20

### Added
- `_into` mutable output buffer datetime variants supporting efficient parallelism.
- `TimePeriod` enum consistency for datetime periods with automatic deref on
  string constituents i.e., `week` becomes `TimePeriod::Week` at the call-site.

### Fixed
- `BitmaskV` lifetime.
- `BooleanArray` length visibility.

## [0.13.0] - 2026-06-13

### Added
- Fixed-format ISO 8601 / RFC 3339 timestamp parsing for `DatetimeArray`.
- `ArrowType::upcast` for binary operation type promotion.
- `_into` kernel variants for buffer mutation support.

### Fixed
- The enum accessors. `num()`, `str()`, `bool()`, `dt()` and the typed
  accessors (`i32()` through `f64()`, `str32()`, `cat32()`, `dt32()`, etc.) now
  borrow `&self` and return shared `Arc` handles. This addresses an earlier
  regression where some APIs duplicated, impacting architectural clarity.

## [0.12.1] - 2026-05-26

### Added
- Ergonomic constructor macros for `Table` `tbl!`, `Matrix` `mat!`, and `SuperTable` `st!`.
- Add null mask support for existing `Array` `arr!` and `FieldArray` `fa!` constructors.
- Zero-Copy FFI for the Minarrow `View` types.

## [0.12.0] - 2026-05-25

### Added
- Shared categorical dictionaries behind the new `shared_dict` feature.
  With the feature on, categorical arrays in the same group share one
  dictionary, so codes mean the same string across batches and group-by /
  joins / filters can work on codes directly (#100).
- `fast_dict` feature for faster dictionary interning under heavy
  multi-thread workloads (#100).
- `Consolidate` is now implemented on each typed array via the AVT view
  tuples in `aliases.rs`. The top-level `Vec<ArrayVT<'a>>::consolidate`
  matches on the first chunk's variant and routes to the typed impl,
  replacing the previous per-variant macros (#100).
- `Bitmask::set_range(start, end, value)` for writing a contiguous run
  of bits in one call (#99).
- `Default` for `Scalar` returning `Scalar::Null` (#101).
- `Vec<Value>` terminal coercion into `Array` / `Table` / `SuperTable`
  via the corresponding `TryFrom` impls (#101).

### Changed
- Renamed `CategoricalArray::values()` to `unique_values()`.
- Typed-array `with_capacity(N, true)` constructors now build the null
  mask as all-valid, so a freshly reserved array reports
  `null_count() == 0` rather than `N` (#99).
- `Bitmask::resize` correctly handles extension when `set = true` across
  a partial old-byte boundary (#99).
- `SuperTable::from_batches` validates schema consistency across all
  batches up front, surfacing mismatches as an error rather than
  panicking on a downstream read (#101).
- `SuperArrayV::consolidate` now collects view tuples and routes through
  the new typed `Consolidate` impls.

### Fixed
- `BooleanArray` consolidate path with mixed-null chunks: result mask
  was pre-sized to `total_len` and then extended in place, ending up at
  `2 * total_len` and tripping the validator in `BooleanArray::new`.
  Result mask is now overwritten in place for chunks that carry a null mask (#100).
- `push_nulls` on typed arrays now correctly marks the new positions as null via `Bitmask::set_range`.
- `MinarrowError::DictionaryOverflow` is always present. The variant
  was previously cfg-gated, which forced downstream matches to also
  feature-gate the arm (#100).

## [0.11.0] - 2026-05-15

### Added
- **arrow-rs / polars import bridges** (#70): symmetric `from_apache_arrow` /
  `from_polars` across `Array`, `FieldArray`, `Table`, `SuperArray`, and
  `SuperTable`, each with a `try_*` sibling returning `Result<_, MinarrowError>`.
  Adds `From<&Series>`, `From<&RecordBatch>`, `From<&DataFrame>`, and
  `From<&[RecordBatch]>` for `.into()` ergonomics.
- New feature-gated bridge modules `src/ffi/arrow_rs.rs` (`cast_arrow`) and
  `src/ffi/polars.rs` (`cast_polars`) centralising the export / import pairs (#70).
- `MinarrowError::BridgeError` variant carrying arrow-rs / polars FFI failures,
  with feature-gated `From` impls for `ArrowError` and `PolarsError` (#70).
- Matrix: strided LAPACK matrix getters, improved interoperability, and
  improved docs (#59, #62).
- Cross-tabulate string kernel.
- `has_nulls` accessor (#63).
- `with_capacity` for `CategoricalArray<T>` (#67).
- Filled missing trait impls: `SuperTable` `From`, `TryFrom<Value>` gaps,
  `From<BooleanArrayV>` for `Value`, plus other `From` impls (#67).
- `Vec64` arm for the `fa!` macro.
- Zero-copy `to_array` escape path.
- Minimal `log` dependency.

### Changed
- View -> owned conversions take a fast path when the view spans its full
  backing storage (offset 0, length matches the backing array): skips
  `slice_clone` and returns an `Arc` clone of the underlying allocation (#80).
- Polars `Array` / `FieldArray` / `Table` `from_polars` now route through
  `SuperArray::from_polars` / `SuperTable::from_polars`, correctly handling
  multi-chunked `Series` / `DataFrame` inputs (#76, #77).
- Bumped all dependencies to latest semver (#68).
- **Breaking:** renamed `SuperArray::to_apache_arrow_chunks` and
  `SuperTable::to_apache_arrow_batches` to `to_apache_arrow` (#70).

### Removed
- **Breaking:** removed `Array::to_apache_arrow_with_field` and
  `Array::to_polars_with_field`. Wrap in a `FieldArray` and call its `to_*()`
  method when an explicit `Field` is needed (#70).

### Fixed
- Per-call `Box` leak in the `to_*` export paths — `ArrowArray` / `ArrowSchema`
  heap wrappers were not freed after `read()` (#70).
- Categorical pandas `-1` null sentinel handling (#69).
- Zero-sized shared buffer checks: round-trips through `SharedBuffer` for
  zero-row columns no longer panic on alignment assertions (#73).
- Polars default features (#77).
- Default features and the test harness; stale ref in benches.
- Pinned the toolchain via `rust-toolchain.toml` to work around an upstream
  issue.

## [0.10.1] - 2026-04-08

### Added
- Selection variants and edge-case handling.
- `fa!` macro for `FieldArray` construction; migrated existing `FieldArray`
  construction sites to it.

### Changed
- Refined `Selections` trait and `Cube` behaviour.

### Fixed
- Popcount edge cases.

### Documentation
- Documented `ArrayView`.

## [0.10.0] - 2026-04-04

### Added
- `TableView` column selections.
- `Value` arity.
- `Eq` / `Hash` impls across `Field` relations.
- `SharedBuffer` `Arc` interoperability tool.
- `default_categorical_8` feature.
- `append_range` on arrays.

### Changed
- Kernel performance improvements via better memory management.

### Fixed
- `SharedBuffer` drop bug.

## [0.9.3] - 2026-03-22

### Added
- Feature-flagged table metadata, with conditional broadcast handling.
- Matrix upgraded to an arena-style strided buffer.
- Minor table numeric and view improvements for floats.
- Extended string kernels.

### Fixed
- `extended_categorical` feature flag.
- Misc kernel improvements.

## [0.9.2] - 2026-03-15

### Added
- `apply` helpers and typed column getters.

### Changed
- Improved categorical type handling for the arrow-stream FFI.
- Improved Pandas FFI compatibility.

## [0.9.1] - 2026-03-08

### Changed
- Dependency maintenance: bumped package versions.

## [0.9.0] - 2026-03-08

### Added
- Conversion checks.
- Consolidate bench.

### Changed
- Bumped `Vec64` for improved performance; reorganised benches.
- Updated SIMD API for lane count to track upstream changes.
