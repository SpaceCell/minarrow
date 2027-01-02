# Changelog

All notable changes to **minarrow** are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

# Minarrow Rust

## Unreleased

### Release Summary

Sustained use of Minarrow across a range of applications has provided a clear picture of where the library delivers the most value: high-performance, industry-compatible data foundations that are ready to use out of the box.

This release builds on that direction, strengthening the core data structures, improving performance and sharpening the library's focus.

A significant milestone is the adoption of C ABI-compatible layouts across Minarrow's core types. This opens up opportunities for cross-language interoperability, foreign function interfaces and integration with native systems, while retaining the performance and ergonomics of the Rust API.

A passing Miri test suite, alongside an extensive review that resolved memory safety, correctness and edge-case issues, strengthens the library's reliability for production use. It is recommended for all users to upgrade.

Minarrow now also supports stable Rust from version 1.100 onwards, enabled in part by improvements to the underlying `Vec64` library.

While some of these improvements introduce breaking changes, making them at this stage allows us to establish a cleaner, more interoperable and maintainable foundation before wider adoption makes such changes more disruptive.

### Added

- Minarrow now supports stable Rust 1.100 and later.
- Added `arr_dt32_opt!`, `arr_dt64_opt!`, `fa_dt32_opt!` and `fa_dt64_opt!`, alongside null mask support in the existing datetime macros.
- Added fallible `try_new` constructors across array and view types, `Bitmask`, `XArray` and `Cube`.
- Introduced `Utf8`, a C-compatible string type with direct `&str` access and zero-copy conversion to and from `String`.
- Introduced `CTMap`, an ordered, C-compatible metadata map that converts to and from `BTreeMap<String, String>` without copying the underlying strings.
- `Buffer::split_off`, `Bitmask::split_off`, `Array::split` and `Table::split` now support shared buffers, such as those from Arrow imports, instead of panicking.

#### C ABI compatibility

- `Buffer` now exposes a consistent pointer and length layout across owned and shared memory, without increasing the size of `Buffer`, `Bitmask` or the array types.
- `IntegerArray` and `DecimalArray` now use a fixed C layout, consistent with the other array types. Size and alignment remain unchanged.
- `ArrayV`, `NumericArrayV`, `TextArrayV`, `TemporalArrayV`, `BooleanArrayV` and `BitmaskV` now use a fixed C layout. Cached null counts use atomic storage, with `-1` indicating an uncomputed count. This also reduces `BooleanArrayV` from 40 to 32 bytes.
- `Matrix`, `MatrixV`, `NdArray`, `NdArrayV`, `SuperNdArray`, `SuperNdArrayV`, `XArray` and `Axis` now have C ABI-compatible layouts.
- The internal `SharedBuffer` function table is now C ABI-compatible.

### Optimisations

- Improved `Bitmask::window_bytes` performance by exploiting byte adjacency.
- Accelerated nullable integer arithmetic for addition, subtraction and multiplication.
- Accelerated nullable floating-point arithmetic for addition, subtraction, multiplication, division and fused multiply-add.
- `Dictionary` has been optimised.
- Improved `all_eq` performance when compiled without SIMD.
- `SuperTableV::consolidate` now writes each window into the output without building a `Table` for every slice.
- Zero-filled buffers in `NdArray`, `Arena`, `Bitmask` and all-null numeric arrays now use the allocator's zeroed path.

### Bug fixes

#### Memory safety and bounds

- Fixed a use-after-free when importing Arrow or DLPack data that has to be copied, such as misaligned buffers.
- Array views now reject windows where `offset + len` overflows `usize`, which release builds previously accepted.
- `Buffer::from_memfd` and `from_memfd_remote` now return an error when the byte size overflows.

#### Arrow interoperability

- Corrected Arrow C Data Interface release handling for schemas, empty arrays and categorical dictionaries.
- Arrow C exports now set the nullable flag on nullable fields. Previously, they set the dictionary-ordered flag.
- Sliced `Utf8View` arrays are now imported from their slice offset.
- Arrow dictionary imports now mark rows as null when they refer to a null dictionary value.

#### Tables, views and chunked data

- `Table::new` and `Table::n_rows` now exclude `Array::Null` columns when determining row counts.
- `ArrayV::new` and `ArrayV::new_nc` now accept arbitrary windows over `Array::Null`.
- `SuperTable::insert_rows` and `SuperArray::insert_rows` now join inserted batches to the existing shared dictionary.
- `SuperTable::insert_rows` now leaves the table unchanged when a column cannot be split at the insertion point. Previously, the batch was lost.
- View equality no longer depends on whether null counts have been computed and cached, consistent with `ArrayV`.
- `SuperArrayV::consolidate` now returns the selected rows when slices come from different arrays of the same length.
- `TableV::get` now returns the correct column and field under a column selection.
- Printing a `TableV` now respects its row offset and column selection.

#### Strings and categoricals

- Fixed row counts in nullable dictionary string arithmetic.
- `arithmetic::string_ops::apply_str_str` now returns null for rows where either input is null.
- Fixed `CategoricalArray::insert_rows` to support null rows with categorical codes.
- `Dictionary::detach_to_owned` and `CategoricalArray::values_iter_mut` now support dictionaries above the new default capacity of 65,536 values.
- `consolidate` on `SuperTable`, `SuperTableV` and `SuperArray` now creates a new dictionary when the unique values of a categorical column exceed the capacity of the first one. Previously, it returned incorrect strings. It panics when the values exceed the number of codes that the code type can represent, such as 256 for `u8`.
- Splitting a string array, including through `Array::split` and `Table::split`, no longer drops the last row of the first half.
- String array append, extend, resize, concatenate and insert operations now produce correct strings when an array has unused bytes or offsets that start above zero.
- String arithmetic now trims unused bytes from its output, which previously corrupted the next appended string.
- Appending and concatenating categorical arrays no longer panics when null rows have codes outside the dictionary. Narrowing conversions no longer report an overflow for those rows.
- Appending categorical arrays that have different dictionaries now remaps the codes. Previously, `append_array` and `append_range` on `CategoricalArray`, `concat_array` and `concat_array_range` on `Array`, `concat_field_array` on `FieldArray`, and consolidating a `Vec<Table>` returned incorrect strings.
- `CategoricalArray::new` now remaps codes when the supplied values contain repeats. Previously, under the `shared_dict` feature, codes after the first repeat referred to the wrong values.
- `cross_tabulate` now keeps every count when new column values appear part way through the input.
- Categorical string predicates and regex kernels no longer return an error for a window that ends before its nullable array does.
- String division now returns a null mask that matches its output rows.
- String kernels now return an error when output exceeds the offset type, and Arrow imports reject negative string offsets.

#### Arrays, buffers and null masks

- Fixed `SharedBuffer::into_vec` and `into_vec64` to return only the sliced buffer contents.
- `FieldArray::refresh_null_count` now updates field nullability when an array acquires null values. This also applies to mutation and concatenation operations, ensuring null masks are preserved during Arrow IPC and Parquet serialisation.
- Fixed tail processing in masked arithmetic and bitwise kernels.
- Corrected `all_eq` bitmask comparisons across all lengths.
- Bitmask equality and resizing now ignore trailing bits beyond the logical mask length.
- Corrected null mask offsets in windowed datetime and dictionary arithmetic.
- `resize` on arrays now resizes the null mask at the same time.
- `push_unchecked` and `push_null_unchecked` now append rows on all array types, and `CategoricalArray::push_str_unchecked` no longer panics.
- `extend_from_slice` and `extend_from_iter_with_capacity` on numeric and decimal arrays now extend the null mask with the data.

### Breaking changes

#### API and feature changes

- Removed `Value` and broadcasting as part of a broader effort to reduce compilation times, simplify maintenance and keep Minarrow focused on general-purpose Arrow data structures. If your application relies on either capability, please open an issue or get in touch.
- SIMD is no longer enabled by default. The `simd` feature remains available and requires nightly Rust.
- Removed consuming iteration from `SharedBuffer`, which previously incurred a memory copy. Iterate by reference using `&buffer` instead.
- `Bitmask::new` now validates the requested length against the underlying buffer. Use `try_new` for fallible construction.
- `all_ne` now returns `true` only when every corresponding bit differs, as documented.
- `arr_dt32!`, `arr_dt64!`, `fa_dt32!` and `fa_dt64!` now accept multiple input collection types, consistent with the other array macros.
- Removed `Duration32` to align with the Arrow specification. `Duration64` now supports all duration time units.
- Removed the `fast_dict` feature, along with the `hashbrown` and `parking_lot` dependencies, as the new custom native dictionary is faster when `shared_dict` is on.
- Removed the `shared_dict` feature, as shared dictionaries are now the default for all categorical arrays. The `unique_values` field is superseded by `dictionary`, with existing read access preserved through `unique_values()`.
- Reduced the default capacity of categorical dictionaries from 1,048,576 to 65,536 unique values. Use `Dictionary::with_capacity` for larger sets of categories.
- `add_remap_cat` on `Dictionary` and `CategoryManagerT` now returns an error when the dictionary is full. Previously, the array kept its own dictionary without an error.
- Replaced `MemfdBuffer::reopen` with `MemfdBuffer::open`, which is read-only, and `MemfdBuffer::open_mut`, which is writable. `MemfdBuffer::new` now requires a `writable` argument, which specifies whether other processes can write to the buffer. `open_mut` returns an error if they cannot. `Buffer::from_memfd` and `Buffer::from_memfd_remote` now accept numeric types only, through the `Numeric` trait.
- Arrow C Data Interface exports (`export_to_c`, `export_view_to_c`, `export_struct_to_c` and `export_table_view_to_c`) now return a `Result`. `String32` or dictionary text above Arrow's signed 32-bit offset limit now returns an error instead of exporting offsets that Arrow reads as negative.
- `decimal_binary` now receives `DecimalAVT` windows rather than array references. `merge_bitmasks_to_new` now receives `BitmaskVT` windows, without a separate length. This corrects those kernels consistency-wise, ensuring cohesiveness of the architectural layering.
- Debug builds of `StringArray::new` now panic on invalid offsets or text that is not UTF-8.

#### C ABI and type changes

- `Array`, `NumericArray`, `TextArray`, `TemporalArray`, `ArrowType`, `Dt`, `CategoricalIndexType`, `TimeUnit`, `IntervalUnit` and `Scalar` now have C ABI-compatible layouts with fixed discriminants across feature configurations.
- `Table`, `Field`, `FieldArray` and `Schema` now have C ABI-compatible layouts.
- `SuperTable`, `SuperArray`, `TableV`, `SuperTableV` and `SuperArrayV` now have C ABI-compatible layouts.
- Standardised null mask representation to C-ABI compatible across `IntegerArray`, `FloatArray`, `DecimalArray`, `StringArray`, `DatetimeArray` and `BooleanArray`. Empty masks (i.e., `Bitmask` / `Vec64` length of `0`) now represent the exact equivalent of what `None` referred to previously (i.e. no side effects), with access and mutation provided through `null_mask()` and `set_null_mask()` respectively.
- Moving forward `Dt::Timestamp` uses a C-compatible timezone representation.
- `Scalar::String32` and `Scalar::String64` now use C-compatible strings. `Scalar::Decimal128` uses `I128` to constrain the enum's size. Owned `String` and `i128` values require `.into()`, and the native `i128` value can be retrieved using `get()`.
- Names on `Table`, `Field`, `SuperTable`, `TableV`, `Matrix`, `NdArray`, `SuperNdArray` and `Axis` are now accessed through `name()` and modified through `set_name()`. Axis coordinates are accessed through `coords()`.
- Metadata on `Field`, `Table`, `SuperTable` and `Schema` is now a `CTMap` rather than a `BTreeMap<String, String>`, including in constructors and Arrow FFI functions. This ensures C-ABI compatibility so that Minarrow remains compatible across multiple languages and compiler versions. Performance is essentially on par with `BTreeMap`. CT ≈ "C and Tree".
- Public collection fields on the chunked, view, schema and cube types, such as `SuperTable::batches`, `SuperArray::chunks` and `TableV::cols`, are now `CVec` rather than `Vec`. `Table::cols` is now a `Vec64`, and `Cube::tables_mut` returns a slice. `CVec` is C-ABI compatible. For all intents and purposes, it provides a `Vec` off its methods and the `CVec` is for housing on the data structure for the C-ABI benefit only.
- Named constructors now accept `&str` directly. For example, use `SuperTable::new("trades")` rather than `SuperTable::new("trades".into())`.
- Migrated categorical dictionary storage to C ABI-compatible strings. Rust does not guarantee the layout of `String`, and this ensures that Minarrow remains compatible across multiple languages and compiler versions. `CategoricalArray::unique_values()` and `Dictionary::values()` now return `&Utf8s` rather than `&[String]`. For all intents and purposes, `Utf8s` behaves as a list of strings, with `&str` access to each value through all normal operations and `to_vec()` for an owned `Vec<String>`.
- Mutable iteration through `CategoricalArray::values_iter_mut` and `Dictionary::try_values_iter_mut` continues to expose `String` values, and now requires a mutable binding, for example `for mut value in array.values_iter_mut()`.
- `CategoricalArray::dictionary` is now an `Arc<Dictionary<T>>`, and `Dictionary` no longer implements `Clone`. Share it with `Arc::clone`.
- Migrated `Cube` to a C ABI-compatible layout, with dedicated accessors for its name (`name()`, `set_name()`) and third-dimension index (`third_dim_index()`, `set_third_dim_index()`). The index accessor returns `Vec<&str>`.
- Consolidated cube construction around `Cube::new` and `Cube::try_new`, which now accept tables rather than columns, superseding `Cube::from_tables`. Column-based construction remains supported via `Cube::new(name, vec![Table::new(name, Some(cols))], None)`. External index columns can be configured through `set_third_dim_index()`. Unnamed cubes receive a sequentially generated name.
- Tables that are renamed or reordered by hand now resolve to the correct position.
- Reworked shared dictionary handling, with `category_manager()` on `SuperTable` and `SuperArray` now returning `CategoryManagerT` by value. Removed `CategoryManagerT::add_remap_cats`, as merging lists of arrays is now handled internally.

### Maintenance

- Upgraded `vec64` to 0.6.1.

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
