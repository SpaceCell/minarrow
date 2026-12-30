# Changelog

All notable changes to **minarrow-py** are documented here. Changes to
**minarrow-pyo3** are documented in `pyo3/CHANGELOG.md`.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased
* Removes `Duration32`, as the Arrow spec durations are always 64-bit. Also completes time unit support for `Duration64`.

## 0.20.0 - 2026-12-20
* Versions aligned with minarrow 0.20.0.

### Fixed
* `Matrix` in minarrow-py is now held behind an `Arc`. Its 64-byte alignment requirement is not met by Python object storage, which aborted debug builds with a misaligned pointer dereference when a `Matrix` was created, for example through `Matrix.from_table`.

## 0.19.0 - 2026-10-27
* Versions aligned with minarrow 0.19.0.

## 0.18.0 - 2026-09-09

### Added
- Decimal array support: construction from `list[int]` via dtype strings
  (`decimal128(P,S)`, `decimal64(P,S)`, `decimal32(P,S)`), element
  access returning `decimal.Decimal`, scale-aware `repr`, and PyArrow
  round-trips via `from_arrow()` / `to_arrow()`.
- `.precision` and `.scale` properties on `Array` for all numeric types.
- `decimal` feature flag (default-on).

## 0.17.0 - 2026-08-15

### Added
- `PyMatrix` class with construction from rows, columns or a `PyTable`,
  indexing, transpose, row/column extraction and `to_table()`.
- `PyCube` class with construction from a list of tables, positional and named
  indexing, iteration, and `from_table` for column-based splitting.
- Temporal dtype support in `build_array`: `Date32`, `Date64`, `Time32`,
  `Time64`, `Duration32`, `Duration64` and `Timestamp` with unit specifiers.
- `py_to_scalar` publicly re-exported from minarrow-py.
- `PyArray` and `PyTable` publicly re-exported from minarrow-py for downstream
  pyo3 crates.
- Efficient `read_sequence<T>` extraction into `Vec64<T>`, avoiding double
  allocation through pyo3's `Vec` path.

### Changed
- `parse_dtype` categorical alias respects `default_categorical_8`, returning
  `UInt8` when that feature is active.
- `default_categorical_8` feature propagates from minarrow-py to minarrow-pyo3.
- Bumped minarrow dependency to 0.17.0.
