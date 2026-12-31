# Changelog

All notable changes to **minarrow-pyo3** are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
- Arrow stream imports free the stream struct once the import completes.
- Imports that use `_export_to_c` free their structs when the export raises an error.
- Removes `Duration32`, as the Arrow spec durations are always 64-bit. Also completes time unit support for `Duration64`.
- Minarrow's `simd` feature is no longer enabled by default, as it requires nightly. Add `minarrow` with `features = ["simd"]` to keep using it.

## [0.20.0] - 2026-12-20
- Versions aligned with minarrow 0.20.0.

## [0.19.0] - 2026-10-27
- Versions aligned with minarrow 0.19.0.
- minarrow-pyo3 now publishes its source root to dependent build scripts as `DEP_MINARROW_PYO3_ROOT`, and adds `From<PyArray> for Array`.

## [0.18.3] - 2026-10-01
- Bumped `minarrow` dependency from 0.18.2 to 0.18.3 for compatibility with the 2026-09-30 Rust nightly.

## [0.18.2] - 2026-09-19
- Bumped `minarrow` dependency from 0.18.1 to 0.18.2.

## [0.18.1] - 2026-09-10
- Bumped `minarrow` dependency from 0.18.0 to 0.18.1.

## [0.18.0] - 2026-09-09
- Bumped `minarrow` dependency from 0.17.0 to 0.18.0.

### Added
- Decimal32/64/128 export and import via the Arrow C Data Interface
  PyCapsule protocol. All widths map to PyArrow `decimal128` for
  interoperability. Zero-copy confirmed.
- `decimal` feature flag (default-on).

## [0.17.0] - 2026-08-15
- Bumped `minarrow` dependency from 0.16.2 to 0.17.0.

## [0.16.2] - 2026-07-23
- Bumped `minarrow` dependency from 0.16.1 to 0.16.2.

## [0.3.1] - 2026-05-26
- Bumped `minarrow` dependency from 0.11.0 to 0.12.1

## [0.3.0] - 2026-05-17

### Changed
- Bumped `minarrow` dependency from `0.10.1` to `0.11.0`.

### Removed
- Unused nightly feature gates (`allocator_api`, `slice_ptr_get`,
  `portable_simd`) from the crate root. The underlying allocator-aware types
  are re-exported from `minarrow`, so the gates are not required at this
  crate's call sites.
