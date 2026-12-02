# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
All crates in the workspace (`serrf`, `serrf-cli`, `serrf-testdata`) share one version.

## [0.2.1] - 2026-12-02

### Fixed

- `serrf-testdata` builds on its declared MSRV (Rust 1.85). Versions 0.1.0 and 0.2.0
  used `usize::is_multiple_of`, which needs Rust 1.87.

## [0.2.0] - 2026-12-02

### Breaking

- `SerrfConfig::max_depth` is now `Option<u16>` (was `Option<usize>`, silently truncated
  to `u16` before use). The CLI `--max-depth` flag rejects values above 65535.
- `SerrfError::ModelFailed` is removed. Model failures were never returned to callers;
  they are reported per compound in the report.
- `SerrfWarning::CompoundSkipped` has a new `detail: Option<String>` field. It is omitted
  from the JSON report when empty.
- The CLI `-v` / `-vv` flag is removed. It had no effect.

### Fixed

- A compound without any valid QC value no longer crashes the whole run when
  `--min-qc-non-missing-fraction 0` is set. A compound now needs at least 2 valid QC
  values, otherwise it is skipped with `insufficient_qc`.
- In `--log-space` mode, raw values of zero or below are copied unchanged. Before, they
  became empty (NaN) in the output with no warning.
- When no compound is normalized, the CLI still writes the JSON report before it exits
  with an error, so the skip reasons are available.
- `median` no longer overflows to infinity for two very large values.
- Model training and prediction failures are reported as `model_training_failed` and
  `prediction_failed`, with the backend message in the warning's `detail` field.
- The `validation_split_skipped` warning is emitted when a validation split was requested
  but there were too few QC samples.
- `scripts/convert_shiny_serrf_xlsx.py` places cells by their column reference, so a blank
  cell no longer shifts later values into the wrong sample. Rich-text strings are read as
  one string.

### Changed

- The CLI rejects `--qc-validation-fraction` and `--min-qc-non-missing-fraction` values
  outside `0..=1`. In the library, these fractions are clamped to `0..=1`.
- `tracing` and `tracing-subscriber` are no longer dependencies of `serrf-cli`.

### Added

- Property tests (proptest) for the normalization loop, the statistics helpers and the
  CSV round trip.
- Kani proofs for the QC threshold, injection-order scaling and the improvement ratio.
- `scripts/verify-bounded.sh` runs the property tests and Kani proofs in a CPU- and
  memory-capped cgroup.

## [0.1.0] - 2026-05-15

Initial release.

[0.2.1]: https://github.com/sunsided/serrf/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/sunsided/serrf/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/sunsided/serrf/releases/tag/v0.1.0
