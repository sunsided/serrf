# SERRF Milestone 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a working Rust SERRF implementation that parses CSV metabolomics data, applies per-compound random forest normalization using QC samples, shows measurable QC RSD improvement on synthetic drift data, and exposes a CLI.

**Architecture:** Three-crate workspace: `serrf-core` owns the algorithm and types (no CLI deps), `serrf-testdata` owns synthetic data generation and is a dev-only dependency, `serrf-cli` owns the binary. The normalization loop is parameterized over a `Regressor` trait so edge cases can be tested with fake regressors without hitting smartcore.

**Tech Stack:** Rust 2024 edition, smartcore 0.3 (RandomForestRegressor), ndarray 0.16, csv 1.3, thiserror 2, serde 1, clap 4, tracing 0.1, rand 0.9, assert_cmd 2.

---

## File Map

```
serrf/
  Cargo.toml                              MODIFY - convert to workspace manifest

  crates/serrf-core/
    Cargo.toml                            CREATE
    src/
      lib.rs                              CREATE - pub re-exports
      error.rs                            CREATE - SerrfError enum
      model.rs                            CREATE - all data types + Default impls
      io.rs                               CREATE - parse_intensities, parse_metadata, load_input, write_intensities
      metrics.rs                          CREATE - rsd(), median(), improvement_ratio()
      algorithm.rs                        CREATE - Regressor trait, SmartcoreRegressor, normalize(), normalize_inner()
    tests/
      fixtures/tiny/intensities.csv       CREATE
      fixtures/tiny/metadata.csv          CREATE
      fixtures/missing_metadata/intensities.csv  CREATE
      fixtures/missing_metadata/metadata.csv     CREATE

  crates/serrf-testdata/
    Cargo.toml                            CREATE
    src/
      lib.rs                              CREATE
      synthetic.rs                        CREATE - SyntheticConfig, generate_dataset()
    tests/
      fixtures/synthetic_seed_42/
        expected_report_ranges.json       CREATE (after Task 9 golden run)

  crates/serrf-cli/
    Cargo.toml                            CREATE
    src/
      main.rs                             CREATE
      args.rs                             CREATE - Args + NormalizeArgs structs
      commands/
        mod.rs                            CREATE
        normalize.rs                      CREATE - run_normalize()
      output.rs                           CREATE - print_summary()
    tests/
      smoke_test.rs                       CREATE
```

---

## Task 1: Convert workspace and scaffold crates

**Files:**
- Modify: `Cargo.toml`
- Create: `crates/serrf-core/Cargo.toml`
- Create: `crates/serrf-core/src/lib.rs`
- Create: `crates/serrf-testdata/Cargo.toml`
- Create: `crates/serrf-testdata/src/lib.rs`
- Create: `crates/serrf-cli/Cargo.toml`
- Create: `crates/serrf-cli/src/main.rs`

- [ ] **Step 1: Replace root Cargo.toml with workspace manifest**

```toml
[workspace]
members = [
    "crates/serrf-core",
    "crates/serrf-testdata",
    "crates/serrf-cli",
]
resolver = "2"
```

Delete `src/lib.rs` — it belonged to the old single-crate setup.

- [ ] **Step 2: Create `crates/serrf-core/Cargo.toml`**

```toml
[package]
name = "serrf-core"
version = "0.1.0"
edition = "2024"

[dependencies]
smartcore = "0.3"
ndarray = "0.16"
csv = "1.3"
thiserror = "2"
serde = { version = "1", features = ["derive"] }
rand = "0.9"

[dev-dependencies]
serde_json = "1"
```

- [ ] **Step 3: Create `crates/serrf-core/src/lib.rs`**

```rust
pub mod error;
pub mod model;
pub mod io;
pub mod metrics;
pub mod algorithm;

pub use error::SerrfError;
pub use model::{
    CompoundReport, IntensityMatrix, SampleMeta, SampleType,
    SerrfConfig, SerrfInput, SerrfOutput, SerrfReport, SerrfWarning, SkipReason,
};
pub use io::{load_input, write_intensities};
pub use algorithm::normalize;
pub use metrics::{improvement_ratio, median, rsd};
```

- [ ] **Step 4: Create `crates/serrf-testdata/Cargo.toml`**

```toml
[package]
name = "serrf-testdata"
version = "0.1.0"
edition = "2024"

[dependencies]
serrf-core = { path = "../serrf-core" }
ndarray = "0.16"
rand = "0.9"
```

- [ ] **Step 5: Create `crates/serrf-testdata/src/lib.rs`**

```rust
pub mod synthetic;
pub use synthetic::{generate_dataset, SyntheticConfig};
```

- [ ] **Step 6: Create `crates/serrf-cli/Cargo.toml`**

```toml
[package]
name = "serrf-cli"
version = "0.1.0"
edition = "2024"

[[bin]]
name = "serrf"
path = "src/main.rs"

[dependencies]
serrf-core = { path = "../serrf-core" }
clap = { version = "4", features = ["derive"] }
tracing = "0.1"
tracing-subscriber = { version = "0.3", features = ["env-filter"] }
serde_json = "1"
anyhow = "1"

[dev-dependencies]
serrf-testdata = { path = "../serrf-testdata" }
assert_cmd = "2"
predicates = "3"
```

- [ ] **Step 7: Create `crates/serrf-cli/src/main.rs`**

```rust
fn main() {
    println!("serrf placeholder");
}
```

- [ ] **Step 8: Verify workspace compiles**

```bash
cargo check --workspace
```

Expected: all three crates check with no errors (only "unused" warnings are acceptable).

- [ ] **Step 9: Commit**

```bash
git add Cargo.toml crates/
git rm src/lib.rs
git commit -m "chore: convert to three-crate workspace scaffold"
```

---

## Task 2: Error types and data model

**Files:**
- Create: `crates/serrf-core/src/error.rs`
- Create: `crates/serrf-core/src/model.rs`

- [ ] **Step 1: Create `crates/serrf-core/src/error.rs`**

```rust
#[derive(thiserror::Error, Debug)]
pub enum SerrfError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("CSV error: {0}")]
    Csv(#[from] csv::Error),

    #[error("missing metadata for sample '{sample_id}'")]
    MissingMetadata { sample_id: String },

    #[error("metadata references unknown sample '{sample_id}'")]
    UnknownMetadataSample { sample_id: String },

    #[error("duplicate sample ID '{sample_id}'")]
    DuplicateSampleId { sample_id: String },

    #[error("duplicate compound ID '{compound_id}'")]
    DuplicateCompoundId { compound_id: String },

    #[error("unknown sample type '{value}'")]
    UnknownSampleType { value: String },

    #[error("invalid numeric value '{value}' at compound '{compound}', sample '{sample}'")]
    InvalidNumeric {
        compound: String,
        sample: String,
        value: String,
    },

    #[error("not enough QC samples: got {got}, need at least {need}")]
    InsufficientQcSamples { got: usize, need: usize },

    #[error("model training or prediction failed for compound '{compound_id}': {reason}")]
    ModelFailed { compound_id: String, reason: String },

    #[error("internal error: {0}")]
    Internal(String),
}
```

- [ ] **Step 2: Create `crates/serrf-core/src/model.rs`**

```rust
use ndarray::Array2;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct IntensityMatrix {
    pub compound_ids: Vec<String>,
    pub sample_ids: Vec<String>,
    /// Shape: [n_compounds, n_samples]. NaN = missing.
    pub data: Array2<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SampleType {
    Qc,
    Sample,
    Validate,
}

#[derive(Debug, Clone)]
pub struct SampleMeta {
    pub sample_id: String,
    pub sample_type: SampleType,
    pub batch: String,
    pub injection_order: u32,
}

/// intensities.sample_ids[i] == metadata[i].sample_id for all i.
#[derive(Debug, Clone)]
pub struct SerrfInput {
    pub intensities: IntensityMatrix,
    pub metadata: Vec<SampleMeta>,
}

impl SerrfInput {
    pub fn metadata_at(&self, sample_index: usize) -> &SampleMeta {
        &self.metadata[sample_index]
    }
}

#[derive(Debug, Clone)]
pub struct SerrfOutput {
    /// Normalized intensities. Skipped compounds carry raw values unchanged.
    pub intensities: IntensityMatrix,
    pub report: SerrfReport,
}

#[derive(Debug, Clone)]
pub struct SerrfConfig {
    pub n_trees: usize,
    pub max_depth: Option<usize>,
    pub min_samples_leaf: usize,
    /// Fraction of QC samples held out as validation when no explicit validate samples exist.
    pub qc_validation_fraction: f64,
    pub random_seed: u64,
    /// If true, include other compound intensities as predictors. Off by default.
    pub use_correlated_compounds: bool,
    pub min_qc_non_missing_fraction: f64,
    pub min_qc_train_samples: usize,
    pub min_qc_validate_samples: usize,
    /// Values below this are treated as zero.
    pub epsilon: f64,
}

impl Default for SerrfConfig {
    fn default() -> Self {
        SerrfConfig {
            n_trees: 500,
            max_depth: None,
            min_samples_leaf: 1,
            qc_validation_fraction: 0.2,
            random_seed: 42,
            use_correlated_compounds: false,
            min_qc_non_missing_fraction: 0.6,
            min_qc_train_samples: 5,
            min_qc_validate_samples: 3,
            epsilon: 1e-12,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SerrfReport {
    pub compounds_total: usize,
    pub compounds_normalized: usize,
    pub compounds_skipped: usize,
    pub samples_total: usize,
    pub qc_train_samples: usize,
    pub qc_validate_samples: usize,
    pub validation_split_skipped: bool,

    pub median_qc_train_rsd_before: Option<f64>,
    pub median_qc_train_rsd_after: Option<f64>,
    pub median_qc_validate_rsd_before: Option<f64>,
    pub median_qc_validate_rsd_after: Option<f64>,
    pub qc_train_rsd_improvement_ratio: Option<f64>,
    pub qc_validate_rsd_improvement_ratio: Option<f64>,

    pub compounds: Vec<CompoundReport>,
    pub warnings: Vec<SerrfWarning>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompoundReport {
    pub compound_id: String,
    pub normalized: bool,
    pub skip_reason: Option<SkipReason>,

    pub qc_train_rsd_before: Option<f64>,
    pub qc_train_rsd_after: Option<f64>,
    pub qc_validate_rsd_before: Option<f64>,
    pub qc_validate_rsd_after: Option<f64>,

    pub valid_qc_train_values: usize,
    pub invalid_prediction_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkipReason {
    InsufficientQc,
    InvalidAnchor,
    ModelTrainingFailed,
    PredictionFailed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SerrfWarning {
    CompoundSkipped {
        compound_id: String,
        reason: SkipReason,
    },
    InvalidPrediction {
        compound_id: String,
        sample_id: String,
    },
    ValidationSplitSkipped {
        n_qc: usize,
    },
    InvalidAnchor {
        compound_id: String,
    },
}
```

- [ ] **Step 3: Verify compilation**

```bash
cargo check -p serrf-core
```

Expected: no errors.

- [ ] **Step 4: Commit**

```bash
git add crates/serrf-core/src/error.rs crates/serrf-core/src/model.rs crates/serrf-core/src/lib.rs
git commit -m "feat(core): add error types and data model"
```

---

## Task 3: Metrics (TDD)

**Files:**
- Create: `crates/serrf-core/src/metrics.rs`

- [ ] **Step 1: Write the failing tests**

Create `crates/serrf-core/src/metrics.rs`:

```rust
/// RSD = sample_stddev(finite values) / abs(mean(finite values)).
/// Uses n-1 (Bessel's correction).
/// Returns None when fewer than 2 finite values, mean is non-finite, or abs(mean) < epsilon.
pub fn rsd(values: &[f64], epsilon: f64) -> Option<f64> {
    todo!()
}

/// Median of finite values. Returns None when no finite values.
pub fn median(values: &[f64]) -> Option<f64> {
    todo!()
}

/// improvement_ratio = before / after.
/// Values > 1.0 mean improvement. Returns None when either side is missing or abs(after) < epsilon.
pub fn improvement_ratio(before: Option<f64>, after: Option<f64>, epsilon: f64) -> Option<f64> {
    todo!()
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f64 = 1e-12;

    #[test]
    fn rsd_all_equal() {
        assert_eq!(rsd(&[10.0, 10.0, 10.0], EPS), Some(0.0));
    }

    #[test]
    fn rsd_varying() {
        assert!(rsd(&[10.0, 20.0, 30.0], EPS).unwrap() > 0.0);
    }

    #[test]
    fn rsd_with_nan_still_computes() {
        assert_eq!(rsd(&[f64::NAN, 10.0, 10.0], EPS), Some(0.0));
    }

    #[test]
    fn rsd_too_few_finite() {
        assert_eq!(rsd(&[f64::NAN, 10.0], EPS), None);
    }

    #[test]
    fn rsd_zero_mean() {
        assert_eq!(rsd(&[0.0, 0.0, 0.0], EPS), None);
    }

    #[test]
    fn rsd_negative_equal_values() {
        assert_eq!(rsd(&[-10.0, -10.0, -10.0], EPS), Some(0.0));
    }

    #[test]
    fn rsd_uses_bessel_correction() {
        // stddev([10, 20]) with n-1 = sqrt(((10-15)^2 + (20-15)^2) / 1) = sqrt(50) ≈ 7.071
        // mean = 15, rsd ≈ 7.071 / 15 ≈ 0.4714
        let r = rsd(&[10.0, 20.0], EPS).unwrap();
        assert!((r - 0.4714).abs() < 0.001, "got {r}");
    }

    #[test]
    fn median_empty() {
        assert_eq!(median(&[]), None);
    }

    #[test]
    fn median_single() {
        assert_eq!(median(&[1.0]), Some(1.0));
    }

    #[test]
    fn median_even_count() {
        assert_eq!(median(&[1.0, 3.0]), Some(2.0));
    }

    #[test]
    fn median_odd_count() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), Some(2.0));
    }

    #[test]
    fn median_ignores_nan() {
        assert_eq!(median(&[f64::NAN, 1.0, 2.0]), Some(1.5));
    }

    #[test]
    fn improvement_ratio_basic() {
        let r = improvement_ratio(Some(0.24), Some(0.08), EPS).unwrap();
        assert!((r - 3.0).abs() < 1e-9, "got {r}");
    }

    #[test]
    fn improvement_ratio_none_when_before_missing() {
        assert_eq!(improvement_ratio(None, Some(0.08), EPS), None);
    }

    #[test]
    fn improvement_ratio_none_when_after_zero() {
        assert_eq!(improvement_ratio(Some(0.1), Some(0.0), EPS), None);
    }
}
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cargo test -p serrf-core metrics
```

Expected: multiple FAILED with "not yet implemented".

- [ ] **Step 3: Implement the three metric functions**

Replace the `todo!()` stubs:

```rust
pub fn rsd(values: &[f64], epsilon: f64) -> Option<f64> {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.len() < 2 {
        return None;
    }
    let n = finite.len() as f64;
    let mean = finite.iter().sum::<f64>() / n;
    if !mean.is_finite() || mean.abs() < epsilon {
        return None;
    }
    let variance = finite.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    Some(variance.sqrt() / mean.abs())
}

pub fn median(values: &[f64]) -> Option<f64> {
    let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return None;
    }
    finite.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = finite.len();
    if n % 2 == 0 {
        Some((finite[n / 2 - 1] + finite[n / 2]) / 2.0)
    } else {
        Some(finite[n / 2])
    }
}

pub fn improvement_ratio(before: Option<f64>, after: Option<f64>, epsilon: f64) -> Option<f64> {
    let b = before?;
    let a = after?;
    if !b.is_finite() || !a.is_finite() || a.abs() < epsilon {
        return None;
    }
    Some(b / a)
}
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
cargo test -p serrf-core metrics
```

Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/serrf-core/src/metrics.rs
git commit -m "feat(core): add rsd, median, improvement_ratio with tests"
```

---

## Task 4: CSV IO - parsing and validation (TDD)

**Files:**
- Create: `crates/serrf-core/src/io.rs`
- Create: `crates/serrf-core/tests/fixtures/tiny/intensities.csv`
- Create: `crates/serrf-core/tests/fixtures/tiny/metadata.csv`
- Create: `crates/serrf-core/tests/fixtures/missing_metadata/intensities.csv`
- Create: `crates/serrf-core/tests/fixtures/missing_metadata/metadata.csv`

- [ ] **Step 1: Create fixture files**

`crates/serrf-core/tests/fixtures/tiny/intensities.csv`:
```csv
compound,qc_001,qc_002,qc_003,sample_001,sample_002,validate_001
glucose,100.0,102.0,98.0,150.0,160.0,101.0
lactate,50.0,51.0,49.0,75.0,80.0,50.5
alanine,200.0,198.0,202.0,300.0,310.0,199.0
```

`crates/serrf-core/tests/fixtures/tiny/metadata.csv`:
```csv
sample_id,sample_type,batch,injection_order
qc_001,qc,A,1
qc_002,qc,A,3
qc_003,qc,A,5
sample_001,sample,A,2
sample_002,sample,A,4
validate_001,validate,A,6
```

`crates/serrf-core/tests/fixtures/missing_metadata/intensities.csv`:
```csv
compound,qc_001,mystery_sample
glucose,100.0,150.0
```

`crates/serrf-core/tests/fixtures/missing_metadata/metadata.csv`:
```csv
sample_id,sample_type,batch,injection_order
qc_001,qc,A,1
```

- [ ] **Step 2: Write failing tests in `crates/serrf-core/src/io.rs`**

Create the file with just the imports and test module (functions stubbed):

```rust
use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use ndarray::Array2;
use serde::Deserialize;

use crate::error::SerrfError;
use crate::model::{IntensityMatrix, SampleMeta, SampleType, SerrfInput};

pub fn parse_intensities(reader: impl Read) -> Result<IntensityMatrix, SerrfError> {
    todo!()
}

pub fn parse_metadata(reader: impl Read) -> Result<Vec<SampleMeta>, SerrfError> {
    todo!()
}

pub fn load_input(
    intensities_reader: impl Read,
    metadata_reader: impl Read,
) -> Result<SerrfInput, SerrfError> {
    todo!()
}

pub fn write_intensities(
    intensities: &IntensityMatrix,
    writer: impl Write,
) -> Result<(), SerrfError> {
    todo!()
}

#[derive(Deserialize)]
struct MetadataRecord {
    sample_id: String,
    sample_type: String,
    batch: String,
    injection_order: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn fixture(parts: &[&str]) -> std::path::PathBuf {
        let mut p = Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf();
        p.push("tests/fixtures");
        for part in parts {
            p.push(part);
        }
        p
    }

    #[test]
    fn parse_tiny_intensities() {
        let f = std::fs::File::open(fixture(&["tiny", "intensities.csv"])).unwrap();
        let mat = parse_intensities(f).unwrap();
        assert_eq!(mat.compound_ids.len(), 3);
        assert_eq!(mat.sample_ids.len(), 6);
        assert_eq!(mat.compound_ids[0], "glucose");
        assert!((mat.data[[0, 0]] - 100.0).abs() < 1e-9);
    }

    #[test]
    fn parse_empty_cell_becomes_nan() {
        let csv = "compound,s1,s2\nfoo,,123.0\n";
        let mat = parse_intensities(csv.as_bytes()).unwrap();
        assert!(mat.data[[0, 0]].is_nan());
        assert!((mat.data[[0, 1]] - 123.0).abs() < 1e-9);
    }

    #[test]
    fn parse_invalid_numeric_errors() {
        let csv = "compound,s1\nfoo,not_a_number\n";
        let result = parse_intensities(csv.as_bytes());
        assert!(matches!(result, Err(SerrfError::InvalidNumeric { .. })));
    }

    #[test]
    fn duplicate_sample_id_errors() {
        let csv = "compound,s1,s1\nfoo,1.0,2.0\n";
        let result = parse_intensities(csv.as_bytes());
        assert!(matches!(result, Err(SerrfError::DuplicateSampleId { .. })));
    }

    #[test]
    fn duplicate_compound_id_errors() {
        let csv = "compound,s1\nfoo,1.0\nfoo,2.0\n";
        let result = parse_intensities(csv.as_bytes());
        assert!(matches!(result, Err(SerrfError::DuplicateCompoundId { .. })));
    }

    #[test]
    fn parse_tiny_metadata() {
        let f = std::fs::File::open(fixture(&["tiny", "metadata.csv"])).unwrap();
        let meta = parse_metadata(f).unwrap();
        assert_eq!(meta.len(), 6);
        assert_eq!(meta[0].sample_id, "qc_001");
        assert_eq!(meta[0].sample_type, SampleType::Qc);
        assert_eq!(meta[0].batch, "A");
        assert_eq!(meta[0].injection_order, 1);
    }

    #[test]
    fn unknown_sample_type_errors() {
        let csv = "sample_id,sample_type,batch,injection_order\ns1,alien,A,1\n";
        let result = parse_metadata(csv.as_bytes());
        assert!(matches!(result, Err(SerrfError::UnknownSampleType { .. })));
    }

    #[test]
    fn load_input_missing_metadata_errors() {
        let int_f = std::fs::File::open(fixture(&["missing_metadata", "intensities.csv"])).unwrap();
        let meta_f = std::fs::File::open(fixture(&["missing_metadata", "metadata.csv"])).unwrap();
        let result = load_input(int_f, meta_f);
        assert!(matches!(result, Err(SerrfError::MissingMetadata { .. })));
    }

    #[test]
    fn load_input_aligns_metadata_to_column_order() {
        let int_f = std::fs::File::open(fixture(&["tiny", "intensities.csv"])).unwrap();
        let meta_f = std::fs::File::open(fixture(&["tiny", "metadata.csv"])).unwrap();
        let input = load_input(int_f, meta_f).unwrap();
        // metadata must be in same order as intensity columns
        for (i, id) in input.intensities.sample_ids.iter().enumerate() {
            assert_eq!(&input.metadata[i].sample_id, id);
        }
    }

    #[test]
    fn write_and_reparse_roundtrip() {
        let int_f = std::fs::File::open(fixture(&["tiny", "intensities.csv"])).unwrap();
        let original = parse_intensities(int_f).unwrap();
        let mut buf = Vec::new();
        write_intensities(&original, &mut buf).unwrap();
        let reparsed = parse_intensities(buf.as_slice()).unwrap();
        assert_eq!(original.compound_ids, reparsed.compound_ids);
        assert_eq!(original.sample_ids, reparsed.sample_ids);
        for i in 0..original.data.nrows() {
            for j in 0..original.data.ncols() {
                let o = original.data[[i, j]];
                let r = reparsed.data[[i, j]];
                if o.is_nan() {
                    assert!(r.is_nan());
                } else {
                    assert!((o - r).abs() < 1e-6, "mismatch at [{i},{j}]: {o} vs {r}");
                }
            }
        }
    }
}
```

- [ ] **Step 3: Run tests to confirm they fail**

```bash
cargo test -p serrf-core io
```

Expected: FAILED with "not yet implemented".

- [ ] **Step 4: Implement `parse_intensities`**

```rust
pub fn parse_intensities(reader: impl Read) -> Result<IntensityMatrix, SerrfError> {
    let mut rdr = csv::Reader::from_reader(reader);
    let headers = rdr.headers()?.clone();

    let sample_ids: Vec<String> = headers.iter().skip(1).map(String::from).collect();

    let mut seen_samples = HashSet::new();
    for id in &sample_ids {
        if !seen_samples.insert(id.clone()) {
            return Err(SerrfError::DuplicateSampleId { sample_id: id.clone() });
        }
    }

    let mut compound_ids = Vec::new();
    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut seen_compounds = HashSet::new();

    for result in rdr.records() {
        let record = result?;
        let compound_id = record.get(0).unwrap_or("").to_string();

        if !seen_compounds.insert(compound_id.clone()) {
            return Err(SerrfError::DuplicateCompoundId { compound_id });
        }

        let mut row = Vec::with_capacity(sample_ids.len());
        for (i, field) in record.iter().skip(1).enumerate() {
            let trimmed = field.trim();
            if trimmed.is_empty() {
                row.push(f64::NAN);
            } else {
                row.push(trimmed.parse::<f64>().map_err(|_| SerrfError::InvalidNumeric {
                    compound: compound_id.clone(),
                    sample: sample_ids.get(i).cloned().unwrap_or_default(),
                    value: trimmed.to_string(),
                })?);
            }
        }
        compound_ids.push(compound_id);
        rows.push(row);
    }

    let n_compounds = compound_ids.len();
    let n_samples = sample_ids.len();
    let flat: Vec<f64> = rows.into_iter().flatten().collect();
    let data = Array2::from_shape_vec((n_compounds, n_samples), flat)
        .map_err(|e| SerrfError::Internal(e.to_string()))?;

    Ok(IntensityMatrix { compound_ids, sample_ids, data })
}
```

- [ ] **Step 5: Implement `parse_metadata`**

```rust
pub fn parse_metadata(reader: impl Read) -> Result<Vec<SampleMeta>, SerrfError> {
    let mut rdr = csv::Reader::from_reader(reader);
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    for result in rdr.deserialize::<MetadataRecord>() {
        let rec = result?;
        if !seen.insert(rec.sample_id.clone()) {
            return Err(SerrfError::DuplicateSampleId { sample_id: rec.sample_id });
        }
        let sample_type = match rec.sample_type.to_lowercase().as_str() {
            "qc" => SampleType::Qc,
            "sample" => SampleType::Sample,
            "validate" => SampleType::Validate,
            _ => return Err(SerrfError::UnknownSampleType { value: rec.sample_type }),
        };
        out.push(SampleMeta {
            sample_id: rec.sample_id,
            sample_type,
            batch: rec.batch,
            injection_order: rec.injection_order,
        });
    }
    Ok(out)
}
```

- [ ] **Step 6: Implement `load_input` and `write_intensities`**

```rust
pub fn load_input(
    intensities_reader: impl Read,
    metadata_reader: impl Read,
) -> Result<SerrfInput, SerrfError> {
    let intensities = parse_intensities(intensities_reader)?;
    let metadata_raw = parse_metadata(metadata_reader)?;

    let meta_map: HashMap<&str, &SampleMeta> = metadata_raw.iter()
        .map(|m| (m.sample_id.as_str(), m))
        .collect();

    let intensity_id_set: HashSet<&str> = intensities.sample_ids.iter()
        .map(String::as_str)
        .collect();

    for id in &intensities.sample_ids {
        if !meta_map.contains_key(id.as_str()) {
            return Err(SerrfError::MissingMetadata { sample_id: id.clone() });
        }
    }
    for m in &metadata_raw {
        if !intensity_id_set.contains(m.sample_id.as_str()) {
            return Err(SerrfError::UnknownMetadataSample { sample_id: m.sample_id.clone() });
        }
    }

    // Align metadata to intensity column order
    let metadata: Vec<SampleMeta> = intensities.sample_ids.iter()
        .map(|id| (*meta_map.get(id.as_str()).unwrap()).clone())
        .collect();

    Ok(SerrfInput { intensities, metadata })
}

pub fn write_intensities(
    intensities: &IntensityMatrix,
    writer: impl Write,
) -> Result<(), SerrfError> {
    let mut wtr = csv::Writer::from_writer(writer);

    let mut header = vec!["compound".to_string()];
    header.extend(intensities.sample_ids.iter().cloned());
    wtr.write_record(&header)?;

    for (i, compound_id) in intensities.compound_ids.iter().enumerate() {
        let mut row = vec![compound_id.clone()];
        for j in 0..intensities.sample_ids.len() {
            let val = intensities.data[[i, j]];
            row.push(if val.is_nan() { String::new() } else { val.to_string() });
        }
        wtr.write_record(&row)?;
    }
    wtr.flush()?;
    Ok(())
}
```

`SampleMeta` must derive `Clone` — add `#[derive(Debug, Clone)]` if not already there (it is from Task 2).

- [ ] **Step 7: Run tests to confirm they pass**

```bash
cargo test -p serrf-core io
```

Expected: all tests PASS.

- [ ] **Step 8: Commit**

```bash
git add crates/serrf-core/src/io.rs crates/serrf-core/tests/
git commit -m "feat(core): add CSV IO with validation and roundtrip tests"
```

---

## Task 5: Regressor trait and fake regressors

**Files:**
- Create: `crates/serrf-core/src/algorithm.rs`

- [ ] **Step 1: Write `algorithm.rs` with trait and stubs only**

```rust
use ndarray::Array2;
use crate::error::SerrfError;
use crate::model::{SerrfConfig, SerrfInput, SerrfOutput};

/// Internal trait parameterizing the normalization loop over the RF backend.
/// Visibility is pub(crate) so test modules can inject fakes.
pub(crate) trait Regressor {
    /// Fit on `x_train`/`y_train`, predict for every row of `x_all`.
    /// Returns `y_hat_all`: one predicted value per row of `x_all`.
    fn fit_and_predict(
        &self,
        x_train: &Array2<f64>,
        y_train: &[f64],
        x_all: &Array2<f64>,
        seed: u64,
        config: &SerrfConfig,
    ) -> Result<Vec<f64>, SerrfError>;
}

/// Production regressor backed by smartcore RandomForestRegressor.
pub(crate) struct SmartcoreRegressor;

impl Regressor for SmartcoreRegressor {
    fn fit_and_predict(
        &self,
        _x_train: &Array2<f64>,
        _y_train: &[f64],
        _x_all: &Array2<f64>,
        _seed: u64,
        _config: &SerrfConfig,
    ) -> Result<Vec<f64>, SerrfError> {
        todo!("implement in Task 7")
    }
}

/// Public entry point. Uses SmartcoreRegressor.
pub fn normalize(input: &SerrfInput, config: &SerrfConfig) -> Result<SerrfOutput, SerrfError> {
    normalize_inner(input, config, &SmartcoreRegressor)
}

pub(crate) fn normalize_inner<R: Regressor>(
    _input: &SerrfInput,
    _config: &SerrfConfig,
    _regressor: &R,
) -> Result<SerrfOutput, SerrfError> {
    todo!("implement in Task 6")
}

#[cfg(test)]
pub(crate) mod test_regressors {
    use super::*;

    pub(crate) struct ConstantRegressor(pub f64);
    impl Regressor for ConstantRegressor {
        fn fit_and_predict(
            &self,
            _x_train: &Array2<f64>,
            _y_train: &[f64],
            x_all: &Array2<f64>,
            _seed: u64,
            _config: &SerrfConfig,
        ) -> Result<Vec<f64>, SerrfError> {
            Ok(vec![self.0; x_all.nrows()])
        }
    }

    pub(crate) struct NanRegressor;
    impl Regressor for NanRegressor {
        fn fit_and_predict(
            &self,
            _x_train: &Array2<f64>,
            _y_train: &[f64],
            x_all: &Array2<f64>,
            _seed: u64,
            _config: &SerrfConfig,
        ) -> Result<Vec<f64>, SerrfError> {
            Ok(vec![f64::NAN; x_all.nrows()])
        }
    }

    /// Returns `constant` for most samples, NaN for samples at `nan_indices`.
    pub(crate) struct SelectiveNanRegressor {
        pub nan_indices: Vec<usize>,
        pub constant: f64,
    }
    impl Regressor for SelectiveNanRegressor {
        fn fit_and_predict(
            &self,
            _x_train: &Array2<f64>,
            _y_train: &[f64],
            x_all: &Array2<f64>,
            _seed: u64,
            _config: &SerrfConfig,
        ) -> Result<Vec<f64>, SerrfError> {
            let mut result = vec![self.constant; x_all.nrows()];
            for &i in &self.nan_indices {
                if i < result.len() {
                    result[i] = f64::NAN;
                }
            }
            Ok(result)
        }
    }

    pub(crate) struct FailingRegressor;
    impl Regressor for FailingRegressor {
        fn fit_and_predict(
            &self,
            _x_train: &Array2<f64>,
            _y_train: &[f64],
            _x_all: &Array2<f64>,
            _seed: u64,
            _config: &SerrfConfig,
        ) -> Result<Vec<f64>, SerrfError> {
            Err(SerrfError::ModelFailed {
                compound_id: "test".to_string(),
                reason: "injected failure".to_string(),
            })
        }
    }
}
```

- [ ] **Step 2: Verify it compiles**

```bash
cargo check -p serrf-core
```

Expected: no errors (todo! panics are fine at compile time).

- [ ] **Step 3: Commit**

```bash
git add crates/serrf-core/src/algorithm.rs
git commit -m "feat(core): add Regressor trait and test fakes"
```

---

## Task 6: Normalization algorithm (TDD with fake regressors)

**Files:**
- Modify: `crates/serrf-core/src/algorithm.rs`

- [ ] **Step 1: Write failing edge-case tests**

Add this to the bottom of `algorithm.rs` (inside the file, after `test_regressors`):

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use super::test_regressors::*;
    use crate::io::load_input;
    use std::path::Path;

    fn fixture_input(name: &str) -> SerrfInput {
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
        let int_f = std::fs::File::open(base.join("intensities.csv")).unwrap();
        let meta_f = std::fs::File::open(base.join("metadata.csv")).unwrap();
        load_input(int_f, meta_f).unwrap()
    }

    fn small_config() -> SerrfConfig {
        SerrfConfig {
            min_qc_train_samples: 2,
            min_qc_validate_samples: 1,
            qc_validation_fraction: 0.0, // no split; tiny fixture only has 3 QC
            ..SerrfConfig::default()
        }
    }

    #[test]
    fn constant_regressor_preserves_output_shape() {
        let input = fixture_input("tiny");
        let config = small_config();
        let out = normalize_inner(&input, &config, &ConstantRegressor(100.0)).unwrap();
        assert_eq!(out.intensities.compound_ids, input.intensities.compound_ids);
        assert_eq!(out.intensities.sample_ids, input.intensities.sample_ids);
        assert_eq!(out.intensities.data.shape(), input.intensities.data.shape());
    }

    #[test]
    fn nan_regressor_produces_invalid_anchor_skip() {
        let input = fixture_input("tiny");
        let config = small_config();
        let out = normalize_inner(&input, &config, &NanRegressor).unwrap();
        // All compounds skipped due to invalid anchor (mean of NaN predictions)
        assert_eq!(out.report.compounds_normalized, 0);
        for cr in &out.report.compounds {
            assert!(!cr.normalized);
            assert!(matches!(cr.skip_reason, Some(SkipReason::InvalidAnchor)));
        }
    }

    #[test]
    fn raw_nan_preserved_in_output() {
        // Build a tiny input with a NaN in sample position
        let csv_int = "compound,qc_001,qc_002,qc_003,sample_001\nfoo,10.0,10.0,10.0,\n";
        let csv_meta = "sample_id,sample_type,batch,injection_order\n\
                        qc_001,qc,A,1\nqc_002,qc,A,2\nqc_003,qc,A,3\nsample_001,sample,A,4\n";
        let input = load_input(csv_int.as_bytes(), csv_meta.as_bytes()).unwrap();
        let config = SerrfConfig {
            min_qc_train_samples: 2,
            min_qc_validate_samples: 1,
            qc_validation_fraction: 0.0,
            ..SerrfConfig::default()
        };
        // Constant regressor with valid constant so normalization proceeds
        let out = normalize_inner(&input, &config, &ConstantRegressor(10.0)).unwrap();
        // sample_001 was NaN in raw, must still be NaN
        assert!(out.intensities.data[[0, 3]].is_nan());
    }

    #[test]
    fn selective_nan_prediction_emits_warning_and_nan() {
        // sample_001 is at index 3; inject NaN for that sample's prediction
        let csv_int = "compound,qc_001,qc_002,qc_003,sample_001\nfoo,10.0,10.0,10.0,15.0\n";
        let csv_meta = "sample_id,sample_type,batch,injection_order\n\
                        qc_001,qc,A,1\nqc_002,qc,A,2\nqc_003,qc,A,3\nsample_001,sample,A,4\n";
        let input = load_input(csv_int.as_bytes(), csv_meta.as_bytes()).unwrap();
        let config = SerrfConfig {
            min_qc_train_samples: 2,
            min_qc_validate_samples: 1,
            qc_validation_fraction: 0.0,
            ..SerrfConfig::default()
        };
        let regressor = SelectiveNanRegressor { nan_indices: vec![3], constant: 10.0 };
        let out = normalize_inner(&input, &config, &regressor).unwrap();
        assert!(out.intensities.data[[0, 3]].is_nan());
        assert!(out.report.compounds[0].invalid_prediction_count > 0);
        let has_invalid_warn = out.report.warnings.iter().any(|w| {
            matches!(w, SerrfWarning::InvalidPrediction { .. })
        });
        assert!(has_invalid_warn);
    }

    #[test]
    fn insufficient_qc_compound_skipped() {
        // Only 1 QC value but threshold requires more
        let csv_int = "compound,qc_001,sample_001\nfoo,10.0,15.0\n";
        let csv_meta = "sample_id,sample_type,batch,injection_order\n\
                        qc_001,qc,A,1\nsample_001,sample,A,2\n";
        let input = load_input(csv_int.as_bytes(), csv_meta.as_bytes()).unwrap();
        let config = SerrfConfig {
            min_qc_train_samples: 1,
            min_qc_validate_samples: 0,
            qc_validation_fraction: 0.0,
            min_qc_non_missing_fraction: 1.0, // require all QC non-missing
            ..SerrfConfig::default()
        };
        // With only 1 QC sample, required = ceil(1.0 * 1) = 1 — actually sufficient.
        // To test InsufficientQc, set a NaN in the QC value.
        let csv_int2 = "compound,qc_001,sample_001\nfoo,,15.0\n";
        let input2 = load_input(csv_int2.as_bytes(), csv_meta.as_bytes()).unwrap();
        let out = normalize_inner(&input2, &config, &ConstantRegressor(10.0)).unwrap();
        assert!(!out.report.compounds[0].normalized);
        assert!(matches!(
            out.report.compounds[0].skip_reason,
            Some(SkipReason::InsufficientQc)
        ));
    }

    #[test]
    fn too_few_qc_returns_error() {
        let csv_int = "compound,qc_001,sample_001\nfoo,10.0,15.0\n";
        let csv_meta = "sample_id,sample_type,batch,injection_order\n\
                        qc_001,qc,A,1\nsample_001,sample,A,2\n";
        let input = load_input(csv_int.as_bytes(), csv_meta.as_bytes()).unwrap();
        let config = SerrfConfig {
            min_qc_train_samples: 5, // impossible with 1 QC sample
            ..SerrfConfig::default()
        };
        let result = normalize_inner(&input, &config, &ConstantRegressor(10.0));
        assert!(matches!(result, Err(SerrfError::InsufficientQcSamples { .. })));
    }

    #[test]
    fn correlated_feature_order_is_deterministic() {
        // With use_correlated_compounds, compound feature order must be ascending index.
        // We test this indirectly: two calls produce identical output.
        let input = fixture_input("tiny");
        let config = SerrfConfig {
            use_correlated_compounds: true,
            min_qc_train_samples: 2,
            min_qc_validate_samples: 1,
            qc_validation_fraction: 0.0,
            ..SerrfConfig::default()
        };
        let out1 = normalize_inner(&input, &config, &ConstantRegressor(100.0)).unwrap();
        let out2 = normalize_inner(&input, &config, &ConstantRegressor(100.0)).unwrap();
        for i in 0..out1.intensities.data.nrows() {
            for j in 0..out1.intensities.data.ncols() {
                let a = out1.intensities.data[[i, j]];
                let b = out2.intensities.data[[i, j]];
                if a.is_nan() { assert!(b.is_nan()); } else { assert_eq!(a, b); }
            }
        }
    }
}
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cargo test -p serrf-core algorithm::tests
```

Expected: FAILED with "not yet implemented".

- [ ] **Step 3: Implement helper functions in `algorithm.rs`**

First, update the top-level imports in `algorithm.rs` (the file currently has only `SerrfConfig`, `SerrfInput`, `SerrfOutput`):

```rust
use crate::model::{IntensityMatrix, SampleMeta, SampleType};
```

Then add these helper functions before `normalize_inner`:

```rust
fn split_qc_indices(
    all_qc: &[usize],
    config: &SerrfConfig,
) -> (Vec<usize>, Vec<usize>, bool) {
    use rand::{SeedableRng, seq::SliceRandom};
    use rand::rngs::StdRng;

    let n_qc = all_qc.len();
    let min_needed = config.min_qc_train_samples + config.min_qc_validate_samples;

    if n_qc < min_needed || config.qc_validation_fraction <= 0.0 {
        return (all_qc.to_vec(), vec![], true);
    }

    let n_validate = ((n_qc as f64 * config.qc_validation_fraction).floor() as usize)
        .min(n_qc - config.min_qc_train_samples);

    let mut rng = StdRng::seed_from_u64(config.random_seed);
    let mut shuffled = all_qc.to_vec();
    shuffled.shuffle(&mut rng);

    let split = n_qc - n_validate;
    (shuffled[..split].to_vec(), shuffled[split..].to_vec(), false)
}

fn compute_injection_order_norm(meta: &[&SampleMeta]) -> Vec<f64> {
    let orders: Vec<f64> = meta.iter().map(|m| m.injection_order as f64).collect();
    let min = orders.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = orders.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if (max - min).abs() < 1e-12 {
        return vec![0.0; orders.len()];
    }
    orders.iter().map(|&o| (o - min) / (max - min)).collect()
}

fn compute_batch_indices(meta: &[&SampleMeta]) -> Vec<f64> {
    let mut labels: Vec<&str> = meta.iter().map(|m| m.batch.as_str()).collect();
    labels.sort_unstable();
    labels.dedup();
    let label_to_idx: std::collections::HashMap<&str, f64> = labels.iter()
        .enumerate()
        .map(|(i, &l)| (l, i as f64))
        .collect();
    meta.iter().map(|m| label_to_idx[m.batch.as_str()]).collect()
}

fn build_feature_matrix(
    sample_indices: &[usize],
    inj_norm: &[f64],
    batch_idx: &[f64],
    correlated_compound_indices: &[usize],
    intensities: &crate::model::IntensityMatrix,
) -> Array2<f64> {
    let n_rows = sample_indices.len();
    let n_base = 2; // injection_order_norm, batch_index
    let n_cols = n_base + correlated_compound_indices.len();
    let mut x = Array2::zeros((n_rows, n_cols));
    for (row, &s) in sample_indices.iter().enumerate() {
        x[[row, 0]] = inj_norm[s];
        x[[row, 1]] = batch_idx[s];
        for (f, &k) in correlated_compound_indices.iter().enumerate() {
            x[[row, n_base + f]] = intensities.data[[k, s]];
        }
    }
    x
}

fn impute_with_medians(x: &Array2<f64>, epsilon: f64) -> (Array2<f64>, Vec<f64>) {
    use crate::metrics::median;
    let ncols = x.ncols();
    let mut medians = Vec::with_capacity(ncols);
    for j in 0..ncols {
        let col: Vec<f64> = x.column(j).iter().copied().collect();
        medians.push(median(&col).unwrap_or(0.0));
    }
    let imputed = apply_medians(x, &medians, epsilon);
    (imputed, medians)
}

fn apply_medians(x: &Array2<f64>, medians: &[f64], _epsilon: f64) -> Array2<f64> {
    let mut out = x.clone();
    for j in 0..x.ncols() {
        for i in 0..x.nrows() {
            if !out[[i, j]].is_finite() {
                out[[i, j]] = medians[j];
            }
        }
    }
    out
}

fn mean_finite(values: &[f64]) -> Option<f64> {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() { return None; }
    Some(finite.iter().sum::<f64>() / finite.len() as f64)
}
```

- [ ] **Step 4: Implement `normalize_inner`**

Replace the `todo!("implement in Task 6")` stub:

```rust
pub(crate) fn normalize_inner<R: Regressor>(
    input: &SerrfInput,
    config: &SerrfConfig,
    regressor: &R,
) -> Result<SerrfOutput, SerrfError> {
    use crate::model::{CompoundReport, SerrfReport, SerrfWarning, SkipReason};
    use crate::metrics::{improvement_ratio, median, rsd};

    let n_compounds = input.intensities.compound_ids.len();
    let n_samples = input.intensities.sample_ids.len();

    let meta: Vec<&SampleMeta> = (0..n_samples)
        .map(|i| input.metadata_at(i))
        .collect();

    let all_qc_indices: Vec<usize> = meta.iter().enumerate()
        .filter(|(_, m)| m.sample_type == SampleType::Qc)
        .map(|(i, _)| i)
        .collect();

    let n_qc = all_qc_indices.len();
    if n_qc < config.min_qc_train_samples {
        return Err(SerrfError::InsufficientQcSamples {
            got: n_qc,
            need: config.min_qc_train_samples,
        });
    }

    let has_explicit_validate = meta.iter().any(|m| m.sample_type == SampleType::Validate);

    let (qc_train_indices, qc_validate_indices, validation_split_skipped) =
        if has_explicit_validate {
            let val: Vec<usize> = meta.iter().enumerate()
                .filter(|(_, m)| m.sample_type == SampleType::Validate)
                .map(|(i, _)| i)
                .collect();
            (all_qc_indices, val, false)
        } else {
            split_qc_indices(&all_qc_indices, config)
        };

    let inj_norm = compute_injection_order_norm(&meta);
    let batch_idx = compute_batch_indices(&meta);
    let all_sample_indices: Vec<usize> = (0..n_samples).collect();

    // Identify compounds eligible as correlated features
    let correlated_eligible: Vec<usize> = if config.use_correlated_compounds {
        let threshold = (config.min_qc_non_missing_fraction * qc_train_indices.len() as f64)
            .ceil() as usize;
        (0..n_compounds).filter(|&k| {
            qc_train_indices.iter()
                .filter(|&&j| input.intensities.data[[k, j]].is_finite())
                .count() >= threshold
        }).collect()
    } else {
        vec![]
    };

    let mut normalized_data = input.intensities.data.clone();
    let mut compound_reports = Vec::with_capacity(n_compounds);
    let mut warnings: Vec<SerrfWarning> = Vec::new();
    let mut compounds_normalized = 0usize;
    let mut compounds_skipped = 0usize;

    for (i, compound_id) in input.intensities.compound_ids.iter().enumerate() {
        let seed = config.random_seed.wrapping_add(i as u64);

        // Valid QC training targets (finite only)
        let valid_qc_pairs: Vec<(usize, f64)> = qc_train_indices.iter()
            .map(|&j| (j, input.intensities.data[[i, j]]))
            .filter(|(_, v)| v.is_finite())
            .collect();
        let valid_qc_count = valid_qc_pairs.len();

        let required = (config.min_qc_non_missing_fraction * qc_train_indices.len() as f64)
            .ceil() as usize;

        if valid_qc_count < required {
            compound_reports.push(CompoundReport {
                compound_id: compound_id.clone(),
                normalized: false,
                skip_reason: Some(SkipReason::InsufficientQc),
                valid_qc_train_values: valid_qc_count,
                ..Default::default()
            });
            warnings.push(SerrfWarning::CompoundSkipped {
                compound_id: compound_id.clone(),
                reason: SkipReason::InsufficientQc,
            });
            compounds_skipped += 1;
            continue;
        }

        // RSDs before normalization
        let qc_train_vals_before: Vec<f64> = valid_qc_pairs.iter().map(|(_, v)| *v).collect();
        let qc_train_rsd_before = rsd(&qc_train_vals_before, config.epsilon);

        let qc_validate_vals_before: Vec<f64> = qc_validate_indices.iter()
            .map(|&j| input.intensities.data[[i, j]])
            .filter(|v| v.is_finite())
            .collect();
        let qc_validate_rsd_before = rsd(&qc_validate_vals_before, config.epsilon);

        // Feature matrices
        let correlated_for_i: Vec<usize> = correlated_eligible.iter()
            .copied()
            .filter(|&k| k != i)
            .collect();

        let valid_qc_indices: Vec<usize> = valid_qc_pairs.iter().map(|(j, _)| *j).collect();
        let y_train: Vec<f64> = valid_qc_pairs.iter().map(|(_, v)| *v).collect();

        let x_qc_raw = build_feature_matrix(
            &valid_qc_indices, &inj_norm, &batch_idx, &correlated_for_i, &input.intensities,
        );
        let (x_qc, medians) = impute_with_medians(&x_qc_raw, config.epsilon);

        let x_all_raw = build_feature_matrix(
            &all_sample_indices, &inj_norm, &batch_idx, &correlated_for_i, &input.intensities,
        );
        let x_all = apply_medians(&x_all_raw, &medians, config.epsilon);

        // Fit and predict
        let y_hat_all = match regressor.fit_and_predict(&x_qc, &y_train, &x_all, seed, config) {
            Ok(v) => v,
            Err(_) => {
                compound_reports.push(CompoundReport {
                    compound_id: compound_id.clone(),
                    normalized: false,
                    skip_reason: Some(SkipReason::ModelTrainingFailed),
                    valid_qc_train_values: valid_qc_count,
                    ..Default::default()
                });
                warnings.push(SerrfWarning::CompoundSkipped {
                    compound_id: compound_id.clone(),
                    reason: SkipReason::ModelTrainingFailed,
                });
                compounds_skipped += 1;
                continue;
            }
        };

        // Anchor = mean of predictions at QC training samples
        let qc_preds: Vec<f64> = valid_qc_indices.iter()
            .map(|&j| y_hat_all[j])
            .filter(|v| v.is_finite())
            .collect();
        let anchor = match mean_finite(&qc_preds) {
            Some(a) if a.abs() >= config.epsilon => a,
            _ => {
                compound_reports.push(CompoundReport {
                    compound_id: compound_id.clone(),
                    normalized: false,
                    skip_reason: Some(SkipReason::InvalidAnchor),
                    valid_qc_train_values: valid_qc_count,
                    ..Default::default()
                });
                warnings.push(SerrfWarning::InvalidAnchor { compound_id: compound_id.clone() });
                compounds_skipped += 1;
                continue;
            }
        };

        // Apply correction per sample
        let mut invalid_prediction_count = 0usize;
        for s in 0..n_samples {
            let raw = input.intensities.data[[i, s]];
            if raw.is_nan() {
                continue; // keep NaN
            }
            let pred = y_hat_all[s];
            if !pred.is_finite() || pred.abs() < config.epsilon {
                normalized_data[[i, s]] = f64::NAN;
                invalid_prediction_count += 1;
                warnings.push(SerrfWarning::InvalidPrediction {
                    compound_id: compound_id.clone(),
                    sample_id: input.intensities.sample_ids[s].clone(),
                });
            } else {
                normalized_data[[i, s]] = raw / pred * anchor;
            }
        }

        // RSDs after normalization
        let qc_train_vals_after: Vec<f64> = valid_qc_indices.iter()
            .map(|&j| normalized_data[[i, j]])
            .filter(|v| v.is_finite())
            .collect();
        let qc_train_rsd_after = rsd(&qc_train_vals_after, config.epsilon);

        let qc_validate_vals_after: Vec<f64> = qc_validate_indices.iter()
            .map(|&j| normalized_data[[i, j]])
            .filter(|v| v.is_finite())
            .collect();
        let qc_validate_rsd_after = rsd(&qc_validate_vals_after, config.epsilon);

        compound_reports.push(CompoundReport {
            compound_id: compound_id.clone(),
            normalized: true,
            skip_reason: None,
            qc_train_rsd_before,
            qc_train_rsd_after,
            qc_validate_rsd_before,
            qc_validate_rsd_after,
            valid_qc_train_values: valid_qc_count,
            invalid_prediction_count,
        });
        compounds_normalized += 1;
    }

    // Summary metrics across normalized compounds only
    let norm: Vec<&CompoundReport> = compound_reports.iter().filter(|r| r.normalized).collect();
    let mq_tr_b = median(&norm.iter().filter_map(|r| r.qc_train_rsd_before).collect::<Vec<_>>());
    let mq_tr_a = median(&norm.iter().filter_map(|r| r.qc_train_rsd_after).collect::<Vec<_>>());
    let mq_val_b = median(&norm.iter().filter_map(|r| r.qc_validate_rsd_before).collect::<Vec<_>>());
    let mq_val_a = median(&norm.iter().filter_map(|r| r.qc_validate_rsd_after).collect::<Vec<_>>());

    let report = SerrfReport {
        compounds_total: n_compounds,
        compounds_normalized,
        compounds_skipped,
        samples_total: n_samples,
        qc_train_samples: qc_train_indices.len(),
        qc_validate_samples: qc_validate_indices.len(),
        validation_split_skipped,
        median_qc_train_rsd_before: mq_tr_b,
        median_qc_train_rsd_after: mq_tr_a,
        median_qc_validate_rsd_before: mq_val_b,
        median_qc_validate_rsd_after: mq_val_a,
        qc_train_rsd_improvement_ratio: improvement_ratio(mq_tr_b, mq_tr_a, config.epsilon),
        qc_validate_rsd_improvement_ratio: improvement_ratio(mq_val_b, mq_val_a, config.epsilon),
        compounds: compound_reports,
        warnings,
    };

    Ok(SerrfOutput {
        intensities: IntensityMatrix {
            compound_ids: input.intensities.compound_ids.clone(),
            sample_ids: input.intensities.sample_ids.clone(),
            data: normalized_data,
        },
        report,
    })
}
```

Add the missing use statements to the top of `algorithm.rs`:

```rust
use crate::model::{IntensityMatrix, SampleMeta, SampleType};
```

- [ ] **Step 5: Run edge-case tests**

```bash
cargo test -p serrf-core algorithm::tests
```

Expected: all tests PASS.

- [ ] **Step 6: Run full core test suite**

```bash
cargo test -p serrf-core
```

Expected: all tests PASS.

- [ ] **Step 7: Commit**

```bash
git add crates/serrf-core/src/algorithm.rs
git commit -m "feat(core): implement normalization loop with per-compound RF correction"
```

---

## Task 7: SmartcoreRegressor (real RF backend)

**Files:**
- Modify: `crates/serrf-core/src/algorithm.rs`

- [ ] **Step 1: Add a test that uses SmartcoreRegressor on the tiny fixture**

Add to `algorithm.rs` `tests` module:

```rust
    #[test]
    fn smartcore_regressor_runs_on_tiny_fixture() {
        let input = fixture_input("tiny");
        let config = SerrfConfig {
            n_trees: 10, // fast for tests
            min_qc_train_samples: 2,
            min_qc_validate_samples: 1,
            qc_validation_fraction: 0.0,
            ..SerrfConfig::default()
        };
        // This calls the real SmartcoreRegressor through the public API
        let out = normalize(&input, &config).unwrap();
        assert_eq!(out.intensities.data.shape(), input.intensities.data.shape());
        assert!(out.report.compounds_normalized > 0);
    }
```

- [ ] **Step 2: Run the test to confirm it panics at todo!()**

```bash
cargo test -p serrf-core smartcore_regressor_runs
```

Expected: FAILED (panics at `todo!("implement in Task 7")`).

- [ ] **Step 3: Implement SmartcoreRegressor::fit_and_predict**

Replace the `todo!()` in the `SmartcoreRegressor` impl:

```rust
impl Regressor for SmartcoreRegressor {
    fn fit_and_predict(
        &self,
        x_train: &Array2<f64>,
        y_train: &[f64],
        x_all: &Array2<f64>,
        seed: u64,
        config: &SerrfConfig,
    ) -> Result<Vec<f64>, SerrfError> {
        use smartcore::ensemble::random_forest_regressor::{
            RandomForestRegressor, RandomForestRegressorParameters,
        };
        use smartcore::linalg::basic::matrix::DenseMatrix;

        let params = RandomForestRegressorParameters {
            n_trees: config.n_trees,
            max_depth: config.max_depth.map(|d| d as u16),
            min_samples_leaf: config.min_samples_leaf,
            seed,
            ..RandomForestRegressorParameters::default()
        };

        let x_train_dm = to_dense_matrix(x_train);
        let x_all_dm = to_dense_matrix(x_all);
        let y_vec = y_train.to_vec();

        let model = RandomForestRegressor::fit(&x_train_dm, &y_vec, params)
            .map_err(|e| SerrfError::ModelFailed {
                compound_id: String::new(),
                reason: e.to_string(),
            })?;

        model.predict(&x_all_dm).map_err(|e| SerrfError::ModelFailed {
            compound_id: String::new(),
            reason: e.to_string(),
        })
    }
}

fn to_dense_matrix(arr: &Array2<f64>) -> smartcore::linalg::basic::matrix::DenseMatrix<f64> {
    use smartcore::linalg::basic::matrix::DenseMatrix;
    let (nrows, ncols) = arr.dim();
    // ndarray default layout is row-major (C order); collect row by row
    let flat: Vec<f64> = arr.rows().into_iter()
        .flat_map(|row| row.to_vec())
        .collect();
    DenseMatrix::from_row_slice(nrows, ncols, &flat)
}
```

- [ ] **Step 4: Run the test**

```bash
cargo test -p serrf-core smartcore_regressor_runs
```

Expected: PASS (may be slow — 10 trees on a 3-compound fixture is still fast).

- [ ] **Step 5: Run full test suite**

```bash
cargo test -p serrf-core
```

Expected: all tests PASS.

- [ ] **Step 6: Commit**

```bash
git add crates/serrf-core/src/algorithm.rs
git commit -m "feat(core): implement SmartcoreRegressor with ndarray->DenseMatrix conversion"
```

---

## Task 8: Synthetic data generator

**Files:**
- Create: `crates/serrf-testdata/src/synthetic.rs`

- [ ] **Step 1: Write the failing test**

Create `crates/serrf-testdata/src/synthetic.rs`:

```rust
use ndarray::Array2;
use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;
use serrf_core::model::{IntensityMatrix, SampleMeta, SampleType, SerrfInput};

/// Configuration for synthetic dataset generation.
pub struct SyntheticConfig {
    pub n_compounds: usize,
    pub n_qc: usize,
    pub n_validate: usize,
    pub n_samples: usize,
    pub n_batches: usize,
    pub batch_offset_magnitude: f64,
    pub injection_drift_magnitude: f64,
    pub noise_std: f64,
    pub biological_signal_std: f64,
    pub seed: u64,
}

impl Default for SyntheticConfig {
    fn default() -> Self {
        SyntheticConfig {
            n_compounds: 50,
            n_qc: 24,
            n_validate: 8,
            n_samples: 88, // total = n_qc + n_validate + n_samples = 120
            n_batches: 2,
            batch_offset_magnitude: 0.3,
            injection_drift_magnitude: 0.2,
            noise_std: 0.05,
            biological_signal_std: 0.5,
            seed: 42,
        }
    }
}

/// Generate a synthetic SerrfInput with known drift structure.
///
/// Each raw value is:
///   base_intensity * biological_effect * batch_effect * injection_drift * noise
///
/// QC samples have biological_effect = 1.0 (no biological variation).
/// Biological samples have compound-specific group effects.
pub fn generate_dataset(cfg: &SyntheticConfig) -> SerrfInput {
    todo!()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generate_has_correct_shape() {
        let cfg = SyntheticConfig::default();
        let total = cfg.n_qc + cfg.n_validate + cfg.n_samples;
        let input = generate_dataset(&cfg);
        assert_eq!(input.intensities.compound_ids.len(), cfg.n_compounds);
        assert_eq!(input.intensities.sample_ids.len(), total);
        assert_eq!(input.intensities.data.shape(), &[cfg.n_compounds, total]);
    }

    #[test]
    fn generate_has_correct_sample_type_counts() {
        let cfg = SyntheticConfig::default();
        let input = generate_dataset(&cfg);
        let n_qc = input.metadata.iter().filter(|m| m.sample_type == SampleType::Qc).count();
        let n_val = input.metadata.iter().filter(|m| m.sample_type == SampleType::Validate).count();
        let n_bio = input.metadata.iter().filter(|m| m.sample_type == SampleType::Sample).count();
        assert_eq!(n_qc, cfg.n_qc);
        assert_eq!(n_val, cfg.n_validate);
        assert_eq!(n_bio, cfg.n_samples);
    }

    #[test]
    fn generate_is_deterministic() {
        let cfg = SyntheticConfig::default();
        let a = generate_dataset(&cfg);
        let b = generate_dataset(&cfg);
        for i in 0..a.intensities.data.nrows() {
            for j in 0..a.intensities.data.ncols() {
                assert_eq!(a.intensities.data[[i, j]], b.intensities.data[[i, j]]);
            }
        }
    }

    #[test]
    fn generate_values_are_positive() {
        let cfg = SyntheticConfig::default();
        let input = generate_dataset(&cfg);
        for val in input.intensities.data.iter() {
            assert!(*val > 0.0, "got non-positive value: {val}");
        }
    }
}
```

- [ ] **Step 2: Run to confirm failure**

```bash
cargo test -p serrf-testdata synthetic
```

Expected: FAILED with "not yet implemented".

- [ ] **Step 3: Implement `generate_dataset`**

```rust
pub fn generate_dataset(cfg: &SyntheticConfig) -> SerrfInput {
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let total = cfg.n_qc + cfg.n_validate + cfg.n_samples;

    // Interleave QC, validate, and biological samples in injection order
    // Layout: sample types assigned in a round-robin-ish pattern for realism.
    // Simpler: QC every ~5 samples, then remaining are bio, then validate at end.
    let mut sample_ids = Vec::with_capacity(total);
    let mut sample_types = Vec::with_capacity(total);
    let mut batches = Vec::with_capacity(total);
    let mut injection_orders = Vec::with_capacity(total);

    let qc_interval = total / cfg.n_qc.max(1);
    let mut qc_placed = 0usize;
    let mut validate_placed = 0usize;
    let mut bio_placed = 0usize;

    for pos in 0..total {
        let is_qc = qc_placed < cfg.n_qc && (pos % qc_interval == 0 || pos + (cfg.n_qc - qc_placed) >= total - pos);
        let is_validate = !is_qc && validate_placed < cfg.n_validate && pos >= total - cfg.n_validate - (cfg.n_qc - qc_placed).max(0);

        let (stype, prefix) = if is_qc {
            qc_placed += 1;
            (SampleType::Qc, "qc")
        } else if is_validate {
            validate_placed += 1;
            (SampleType::Validate, "validate")
        } else {
            bio_placed += 1;
            (SampleType::Sample, "sample")
        };

        let batch = format!("batch_{}", (pos / (total / cfg.n_batches.max(1))).min(cfg.n_batches - 1) + 1);
        sample_ids.push(format!("{prefix}_{:04}", pos + 1));
        sample_types.push(stype);
        batches.push(batch);
        injection_orders.push((pos + 1) as u32);
    }

    // Per-compound base intensities (log-normal-ish: sample from exponential)
    let base_intensities: Vec<f64> = (0..cfg.n_compounds)
        .map(|_| 1000.0 * (1.0 + rng.random::<f64>() * 9.0))
        .collect();

    // Per-compound biological group effects for biological samples
    // Two groups: first half vs second half of biological samples
    let bio_effects: Vec<f64> = (0..cfg.n_compounds)
        .map(|_| 1.0 + rng.random_range(-cfg.biological_signal_std..cfg.biological_signal_std))
        .collect();

    // Per-batch offsets per compound
    let batch_effects: Vec<Vec<f64>> = (0..cfg.n_compounds)
        .map(|_| {
            (0..cfg.n_batches)
                .map(|_| 1.0 + rng.random_range(-cfg.batch_offset_magnitude..cfg.batch_offset_magnitude))
                .collect()
        })
        .collect();

    // Build intensity matrix
    let mut data = Array2::zeros((cfg.n_compounds, total));
    for j in 0..total {
        let batch_idx: usize = batches[j].trim_start_matches("batch_").parse::<usize>().unwrap_or(1) - 1;
        let inj_frac = j as f64 / total.max(1) as f64;
        let drift = 1.0 + cfg.injection_drift_magnitude * inj_frac;

        for i in 0..cfg.n_compounds {
            let bio = match sample_types[j] {
                SampleType::Qc | SampleType::Validate => 1.0,
                SampleType::Sample => bio_effects[i],
            };
            let batch = batch_effects[i][batch_idx.min(cfg.n_batches - 1)];
            let noise = 1.0 + rng.random_range(-cfg.noise_std..cfg.noise_std);
            data[[i, j]] = base_intensities[i] * bio * batch * drift * noise;
        }
    }

    let compound_ids = (0..cfg.n_compounds)
        .map(|i| format!("compound_{:04}", i + 1))
        .collect();

    let metadata: Vec<SampleMeta> = (0..total)
        .map(|j| SampleMeta {
            sample_id: sample_ids[j].clone(),
            sample_type: sample_types[j].clone(),
            batch: batches[j].clone(),
            injection_order: injection_orders[j],
        })
        .collect();

    SerrfInput {
        intensities: IntensityMatrix {
            compound_ids,
            sample_ids,
            data,
        },
        metadata,
    }
}
```

`SampleType` needs `Clone` and `PartialEq`. Add `#[derive(Debug, Clone, PartialEq)]` to it in `model.rs` — it already has this from Task 2.

- [ ] **Step 4: Run tests**

```bash
cargo test -p serrf-testdata synthetic
```

Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/serrf-testdata/src/synthetic.rs crates/serrf-testdata/src/lib.rs
git commit -m "feat(testdata): add synthetic dataset generator with drift and batch effects"
```

---

## Task 9: Synthetic drift integration test

**Files:**
- Create: `crates/serrf-testdata/tests/integration_test.rs`
- Create: `crates/serrf-testdata/tests/fixtures/synthetic_seed_42/expected_report_ranges.json`

- [ ] **Step 1: Write the integration test**

Create `crates/serrf-testdata/tests/integration_test.rs`:

```rust
use serrf_core::{normalize, SerrfConfig};
use serrf_testdata::{generate_dataset, SyntheticConfig};

fn default_synthetic_config() -> SyntheticConfig {
    SyntheticConfig {
        seed: 42,
        ..SyntheticConfig::default()
    }
}

fn default_serrf_config() -> SerrfConfig {
    SerrfConfig {
        n_trees: 100,
        random_seed: 42,
        qc_validation_fraction: 0.2,
        ..SerrfConfig::default()
    }
}

#[test]
fn synthetic_output_shape_matches_input() {
    let input = generate_dataset(&default_synthetic_config());
    let config = default_serrf_config();
    let out = normalize(&input, &config).unwrap();
    assert_eq!(
        out.intensities.data.shape(),
        input.intensities.data.shape()
    );
}

#[test]
fn synthetic_compounds_normalized_nonzero() {
    let input = generate_dataset(&default_synthetic_config());
    let config = default_serrf_config();
    let out = normalize(&input, &config).unwrap();
    assert!(
        out.report.compounds_normalized > 0,
        "no compounds were normalized"
    );
}

#[test]
fn synthetic_qc_rsd_improves() {
    let input = generate_dataset(&default_synthetic_config());
    let config = default_serrf_config();
    let out = normalize(&input, &config).unwrap();
    let before = out.report.median_qc_train_rsd_before.expect("no before RSD");
    let after = out.report.median_qc_train_rsd_after.expect("no after RSD");
    assert!(
        after < before,
        "QC RSD did not improve: before={before:.4}, after={after:.4}"
    );
}

#[test]
fn synthetic_qc_train_improvement_ratio_above_threshold() {
    let input = generate_dataset(&default_synthetic_config());
    let config = default_serrf_config();
    let out = normalize(&input, &config).unwrap();
    let ratio = out.report.qc_train_rsd_improvement_ratio
        .expect("improvement ratio missing");
    assert!(
        ratio > 1.2,
        "QC train RSD improvement ratio too low: {ratio:.3}"
    );
}

#[test]
fn synthetic_validate_improvement_ratio_above_threshold() {
    let input = generate_dataset(&default_synthetic_config());
    let config = default_serrf_config();
    let out = normalize(&input, &config).unwrap();
    if let Some(ratio) = out.report.qc_validate_rsd_improvement_ratio {
        assert!(
            ratio > 1.1,
            "QC validate RSD improvement ratio too low: {ratio:.3}"
        );
    }
    // If None, there are no validate samples — that's a generator issue, not an algorithm issue.
}
```

- [ ] **Step 2: Run to confirm tests pass**

```bash
cargo test -p serrf-testdata -- --nocapture
```

Expected: all tests PASS. If `qc_rsd_improves` fails, the generator or algorithm has a bug — do not lower thresholds, investigate the cause.

- [ ] **Step 3: Generate golden report ranges file**

Run this one-shot to print the report, then capture the values:

```bash
cargo test -p serrf-testdata synthetic_qc_rsd_improves -- --nocapture 2>&1
```

Then manually write `crates/serrf-testdata/tests/fixtures/synthetic_seed_42/expected_report_ranges.json` using the values observed:

```json
{
  "n_compounds": 50,
  "n_samples_total": 120,
  "median_qc_train_rsd_before_min": 0.05,
  "median_qc_train_rsd_before_max": 0.5,
  "median_qc_train_rsd_after_max": 0.15,
  "qc_train_rsd_improvement_ratio_min": 1.2,
  "qc_validate_rsd_improvement_ratio_min": 1.1
}
```

Adjust bounds to match the actual observed values with ±20% margin. The point is to catch regressions, not to pin exact values.

- [ ] **Step 4: Commit**

```bash
git add crates/serrf-testdata/tests/
git commit -m "test(testdata): add synthetic drift integration test with QC RSD assertions"
```

---

## Task 10: CLI - normalize command

**Files:**
- Create: `crates/serrf-cli/src/args.rs`
- Create: `crates/serrf-cli/src/commands/mod.rs`
- Create: `crates/serrf-cli/src/commands/normalize.rs`
- Create: `crates/serrf-cli/src/output.rs`
- Modify: `crates/serrf-cli/src/main.rs`

- [ ] **Step 1: Create `args.rs`**

```rust
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(name = "serrf", about = "SERRF metabolomics normalization")]
pub struct Args {
    #[command(subcommand)]
    pub command: Command,

    /// Verbosity: -v for info, -vv for debug
    #[arg(short, long, action = clap::ArgAction::Count, global = true)]
    pub verbose: u8,

    /// Suppress stderr summary
    #[arg(long, global = true)]
    pub quiet: bool,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Normalize an intensity matrix using SERRF
    Normalize(NormalizeArgs),
}

#[derive(clap::Args, Debug)]
pub struct NormalizeArgs {
    /// Path to intensity CSV (compounds as rows, samples as columns)
    #[arg(long)]
    pub intensities: PathBuf,

    /// Path to metadata CSV (sample_id, sample_type, batch, injection_order)
    #[arg(long)]
    pub metadata: PathBuf,

    /// Output path for normalized CSV
    #[arg(long)]
    pub output: PathBuf,

    /// Output path for JSON report
    #[arg(long)]
    pub report: PathBuf,

    /// Number of trees in each random forest
    #[arg(long, default_value = "500")]
    pub trees: usize,

    /// Maximum tree depth (omit for unlimited)
    #[arg(long)]
    pub max_depth: Option<usize>,

    /// Minimum samples per leaf node
    #[arg(long, default_value = "1")]
    pub min_samples_leaf: usize,

    /// Fraction of QC samples held out as validation (when no explicit validate samples)
    #[arg(long, default_value = "0.2")]
    pub qc_validation_fraction: f64,

    /// Random seed for reproducibility
    #[arg(long, default_value = "42")]
    pub seed: u64,

    /// Minimum fraction of QC samples that must be non-missing per compound
    #[arg(long, default_value = "0.6")]
    pub min_qc_non_missing_fraction: f64,

    /// Near-zero threshold for predictions and anchors
    #[arg(long, default_value = "1e-12")]
    pub epsilon: f64,

    /// Include other compound intensities as predictors (slower, opt-in)
    #[arg(long, default_value = "false")]
    pub use_correlated_compounds: bool,
}
```

- [ ] **Step 2: Create `output.rs`**

```rust
use serrf_core::SerrfReport;

pub fn print_summary(report: &SerrfReport) {
    eprintln!(
        "Normalized {}/{} compounds.",
        report.compounds_normalized, report.compounds_total
    );
    if let (Some(before), Some(after)) = (
        report.median_qc_train_rsd_before,
        report.median_qc_train_rsd_after,
    ) {
        let ratio = report.qc_train_rsd_improvement_ratio.unwrap_or(0.0);
        eprintln!(
            "Median QC train RSD: {:.4} -> {:.4}, improvement {:.2}x.",
            before, after, ratio
        );
    }
    if let (Some(before), Some(after)) = (
        report.median_qc_validate_rsd_before,
        report.median_qc_validate_rsd_after,
    ) {
        let ratio = report.qc_validate_rsd_improvement_ratio.unwrap_or(0.0);
        eprintln!(
            "Median QC validate RSD: {:.4} -> {:.4}, improvement {:.2}x.",
            before, after, ratio
        );
    }
}
```

- [ ] **Step 3: Create `commands/mod.rs` and `commands/normalize.rs`**

`crates/serrf-cli/src/commands/mod.rs`:

```rust
pub mod normalize;
```

`crates/serrf-cli/src/commands/normalize.rs`:

```rust
use std::fs::File;
use anyhow::{Context, Result};
use serrf_core::{load_input, normalize, write_intensities, SerrfConfig};
use crate::args::NormalizeArgs;
use crate::output::print_summary;

pub fn run(args: &NormalizeArgs, quiet: bool) -> Result<()> {
    let config = SerrfConfig {
        n_trees: args.trees,
        max_depth: args.max_depth,
        min_samples_leaf: args.min_samples_leaf,
        qc_validation_fraction: args.qc_validation_fraction,
        random_seed: args.seed,
        use_correlated_compounds: args.use_correlated_compounds,
        min_qc_non_missing_fraction: args.min_qc_non_missing_fraction,
        epsilon: args.epsilon,
        ..SerrfConfig::default()
    };

    let int_file = File::open(&args.intensities)
        .with_context(|| format!("opening intensities file {:?}", args.intensities))?;
    let meta_file = File::open(&args.metadata)
        .with_context(|| format!("opening metadata file {:?}", args.metadata))?;

    let input = load_input(int_file, meta_file)
        .with_context(|| "parsing input files")?;

    let output = normalize(&input, &config)
        .with_context(|| "running SERRF normalization")?;

    if output.report.compounds_normalized == 0 {
        anyhow::bail!(
            "no compounds were normalized — check input data and QC sample count"
        );
    }

    // Write normalized CSV
    let out_file = File::create(&args.output)
        .with_context(|| format!("creating output file {:?}", args.output))?;
    write_intensities(&output.intensities, out_file)
        .with_context(|| "writing normalized CSV")?;

    // Write JSON report
    let report_file = File::create(&args.report)
        .with_context(|| format!("creating report file {:?}", args.report))?;
    serde_json::to_writer_pretty(report_file, &output.report)
        .with_context(|| "writing JSON report")?;

    if !quiet {
        print_summary(&output.report);
        eprintln!(
            "Wrote {:?} and {:?}.",
            args.output, args.report
        );
    }

    Ok(())
}
```

- [ ] **Step 4: Rewrite `main.rs`**

```rust
mod args;
mod commands;
mod output;

use args::{Args, Command};
use clap::Parser;
use tracing_subscriber::{EnvFilter, fmt};

fn main() {
    let args = Args::parse();

    let filter = match args.verbose {
        0 => "warn",
        1 => "info",
        _ => "debug",
    };
    fmt()
        .with_env_filter(EnvFilter::new(filter))
        .with_writer(std::io::stderr)
        .init();

    let result = match &args.command {
        Command::Normalize(n_args) => commands::normalize::run(n_args, args.quiet),
    };

    if let Err(e) = result {
        eprintln!("Error: {e:#}");
        std::process::exit(1);
    }
}
```

- [ ] **Step 5: Build the CLI**

```bash
cargo build -p serrf-cli
```

Expected: compiles with no errors.

- [ ] **Step 6: Manual smoke run using tiny fixture**

First, create `examples/tiny/intensities.csv` and `examples/tiny/metadata.csv` (copy from `crates/serrf-core/tests/fixtures/tiny/`):

```bash
mkdir -p examples/tiny
cp crates/serrf-core/tests/fixtures/tiny/intensities.csv examples/tiny/
cp crates/serrf-core/tests/fixtures/tiny/metadata.csv examples/tiny/
```

Then run:

```bash
cargo run -p serrf-cli -- normalize \
  --intensities examples/tiny/intensities.csv \
  --metadata examples/tiny/metadata.csv \
  --output /tmp/normalized.csv \
  --report /tmp/report.json \
  --trees 10 \
  --seed 42
```

Expected: exits 0, prints summary to stderr, `/tmp/normalized.csv` and `/tmp/report.json` exist.

- [ ] **Step 7: Commit**

```bash
git add crates/serrf-cli/src/ examples/
git commit -m "feat(cli): add normalize command with all SerrfConfig flags"
```

---

## Task 11: CLI smoke tests

**Files:**
- Create: `crates/serrf-cli/tests/smoke_test.rs`

- [ ] **Step 1: Write the smoke tests**

```rust
use assert_cmd::Command;
use std::path::Path;

fn fixture(parts: &[&str]) -> std::path::PathBuf {
    // Use the tiny fixtures from serrf-core
    let mut p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent().unwrap()  // crates/
        .parent().unwrap()  // workspace root
        .join("crates/serrf-core/tests/fixtures");
    for part in parts {
        p = p.join(part);
    }
    p
}

fn tmp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("serrf_test_{name}"))
}

#[test]
fn normalize_tiny_fixture_exits_zero() {
    let out_csv = tmp("normalized.csv");
    let out_json = tmp("report.json");
    Command::cargo_bin("serrf")
        .unwrap()
        .args([
            "normalize",
            "--intensities", fixture(&["tiny", "intensities.csv"]).to_str().unwrap(),
            "--metadata",    fixture(&["tiny", "metadata.csv"]).to_str().unwrap(),
            "--output",      out_csv.to_str().unwrap(),
            "--report",      out_json.to_str().unwrap(),
            "--trees", "10",
            "--seed", "42",
            "--quiet",
        ])
        .assert()
        .success();
}

#[test]
fn normalized_csv_exists_after_run() {
    let out_csv = tmp("normalized2.csv");
    let out_json = tmp("report2.json");
    Command::cargo_bin("serrf")
        .unwrap()
        .args([
            "normalize",
            "--intensities", fixture(&["tiny", "intensities.csv"]).to_str().unwrap(),
            "--metadata",    fixture(&["tiny", "metadata.csv"]).to_str().unwrap(),
            "--output",      out_csv.to_str().unwrap(),
            "--report",      out_json.to_str().unwrap(),
            "--trees", "10",
            "--quiet",
        ])
        .assert()
        .success();
    assert!(out_csv.exists(), "normalized CSV not created");
    assert!(out_json.exists(), "report JSON not created");
}

#[test]
fn report_json_parses_as_serrf_report() {
    let out_csv = tmp("normalized3.csv");
    let out_json = tmp("report3.json");
    Command::cargo_bin("serrf")
        .unwrap()
        .args([
            "normalize",
            "--intensities", fixture(&["tiny", "intensities.csv"]).to_str().unwrap(),
            "--metadata",    fixture(&["tiny", "metadata.csv"]).to_str().unwrap(),
            "--output",      out_csv.to_str().unwrap(),
            "--report",      out_json.to_str().unwrap(),
            "--trees", "10",
            "--quiet",
        ])
        .assert()
        .success();

    let content = std::fs::read_to_string(&out_json).unwrap();
    let report: serrf_core::SerrfReport = serde_json::from_str(&content)
        .expect("report.json did not parse as SerrfReport");
    assert_eq!(report.compounds_total, 3);
    assert_eq!(report.samples_total, 6);
}

#[test]
fn invalid_metadata_exits_nonzero() {
    Command::cargo_bin("serrf")
        .unwrap()
        .args([
            "normalize",
            "--intensities", fixture(&["missing_metadata", "intensities.csv"]).to_str().unwrap(),
            "--metadata",    fixture(&["missing_metadata", "metadata.csv"]).to_str().unwrap(),
            "--output",      tmp("never.csv").to_str().unwrap(),
            "--report",      tmp("never.json").to_str().unwrap(),
            "--trees", "10",
        ])
        .assert()
        .failure();
}
```

- [ ] **Step 2: Run the tests**

```bash
cargo test -p serrf-cli
```

Expected: all four smoke tests PASS.

- [ ] **Step 3: Commit**

```bash
git add crates/serrf-cli/tests/smoke_test.rs
git commit -m "test(cli): add smoke tests for normalize command"
```

---

## Task 12: README

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write README.md**

```markdown
# serrf

Rust implementation of **SERRF**: Systematic Error Removal Using Random Forest.

SERRF is a QC-sample-based normalization algorithm for large-scale untargeted metabolomics and lipidomics data. It trains a random forest model per compound on quality-control samples to estimate systematic measurement drift, then applies a multiplicative correction to all samples.

> **This implementation is not yet scientifically validated against the original SERRF implementation. Use for experimentation until validated on known benchmark datasets.**

Reference implementations:
- Original R/Shiny: [SERRFweb](https://github.com/slfan2013/Shiny-SERRF)
- Python: [pySERRF](https://github.com/matteobolner/pyserrf)
- Paper: "Systematic Error Removal Using Random Forest for Normalizing Large-Scale Untargeted Lipidomics Data", Analytical Chemistry 2019.

---

## Input format

Two CSV files are required.

### intensities.csv

Rows are compounds, columns are samples. First column is compound ID. Empty cells are treated as missing (NaN). Invalid non-numeric cells are errors.

```csv
compound,sample_001,sample_002,qc_001
glucose,123.4,125.0,120.0
lactate,55.1,,54.9
```

### metadata.csv

One row per sample. Supported sample types: `qc`, `sample`, `validate`.

```csv
sample_id,sample_type,batch,injection_order
qc_001,qc,A,1
sample_001,sample,A,2
sample_002,sample,A,3
```

Every sample column in the intensity file must have a metadata row, and vice versa.

---

## CLI usage

```bash
serrf normalize \
  --intensities intensities.csv \
  --metadata metadata.csv \
  --output normalized.csv \
  --report report.json \
  --seed 42 \
  --trees 500
```

All flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--intensities` | required | Intensity matrix CSV |
| `--metadata` | required | Sample metadata CSV |
| `--output` | required | Normalized CSV output path |
| `--report` | required | JSON report output path |
| `--trees` | 500 | Number of RF trees per compound |
| `--max-depth` | unlimited | Maximum tree depth |
| `--min-samples-leaf` | 1 | Minimum samples per leaf |
| `--qc-validation-fraction` | 0.2 | Fraction of QC held out as validation (when no explicit validate samples) |
| `--seed` | 42 | Random seed |
| `--min-qc-non-missing-fraction` | 0.6 | Minimum fraction of non-missing QC values required per compound |
| `--epsilon` | 1e-12 | Near-zero threshold |
| `--use-correlated-compounds` | false | Include other compound intensities as predictors |
| `--quiet` | false | Suppress stderr summary |
| `-v` / `-vv` | | Verbose / debug logging |

---

## Algorithm

For each compound:

1. Select QC training samples with at least `min-qc-non-missing-fraction` non-missing values.
2. Build a feature matrix: injection order (normalized to [0,1]), batch index, and optionally other compound intensities.
3. Train a random forest regressor to predict the compound's intensity from those features.
4. Predict for all samples.
5. Apply multiplicative correction: `normalized = raw / prediction * anchor`, where `anchor = mean(predictions at QC training samples)`.

Compounds with too few QC values, invalid predictions, or invalid anchors are skipped and their raw values are copied unchanged to the output.

---

## Metrics

The report includes:

- `median_qc_train_rsd_before` / `after`: median relative standard deviation across QC training samples, before and after normalization.
- `median_qc_validate_rsd_before` / `after`: same for validation QC.
- `qc_train_rsd_improvement_ratio`: before/after ratio. Values above 1.0 indicate improvement.
- Per-compound `qc_train_rsd_before` / `after` and skip reasons.

---

## Warnings and skipped compounds

The report includes a `warnings` array. Compounds are skipped when:

- `insufficient_qc`: too few non-missing QC values.
- `invalid_anchor`: the mean RF prediction at QC training samples is near zero or non-finite.
- `model_training_failed` / `prediction_failed`: the RF model failed.

Skipped compounds have their raw values copied unchanged to the output.

---

## Limitations

- Batch encoding is integer-based. One-hot encoding would be more correct for large batch counts.
- No log-space normalization mode (planned).
- `use-correlated-compounds` is off by default; it increases runtime and can remove biological signal if biological variation correlates with injection order.
- Not validated against SERRFweb or pySERRF output numerically.

---

## Future work

- Log-space normalization (`--log-space`)
- One-hot batch encoding
- Python bindings via pyo3 (`serrf-py`)
- PCA report output
- MTBLS79 / pySERRF metric golden comparison
- Config file support (`--config serrf.toml`)
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: add README with algorithm overview, CLI usage, and limitations"
```

---

## Task 13: Final verification

- [ ] **Step 1: Run all tests across the workspace**

```bash
cargo test --workspace
```

Expected: all tests PASS. No compilation warnings for unused imports or dead code that indicate unfinished work.

- [ ] **Step 2: Check for unused dependencies and clean build**

```bash
cargo check --workspace
cargo clippy --workspace -- -D warnings
```

Fix any warnings that indicate real issues. Ignore style-only suggestions if they conflict with the plan.

- [ ] **Step 3: Run CLI end-to-end on tiny fixture and inspect output**

```bash
cargo run -p serrf-cli -- normalize \
  --intensities examples/tiny/intensities.csv \
  --metadata examples/tiny/metadata.csv \
  --output /tmp/final_normalized.csv \
  --report /tmp/final_report.json \
  --trees 50 \
  --seed 42

cat /tmp/final_report.json
```

Expected: report shows `compounds_normalized > 0` and some `qc_train_rsd_improvement_ratio`.

- [ ] **Step 4: Final commit**

```bash
git add -A
git status  # verify nothing unexpected is staged
git commit -m "chore: milestone 1 complete — SERRF core, CLI, tests, docs"
```

---

## Acceptance Criteria Checklist

- [ ] `cargo test --workspace` passes
- [ ] CLI normalizes tiny fixture (exit 0, CSV and JSON exist, report parses)
- [ ] Synthetic drift test shows `qc_train_rsd_improvement_ratio > 1.2`
- [ ] `SerrfReport` includes aggregate and per-compound metrics
- [ ] Warnings and skip reasons are typed enums serialized as snake_case
- [ ] README documents input format, algorithm, and limitations with scientific validation disclaimer
