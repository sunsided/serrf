# SERRF Rust Design

## 1. Goal

Build a Rust implementation of **SERRF**: **Systematic Error Removal using Random Forest**.

SERRF is a QC-sample-based normalization algorithm for large-scale untargeted metabolomics / lipidomics data. It learns systematic measurement drift from quality-control samples and applies a multiplicative correction to biological study samples.

The first milestone is not full scientific parity with the original R/Python implementations. The first milestone is:

- parse CSV input
- run deterministic per-compound random forest normalization
- improve QC RSD on synthetic drift data
- expose a CLI
- emit structured reports
- document assumptions and limitations

Reference implementations to compare against later:

- Original R/Shiny implementation: SERRF / SERRFweb
- Python implementation: pySERRF

No exact numerical parity is required in milestone 1.

---

## 2. Workspace layout

```text
serrf/
  Cargo.toml                 <- workspace manifest (convert existing single-crate Cargo.toml)
  crates/
    serrf-core/
    serrf-cli/
    serrf-testdata/
  examples/                  <- example CSVs for README
  docs/
```

### `serrf-core`

```text
serrf-core/src/
  lib.rs
  model.rs       <- data types: IntensityMatrix, SampleMeta, SerrfConfig, SerrfOutput
  io.rs          <- CSV parsing and writing, validation
  algorithm.rs   <- per-compound normalization loop
  metrics.rs     <- RSD, median, improvement ratio
  error.rs       <- thiserror error types
```

Owns: data model, CSV parsing helpers, validation, normalization algorithm, metrics, report types, errors. No CLI deps.

### `serrf-cli`

```text
serrf-cli/src/
  main.rs
  args.rs
  commands/
    mod.rs
    normalize.rs
  output.rs
```

Owns: CLI args, command dispatch, logging, file I/O, human-readable summary output.

### `serrf-testdata`

```text
serrf-testdata/src/
  lib.rs
  synthetic.rs   <- SyntheticConfig, generate_dataset()
  fixtures.rs    <- bundled Shiny-SERRF example fixture (future)
serrf-testdata/tests/fixtures/
  synthetic_seed_42/
    expected_report_ranges.json
```

Owns: synthetic data generation, reusable test fixtures, optional real-dataset converters later.

### Dependency graph

```
serrf-cli -> serrf-core
serrf-testdata -> serrf-core
serrf-core -> smartcore, ndarray, csv, thiserror, serde
```

`serrf-testdata` is a dev/test dependency only. Production CLI builds do not pull in fixture generation.

---

## 3. Input data model

### Intensities CSV

```csv
compound,sample_001,sample_002,sample_003
glucose,123.4,125.0,130.2
unknown_001,55.1,,60.0
```

Rules:

- first column is compound ID
- remaining columns are sample IDs
- empty cells become `NaN`
- invalid numeric cells are errors
- compound order must be preserved
- sample column order must be preserved
- duplicate compound IDs are errors
- duplicate sample IDs are errors

### Metadata CSV

```csv
sample_id,sample_type,batch,injection_order
sample_001,qc,A,1
sample_002,sample,A,2
sample_003,validate,A,3
```

Rules:

- `sample_id` required
- `sample_type` required: `qc`, `sample`, `validate`
- `batch` required (opaque label, encoded to integer index internally)
- `injection_order` required and numeric
- every intensity sample column must have metadata
- every metadata sample must exist in the intensity matrix
- unknown sample types are errors

---

## 4. Core types and configuration

### IntensityMatrix

```rust
pub struct IntensityMatrix {
    pub compound_ids: Vec<String>,
    pub sample_ids: Vec<String>,
    pub data: ndarray::Array2<f64>,  // shape: [n_compounds, n_samples], NaN = missing
}
```

Missing values: `f64::NAN` throughout. No `Option<f64>` wrapping - keeps ndarray slices clean for RF feature construction. All metric functions filter NaN explicitly.

### SampleMeta

```rust
pub enum SampleType { Qc, Sample, Validate }

pub struct SampleMeta {
    pub sample_id: String,
    pub sample_type: SampleType,
    pub batch: String,          // opaque label; encoded to integer index at algorithm time
    pub injection_order: u32,
}
```

### SerrfInput / SerrfOutput

```rust
pub struct SerrfInput {
    pub intensities: IntensityMatrix,
    pub metadata: Vec<SampleMeta>,  // ordered to match sample_ids
}

pub struct SerrfOutput {
    pub intensities: IntensityMatrix,    // normalized; skipped compounds carry raw values unchanged
    pub report: SerrfReport,
}
// Skipped compound IDs are in report.compounds where normalized == false.
// No separate skipped_compounds field to avoid duplication.
```

### SerrfConfig

```rust
pub struct SerrfConfig {
    pub n_trees: usize,
    pub max_depth: Option<usize>,
    pub min_samples_leaf: usize,
    pub qc_validation_fraction: f64,
    pub random_seed: u64,
    pub use_correlated_compounds: bool,
    pub min_qc_non_missing_fraction: f64,
    pub min_qc_train_samples: usize,
    pub min_qc_validate_samples: usize,
    pub epsilon: f64,
}
```

Defaults:

```rust
SerrfConfig {
    n_trees: 500,
    max_depth: None,
    min_samples_leaf: 1,
    qc_validation_fraction: 0.2,
    random_seed: 42,
    use_correlated_compounds: false,  // opt-in; batch+order correction first
    min_qc_non_missing_fraction: 0.6,
    min_qc_train_samples: 5,
    min_qc_validate_samples: 3,
    epsilon: 1e-12,
}
```

Future (not milestone 1): `pub log_space: bool`

---

## 5. QC train/validation split

**Input validation (before any algorithm):** if `n_qc < min_qc_train_samples`, return a hard validation error. Too few QC samples to train any compound.

If explicit `validate` samples exist, use them as validation. All QC samples remain training QC. The split guard below does not apply.

If no `validate` samples exist and `qc_validation_fraction > 0`:

1. Shuffle QC sample indices with `random_seed` (seeded shuffle, not first/last N%).
2. Take the final `floor(n_qc * qc_validation_fraction)` indices from the shuffled list as validation QC.

The split is computed once globally before the per-compound normalization loop. All compounds use the same QC train/validate partition.

Guard (applies only to synthetic splits): if `n_qc < min_qc_train_samples + min_qc_validate_samples`:

- use all QC for training
- set `validation_split_skipped = true` in report
- emit `SerrfWarning::ValidationSplitSkipped { n_qc }`

Bias note: never split by taking the first or last chunk in injection order. That biases validation toward early or late drift in chronologically ordered QC runs.

---

## 6. Algorithm

### Regressor abstraction

Internal trait for testability. Visibility: `pub(crate)`. Test fakes live in `#[cfg(test)]` modules inside `algorithm.rs`.

```rust
pub(crate) trait Regressor {
    fn fit(
        x: &Array2<f64>,
        y: &[f64],
        seed: u64,
        config: &SerrfConfig,
    ) -> Result<Self>
    where
        Self: Sized;

    fn predict(&self, x: &Array2<f64>) -> Result<Vec<f64>>;
}
```

Production: `SmartcoreRegressor` wrapping `smartcore::ensemble::random_forest_regressor::RandomForestRegressor`. All conversion between `ndarray::Array2<f64>` and smartcore's `DenseMatrix` stays inside `SmartcoreRegressor::fit` and `SmartcoreRegressor::predict`. Smartcore types do not leak into the trait or caller code.

Test fakes: `ConstantRegressor(value)`, `NanRegressor`, `SelectiveNanRegressor`, `FailingRegressor`.

### Feature construction

For compound `i`, features per sample `j`:

```
features[j] = [
  injection_order_norm[j],           // scaled to [0, 1] across all samples
  batch_index[j],                    // integer encoding as f64
  intensity[k, j] for k != i         // only if use_correlated_compounds = true
]
```

Correlated compound feature rules:

- ascending compound index (deterministic order)
- exclude current compound `i`
- only include compounds passing `min_qc_non_missing_fraction`

Batch encoding: integer index as `f64` for milestone 1. One-hot encoding is future work; document the limitation.

### Missing feature imputation

Per feature column:

1. Compute median from QC training rows only.
2. Fill NaN feature values with that median.
3. If no finite median exists, use `0.0`.

### Per-compound normalization loop

```
For each compound i (0..n_compounds):

1.  Select QC training sample indices.
2.  Collect target values: intensity[i, qc_train].
3.  Drop NaN targets. Count valid_qc_train_values.
4.  Compute required_valid_qc = ceil(min_qc_non_missing_fraction * n_qc_train as f64) as usize.
    If valid_qc_train_values < required_valid_qc:
        copy raw compound unchanged
        mark skipped: SkipReason::InsufficientQc
        continue

5.  Build X_qc from QC training rows (features for QC samples only).
6.  Impute NaN features in X_qc using per-feature QC-training median.
7.  Train Regressor:
        seed = config.random_seed + compound_index as u64
        on failure: skip compound, SkipReason::ModelTrainingFailed

8.  Build X_all from all sample rows.
9.  Impute NaN features in X_all using same per-feature QC-training medians.
10. Predict y_hat = regressor.predict(X_all)
        on failure: skip compound, SkipReason::PredictionFailed

11. anchor = mean(y_hat[qc_train_indices])
12. If anchor is non-finite or abs(anchor) < epsilon:
        copy raw compound unchanged
        mark skipped: SkipReason::InvalidAnchor
        emit SerrfWarning::InvalidAnchor
        continue

13. For each sample s:
        if raw[i, s].is_nan():
            normalized[i, s] = NaN
        else if !y_hat[s].is_finite() || y_hat[s].abs() < epsilon:
            normalized[i, s] = NaN
            emit SerrfWarning::InvalidPrediction { compound_id, sample_id }
        else:
            normalized[i, s] = raw[i, s] / y_hat[s] * anchor
```

### Correction formula

```
normalized[i, s] = raw[i, s] / y_hat[s] * anchor

where anchor = mean(y_hat[qc_train_indices])
```

Rationale: multiplicative correction. RF predicts expected technical intensity at sample `s`. Dividing by that prediction removes the drift. Multiplying by the QC training anchor preserves the original intensity scale. Validation QC is not used for the anchor to avoid leakage.

---

## 7. Metrics

### RSD

```
rsd(values) = sample_stddev(finite_values) / abs(mean(finite_values))
```

`sample_stddev` uses `n - 1` (Bessel's correction). For `n = 2` this matters.

Return `None` when:

- fewer than 2 finite values
- mean is non-finite
- `abs(mean) < epsilon`

Use `abs(mean)` in denominator so negative transformed values do not produce signed RSDs.

### Median

Ignores non-finite values. Returns `None` when no finite values exist.

### Improvement ratio

```
improvement_ratio = rsd_before / rsd_after
```

Interpretation: `> 1.0` improved, `= 1.0` unchanged, `< 1.0` worse.

Returns `None` when either side is missing, non-finite, or `abs(after) < epsilon`.

---

## 8. Report model

```rust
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

pub enum SkipReason {
    InsufficientQc,
    InvalidAnchor,
    ModelTrainingFailed,
    PredictionFailed,
}
// serialize as snake_case

pub enum SerrfWarning {
    CompoundSkipped { compound_id: String, reason: SkipReason },
    InvalidPrediction { compound_id: String, sample_id: String },
    ValidationSplitSkipped { n_qc: usize },
    InvalidAnchor { compound_id: String },  // non-finite or abs < epsilon
}
```

Warnings accumulate during the normalization loop. They do not panic or fail the run.

---

## 9. CLI

### Command

```bash
serrf normalize \
  --intensities <PATH> \
  --metadata <PATH> \
  --output <PATH> \
  --report <PATH>
```

### Flags

All `SerrfConfig` fields exposed:

```
--trees
--max-depth
--min-samples-leaf
--qc-validation-fraction
--seed
--min-qc-non-missing-fraction
--epsilon
--use-correlated-compounds      (flag, no value)
```

Plus:

```
--quiet
-v
-vv
```

### Output

Normalized CSV:

- same shape as input
- same compound row order
- same sample column order
- NaN written as empty cell (not the string "NaN")
- finite `f64` values use Rust default `Display` formatting; stable decimal formatting can be added later if golden CSV tests require it

Report JSON: pretty-printed `SerrfReport`.

Default stderr summary (suppressed with `--quiet`):

```
Normalized 48/50 compounds.
Median QC train RSD: 0.24 -> 0.08, improvement 3.00x.
Median QC validate RSD: 0.26 -> 0.11, improvement 2.36x.
Wrote normalized.csv and report.json.
```

### Logging levels

```
--quiet   no summary
default   summary only
-v        info
-vv       debug
```

### Exit codes

```
0   success
1   input / config / algorithm error
2   CLI argument error (clap)
```

Hard error: `compounds_normalized == 0`. The run technically completed but the output is unusable.

### Future: config file

Not milestone 1. Future shape: `serrf normalize --config serrf.toml`.

---

## 10. Testing strategy

Agent test order: metrics -> parser -> synthetic generator -> synthetic normalization -> CLI smoke.

### Layer 1: pure metric tests (serrf-core, unit)

```
rsd([10, 10, 10]) == 0.0
rsd([10, 20, 30]) > 0.0
rsd([NaN, 10, 10]) == 0.0
rsd([NaN, 10]) == None
rsd([0, 0, 0]) == None
rsd([-10, -10, -10]) == 0.0

median([]) == None
median([1]) == Some(1.0)
median([1, 3]) == Some(2.0)
median([3, 1, 2]) == Some(2.0)
median([NaN, 1, 2]) == Some(1.5)
```

### Layer 2: parser / validation tests (serrf-core, unit, hand-written fixtures)

```
valid input parses correctly
missing metadata for a sample column -> error
metadata references unknown sample -> error
duplicate sample ID -> error
duplicate compound ID -> error
unknown sample type -> error
empty cell -> NaN
invalid numeric cell -> error
```

### Layer 3: algorithm edge-case tests (serrf-core, unit, fake regressors)

```
compound with too few non-missing QC values -> skipped, SkipReason::InsufficientQc
raw NaN preserved in output
invalid anchor (ConstantRegressor(0.0)) -> skipped, SkipReason::InvalidAnchor
NanRegressor returning all NaN -> anchor invalid -> skipped, SkipReason::InvalidAnchor
SelectiveNanRegressor returning NaN for one non-QC sample -> NaN in output + InvalidPrediction warning, not panic
split guard fires when too few QC samples -> validation_split_skipped = true
validation split works when enough QC samples exist
correlated feature order is deterministic (ascending compound index)
```

### Layer 4: synthetic drift integration test (serrf-testdata, integration)

Generate deterministic dataset:

```
n_compounds = 50
n_samples = 120
n_qc = 24
n_validate = 8
n_batches = 2
seed = 42

raw[i, s] = base_intensity[i]
          * biological_effect[i, s]  (1.0 for QC samples)
          * batch_effect[batch[s]]
          * injection_drift[injection_order[s]]
          * noise[i, s]
```

Assertions (loose thresholds - RF is noisy):

```
output shape == input shape
compounds_normalized > 0
median_qc_train_rsd_after < median_qc_train_rsd_before
qc_train_rsd_improvement_ratio > 1.2
qc_validate_rsd_improvement_ratio > 1.1
```

### Layer 5: CLI smoke tests (serrf-cli, integration, assert_cmd)

```
valid tiny fixture: exit 0
normalized.csv exists
report.json exists
report.json parses as SerrfReport
compounds_total matches fixture
samples_total matches fixture
invalid metadata: exit non-zero
```

### Fixture layout

```
serrf-core/tests/fixtures/
  tiny/
    intensities.csv
    metadata.csv
  missing_metadata/
    intensities.csv
    metadata.csv

serrf-testdata/tests/fixtures/
  synthetic_seed_42/
    expected_report_ranges.json
```

---

## 11. Dependencies

### serrf-core

```toml
[dependencies]
smartcore = "..."
ndarray = "..."
csv = "..."
thiserror = "..."
serde = { version = "...", features = ["derive"] }
rand = "..."

[dev-dependencies]
serde_json = "..."   # only needed if core tests use JSON fixtures
```

### serrf-testdata

```toml
[dependencies]
serrf-core = { path = "../serrf-core" }
rand = "..."
ndarray = "..."
```

### serrf-cli

```toml
[dependencies]
serrf-core = { path = "../serrf-core" }
clap = { version = "...", features = ["derive"] }
tracing = "..."
tracing-subscriber = "..."
serde_json = "..."
anyhow = "..."

[dev-dependencies]
serrf-testdata = { path = "../serrf-testdata" }
assert_cmd = "..."
```

---

## 12. Documentation

README sections to include:

- What is SERRF?
- Input format with examples
- CLI usage
- Algorithm overview
- Metrics explained
- Warnings and skipped compounds
- Limitations
- Comparison to SERRFweb / pySERRF
- Scientific validation status

Required disclaimer:

```
This implementation is not yet scientifically validated against the original SERRF
implementation. Use for experimentation until validated on known benchmark datasets.
```

Future work (not milestone 1):

- log-space normalization mode (`SerrfConfig::log_space`)
- one-hot batch encoding (currently integer-encoded as f64)
- real dataset converter (MTBLS79, pySERRF fixture format)
- PCA report output
- Python bindings via pyo3
- metric golden comparisons against pySERRF output
- config file support (`--config serrf.toml`)

---

## 13. First milestone acceptance criteria

The milestone is complete when:

```
cargo test passes
CLI normalizes tiny fixture (exit 0, output files exist, report parses)
synthetic drift test shows QC RSD improvement (ratio > 1.2)
SerrfReport includes aggregate and per-compound metrics
warnings and skips are structured (typed enum, not raw strings)
README documents input format, algorithm, and limitations
```

Do not chase real-world dataset performance in milestone 1. That belongs in a separate validation milestone after synthetic tests pass.
