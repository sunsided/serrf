//! SERRF normalization for metabolomics data.
//!
//! This crate implements **Systematic Error Removal using Random Forests (SERRF)**, a
//! method for correcting measurement drift and batch effects in untargeted metabolomics
//! LC-MS datasets. A random forest is trained per compound on quality-control (QC) samples
//! to model the relationship between systematic error and injection order, batch, and
//! (optionally) correlated compounds. The learned model is then applied to all samples to
//! remove the predicted drift component while preserving biological signal.
//!
//! # Quick start
//!
//! ```no_run
//! use serrf::{load_input, normalize, SerrfConfig};
//! use std::fs::File;
//!
//! let input = load_input(
//!     File::open("intensities.csv")?,
//!     File::open("metadata.csv")?,
//! )?;
//!
//! let output = normalize(&input, &SerrfConfig::default())?;
//!
//! println!(
//!     "Normalized {}/{} compounds. Median QC RSD: {:.3} -> {:.3}",
//!     output.report.compounds_normalized,
//!     output.report.compounds_total,
//!     output.report.median_qc_train_rsd_before.unwrap_or(f64::NAN),
//!     output.report.median_qc_train_rsd_after.unwrap_or(f64::NAN),
//! );
//! # Ok::<_, serrf::SerrfError>(())
//! ```
//!
//! # Input format
//!
//! **Intensity CSV** - first column is compound ID; remaining columns are sample IDs.
//! Missing values are empty cells (stored as `NaN` internally).
//!
//! **Metadata CSV** - required columns: `sample_id`, `sample_type` (`qc`, `sample`, or
//! `validate`), `batch`, `injection_order`. Sample IDs must match intensity columns exactly.
//!
//! # Configuration
//!
//! [`SerrfConfig`] controls all tunable parameters. The defaults are reasonable starting
//! points; the most impactful options are:
//!
//! | Field | Effect |
//! |-------|--------|
//! | `n_trees` | Forest size; more trees = more stable, slower |
//! | `log_space` | Train on log-transformed intensities; recommended for log-normal data |
//! | `use_correlated_compounds` | Add other compound intensities as features; increases runtime |
//! | `qc_validation_fraction` | Fraction of QC samples held out to measure normalization quality |
//!
//! # Output
//!
//! [`normalize`] returns a [`SerrfOutput`] containing:
//! - `intensities` - normalized intensity matrix (same shape as input; skipped compounds carry raw values)
//! - `report` - [`SerrfReport`] with per-compound statistics, RSD improvement ratios, and any warnings

pub(crate) mod algorithm;
pub(crate) mod error;
pub(crate) mod io;
pub(crate) mod metrics;
pub(crate) mod model;

pub use algorithm::{normalize, normalize_with_callback};
pub use error::SerrfError;
pub use io::{load_input, parse_intensities, parse_metadata, write_intensities};
pub use metrics::{improvement_ratio, median, rsd};
pub use model::{
    CompoundReport, IntensityMatrix, SampleMeta, SampleType, SerrfConfig, SerrfInput, SerrfOutput,
    SerrfReport, SerrfWarning, SkipReason,
};
