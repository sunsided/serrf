//! Synthetic metabolomics dataset generation for testing SERRF normalization.
//!
//! This crate provides [`generate_dataset`] and [`SyntheticConfig`] for producing
//! [`serrf::SerrfInput`] values with a known, parameterized drift structure. Use
//! it in tests to verify that a normalization run measurably improves QC RSD.
//!
//! # Example
//!
//! ```rust
//! use serrf::{normalize, SerrfConfig};
//! use serrf_testdata::{generate_dataset, SyntheticConfig};
//!
//! let input = generate_dataset(&SyntheticConfig::default());
//! let config = SerrfConfig { n_trees: 50, ..SerrfConfig::default() };
//! let output = normalize(&input, &config).unwrap();
//!
//! let before = output.report.median_qc_train_rsd_before.unwrap();
//! let after  = output.report.median_qc_train_rsd_after.unwrap();
//! assert!(after < before, "normalization should reduce QC RSD");
//! ```

pub mod synthetic;
pub use synthetic::{generate_dataset, SyntheticConfig};
