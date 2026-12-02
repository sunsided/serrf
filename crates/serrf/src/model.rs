//! Core data types for SERRF input, output, configuration, and reporting.

use ndarray::Array2;
use serde::{Deserialize, Serialize};

/// Intensity matrix with compound and sample identifiers.
///
/// Shape of `data` is `[n_compounds, n_samples]`. Missing values are represented as `NaN`.
#[derive(Debug, Clone)]
pub struct IntensityMatrix {
    /// Compound identifiers, one per row of `data`.
    pub compound_ids: Vec<String>,
    /// Sample identifiers, one per column of `data`.
    pub sample_ids: Vec<String>,
    /// Raw or normalized intensity values. Shape: `[n_compounds, n_samples]`. `NaN` = missing.
    pub data: Array2<f64>,
}

/// Classification of a sample's role in the experiment.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum SampleType {
    /// Quality control sample used to model and correct measurement drift.
    Qc,
    /// Biological study sample to be normalized.
    Sample,
    /// Held-out QC sample used to evaluate normalization quality.
    Validate,
}

/// Per-sample metadata required for normalization.
#[derive(Debug, Clone)]
pub struct SampleMeta {
    /// Unique identifier matching a column in the intensity matrix.
    pub sample_id: String,
    /// Role of this sample in the experiment.
    pub sample_type: SampleType,
    /// Batch label. Samples sharing a label are treated as one batch.
    pub batch: String,
    /// Injection order (1-based). Used to model time-dependent drift.
    pub injection_order: u32,
}

/// Combined intensity matrix and sample metadata.
///
/// Invariant: `intensities.sample_ids[i] == metadata[i].sample_id` for all `i`.
#[derive(Debug, Clone)]
pub struct SerrfInput {
    /// Intensity matrix (compounds × samples).
    pub intensities: IntensityMatrix,
    /// One entry per sample column, in the same order.
    pub metadata: Vec<SampleMeta>,
}

impl SerrfInput {
    /// Returns the metadata for the sample at the given column index.
    pub fn metadata_at(&self, sample_index: usize) -> &SampleMeta {
        &self.metadata[sample_index]
    }
}

/// Normalized intensities and a summary report produced by [`normalize`](crate::normalize).
#[derive(Debug, Clone)]
pub struct SerrfOutput {
    /// Normalized intensity matrix. Skipped compounds carry their raw values unchanged.
    pub intensities: IntensityMatrix,
    /// Per-compound statistics and any warnings generated during normalization.
    pub report: SerrfReport,
}

/// Algorithm configuration passed to [`normalize`](crate::normalize).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SerrfConfig {
    /// Number of trees in each per-compound random forest. Higher values improve stability at the
    /// cost of runtime.
    pub n_trees: usize,
    /// Maximum depth of each tree. `None` grows trees until leaves are pure.
    pub max_depth: Option<u16>,
    /// Minimum number of samples required to be in a leaf node.
    pub min_samples_leaf: usize,
    /// Fraction of QC samples held out as a validation set when no explicit `Validate` samples
    /// exist in the input.
    pub qc_validation_fraction: f64,
    /// Random seed for reproducibility (tree building and QC split).
    pub random_seed: u64,
    /// When `true`, other compound intensities are added as predictors. Increases runtime
    /// significantly and may remove biological signal if it correlates with injection order.
    pub use_correlated_compounds: bool,
    /// Minimum fraction of QC training values that must be non-missing for a compound to be
    /// normalised. Compounds below this threshold are skipped.
    pub min_qc_non_missing_fraction: f64,
    /// Minimum number of QC training samples required. Returns an error if the input has fewer.
    pub min_qc_train_samples: usize,
    /// Minimum number of QC validation samples required to report validation metrics.
    pub min_qc_validate_samples: usize,
    /// Values whose absolute magnitude is below this threshold are treated as zero.
    pub epsilon: f64,
    /// When `true`, the random forest is trained on log-transformed intensities and predictions
    /// are back-transformed before applying the correction. Recommended for log-normal data.
    pub log_space: bool,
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
            log_space: false,
        }
    }
}

/// Summary statistics produced by a normalization run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SerrfReport {
    /// Total number of compounds in the input.
    pub compounds_total: usize,
    /// Number of compounds that were successfully normalized.
    pub compounds_normalized: usize,
    /// Number of compounds that were skipped (see `warnings`).
    pub compounds_skipped: usize,
    /// Total number of samples in the input.
    pub samples_total: usize,
    /// Number of QC samples used for training.
    pub qc_train_samples: usize,
    /// Number of QC (or explicit validate) samples used for validation.
    pub qc_validate_samples: usize,
    /// `true` when the validation split was skipped due to too few QC samples.
    pub validation_split_skipped: bool,

    /// Median QC training RSD across all normalized compounds, before normalization.
    pub median_qc_train_rsd_before: Option<f64>,
    /// Median QC training RSD across all normalized compounds, after normalization.
    pub median_qc_train_rsd_after: Option<f64>,
    /// Median QC validation RSD across all normalized compounds, before normalization.
    pub median_qc_validate_rsd_before: Option<f64>,
    /// Median QC validation RSD across all normalized compounds, after normalization.
    pub median_qc_validate_rsd_after: Option<f64>,
    /// `median_qc_train_rsd_before / after`. Values above 1.0 indicate improvement.
    pub qc_train_rsd_improvement_ratio: Option<f64>,
    /// `median_qc_validate_rsd_before / after`. Values above 1.0 indicate improvement.
    pub qc_validate_rsd_improvement_ratio: Option<f64>,

    /// Per-compound reports in the same order as the input intensity matrix.
    pub compounds: Vec<CompoundReport>,
    /// Warnings generated during normalization (skipped compounds, invalid predictions, etc.).
    pub warnings: Vec<SerrfWarning>,
}

/// Per-compound normalization outcome and quality metrics.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompoundReport {
    /// Compound identifier.
    pub compound_id: String,
    /// Whether this compound was normalized. `false` means raw values were copied unchanged.
    pub normalized: bool,
    /// Reason the compound was skipped, if `normalized` is `false`.
    pub skip_reason: Option<SkipReason>,

    /// QC training RSD before normalization.
    pub qc_train_rsd_before: Option<f64>,
    /// QC training RSD after normalization.
    pub qc_train_rsd_after: Option<f64>,
    /// QC validation RSD before normalization.
    pub qc_validate_rsd_before: Option<f64>,
    /// QC validation RSD after normalization.
    pub qc_validate_rsd_after: Option<f64>,

    /// Number of non-missing QC training values used to train the model.
    pub valid_qc_train_values: usize,
    /// Number of samples where the RF prediction was invalid (set to `NaN` in output).
    pub invalid_prediction_count: usize,
}

/// Reason a compound was not normalized.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SkipReason {
    /// Too few non-missing QC values to train a reliable model.
    InsufficientQc,
    /// The mean RF prediction at QC training samples was near zero or non-finite.
    InvalidAnchor,
    /// The random forest model could not be trained.
    ModelTrainingFailed,
    /// The random forest model could not produce predictions.
    PredictionFailed,
}

/// A warning emitted during normalization.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum SerrfWarning {
    /// A compound was skipped and its raw values were copied unchanged to the output.
    CompoundSkipped {
        compound_id: String,
        reason: SkipReason,
        /// Backend message for model failures. `None` for the other reasons.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    /// A single-sample RF prediction was invalid; that sample's value was set to `NaN`.
    InvalidPrediction {
        compound_id: String,
        sample_id: String,
    },
    /// A validation split was requested, but there were too few QC samples to make one.
    ValidationSplitSkipped { n_qc: usize },
    /// The RF anchor (mean prediction at QC training samples) was invalid.
    InvalidAnchor { compound_id: String },
}
