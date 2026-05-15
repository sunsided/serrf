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
    /// If true, train RF on log-transformed intensities and back-transform predictions.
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
