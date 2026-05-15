//! Error type returned by all fallible public functions.

/// Errors that can be produced by serrf operations.
#[derive(thiserror::Error, Debug)]
pub enum SerrfError {
    /// An underlying I/O error occurred while reading or writing files.
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    /// A CSV parsing or serialization error occurred.
    #[error("CSV error: {0}")]
    Csv(#[from] csv::Error),

    /// The intensity matrix contains a sample ID that has no matching metadata row.
    #[error("missing metadata for sample '{sample_id}'")]
    MissingMetadata { sample_id: String },

    /// The metadata file references a sample ID that does not appear in the intensity matrix.
    #[error("metadata references unknown sample '{sample_id}'")]
    UnknownMetadataSample { sample_id: String },

    /// The same sample ID appears more than once in a file.
    #[error("duplicate sample ID '{sample_id}'")]
    DuplicateSampleId { sample_id: String },

    /// The same compound ID appears more than once in the intensity file.
    #[error("duplicate compound ID '{compound_id}'")]
    DuplicateCompoundId { compound_id: String },

    /// A `sample_type` field could not be mapped to a known [`crate::SampleType`] variant.
    #[error("unknown sample type '{value}'")]
    UnknownSampleType { value: String },

    /// A cell in the intensity matrix could not be parsed as a floating-point number.
    #[error("invalid numeric value '{value}' at compound '{compound}', sample '{sample}'")]
    InvalidNumeric {
        compound: String,
        sample: String,
        value: String,
    },

    /// The input contains fewer QC samples than [`crate::SerrfConfig::min_qc_train_samples`] requires.
    #[error("not enough QC samples: got {got}, need at least {need}")]
    InsufficientQcSamples { got: usize, need: usize },

    /// The random forest model failed to train or predict for the named compound.
    #[error("model training or prediction failed for compound '{compound_id}': {reason}")]
    ModelFailed { compound_id: String, reason: String },

    /// An unexpected internal invariant was violated.
    #[error("internal error: {0}")]
    Internal(String),
}
