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
