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
