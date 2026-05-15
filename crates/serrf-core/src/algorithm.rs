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
