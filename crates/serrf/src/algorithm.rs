//! Per-compound random-forest normalization.
//!
//! Public entry points are [`normalize`] and [`normalize_with_callback`].
//! Both delegate to [`normalize_inner`], which is `pub(crate)` so tests can
//! inject a fake [`Regressor`] without touching the real random forest.

use crate::error::SerrfError;
use crate::model::{
    CompoundReport, IntensityMatrix, SampleMeta, SampleType, SerrfConfig, SerrfInput, SerrfOutput,
    SerrfWarning, SkipReason,
};
use ndarray::Array2;

/// Minimum number of valid QC values a compound needs to train a model.
///
/// The random forest cannot train on zero rows, and one row gives no drift information.
const MIN_VALID_QC_VALUES: usize = 2;

/// Failure of one [`Regressor::fit_and_predict`] call, with the backend message.
#[derive(Debug)]
pub(crate) enum ModelFailure {
    /// The model could not be trained.
    Fit(String),
    /// The trained model could not produce predictions.
    Predict(String),
}

/// Internal trait parameterizing the normalization loop over the RF backend.
/// Visibility is pub(crate) so test modules can inject fakes.
pub(crate) trait Regressor: Sync {
    /// Fit on `x_train`/`y_train`, predict for every row of `x_all`.
    /// Returns `y_hat_all`: one predicted value per row of `x_all`.
    fn fit_and_predict(
        &self,
        x_train: &Array2<f64>,
        y_train: &[f64],
        x_all: &Array2<f64>,
        seed: u64,
        config: &SerrfConfig,
    ) -> Result<Vec<f64>, ModelFailure>;
}

/// Production regressor backed by smartcore `RandomForestRegressor`.
pub(crate) struct SmartcoreRegressor;

impl Regressor for SmartcoreRegressor {
    fn fit_and_predict(
        &self,
        x_train: &Array2<f64>,
        y_train: &[f64],
        x_all: &Array2<f64>,
        seed: u64,
        config: &SerrfConfig,
    ) -> Result<Vec<f64>, ModelFailure> {
        use smartcore::ensemble::random_forest_regressor::{
            RandomForestRegressor, RandomForestRegressorParameters,
        };

        let params = RandomForestRegressorParameters {
            n_trees: config.n_trees,
            max_depth: config.max_depth,
            min_samples_leaf: config.min_samples_leaf,
            seed,
            ..RandomForestRegressorParameters::default()
        };

        let x_train_dm = to_dense_matrix(x_train);
        let x_all_dm = to_dense_matrix(x_all);
        let y_vec = y_train.to_vec();

        let model = RandomForestRegressor::fit(&x_train_dm, &y_vec, params)
            .map_err(|e| ModelFailure::Fit(e.to_string()))?;

        model
            .predict(&x_all_dm)
            .map_err(|e| ModelFailure::Predict(e.to_string()))
    }
}

/// Normalize an intensity matrix using Systematic Error Removal using Random Forests (SERRF).
///
/// Trains one random forest per compound on QC samples to model measurement drift,
/// then applies a multiplicative (or log-space) correction to all samples.
/// Returns normalized intensities and a per-compound report with quality metrics.
///
/// Use [`normalize_with_callback`] to receive progress notifications per compound.
///
/// # Errors
///
/// Returns [`SerrfError::InsufficientQcSamples`] when the input has fewer QC samples than
/// [`SerrfConfig::min_qc_train_samples`].
pub fn normalize(input: &SerrfInput, config: &SerrfConfig) -> Result<SerrfOutput, SerrfError> {
    normalize_inner(input, config, &SmartcoreRegressor, None)
}

/// Like [`normalize`], but invokes `on_compound` once after each compound is processed.
///
/// Use this to drive a progress bar or any other indicator. The callback is called
/// from a Rayon worker thread, so it must be `Send + Sync`. Typical usage:
///
/// ```no_run
/// # use serrf::{SerrfInput, SerrfConfig, normalize_with_callback};
/// # let input: SerrfInput = todo!();
/// # let config = SerrfConfig::default();
/// let mut count = std::sync::atomic::AtomicUsize::new(0);
/// let output = normalize_with_callback(&input, &config, || {
///     count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
/// })?;
/// # Ok::<_, serrf::SerrfError>(())
/// ```
///
/// # Errors
///
/// Same as [`normalize`].
pub fn normalize_with_callback<F>(
    input: &SerrfInput,
    config: &SerrfConfig,
    on_compound: F,
) -> Result<SerrfOutput, SerrfError>
where
    F: Fn() + Send + Sync,
{
    normalize_inner(input, config, &SmartcoreRegressor, Some(&on_compound))
}

/// Split QC sample indices into training and validation sets.
///
/// Returns `(train, validate, split_skipped)`. The split is skipped when there are too few QC
/// samples or the validation fraction is not positive.
fn split_qc_indices(all_qc: &[usize], config: &SerrfConfig) -> (Vec<usize>, Vec<usize>, bool) {
    use rand::rngs::StdRng;
    use rand::{SeedableRng, seq::SliceRandom};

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
    (
        shuffled[..split].to_vec(),
        shuffled[split..].to_vec(),
        false,
    )
}

/// Scale injection orders to `[0, 1]`. All zeros when every sample has the same order.
fn compute_injection_order_norm(orders: &[u32]) -> Vec<f64> {
    let min = orders.iter().copied().min().unwrap_or(0);
    let max = orders.iter().copied().max().unwrap_or(0);

    orders.iter().map(|&o| scale_to_unit(o, min, max)).collect()
}

/// Map `order` from `[min, max]` to `[0, 1]`. Gives 0 when `min == max`.
///
/// Caller guarantees `min <= order <= max`.
fn scale_to_unit(order: u32, min: u32, max: u32) -> f64 {
    if max == min {
        return 0.0;
    }

    f64::from(order - min) / f64::from(max - min)
}

/// Number of valid QC values a compound needs: `ceil(fraction * n_train)`, but never fewer
/// than [`MIN_VALID_QC_VALUES`].
///
/// `fraction` is clamped to `0..=1`; NaN counts as 0.
fn min_valid_qc_values(fraction: f64, n_train: usize) -> usize {
    let fraction = if fraction.is_nan() {
        0.0
    } else {
        fraction.clamp(0.0, 1.0)
    };

    // In range: 0 <= fraction * n_train <= n_train, so the cast is exact up to 2^53.
    ((fraction * n_train as f64).ceil() as usize).max(MIN_VALID_QC_VALUES)
}

/// Map each sample's batch label to an integer index, in sorted label order.
fn compute_batch_indices(meta: &[&SampleMeta]) -> Vec<f64> {
    let mut labels: Vec<&str> = meta.iter().map(|m| m.batch.as_str()).collect();
    labels.sort_unstable();
    labels.dedup();
    let label_to_idx: std::collections::HashMap<&str, f64> = labels
        .iter()
        .enumerate()
        .map(|(i, &l)| (l, i as f64))
        .collect();

    meta.iter()
        .map(|m| label_to_idx[m.batch.as_str()])
        .collect()
}

/// Build the feature matrix for the given samples: injection order, batch index, and the
/// intensities of the correlated compounds.
fn build_feature_matrix(
    sample_indices: &[usize],
    inj_norm: &[f64],
    batch_idx: &[f64],
    correlated_compound_indices: &[usize],
    intensities: &IntensityMatrix,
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

/// Replace non-finite cells with the column median. Returns the imputed matrix and the medians.
fn impute_with_medians(x: &Array2<f64>) -> (Array2<f64>, Vec<f64>) {
    use crate::metrics::median;

    let medians: Vec<f64> = x
        .columns()
        .into_iter()
        .map(|col| median(&col.to_vec()).unwrap_or(0.0))
        .collect();
    let imputed = apply_medians(x, &medians);

    (imputed, medians)
}

/// Replace non-finite cells with the given per-column values.
fn apply_medians(x: &Array2<f64>, medians: &[f64]) -> Array2<f64> {
    let mut out = x.clone();
    for (mut col, &m) in out.columns_mut().into_iter().zip(medians) {
        col.mapv_inplace(|v| if v.is_finite() { v } else { m });
    }

    out
}

/// Mean of the finite values, or `None` when there are none.
fn mean_finite(values: &[f64]) -> Option<f64> {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return None;
    }

    Some(finite.iter().sum::<f64>() / finite.len() as f64)
}

/// Outcome of normalizing one compound.
struct CompoundResult {
    /// Per-compound statistics for the report.
    report: CompoundReport,
    /// Normalized row, or `None` when the compound was skipped and keeps its raw values.
    normalized_row: Option<Vec<f64>>,
    /// Warnings for this compound.
    warnings: Vec<SerrfWarning>,
}

impl CompoundResult {
    /// Result for a skipped compound: raw values stay, one warning explains why.
    fn skipped(
        compound_id: &str,
        valid_qc_train_values: usize,
        reason: SkipReason,
        warning: SerrfWarning,
    ) -> Self {
        Self {
            report: CompoundReport {
                compound_id: compound_id.to_string(),
                normalized: false,
                skip_reason: Some(reason),
                valid_qc_train_values,
                ..Default::default()
            },
            normalized_row: None,
            warnings: vec![warning],
        }
    }
}

/// Data shared by every per-compound job.
struct CompoundContext<'a> {
    /// The full input.
    input: &'a SerrfInput,
    /// Algorithm configuration.
    config: &'a SerrfConfig,
    /// Sample indices of the QC samples used for training.
    qc_train_indices: &'a [usize],
    /// Sample indices of the samples used for validation metrics.
    qc_validate_indices: &'a [usize],
    /// Injection order per sample, scaled to `[0, 1]`.
    inj_norm: &'a [f64],
    /// Batch index per sample.
    batch_idx: &'a [f64],
    /// `0..n_samples`.
    all_sample_indices: &'a [usize],
    /// Compounds with enough QC values to serve as features. Empty when the feature is off.
    correlated_eligible: &'a [usize],
}

/// Normalize all compounds with the given regressor and build the report.
pub(crate) fn normalize_inner<R: Regressor>(
    input: &SerrfInput,
    config: &SerrfConfig,
    regressor: &R,
    on_compound: Option<&(dyn Fn() + Send + Sync)>,
) -> Result<SerrfOutput, SerrfError> {
    use crate::metrics::{improvement_ratio, median};
    use rayon::prelude::*;

    let n_compounds = input.intensities.compound_ids.len();
    let n_samples = input.intensities.sample_ids.len();

    let meta: Vec<&SampleMeta> = input.metadata.iter().collect();

    let all_qc_indices: Vec<usize> = meta
        .iter()
        .enumerate()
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

    let (qc_train_indices, qc_validate_indices, validation_split_skipped) = if has_explicit_validate
    {
        let val: Vec<usize> = meta
            .iter()
            .enumerate()
            .filter(|(_, m)| m.sample_type == SampleType::Validate)
            .map(|(i, _)| i)
            .collect();
        (all_qc_indices, val, false)
    } else {
        split_qc_indices(&all_qc_indices, config)
    };

    let orders: Vec<u32> = meta.iter().map(|m| m.injection_order).collect();
    let inj_norm = compute_injection_order_norm(&orders);
    let batch_idx = compute_batch_indices(&meta);
    let all_sample_indices: Vec<usize> = (0..n_samples).collect();

    let correlated_eligible: Vec<usize> = if config.use_correlated_compounds {
        let threshold =
            (config.min_qc_non_missing_fraction * qc_train_indices.len() as f64).ceil() as usize;
        (0..n_compounds)
            .filter(|&k| {
                qc_train_indices
                    .iter()
                    .filter(|&&j| input.intensities.data[[k, j]].is_finite())
                    .count()
                    >= threshold
            })
            .collect()
    } else {
        vec![]
    };

    let ctx = CompoundContext {
        input,
        config,
        qc_train_indices: &qc_train_indices,
        qc_validate_indices: &qc_validate_indices,
        inj_norm: &inj_norm,
        batch_idx: &batch_idx,
        all_sample_indices: &all_sample_indices,
        correlated_eligible: &correlated_eligible,
    };

    // Per-compound work runs in parallel; results collected in index order.
    let compound_results: Vec<CompoundResult> = input
        .intensities
        .compound_ids
        .par_iter()
        .enumerate()
        .map(|(i, compound_id)| {
            let result = normalize_compound(&ctx, regressor, i, compound_id);
            if let Some(cb) = on_compound {
                cb();
            }
            result
        })
        .collect();

    // Sequential assembly: write rows into normalized_data, collect reports and warnings.
    let mut normalized_data = input.intensities.data.clone();
    let mut compound_reports = Vec::with_capacity(n_compounds);
    let mut warnings: Vec<SerrfWarning> = Vec::new();
    let mut compounds_normalized = 0usize;
    let mut compounds_skipped = 0usize;

    // Warn only when the caller asked for a split and did not get one.
    if validation_split_skipped && !has_explicit_validate && config.qc_validation_fraction > 0.0 {
        warnings.push(SerrfWarning::ValidationSplitSkipped { n_qc });
    }

    for (i, result) in compound_results.into_iter().enumerate() {
        if let Some(row) = result.normalized_row {
            normalized_data
                .row_mut(i)
                .assign(&ndarray::ArrayView1::from(&row));
            compounds_normalized += 1;
        } else {
            compounds_skipped += 1;
        }
        compound_reports.push(result.report);
        warnings.extend(result.warnings);
    }

    // Summary metrics across normalized compounds only
    let norm: Vec<&CompoundReport> = compound_reports.iter().filter(|r| r.normalized).collect();
    let median_of = |f: fn(&CompoundReport) -> Option<f64>| {
        median(&norm.iter().filter_map(|r| f(r)).collect::<Vec<_>>())
    };
    let mq_tr_b = median_of(|r| r.qc_train_rsd_before);
    let mq_tr_a = median_of(|r| r.qc_train_rsd_after);
    let mq_val_b = median_of(|r| r.qc_validate_rsd_before);
    let mq_val_a = median_of(|r| r.qc_validate_rsd_after);

    let report = crate::model::SerrfReport {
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

/// Train the model for compound `i`, correct its row, and compute its QC metrics.
fn normalize_compound<R: Regressor>(
    ctx: &CompoundContext<'_>,
    regressor: &R,
    i: usize,
    compound_id: &str,
) -> CompoundResult {
    use crate::metrics::rsd;

    let CompoundContext {
        input,
        config,
        qc_train_indices,
        qc_validate_indices,
        inj_norm,
        batch_idx,
        all_sample_indices,
        correlated_eligible,
    } = *ctx;

    let seed = config.random_seed.wrapping_add(i as u64);

    let valid_qc_pairs: Vec<(usize, f64)> = qc_train_indices
        .iter()
        .map(|&j| (j, input.intensities.data[[i, j]]))
        .filter(|(_, v)| v.is_finite() && (!config.log_space || *v > 0.0))
        .collect();
    let valid_qc_count = valid_qc_pairs.len();

    let required = min_valid_qc_values(config.min_qc_non_missing_fraction, qc_train_indices.len());

    if valid_qc_count < required {
        return CompoundResult::skipped(
            compound_id,
            valid_qc_count,
            SkipReason::InsufficientQc,
            SerrfWarning::CompoundSkipped {
                compound_id: compound_id.to_string(),
                reason: SkipReason::InsufficientQc,
                detail: None,
            },
        );
    }

    let qc_train_vals_before: Vec<f64> = valid_qc_pairs.iter().map(|(_, v)| *v).collect();
    let qc_train_rsd_before = rsd(&qc_train_vals_before, config.epsilon);

    let qc_validate_vals_before: Vec<f64> = qc_validate_indices
        .iter()
        .map(|&j| input.intensities.data[[i, j]])
        .filter(|v| v.is_finite())
        .collect();
    let qc_validate_rsd_before = rsd(&qc_validate_vals_before, config.epsilon);

    let correlated_for_i: Vec<usize> = correlated_eligible
        .iter()
        .copied()
        .filter(|&k| k != i)
        .collect();

    let valid_qc_indices: Vec<usize> = valid_qc_pairs.iter().map(|(j, _)| *j).collect();
    let y_train: Vec<f64> = valid_qc_pairs
        .iter()
        .map(|(_, v)| if config.log_space { v.ln() } else { *v })
        .collect();

    let x_qc_raw = build_feature_matrix(
        &valid_qc_indices,
        inj_norm,
        batch_idx,
        &correlated_for_i,
        &input.intensities,
    );
    let (x_qc, medians) = impute_with_medians(&x_qc_raw);

    let x_all_raw = build_feature_matrix(
        all_sample_indices,
        inj_norm,
        batch_idx,
        &correlated_for_i,
        &input.intensities,
    );
    let x_all = apply_medians(&x_all_raw, &medians);

    let y_hat_all = match regressor.fit_and_predict(&x_qc, &y_train, &x_all, seed, config) {
        Ok(v) => v,
        Err(failure) => {
            let (reason, detail) = match failure {
                ModelFailure::Fit(msg) => (SkipReason::ModelTrainingFailed, msg),
                ModelFailure::Predict(msg) => (SkipReason::PredictionFailed, msg),
            };
            return CompoundResult::skipped(
                compound_id,
                valid_qc_count,
                reason.clone(),
                SerrfWarning::CompoundSkipped {
                    compound_id: compound_id.to_string(),
                    reason,
                    detail: Some(detail),
                },
            );
        }
    };

    let qc_preds: Vec<f64> = valid_qc_indices
        .iter()
        .map(|&j| y_hat_all[j])
        .filter(|v| v.is_finite())
        .collect();
    let anchor = match mean_finite(&qc_preds) {
        Some(a) if config.log_space || a.abs() >= config.epsilon => a,
        _ => {
            return CompoundResult::skipped(
                compound_id,
                valid_qc_count,
                SkipReason::InvalidAnchor,
                SerrfWarning::InvalidAnchor {
                    compound_id: compound_id.to_string(),
                },
            );
        }
    };

    let n = input.intensities.sample_ids.len();
    let mut row: Vec<f64> = (0..n).map(|s| input.intensities.data[[i, s]]).collect();
    let mut compound_warnings: Vec<SerrfWarning> = Vec::new();
    let mut invalid_prediction_count = 0usize;

    for s in 0..n {
        let raw = row[s];
        // Missing values stay missing. In log space, values <= 0 have no log; they stay raw,
        // the same as a raw 0 stays 0 in linear space.
        if raw.is_nan() || (config.log_space && raw <= 0.0) {
            continue;
        }

        let pred = y_hat_all[s];
        if !pred.is_finite() || (!config.log_space && pred.abs() < config.epsilon) {
            row[s] = f64::NAN;
            invalid_prediction_count += 1;
            compound_warnings.push(SerrfWarning::InvalidPrediction {
                compound_id: compound_id.to_string(),
                sample_id: input.intensities.sample_ids[s].clone(),
            });
        } else if config.log_space {
            // pred is in log space; correction: raw * exp(anchor - pred)
            row[s] = raw * (anchor - pred).exp();
        } else {
            row[s] = raw / pred * anchor;
        }
    }

    let qc_train_vals_after: Vec<f64> = valid_qc_indices
        .iter()
        .map(|&j| row[j])
        .filter(|v| v.is_finite())
        .collect();
    let qc_train_rsd_after = rsd(&qc_train_vals_after, config.epsilon);

    let qc_validate_vals_after: Vec<f64> = qc_validate_indices
        .iter()
        .map(|&j| row[j])
        .filter(|v| v.is_finite())
        .collect();
    let qc_validate_rsd_after = rsd(&qc_validate_vals_after, config.epsilon);

    CompoundResult {
        report: CompoundReport {
            compound_id: compound_id.to_string(),
            normalized: true,
            skip_reason: None,
            qc_train_rsd_before,
            qc_train_rsd_after,
            qc_validate_rsd_before,
            qc_validate_rsd_after,
            valid_qc_train_values: valid_qc_count,
            invalid_prediction_count,
        },
        normalized_row: Some(row),
        warnings: compound_warnings,
    }
}

/// Copy an `ndarray` matrix into the smartcore dense matrix type.
fn to_dense_matrix(arr: &Array2<f64>) -> smartcore::linalg::basic::matrix::DenseMatrix<f64> {
    use smartcore::linalg::basic::matrix::DenseMatrix;
    let rows: Vec<Vec<f64>> = arr.rows().into_iter().map(|row| row.to_vec()).collect();
    DenseMatrix::from_2d_vec(&rows)
}

#[cfg(test)]
mod proptests;

#[cfg(kani)]
mod verification;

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
        ) -> Result<Vec<f64>, ModelFailure> {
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
        ) -> Result<Vec<f64>, ModelFailure> {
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
        ) -> Result<Vec<f64>, ModelFailure> {
            let mut result = vec![self.constant; x_all.nrows()];
            for &i in &self.nan_indices {
                if i < result.len() {
                    result[i] = f64::NAN;
                }
            }
            Ok(result)
        }
    }

    /// Returns a fixed prediction per sample, so a test can check the exact correction.
    pub(crate) struct FixedRegressor(pub Vec<f64>);
    impl Regressor for FixedRegressor {
        fn fit_and_predict(
            &self,
            _x_train: &Array2<f64>,
            _y_train: &[f64],
            _x_all: &Array2<f64>,
            _seed: u64,
            _config: &SerrfConfig,
        ) -> Result<Vec<f64>, ModelFailure> {
            Ok(self.0.clone())
        }
    }

    /// Fails at the training step with a fixed message.
    pub(crate) struct FailingRegressor;
    impl Regressor for FailingRegressor {
        fn fit_and_predict(
            &self,
            _x_train: &Array2<f64>,
            _y_train: &[f64],
            _x_all: &Array2<f64>,
            _seed: u64,
            _config: &SerrfConfig,
        ) -> Result<Vec<f64>, ModelFailure> {
            Err(ModelFailure::Fit("injected failure".to_string()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_regressors::*;
    use super::*;
    use crate::io::load_input;
    use crate::model::{SerrfWarning, SkipReason};
    use std::path::Path;

    fn fixture_input(name: &str) -> SerrfInput {
        let base = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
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
        let out = normalize_inner(&input, &config, &ConstantRegressor(100.0), None).unwrap();
        assert_eq!(out.intensities.compound_ids, input.intensities.compound_ids);
        assert_eq!(out.intensities.sample_ids, input.intensities.sample_ids);
        assert_eq!(out.intensities.data.shape(), input.intensities.data.shape());
    }

    #[test]
    fn nan_regressor_produces_invalid_anchor_skip() {
        let input = fixture_input("tiny");
        let config = small_config();
        let out = normalize_inner(&input, &config, &NanRegressor, None).unwrap();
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
        let out = normalize_inner(&input, &config, &ConstantRegressor(10.0), None).unwrap();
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
        let regressor = SelectiveNanRegressor {
            nan_indices: vec![3],
            constant: 10.0,
        };
        let out = normalize_inner(&input, &config, &regressor, None).unwrap();
        assert!(out.intensities.data[[0, 3]].is_nan());
        assert!(out.report.compounds[0].invalid_prediction_count > 0);
        let has_invalid_warn = out
            .report
            .warnings
            .iter()
            .any(|w| matches!(w, SerrfWarning::InvalidPrediction { .. }));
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
        // With only 1 QC sample, required = ceil(1.0 * 1) = 1 -- actually sufficient.
        // To test InsufficientQc, set a NaN in the QC value.
        let csv_int2 = "compound,qc_001,sample_001\nfoo,,15.0\n";
        let input2 = load_input(csv_int2.as_bytes(), csv_meta.as_bytes()).unwrap();
        let out = normalize_inner(&input2, &config, &ConstantRegressor(10.0), None).unwrap();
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
        let result = normalize_inner(&input, &config, &ConstantRegressor(10.0), None);
        assert!(matches!(
            result,
            Err(SerrfError::InsufficientQcSamples { .. })
        ));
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
        let out1 = normalize_inner(&input, &config, &ConstantRegressor(100.0), None).unwrap();
        let out2 = normalize_inner(&input, &config, &ConstantRegressor(100.0), None).unwrap();
        for i in 0..out1.intensities.data.nrows() {
            for j in 0..out1.intensities.data.ncols() {
                let a = out1.intensities.data[[i, j]];
                let b = out2.intensities.data[[i, j]];
                if a.is_nan() {
                    assert!(b.is_nan());
                } else {
                    assert_eq!(a, b);
                }
            }
        }
    }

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

    /// Three QC samples and two study samples in one batch.
    fn five_sample_input(values: &str) -> SerrfInput {
        let csv_int = format!("compound,q1,q2,q3,s1,s2\nfoo,{values}\n");
        let csv_meta = "sample_id,sample_type,batch,injection_order\n\
                        q1,qc,A,1\nq2,qc,A,2\nq3,qc,A,3\ns1,sample,A,4\ns2,sample,A,5\n";
        load_input(csv_int.as_bytes(), csv_meta.as_bytes()).unwrap()
    }

    #[test]
    fn linear_correction_is_raw_over_prediction_times_anchor() {
        let input = five_sample_input("10,20,40,30,0");
        let regressor = FixedRegressor(vec![10.0, 20.0, 40.0, 15.0, 5.0]);
        let out = normalize_inner(&input, &small_config(), &regressor, None).unwrap();

        // anchor = mean(10, 20, 40) = 70 / 3
        let anchor = 70.0 / 3.0;
        let row = out.intensities.data.row(0);
        for (got, want) in row.iter().zip([anchor, anchor, anchor, 2.0 * anchor, 0.0]) {
            assert!((got - want).abs() < 1e-9, "got {got}, want {want}");
        }
        assert_eq!(out.report.compounds[0].qc_train_rsd_after, Some(0.0));
    }

    #[test]
    fn log_correction_is_raw_times_exp_of_anchor_minus_prediction() {
        let input = five_sample_input("10,20,40,30,0");
        let ln = f64::ln;
        let regressor = FixedRegressor(vec![ln(10.0), ln(20.0), ln(40.0), ln(15.0), 0.0]);
        let config = SerrfConfig {
            log_space: true,
            ..small_config()
        };
        let out = normalize_inner(&input, &config, &regressor, None).unwrap();

        // anchor = mean of log predictions = ln(geometric mean(10, 20, 40)) = ln(20)
        let row = out.intensities.data.row(0);
        for (got, want) in row.iter().zip([20.0, 20.0, 20.0, 40.0]) {
            assert!((got - want).abs() < 1e-9, "got {got}, want {want}");
        }
        assert_eq!(row[4], 0.0, "a raw 0 stays 0 in log space");
        assert_eq!(out.report.compounds[0].invalid_prediction_count, 0);
    }

    #[test]
    fn compound_without_qc_values_is_skipped_not_panicking() {
        let input = five_sample_input(",,,30,5");
        let config = SerrfConfig {
            n_trees: 5,
            min_qc_non_missing_fraction: 0.0,
            ..small_config()
        };
        let out = normalize(&input, &config).unwrap();
        assert!(matches!(
            out.report.compounds[0].skip_reason,
            Some(SkipReason::InsufficientQc)
        ));
    }

    #[test]
    fn model_failure_message_reaches_the_warning() {
        let input = five_sample_input("10,20,40,30,5");
        let out = normalize_inner(&input, &small_config(), &FailingRegressor, None).unwrap();
        assert!(out.report.warnings.iter().any(|w| matches!(
            w,
            SerrfWarning::CompoundSkipped {
                reason: SkipReason::ModelTrainingFailed,
                detail: Some(d),
                ..
            } if d == "injected failure"
        )));
    }
}
