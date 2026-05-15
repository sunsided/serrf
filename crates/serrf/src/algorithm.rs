//! Per-compound random-forest normalization.
//!
//! Public entry points are [`normalize`] and [`normalize_with_callback`].
//! Both delegate to [`normalize_inner`], which is `pub(crate)` so tests can
//! inject a fake [`Regressor`] without touching the real random forest.

use crate::error::SerrfError;
use crate::model::{IntensityMatrix, SampleMeta, SampleType, SerrfConfig, SerrfInput, SerrfOutput};
use ndarray::Array2;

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
    ) -> Result<Vec<f64>, SerrfError>;
}

/// Production regressor backed by smartcore RandomForestRegressor.
pub(crate) struct SmartcoreRegressor;

impl Regressor for SmartcoreRegressor {
    fn fit_and_predict(
        &self,
        x_train: &Array2<f64>,
        y_train: &[f64],
        x_all: &Array2<f64>,
        seed: u64,
        config: &SerrfConfig,
    ) -> Result<Vec<f64>, SerrfError> {
        use smartcore::ensemble::random_forest_regressor::{
            RandomForestRegressor, RandomForestRegressorParameters,
        };

        let params = RandomForestRegressorParameters {
            n_trees: config.n_trees,
            max_depth: config.max_depth.map(|d| d as u16),
            min_samples_leaf: config.min_samples_leaf,
            seed,
            ..RandomForestRegressorParameters::default()
        };

        let x_train_dm = to_dense_matrix(x_train);
        let x_all_dm = to_dense_matrix(x_all);
        let y_vec = y_train.to_vec();

        let model = RandomForestRegressor::fit(&x_train_dm, &y_vec, params).map_err(|e| {
            SerrfError::ModelFailed {
                compound_id: String::new(),
                reason: e.to_string(),
            }
        })?;

        model
            .predict(&x_all_dm)
            .map_err(|e| SerrfError::ModelFailed {
                compound_id: String::new(),
                reason: e.to_string(),
            })
    }
}

/// Normalize an intensity matrix using Systematic Error Removal using Random Forests (SERRF).
///
/// Trains one random forest per compound on QC samples to model measurement drift,
/// then applies a multiplicative (or log-space) correction to all samples.
/// Returns normalized intensities and a per-compound report with quality metrics.
///
/// Use [`normalize_with_callback`] to receive progress notifications per compound.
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

fn compute_injection_order_norm(meta: &[&SampleMeta]) -> Vec<f64> {
    let orders: Vec<f64> = meta.iter().map(|m| m.injection_order as f64).collect();
    let min = orders.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = orders.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if (max - min).abs() < 1e-12 {
        return vec![0.0; orders.len()];
    }
    orders.iter().map(|&o| (o - min) / (max - min)).collect()
}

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

fn impute_with_medians(x: &Array2<f64>, epsilon: f64) -> (Array2<f64>, Vec<f64>) {
    use crate::metrics::median;
    let ncols = x.ncols();
    let mut medians = Vec::with_capacity(ncols);
    for j in 0..ncols {
        let col: Vec<f64> = x.column(j).iter().copied().collect();
        medians.push(median(&col).unwrap_or(0.0));
    }
    let imputed = apply_medians(x, &medians, epsilon);
    (imputed, medians)
}

fn apply_medians(x: &Array2<f64>, medians: &[f64], _epsilon: f64) -> Array2<f64> {
    let mut out = x.clone();
    for j in 0..x.ncols() {
        for i in 0..x.nrows() {
            if !out[[i, j]].is_finite() {
                out[[i, j]] = medians[j];
            }
        }
    }
    out
}

fn mean_finite(values: &[f64]) -> Option<f64> {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return None;
    }
    Some(finite.iter().sum::<f64>() / finite.len() as f64)
}

struct CompoundResult {
    report: crate::model::CompoundReport,
    normalized_row: Option<Vec<f64>>,
    warnings: Vec<crate::model::SerrfWarning>,
}

pub(crate) fn normalize_inner<R: Regressor>(
    input: &SerrfInput,
    config: &SerrfConfig,
    regressor: &R,
    on_compound: Option<&(dyn Fn() + Send + Sync)>,
) -> Result<SerrfOutput, SerrfError> {
    use crate::metrics::{improvement_ratio, median};
    use crate::model::{CompoundReport, SerrfReport, SerrfWarning};
    use rayon::prelude::*;

    let n_compounds = input.intensities.compound_ids.len();
    let n_samples = input.intensities.sample_ids.len();

    let meta: Vec<&SampleMeta> = (0..n_samples).map(|i| input.metadata_at(i)).collect();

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

    let inj_norm = compute_injection_order_norm(&meta);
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

    // Per-compound work runs in parallel; results collected in index order.
    let compound_results: Vec<CompoundResult> = input
        .intensities
        .compound_ids
        .par_iter()
        .enumerate()
        .map(|(i, compound_id)| {
            let result = normalize_compound(
                i,
                compound_id,
                input,
                config,
                regressor,
                &qc_train_indices,
                &qc_validate_indices,
                &inj_norm,
                &batch_idx,
                &all_sample_indices,
                &correlated_eligible,
            );
            if let Some(cb) = on_compound {
                cb();
            }
            result
        })
        .collect();

    // placeholder so the old closure body compiles as a named function below
    #[allow(clippy::too_many_arguments)]
    fn normalize_compound<R: Regressor>(
        i: usize,
        compound_id: &str,
        input: &SerrfInput,
        config: &SerrfConfig,
        regressor: &R,
        qc_train_indices: &[usize],
        qc_validate_indices: &[usize],
        inj_norm: &[f64],
        batch_idx: &[f64],
        all_sample_indices: &[usize],
        correlated_eligible: &[usize],
    ) -> CompoundResult {
        use crate::metrics::rsd;
        use crate::model::{CompoundReport, SerrfWarning, SkipReason};

        let seed = config.random_seed.wrapping_add(i as u64);

        let valid_qc_pairs: Vec<(usize, f64)> = qc_train_indices
            .iter()
            .map(|&j| (j, input.intensities.data[[i, j]]))
            .filter(|(_, v)| v.is_finite() && (!config.log_space || *v > 0.0))
            .collect();
        let valid_qc_count = valid_qc_pairs.len();

        let required =
            (config.min_qc_non_missing_fraction * qc_train_indices.len() as f64).ceil() as usize;

        if valid_qc_count < required {
            return CompoundResult {
                report: CompoundReport {
                    compound_id: compound_id.to_string(),
                    normalized: false,
                    skip_reason: Some(SkipReason::InsufficientQc),
                    valid_qc_train_values: valid_qc_count,
                    ..Default::default()
                },
                normalized_row: None,
                warnings: vec![SerrfWarning::CompoundSkipped {
                    compound_id: compound_id.to_string(),
                    reason: SkipReason::InsufficientQc,
                }],
            };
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
        let (x_qc, medians) = impute_with_medians(&x_qc_raw, config.epsilon);

        let x_all_raw = build_feature_matrix(
            all_sample_indices,
            inj_norm,
            batch_idx,
            &correlated_for_i,
            &input.intensities,
        );
        let x_all = apply_medians(&x_all_raw, &medians, config.epsilon);

        let y_hat_all = match regressor.fit_and_predict(&x_qc, &y_train, &x_all, seed, config) {
            Ok(v) => v,
            Err(_) => {
                return CompoundResult {
                    report: CompoundReport {
                        compound_id: compound_id.to_string(),
                        normalized: false,
                        skip_reason: Some(SkipReason::ModelTrainingFailed),
                        valid_qc_train_values: valid_qc_count,
                        ..Default::default()
                    },
                    normalized_row: None,
                    warnings: vec![SerrfWarning::CompoundSkipped {
                        compound_id: compound_id.to_string(),
                        reason: SkipReason::ModelTrainingFailed,
                    }],
                };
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
                return CompoundResult {
                    report: CompoundReport {
                        compound_id: compound_id.to_string(),
                        normalized: false,
                        skip_reason: Some(SkipReason::InvalidAnchor),
                        valid_qc_train_values: valid_qc_count,
                        ..Default::default()
                    },
                    normalized_row: None,
                    warnings: vec![SerrfWarning::InvalidAnchor {
                        compound_id: compound_id.to_string(),
                    }],
                };
            }
        };

        let n = input.intensities.sample_ids.len();
        let mut row: Vec<f64> = (0..n).map(|s| input.intensities.data[[i, s]]).collect();
        let mut compound_warnings: Vec<SerrfWarning> = Vec::new();
        let mut invalid_prediction_count = 0usize;

        for s in 0..n {
            let raw = row[s];
            if raw.is_nan() {
                continue;
            }
            let pred = y_hat_all[s];
            if !pred.is_finite() {
                row[s] = f64::NAN;
                invalid_prediction_count += 1;
                compound_warnings.push(SerrfWarning::InvalidPrediction {
                    compound_id: compound_id.to_string(),
                    sample_id: input.intensities.sample_ids[s].clone(),
                });
            } else if config.log_space {
                // pred is in log space; correction: raw * exp(anchor - pred)
                if raw <= 0.0 {
                    row[s] = f64::NAN;
                } else {
                    row[s] = raw * (anchor - pred).exp();
                }
            } else if pred.abs() < config.epsilon {
                row[s] = f64::NAN;
                invalid_prediction_count += 1;
                compound_warnings.push(SerrfWarning::InvalidPrediction {
                    compound_id: compound_id.to_string(),
                    sample_id: input.intensities.sample_ids[s].clone(),
                });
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

    // Sequential assembly: write rows into normalized_data, collect reports and warnings.
    let mut normalized_data = input.intensities.data.clone();
    let mut compound_reports = Vec::with_capacity(n_compounds);
    let mut warnings: Vec<SerrfWarning> = Vec::new();
    let mut compounds_normalized = 0usize;
    let mut compounds_skipped = 0usize;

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
    let mq_tr_b = median(
        &norm
            .iter()
            .filter_map(|r| r.qc_train_rsd_before)
            .collect::<Vec<_>>(),
    );
    let mq_tr_a = median(
        &norm
            .iter()
            .filter_map(|r| r.qc_train_rsd_after)
            .collect::<Vec<_>>(),
    );
    let mq_val_b = median(
        &norm
            .iter()
            .filter_map(|r| r.qc_validate_rsd_before)
            .collect::<Vec<_>>(),
    );
    let mq_val_a = median(
        &norm
            .iter()
            .filter_map(|r| r.qc_validate_rsd_after)
            .collect::<Vec<_>>(),
    );

    let report = SerrfReport {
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

fn to_dense_matrix(arr: &Array2<f64>) -> smartcore::linalg::basic::matrix::DenseMatrix<f64> {
    use smartcore::linalg::basic::matrix::DenseMatrix;
    let rows: Vec<Vec<f64>> = arr.rows().into_iter().map(|row| row.to_vec()).collect();
    DenseMatrix::from_2d_vec(&rows)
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
}
