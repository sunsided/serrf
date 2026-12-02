//! Property tests for the normalization loop.
//!
//! Inputs stay small (at most 4 compounds and 10 samples), so each case is cheap. Most
//! properties use the fake regressors from [`super::test_regressors`]. One property runs the
//! real random forest with few trees and few cases.

use super::test_regressors::{ConstantRegressor, FixedRegressor};
use super::{normalize_inner, split_qc_indices};
use crate::model::{IntensityMatrix, SampleMeta, SampleType, SerrfConfig, SerrfInput};
use ndarray::Array2;
use proptest::prelude::*;

/// Intensity cell: mostly positive values, with missing values and zeros mixed in.
fn arb_value() -> impl Strategy<Value = f64> {
    prop_oneof![
        6 => 0.1f64..1e4,
        1 => Just(f64::NAN),
        1 => Just(0.0),
    ]
}

/// Sample role. The generator adds two QC samples on top, so every input can train.
fn arb_type() -> impl Strategy<Value = SampleType> {
    prop_oneof![
        Just(SampleType::Qc),
        Just(SampleType::Sample),
        Just(SampleType::Validate),
    ]
}

/// Small random input with at least two QC samples.
fn arb_input() -> impl Strategy<Value = SerrfInput> {
    (1usize..=4, 4usize..=10).prop_flat_map(|(n_compounds, n_samples)| {
        (
            proptest::collection::vec(arb_value(), n_compounds * n_samples),
            proptest::collection::vec(arb_type(), n_samples - 2),
            proptest::collection::vec(0u32..1000, n_samples),
            proptest::collection::vec(prop_oneof![Just("A"), Just("B")], n_samples),
        )
            .prop_map(move |(values, types, orders, batches)| {
                let sample_types = [SampleType::Qc, SampleType::Qc].into_iter().chain(types);
                let metadata = sample_types
                    .zip(orders)
                    .zip(batches)
                    .enumerate()
                    .map(|(j, ((sample_type, injection_order), batch))| SampleMeta {
                        sample_id: format!("s{j}"),
                        sample_type,
                        batch: batch.to_string(),
                        injection_order,
                    })
                    .collect::<Vec<_>>();

                SerrfInput {
                    intensities: IntensityMatrix {
                        compound_ids: (0..n_compounds).map(|i| format!("c{i}")).collect(),
                        sample_ids: metadata.iter().map(|m| m.sample_id.clone()).collect(),
                        data: Array2::from_shape_vec((n_compounds, n_samples), values)
                            .expect("length is n_compounds * n_samples by construction"),
                    },
                    metadata,
                }
            })
    })
}

/// Fraction in `0..=1`, with the edges 0 and 1 made likely.
fn arb_fraction() -> impl Strategy<Value = f64> {
    prop_oneof![Just(0.0), Just(1.0), 0.0f64..=1.0]
}

/// Config that accepts the two guaranteed QC samples.
fn base_config(min_qc_non_missing_fraction: f64, qc_validation_fraction: f64) -> SerrfConfig {
    SerrfConfig {
        min_qc_train_samples: 2,
        min_qc_validate_samples: 1,
        min_qc_non_missing_fraction,
        qc_validation_fraction,
        ..SerrfConfig::default()
    }
}

/// `a` and `b` are both NaN, or equal within a relative tolerance of `1e-9`.
fn same_value(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

/// Sample indices of the QC samples.
fn qc_indices(input: &SerrfInput) -> Vec<usize> {
    input
        .metadata
        .iter()
        .enumerate()
        .filter(|(_, m)| m.sample_type == SampleType::Qc)
        .map(|(j, _)| j)
        .collect()
}

proptest! {
    /// A flat drift model changes nothing: `raw / c * c == raw`, NaN stays NaN, and the
    /// report counts add up.
    #[test]
    fn constant_prediction_keeps_every_value(
        input in arb_input(),
        c in 0.5f64..100.0,
        min_frac in arb_fraction(),
        val_frac in arb_fraction(),
    ) {
        let config = base_config(min_frac, val_frac);
        let out = normalize_inner(&input, &config, &ConstantRegressor(c), None).unwrap();

        let r = &out.report;
        prop_assert_eq!(r.compounds_normalized + r.compounds_skipped, r.compounds_total);
        prop_assert_eq!(r.compounds.len(), r.compounds_total);
        prop_assert_eq!(out.intensities.data.dim(), input.intensities.data.dim());
        for (&got, &raw) in out.intensities.data.iter().zip(input.intensities.data.iter()) {
            prop_assert!(same_value(got, raw), "got {got}, raw {raw}");
        }
    }

    /// Linear mode applies `raw / pred * anchor`, where `anchor` is the mean prediction at
    /// the QC samples with a finite raw value.
    #[test]
    fn linear_correction_matches_formula(
        (input, preds) in arb_input().prop_flat_map(|input| {
            let n = input.intensities.sample_ids.len();
            (Just(input), proptest::collection::vec(0.5f64..100.0, n))
        }),
    ) {
        let config = base_config(0.0, 0.0);
        let out = normalize_inner(&input, &config, &FixedRegressor(preds.clone()), None).unwrap();
        let qc = qc_indices(&input);

        for (i, report) in out.report.compounds.iter().enumerate() {
            let raw = input.intensities.data.row(i);
            let got = out.intensities.data.row(i);
            if !report.normalized {
                prop_assert!(raw.iter().zip(got.iter()).all(|(&r, &g)| same_value(r, g)));
                continue;
            }

            let qc_preds: Vec<f64> =
                qc.iter().filter(|&&j| raw[j].is_finite()).map(|&j| preds[j]).collect();
            let anchor = qc_preds.iter().sum::<f64>() / qc_preds.len() as f64;
            for j in 0..raw.len() {
                prop_assert!(same_value(got[j], raw[j] / preds[j] * anchor));
            }
        }
    }

    /// Log mode never changes a missing value or a value at or below zero.
    #[test]
    fn log_mode_keeps_non_positive_and_missing_values(
        input in arb_input(),
        c in -5.0f64..10.0,
    ) {
        let config = SerrfConfig { log_space: true, ..base_config(0.0, 0.0) };
        let out = normalize_inner(&input, &config, &ConstantRegressor(c), None).unwrap();

        for (&got, &raw) in out.intensities.data.iter().zip(input.intensities.data.iter()) {
            if raw.is_nan() || raw <= 0.0 {
                prop_assert!(same_value(got, raw), "got {got}, raw {raw}");
            }
        }
    }

    /// The QC split is a partition of the QC samples, and a real split keeps enough
    /// training samples.
    #[test]
    fn qc_split_is_a_partition(
        n_qc in 0usize..40,
        fraction in 0.0f64..=1.0,
        min_train in 1usize..6,
        min_validate in 0usize..4,
        seed in any::<u64>(),
    ) {
        let all_qc: Vec<usize> = (0..n_qc).map(|j| j * 3).collect();
        let config = SerrfConfig {
            qc_validation_fraction: fraction,
            min_qc_train_samples: min_train,
            min_qc_validate_samples: min_validate,
            random_seed: seed,
            ..SerrfConfig::default()
        };

        let (train, validate, skipped) = split_qc_indices(&all_qc, &config);

        let mut joined: Vec<usize> = train.iter().chain(&validate).copied().collect();
        joined.sort_unstable();
        prop_assert_eq!(joined, all_qc);
        if !skipped {
            prop_assert!(train.len() >= min_train);
        }
    }
}

proptest! {
    // The real forest costs far more per case; few cases and few trees keep the run short.
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// The real random forest never panics, keeps the shape, and keeps missing values.
    #[test]
    fn real_forest_never_panics(
        input in arb_input(),
        min_frac in arb_fraction(),
        val_frac in arb_fraction(),
        log_space in any::<bool>(),
        blank_qc_row in any::<bool>(),
    ) {
        // A compound without any QC value is the edge that once crashed the forest.
        let mut input = input;
        if blank_qc_row {
            for j in qc_indices(&input) {
                input.intensities.data[[0, j]] = f64::NAN;
            }
        }

        let config = SerrfConfig { n_trees: 3, log_space, ..base_config(min_frac, val_frac) };
        let out = super::normalize(&input, &config).unwrap();

        prop_assert_eq!(out.intensities.data.dim(), input.intensities.data.dim());
        for (&got, &raw) in out.intensities.data.iter().zip(input.intensities.data.iter()) {
            if raw.is_nan() {
                prop_assert!(got.is_nan());
            }
        }
    }
}
