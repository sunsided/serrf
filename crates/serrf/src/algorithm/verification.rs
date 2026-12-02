//! Kani proof harnesses for the small numeric helpers of the normalization loop.
//!
//! Run with `cargo kani -p serrf` (see `scripts/verify-bounded.sh`).

use super::{MIN_VALID_QC_VALUES, min_valid_qc_values, scale_to_unit};

/// The QC threshold is never below the minimum, and never asks for more values than the
/// training set has (unless the training set is below the minimum), for any `f64` fraction.
#[kani::proof]
fn min_valid_qc_values_is_bounded() {
    let fraction: f64 = kani::any();
    let n_train = usize::from(kani::any::<u16>());

    let required = min_valid_qc_values(fraction, n_train);
    assert!(
        required >= MIN_VALID_QC_VALUES,
        "threshold is below the minimum"
    );
    assert!(
        required <= n_train.max(MIN_VALID_QC_VALUES),
        "threshold is above the training set size"
    );
}

/// A scaled injection order lies in `[0, 1]` for every order between `min` and `max`.
#[kani::proof]
fn scale_to_unit_is_in_unit_range() {
    let min: u32 = kani::any();
    let max: u32 = kani::any_where(|&m| m >= min);
    let order: u32 = kani::any_where(|&o| (min..=max).contains(&o));

    let v = scale_to_unit(order, min, max);
    assert!((0.0..=1.0).contains(&v), "scaled order is out of range");
}
