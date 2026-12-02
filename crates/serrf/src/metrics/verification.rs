//! Kani proof harnesses for the statistical helpers.
//!
//! Run with `cargo kani -p serrf` (see `scripts/verify-bounded.sh`). Inputs are symbolic
//! `f64` values, so the proofs cover NaN, infinities, signed zeros and subnormals.
//!
//! [`median`](super::median) has no harness: CBMC needs more than 4 GiB to model the sort,
//! even for two values. The property tests in `tests/properties.rs` cover it.

use super::improvement_ratio;

/// The ratio is never NaN, and it is `None` when `after` is near zero.
#[kani::proof]
fn improvement_ratio_is_never_nan() {
    let before: Option<f64> = kani::any();
    let after: Option<f64> = kani::any();
    let epsilon: f64 = kani::any_where(|e: &f64| e.is_finite() && *e > 0.0);

    let ratio = improvement_ratio(before, after, epsilon);
    if let Some(r) = ratio {
        assert!(!r.is_nan(), "ratio is NaN");
    }

    if after.is_some_and(|a| a.abs() < epsilon) {
        assert!(ratio.is_none(), "near-zero denominator gives a ratio");
    }
}
