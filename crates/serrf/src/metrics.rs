//! Statistical helpers used by the normalization pipeline and exposed as public utilities.
//!
//! All functions ignore non-finite values (`NaN`, `±inf`) so callers do not need to
//! pre-filter missing data.

/// RSD = sample_stddev(finite values) / abs(mean(finite values)).
/// Uses n-1 (Bessel's correction).
/// Returns None when fewer than 2 finite values, mean is non-finite, or abs(mean) < epsilon.
pub fn rsd(values: &[f64], epsilon: f64) -> Option<f64> {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.len() < 2 {
        return None;
    }
    let n = finite.len() as f64;
    let mean = finite.iter().sum::<f64>() / n;
    if !mean.is_finite() || mean.abs() < epsilon {
        return None;
    }
    let variance = finite.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    Some(variance.sqrt() / mean.abs())
}

/// Median of finite values. Returns None when no finite values.
pub fn median(values: &[f64]) -> Option<f64> {
    let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return None;
    }
    finite.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = finite.len();
    if n % 2 == 0 {
        // `midpoint` does not overflow to infinity for two large values.
        Some(finite[n / 2 - 1].midpoint(finite[n / 2]))
    } else {
        Some(finite[n / 2])
    }
}

/// improvement_ratio = before / after.
/// Values > 1.0 mean improvement. Returns None when either side is missing or abs(after) < epsilon.
pub fn improvement_ratio(before: Option<f64>, after: Option<f64>, epsilon: f64) -> Option<f64> {
    let b = before?;
    let a = after?;
    if !b.is_finite() || !a.is_finite() || a.abs() < epsilon {
        return None;
    }
    Some(b / a)
}

#[cfg(kani)]
mod verification;

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f64 = 1e-12;

    #[test]
    fn rsd_all_equal() {
        assert_eq!(rsd(&[10.0, 10.0, 10.0], EPS), Some(0.0));
    }

    #[test]
    fn rsd_varying() {
        assert!(rsd(&[10.0, 20.0, 30.0], EPS).unwrap() > 0.0);
    }

    #[test]
    fn rsd_with_nan_still_computes() {
        assert_eq!(rsd(&[f64::NAN, 10.0, 10.0], EPS), Some(0.0));
    }

    #[test]
    fn rsd_too_few_finite() {
        assert_eq!(rsd(&[f64::NAN, 10.0], EPS), None);
    }

    #[test]
    fn rsd_zero_mean() {
        assert_eq!(rsd(&[0.0, 0.0, 0.0], EPS), None);
    }

    #[test]
    fn rsd_negative_equal_values() {
        assert_eq!(rsd(&[-10.0, -10.0, -10.0], EPS), Some(0.0));
    }

    #[test]
    fn rsd_uses_bessel_correction() {
        // stddev([10, 20]) with n-1 = sqrt(((10-15)^2 + (20-15)^2) / 1) = sqrt(50) ≈ 7.071
        // mean = 15, rsd ≈ 7.071 / 15 ≈ 0.4714
        let r = rsd(&[10.0, 20.0], EPS).unwrap();
        assert!((r - 0.4714).abs() < 0.001, "got {r}");
    }

    #[test]
    fn median_empty() {
        assert_eq!(median(&[]), None);
    }

    #[test]
    fn median_single() {
        assert_eq!(median(&[1.0]), Some(1.0));
    }

    #[test]
    fn median_even_count() {
        assert_eq!(median(&[1.0, 3.0]), Some(2.0));
    }

    #[test]
    fn median_odd_count() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), Some(2.0));
    }

    #[test]
    fn median_of_two_large_values_is_finite() {
        assert_eq!(median(&[f64::MAX, f64::MAX]), Some(f64::MAX));
    }

    #[test]
    fn median_ignores_nan() {
        assert_eq!(median(&[f64::NAN, 1.0, 2.0]), Some(1.5));
    }

    #[test]
    fn improvement_ratio_basic() {
        let r = improvement_ratio(Some(0.24), Some(0.08), EPS).unwrap();
        assert!((r - 3.0).abs() < 1e-9, "got {r}");
    }

    #[test]
    fn improvement_ratio_none_when_before_missing() {
        assert_eq!(improvement_ratio(None, Some(0.08), EPS), None);
    }

    #[test]
    fn improvement_ratio_none_when_after_zero() {
        assert_eq!(improvement_ratio(Some(0.1), Some(0.0), EPS), None);
    }
}
