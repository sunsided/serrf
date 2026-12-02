//! Property tests for the public statistics helpers and the CSV round trip.

use ndarray::Array2;
use proptest::prelude::*;
use serrf::{IntensityMatrix, median, parse_intensities, rsd, write_intensities};

/// Any `f64`, with the extremes that break naive arithmetic made likely.
fn arb_f64() -> impl Strategy<Value = f64> {
    prop_oneof![
        4 => any::<f64>(),
        1 => Just(f64::MAX),
        1 => Just(-f64::MAX),
        1 => Just(f64::NAN),
        1 => Just(0.0),
    ]
}

proptest! {
    /// The median is `None` only without finite values, lies between the smallest and the
    /// largest finite value, and does not depend on order.
    #[test]
    fn median_is_bounded_and_order_free(mut values in proptest::collection::vec(arb_f64(), 0..20)) {
        let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
        let m = median(&values);

        if finite.is_empty() {
            prop_assert_eq!(m, None);
        } else {
            let m = m.unwrap();
            let lo = finite.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = finite.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            prop_assert!(lo <= m && m <= hi, "median {m} outside [{lo}, {hi}]");
        }

        values.reverse();
        prop_assert_eq!(median(&values), m);
    }

    /// RSD does not depend on the unit: scaling all values by `k > 0` keeps it.
    #[test]
    fn rsd_is_scale_free(
        values in proptest::collection::vec(1.0f64..1e3, 2..20),
        k in 0.01f64..100.0,
    ) {
        let scaled: Vec<f64> = values.iter().map(|v| v * k).collect();
        let a = rsd(&values, 1e-12).unwrap();
        let b = rsd(&scaled, 1e-12).unwrap();
        prop_assert!((a - b).abs() <= 1e-9 * (1.0 + a), "{a} vs {b}");
    }

    /// Writing then parsing a matrix gives back the same IDs and the same bits.
    /// IDs contain commas and quotes to exercise CSV quoting.
    #[test]
    fn csv_round_trip_is_exact(
        (n_compounds, n_samples, values, names) in (1usize..5, 1usize..6).prop_flat_map(|(r, c)| (
            Just(r),
            Just(c),
            proptest::collection::vec(
                prop_oneof![any::<f64>().prop_filter("finite", |v| v.is_finite()), Just(f64::NAN)],
                r * c,
            ),
            proptest::collection::vec("[a-z ,\"]{0,6}", r + c),
        )),
    ) {
        let matrix = IntensityMatrix {
            compound_ids: (0..n_compounds).map(|i| format!("c{i}{}", names[i])).collect(),
            sample_ids: (0..n_samples).map(|j| format!("s{j}{}", names[n_compounds + j])).collect(),
            data: Array2::from_shape_vec((n_compounds, n_samples), values).unwrap(),
        };

        let mut buf = Vec::new();
        write_intensities(&matrix, &mut buf).unwrap();
        let back = parse_intensities(buf.as_slice()).unwrap();

        prop_assert_eq!(&back.compound_ids, &matrix.compound_ids);
        prop_assert_eq!(&back.sample_ids, &matrix.sample_ids);
        for (&a, &b) in matrix.data.iter().zip(back.data.iter()) {
            prop_assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()), "{a} vs {b}");
        }
    }
}
