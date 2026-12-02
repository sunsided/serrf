use serrf::{
    SerrfConfig, SerrfError, load_input, normalize, normalize_with_callback, write_intensities,
};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

fn fixture(parts: &[&str]) -> std::path::PathBuf {
    let mut p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for part in parts {
        p = p.join(part);
    }
    p
}

fn tiny_input() -> serrf::SerrfInput {
    let int_f = std::fs::File::open(fixture(&["tiny", "intensities.csv"])).unwrap();
    let meta_f = std::fs::File::open(fixture(&["tiny", "metadata.csv"])).unwrap();
    load_input(int_f, meta_f).unwrap()
}

/// Config tuned for the tiny fixture (3 QC, 1 explicit validate).
fn tiny_config() -> SerrfConfig {
    SerrfConfig {
        n_trees: 10,
        min_qc_train_samples: 2,
        min_qc_validate_samples: 1,
        qc_validation_fraction: 0.0,
        ..SerrfConfig::default()
    }
}

// ---------------------------------------------------------------------------
// Shape and report invariants
// ---------------------------------------------------------------------------

#[test]
fn output_shape_matches_input() {
    let input = tiny_input();
    let out = normalize(&input, &tiny_config()).unwrap();
    assert_eq!(out.intensities.data.shape(), input.intensities.data.shape());
    assert_eq!(out.intensities.compound_ids, input.intensities.compound_ids);
    assert_eq!(out.intensities.sample_ids, input.intensities.sample_ids);
}

#[test]
fn report_totals_are_consistent() {
    let input = tiny_input();
    let out = normalize(&input, &tiny_config()).unwrap();
    let r = &out.report;
    assert_eq!(r.compounds_total, input.intensities.compound_ids.len());
    assert_eq!(
        r.compounds_normalized + r.compounds_skipped,
        r.compounds_total
    );
    assert_eq!(r.samples_total, input.intensities.sample_ids.len());
    assert!(
        r.compounds_normalized > 0,
        "expected at least one compound normalized"
    );
}

#[test]
fn per_compound_reports_match_compounds_total() {
    let input = tiny_input();
    let out = normalize(&input, &tiny_config()).unwrap();
    assert_eq!(out.report.compounds.len(), out.report.compounds_total);
}

#[test]
fn explicit_validate_samples_used() {
    let input = tiny_input();
    let out = normalize(&input, &tiny_config()).unwrap();
    let r = &out.report;
    assert!(!r.validation_split_skipped, "expected validation to run");
    assert!(
        r.qc_validate_samples > 0,
        "expected at least one validate sample"
    );
}

// ---------------------------------------------------------------------------
// Progress callback
// ---------------------------------------------------------------------------

#[test]
fn callback_fires_once_per_compound() {
    let input = tiny_input();
    let n_compounds = input.intensities.compound_ids.len();
    let count = Arc::new(AtomicUsize::new(0));
    let count2 = Arc::clone(&count);
    normalize_with_callback(&input, &tiny_config(), move || {
        count2.fetch_add(1, Ordering::Relaxed);
    })
    .unwrap();
    assert_eq!(count.load(Ordering::Relaxed), n_compounds);
}

// ---------------------------------------------------------------------------
// Config serialization
// ---------------------------------------------------------------------------

#[test]
fn config_serde_roundtrip() {
    let original = SerrfConfig {
        n_trees: 250,
        max_depth: Some(8),
        log_space: true,
        ..SerrfConfig::default()
    };
    let json = serde_json::to_string(&original).expect("serialize failed");
    let restored: SerrfConfig = serde_json::from_str(&json).expect("deserialize failed");
    assert_eq!(restored.n_trees, original.n_trees);
    assert_eq!(restored.max_depth, original.max_depth);
    assert_eq!(restored.log_space, original.log_space);
    assert_eq!(restored.random_seed, original.random_seed);
}

// ---------------------------------------------------------------------------
// Full file-based pipeline
// ---------------------------------------------------------------------------

#[test]
fn write_then_reparse_normalized_output() {
    let input = tiny_input();
    let out = normalize(&input, &tiny_config()).unwrap();

    let mut buf: Vec<u8> = Vec::new();
    write_intensities(&out.intensities, &mut buf).expect("write failed");

    let reparsed = serrf::parse_intensities(buf.as_slice()).expect("reparse failed");
    assert_eq!(reparsed.compound_ids, out.intensities.compound_ids);
    assert_eq!(reparsed.sample_ids, out.intensities.sample_ids);
    assert_eq!(reparsed.data.shape(), out.intensities.data.shape());
}

// ---------------------------------------------------------------------------
// Error handling
// ---------------------------------------------------------------------------

#[test]
fn insufficient_qc_returns_error() {
    let csv_int = "compound,qc_001,sample_001\nfoo,10.0,20.0\n";
    let csv_meta = "sample_id,sample_type,batch,injection_order\n\
                    qc_001,qc,A,1\nsample_001,sample,A,2\n";
    let input = load_input(csv_int.as_bytes(), csv_meta.as_bytes()).unwrap();
    let config = SerrfConfig {
        min_qc_train_samples: 5,
        ..SerrfConfig::default()
    };
    let err = normalize(&input, &config).unwrap_err();
    assert!(
        matches!(err, SerrfError::InsufficientQcSamples { .. }),
        "expected InsufficientQcSamples, got {err:?}"
    );
}

#[test]
fn load_input_missing_metadata_returns_error() {
    let int_f = std::fs::File::open(fixture(&["missing_metadata", "intensities.csv"])).unwrap();
    let meta_f = std::fs::File::open(fixture(&["missing_metadata", "metadata.csv"])).unwrap();
    let err = load_input(int_f, meta_f).unwrap_err();
    assert!(
        matches!(err, SerrfError::MissingMetadata { .. }),
        "expected MissingMetadata, got {err:?}"
    );
}
