use assert_cmd::Command;
use std::path::Path;

fn core_fixture(parts: &[&str]) -> std::path::PathBuf {
    let mut p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap() // crates/
        .parent()
        .unwrap() // workspace root
        .join("crates/serrf/tests/fixtures");
    for part in parts {
        p = p.join(part);
    }
    p
}

fn example_fixture(parts: &[&str]) -> std::path::PathBuf {
    let mut p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap() // crates/
        .parent()
        .unwrap() // workspace root
        .join("examples");
    for part in parts {
        p = p.join(part);
    }
    p
}

fn tmp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("serrf_test_{name}"))
}

#[test]
fn normalize_small_fixture_exits_zero() {
    let out_csv = tmp("normalized.csv");
    let out_json = tmp("report.json");
    Command::cargo_bin("serrf")
        .unwrap()
        .args([
            "normalize",
            "--intensities",
            example_fixture(&["small", "intensities.csv"])
                .to_str()
                .unwrap(),
            "--metadata",
            example_fixture(&["small", "metadata.csv"])
                .to_str()
                .unwrap(),
            "--output",
            out_csv.to_str().unwrap(),
            "--report",
            out_json.to_str().unwrap(),
            "--trees",
            "10",
            "--seed",
            "42",
            "--quiet",
        ])
        .assert()
        .success();
}

#[test]
fn normalized_csv_exists_after_run() {
    let out_csv = tmp("normalized2.csv");
    let out_json = tmp("report2.json");
    Command::cargo_bin("serrf")
        .unwrap()
        .args([
            "normalize",
            "--intensities",
            example_fixture(&["small", "intensities.csv"])
                .to_str()
                .unwrap(),
            "--metadata",
            example_fixture(&["small", "metadata.csv"])
                .to_str()
                .unwrap(),
            "--output",
            out_csv.to_str().unwrap(),
            "--report",
            out_json.to_str().unwrap(),
            "--trees",
            "10",
            "--quiet",
        ])
        .assert()
        .success();
    assert!(out_csv.exists(), "normalized CSV not created");
    assert!(out_json.exists(), "report JSON not created");
}

#[test]
fn report_json_parses_as_serrf_report() {
    let out_csv = tmp("normalized3.csv");
    let out_json = tmp("report3.json");
    Command::cargo_bin("serrf")
        .unwrap()
        .args([
            "normalize",
            "--intensities",
            example_fixture(&["small", "intensities.csv"])
                .to_str()
                .unwrap(),
            "--metadata",
            example_fixture(&["small", "metadata.csv"])
                .to_str()
                .unwrap(),
            "--output",
            out_csv.to_str().unwrap(),
            "--report",
            out_json.to_str().unwrap(),
            "--trees",
            "10",
            "--quiet",
        ])
        .assert()
        .success();

    let content = std::fs::read_to_string(&out_json).unwrap();
    let report: serrf::SerrfReport =
        serde_json::from_str(&content).expect("report.json did not parse as SerrfReport");
    assert!(report.compounds_total > 0);
    assert!(report.samples_total > 0);
}

#[test]
fn invalid_metadata_exits_nonzero() {
    Command::cargo_bin("serrf")
        .unwrap()
        .args([
            "normalize",
            "--intensities",
            core_fixture(&["missing_metadata", "intensities.csv"])
                .to_str()
                .unwrap(),
            "--metadata",
            core_fixture(&["missing_metadata", "metadata.csv"])
                .to_str()
                .unwrap(),
            "--output",
            tmp("never.csv").to_str().unwrap(),
            "--report",
            tmp("never.json").to_str().unwrap(),
            "--trees",
            "10",
        ])
        .assert()
        .failure();
}

#[test]
fn report_is_written_when_no_compound_is_normalized() {
    let intensities = tmp("all_skipped_intensities.csv");
    let metadata = tmp("all_skipped_metadata.csv");
    let report = tmp("all_skipped_report.json");
    std::fs::write(&intensities, "compound,q1,q2,q3,q4,q5,s1\nfoo,,,,,,5\n").unwrap();
    std::fs::write(
        &metadata,
        "sample_id,sample_type,batch,injection_order\n\
         q1,qc,A,1\nq2,qc,A,2\nq3,qc,A,3\nq4,qc,A,4\nq5,qc,A,5\ns1,sample,A,6\n",
    )
    .unwrap();
    let _ = std::fs::remove_file(&report);

    Command::cargo_bin("serrf")
        .unwrap()
        .args([
            "normalize",
            "--intensities",
            intensities.to_str().unwrap(),
            "--metadata",
            metadata.to_str().unwrap(),
            "--output",
            tmp("all_skipped.csv").to_str().unwrap(),
            "--report",
            report.to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .failure();

    let text = std::fs::read_to_string(&report).expect("report must exist after failure");
    assert!(text.contains("insufficient_qc"), "report: {text}");
}

#[test]
fn fraction_outside_unit_range_is_rejected() {
    Command::cargo_bin("serrf")
        .unwrap()
        .args([
            "normalize",
            "--intensities",
            "unused.csv",
            "--metadata",
            "unused.csv",
            "--output",
            "unused.csv",
            "--report",
            "unused.json",
            "--min-qc-non-missing-fraction",
            "1.5",
        ])
        .assert()
        .failure()
        .stderr(predicates::str::contains("must be between 0 and 1"));
}
