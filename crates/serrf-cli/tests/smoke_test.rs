use assert_cmd::Command;
use std::path::Path;

fn core_fixture(parts: &[&str]) -> std::path::PathBuf {
    let mut p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap() // crates/
        .parent()
        .unwrap() // workspace root
        .join("crates/serrf-core/tests/fixtures");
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
    let report: serrf_core::SerrfReport =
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
