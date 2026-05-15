use serrf_core::SerrfReport;

pub fn print_summary(report: &SerrfReport) {
    eprintln!(
        "Normalized {}/{} compounds.",
        report.compounds_normalized, report.compounds_total
    );
    if let (Some(before), Some(after)) = (
        report.median_qc_train_rsd_before,
        report.median_qc_train_rsd_after,
    ) {
        let ratio = report.qc_train_rsd_improvement_ratio.unwrap_or(0.0);
        eprintln!(
            "Median QC train RSD: {:.4} -> {:.4}, improvement {:.2}x.",
            before, after, ratio
        );
    }
    if let (Some(before), Some(after)) = (
        report.median_qc_validate_rsd_before,
        report.median_qc_validate_rsd_after,
    ) {
        let ratio = report.qc_validate_rsd_improvement_ratio.unwrap_or(0.0);
        eprintln!(
            "Median QC validate RSD: {:.4} -> {:.4}, improvement {:.2}x.",
            before, after, ratio
        );
    }
}
