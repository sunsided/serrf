use std::fs::File;
use anyhow::{Context, Result};
use serrf_core::{load_input, normalize, write_intensities, SerrfConfig};
use crate::args::NormalizeArgs;
use crate::output::print_summary;

pub fn run(args: &NormalizeArgs, quiet: bool) -> Result<()> {
    let config = SerrfConfig {
        n_trees: args.trees,
        max_depth: args.max_depth,
        min_samples_leaf: args.min_samples_leaf,
        qc_validation_fraction: args.qc_validation_fraction,
        random_seed: args.seed,
        use_correlated_compounds: args.use_correlated_compounds,
        min_qc_non_missing_fraction: args.min_qc_non_missing_fraction,
        epsilon: args.epsilon,
        ..SerrfConfig::default()
    };

    let int_file = File::open(&args.intensities)
        .with_context(|| format!("opening intensities file {:?}", args.intensities))?;
    let meta_file = File::open(&args.metadata)
        .with_context(|| format!("opening metadata file {:?}", args.metadata))?;

    let input = load_input(int_file, meta_file)
        .with_context(|| "parsing input files")?;

    let output = normalize(&input, &config)
        .with_context(|| "running SERRF normalization")?;

    if output.report.compounds_normalized == 0 {
        anyhow::bail!(
            "no compounds were normalized — check input data and QC sample count"
        );
    }

    // Write normalized CSV
    let out_file = File::create(&args.output)
        .with_context(|| format!("creating output file {:?}", args.output))?;
    write_intensities(&output.intensities, out_file)
        .with_context(|| "writing normalized CSV")?;

    // Write JSON report
    let report_file = File::create(&args.report)
        .with_context(|| format!("creating report file {:?}", args.report))?;
    serde_json::to_writer_pretty(report_file, &output.report)
        .with_context(|| "writing JSON report")?;

    if !quiet {
        print_summary(&output.report);
        eprintln!(
            "Wrote {:?} and {:?}.",
            args.output, args.report
        );
    }

    Ok(())
}
