//! CSV parsing and writing for intensity matrices and sample metadata.
//!
//! [`load_input`] is the primary entry point: it calls [`parse_intensities`] and
//! [`parse_metadata`] then validates and aligns the two results into a [`SerrfInput`].
//! [`write_intensities`] serializes an [`IntensityMatrix`] back to CSV.

use ndarray::Array2;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};

use crate::error::SerrfError;
use crate::model::{IntensityMatrix, SampleMeta, SampleType, SerrfInput};

/// Parse an intensity CSV into an [`IntensityMatrix`].
///
/// The first column must be compound identifiers; remaining columns are samples.
/// Empty cells are stored as `NaN`. Duplicate sample or compound IDs are errors.
pub fn parse_intensities(reader: impl Read) -> Result<IntensityMatrix, SerrfError> {
    let mut rdr = csv::Reader::from_reader(reader);
    let headers = rdr.headers()?.clone();

    let sample_ids: Vec<String> = headers.iter().skip(1).map(String::from).collect();

    let mut seen_samples = HashSet::new();
    for id in &sample_ids {
        if !seen_samples.insert(id.clone()) {
            return Err(SerrfError::DuplicateSampleId {
                sample_id: id.clone(),
            });
        }
    }

    let mut compound_ids = Vec::new();
    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut seen_compounds = HashSet::new();

    for result in rdr.records() {
        let record = result?;
        let compound_id = record.get(0).unwrap_or("").to_string();

        if !seen_compounds.insert(compound_id.clone()) {
            return Err(SerrfError::DuplicateCompoundId { compound_id });
        }

        let mut row = Vec::with_capacity(sample_ids.len());
        for (i, field) in record.iter().skip(1).enumerate() {
            let trimmed = field.trim();
            if trimmed.is_empty() {
                row.push(f64::NAN);
            } else {
                row.push(
                    trimmed
                        .parse::<f64>()
                        .map_err(|_| SerrfError::InvalidNumeric {
                            compound: compound_id.clone(),
                            sample: sample_ids.get(i).cloned().unwrap_or_default(),
                            value: trimmed.to_string(),
                        })?,
                );
            }
        }
        compound_ids.push(compound_id);
        rows.push(row);
    }

    let n_compounds = compound_ids.len();
    let n_samples = sample_ids.len();
    let flat: Vec<f64> = rows.into_iter().flatten().collect();
    let data = Array2::from_shape_vec((n_compounds, n_samples), flat)
        .map_err(|e| SerrfError::Internal(e.to_string()))?;

    Ok(IntensityMatrix {
        compound_ids,
        sample_ids,
        data,
    })
}

/// Parse a metadata CSV into a list of [`SampleMeta`] entries.
///
/// Required columns: `sample_id`, `sample_type` (`qc`, `sample`, or `validate`),
/// `batch`, `injection_order`. Duplicate sample IDs are errors.
pub fn parse_metadata(reader: impl Read) -> Result<Vec<SampleMeta>, SerrfError> {
    let mut rdr = csv::Reader::from_reader(reader);
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    for result in rdr.deserialize::<MetadataRecord>() {
        let rec = result?;
        if !seen.insert(rec.sample_id.clone()) {
            return Err(SerrfError::DuplicateSampleId {
                sample_id: rec.sample_id,
            });
        }
        let sample_type = match rec.sample_type.to_lowercase().as_str() {
            "qc" => SampleType::Qc,
            "sample" => SampleType::Sample,
            "validate" => SampleType::Validate,
            _ => {
                return Err(SerrfError::UnknownSampleType {
                    value: rec.sample_type,
                });
            }
        };
        out.push(SampleMeta {
            sample_id: rec.sample_id,
            sample_type,
            batch: rec.batch,
            injection_order: rec.injection_order,
        });
    }
    Ok(out)
}

/// Load and join an intensity CSV and a metadata CSV into a [`SerrfInput`].
///
/// Calls [`parse_intensities`] and [`parse_metadata`] internally, then verifies that every
/// sample in the intensity matrix has a metadata row and vice versa. The returned
/// `SerrfInput` orders metadata to match the column order of the intensity matrix.
pub fn load_input(
    intensities_reader: impl Read,
    metadata_reader: impl Read,
) -> Result<SerrfInput, SerrfError> {
    let intensities = parse_intensities(intensities_reader)?;
    let metadata_raw = parse_metadata(metadata_reader)?;

    let meta_map: HashMap<&str, &SampleMeta> = metadata_raw
        .iter()
        .map(|m| (m.sample_id.as_str(), m))
        .collect();

    let intensity_id_set: HashSet<&str> =
        intensities.sample_ids.iter().map(String::as_str).collect();

    for id in &intensities.sample_ids {
        if !meta_map.contains_key(id.as_str()) {
            return Err(SerrfError::MissingMetadata {
                sample_id: id.clone(),
            });
        }
    }
    for m in &metadata_raw {
        if !intensity_id_set.contains(m.sample_id.as_str()) {
            return Err(SerrfError::UnknownMetadataSample {
                sample_id: m.sample_id.clone(),
            });
        }
    }

    let metadata: Vec<SampleMeta> = intensities
        .sample_ids
        .iter()
        .map(|id| (*meta_map.get(id.as_str()).unwrap()).clone())
        .collect();

    Ok(SerrfInput {
        intensities,
        metadata,
    })
}

/// Write an [`IntensityMatrix`] as a CSV.
///
/// The first column is the compound identifier; remaining columns are samples in
/// the same order as `intensities.sample_ids`. `NaN` values are written as empty cells.
pub fn write_intensities(
    intensities: &IntensityMatrix,
    writer: impl Write,
) -> Result<(), SerrfError> {
    let mut wtr = csv::Writer::from_writer(writer);

    let mut header = vec!["compound".to_string()];
    header.extend(intensities.sample_ids.iter().cloned());
    wtr.write_record(&header)?;

    for (i, compound_id) in intensities.compound_ids.iter().enumerate() {
        let mut row = vec![compound_id.clone()];
        for j in 0..intensities.sample_ids.len() {
            let val = intensities.data[[i, j]];
            row.push(if val.is_nan() {
                String::new()
            } else {
                val.to_string()
            });
        }
        wtr.write_record(&row)?;
    }
    wtr.flush()?;
    Ok(())
}

#[derive(Deserialize)]
struct MetadataRecord {
    sample_id: String,
    sample_type: String,
    batch: String,
    injection_order: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn fixture(parts: &[&str]) -> std::path::PathBuf {
        let mut p = Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf();
        p.push("tests/fixtures");
        for part in parts {
            p.push(part);
        }
        p
    }

    #[test]
    fn parse_tiny_intensities() {
        let f = std::fs::File::open(fixture(&["tiny", "intensities.csv"])).unwrap();
        let mat = parse_intensities(f).unwrap();
        assert_eq!(mat.compound_ids.len(), 3);
        assert_eq!(mat.sample_ids.len(), 6);
        assert_eq!(mat.compound_ids[0], "glucose");
        assert!((mat.data[[0, 0]] - 100.0).abs() < 1e-9);
    }

    #[test]
    fn parse_empty_cell_becomes_nan() {
        let csv = "compound,s1,s2\nfoo,,123.0\n";
        let mat = parse_intensities(csv.as_bytes()).unwrap();
        assert!(mat.data[[0, 0]].is_nan());
        assert!((mat.data[[0, 1]] - 123.0).abs() < 1e-9);
    }

    #[test]
    fn parse_invalid_numeric_errors() {
        let csv = "compound,s1\nfoo,not_a_number\n";
        let result = parse_intensities(csv.as_bytes());
        assert!(matches!(result, Err(SerrfError::InvalidNumeric { .. })));
    }

    #[test]
    fn duplicate_sample_id_errors() {
        let csv = "compound,s1,s1\nfoo,1.0,2.0\n";
        let result = parse_intensities(csv.as_bytes());
        assert!(matches!(result, Err(SerrfError::DuplicateSampleId { .. })));
    }

    #[test]
    fn duplicate_compound_id_errors() {
        let csv = "compound,s1\nfoo,1.0\nfoo,2.0\n";
        let result = parse_intensities(csv.as_bytes());
        assert!(matches!(
            result,
            Err(SerrfError::DuplicateCompoundId { .. })
        ));
    }

    #[test]
    fn parse_tiny_metadata() {
        let f = std::fs::File::open(fixture(&["tiny", "metadata.csv"])).unwrap();
        let meta = parse_metadata(f).unwrap();
        assert_eq!(meta.len(), 6);
        assert_eq!(meta[0].sample_id, "qc_001");
        assert_eq!(meta[0].sample_type, SampleType::Qc);
        assert_eq!(meta[0].batch, "A");
        assert_eq!(meta[0].injection_order, 1);
    }

    #[test]
    fn unknown_sample_type_errors() {
        let csv = "sample_id,sample_type,batch,injection_order\ns1,alien,A,1\n";
        let result = parse_metadata(csv.as_bytes());
        assert!(matches!(result, Err(SerrfError::UnknownSampleType { .. })));
    }

    #[test]
    fn load_input_missing_metadata_errors() {
        let int_f = std::fs::File::open(fixture(&["missing_metadata", "intensities.csv"])).unwrap();
        let meta_f = std::fs::File::open(fixture(&["missing_metadata", "metadata.csv"])).unwrap();
        let result = load_input(int_f, meta_f);
        assert!(matches!(result, Err(SerrfError::MissingMetadata { .. })));
    }

    #[test]
    fn load_input_aligns_metadata_to_column_order() {
        let int_f = std::fs::File::open(fixture(&["tiny", "intensities.csv"])).unwrap();
        let meta_f = std::fs::File::open(fixture(&["tiny", "metadata.csv"])).unwrap();
        let input = load_input(int_f, meta_f).unwrap();
        for (i, id) in input.intensities.sample_ids.iter().enumerate() {
            assert_eq!(&input.metadata[i].sample_id, id);
        }
    }

    #[test]
    fn write_and_reparse_roundtrip() {
        let int_f = std::fs::File::open(fixture(&["tiny", "intensities.csv"])).unwrap();
        let original = parse_intensities(int_f).unwrap();
        let mut buf = Vec::new();
        write_intensities(&original, &mut buf).unwrap();
        let reparsed = parse_intensities(buf.as_slice()).unwrap();
        assert_eq!(original.compound_ids, reparsed.compound_ids);
        assert_eq!(original.sample_ids, reparsed.sample_ids);
        for i in 0..original.data.nrows() {
            for j in 0..original.data.ncols() {
                let o = original.data[[i, j]];
                let r = reparsed.data[[i, j]];
                if o.is_nan() {
                    assert!(r.is_nan());
                } else {
                    assert!((o - r).abs() < 1e-6, "mismatch at [{i},{j}]: {o} vs {r}");
                }
            }
        }
    }
}
