#!/usr/bin/env python3
"""Convert Shiny-SERRF example XLSX to serrf-cli CSV format.

Usage:
    python3 scripts/convert_shiny_serrf_xlsx.py \
        "SERRF example dataset.xlsx" \
        examples/shiny/intensities.csv \
        examples/shiny/metadata.csv
"""

import csv
import sys
import zipfile
import xml.etree.ElementTree as ET


def column_index(cell_ref):
    """Return the 0-based column of a cell reference such as "AB12"."""
    n = 0
    for ch in cell_ref:
        if not ch.isalpha():
            break
        n = n * 26 + ord(ch.upper()) - 64
    return n - 1


def load_xlsx(path):
    NS = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}

    with zipfile.ZipFile(path) as z:
        ss = ET.fromstring(z.read("xl/sharedStrings.xml"))
        # One entry per <si>; rich-text strings hold several <t> runs.
        strings = ["".join(t.text or "" for t in si.iter(f"{{{NS['x']}}}t"))
                   for si in ss.findall("x:si", NS)]

        ws = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))

        def parse_row(row_el):
            # Excel leaves blank cells out; place each value by its "r" column.
            cells = []
            for c in row_el.findall("x:c", NS):
                col = column_index(c.get("r")) if c.get("r") else len(cells)
                while len(cells) < col:
                    cells.append(None)
                v = c.find("x:v", NS)
                t = c.get("t")
                if v is not None:
                    cells.append(strings[int(v.text)] if t == "s" else v.text)
                else:
                    cells.append(None)
            return cells

        return [parse_row(r) for r in ws.findall(".//x:row", NS)]


def convert(xlsx_path, intensities_out, metadata_out):
    rows = load_xlsx(xlsx_path)

    # Header rows (0-indexed)
    batches      = rows[0][2:]   # col C onward
    sample_types = rows[1][2:]
    times        = rows[2][2:]
    sample_ids   = rows[3][2:]
    n_samples    = len(sample_ids)

    # Normalise sample type labels to what serrf-cli expects
    type_map = {"qc": "qc", "sample": "sample", "validate": "validate"}

    # Write metadata CSV
    with open(metadata_out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "sample_type", "batch", "injection_order"])
        for i in range(n_samples):
            label = sample_ids[i] or f"sample_{i+1}"
            order = times[i] or str(i + 1)
            sid   = f"{label}_{int(float(order)):04d}"
            stype = type_map.get((sample_types[i] or "").lower(), "sample")
            batch = batches[i] or "batch_1"
            w.writerow([sid, stype, batch, order])

    # Write intensities CSV  (rows = compounds, cols = samples)
    seen_compounds: dict = {}
    with open(intensities_out, "w", newline="") as f:
        w = csv.writer(f)
        unique_ids = [
            f"{(sample_ids[i] or f'sample_{i+1}')}_{int(float(times[i] or i+1)):04d}"
            for i in range(n_samples)
        ]
        w.writerow(["compound_id"] + unique_ids)
        for idx, row in enumerate(rows[4:]):
            base_id = row[1] or row[0] or f"compound_{idx+1}"
            seen_compounds[base_id] = seen_compounds.get(base_id, 0) + 1
            compound_id = base_id if seen_compounds[base_id] == 1 else f"{base_id}_{seen_compounds[base_id]}"
            values = list(row[2:2 + n_samples])
            # Pad / fill missing with empty (treated as NaN by serrf-cli)
            while len(values) < n_samples:
                values.append(None)
            w.writerow([compound_id] + [v if v is not None else "" for v in values])

    print(f"Wrote {n_samples} samples, {len(rows) - 4} compounds")
    print(f"  {intensities_out}")
    print(f"  {metadata_out}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    convert(sys.argv[1], sys.argv[2], sys.argv[3])
