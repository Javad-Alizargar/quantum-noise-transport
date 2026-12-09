"""Rebuild Gajewski et al. Figure 4b hardware summaries from publisher source data."""

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import statistics
import urllib.request
import xml.etree.ElementTree as ET
import zipfile


PROJECT = Path(__file__).resolve().parents[1]
ARTICLE_DOI = "10.1038/s41467-026-73700-1"
ARCHIVE_NAME = "41467_2026_73700_MOESM3_ESM.zip"
ARCHIVE_URL = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-026-73700-1/"
    f"MediaObjects/{ARCHIVE_NAME}"
)
ARCHIVE_SHA256 = "7bfc68b9ca2f00e647d1c62e2ffd4222b9d163231c5572e197d16c1ee2eb5c14"
ARCHIVE_BYTES = 1_279_326
WORKBOOK_MEMBER = "SourceData/figure_4.xlsx"
WITH_LABEL = "Q. Computer (g=g_0)"
WITHOUT_LABEL = "Q. Computer (g=0)"
NAMESPACE = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
DOCUMENT_RELATIONSHIP = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def archive_bytes(directory, offline):
    """Identify the exact publisher supplement before reading its contents."""
    path = directory / ARCHIVE_NAME
    if path.exists() or offline:
        payload = path.read_bytes()
    else:
        with urllib.request.urlopen(ARCHIVE_URL, timeout=25) as response:
            payload = response.read(ARCHIVE_BYTES + 1)
    if len(payload) != ARCHIVE_BYTES or hashlib.sha256(payload).hexdigest() != ARCHIVE_SHA256:
        raise ValueError(f"Checksum or size mismatch for {path.name}")
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return payload


def sheet_rows(workbook, title):
    """Read the simple numeric and string fields of the requested XLSX sheet."""
    structure = ET.fromstring(workbook.read("xl/workbook.xml"))
    sheet = next((x for x in structure.iter(f"{{{NAMESPACE}}}sheet") if x.get("name") == title), None)
    if sheet is None:
        raise ValueError(f"Missing worksheet {title}")
    link_id = sheet.attrib[f"{{{DOCUMENT_RELATIONSHIP}}}id"]
    relationships = ET.fromstring(workbook.read("xl/_rels/workbook.xml.rels"))
    target = next((x.get("Target") for x in relationships if x.get("Id") == link_id), None)
    if not target:
        raise ValueError(f"Missing worksheet relationship for {title}")
    location = target.lstrip("/") if target.startswith("/") else str(PurePosixPath("xl") / target)
    data = ET.fromstring(workbook.read(location))
    strings = []
    if "xl/sharedStrings.xml" in workbook.namelist():
        table = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
        strings = ["".join(t.text or "" for t in x.iter(f"{{{NAMESPACE}}}t")) for x in table]
    rows = []
    for row in data.iter(f"{{{NAMESPACE}}}row"):
        values = {}
        for cell in row.iter(f"{{{NAMESPACE}}}c"):
            column = re.match(r"[A-Z]+", cell.attrib["r"]).group(0)
            kind = cell.get("t", "n")
            content = cell.findtext(f"{{{NAMESPACE}}}v")
            if kind == "inlineStr":
                values[column] = "".join(t.text or "" for t in cell.iter(f"{{{NAMESPACE}}}t"))
            elif content is not None:
                values[column] = strings[int(content)] if kind == "s" else float(content)
        rows.append(values)
    return rows


def reproduce(workbook_content):
    with zipfile.ZipFile(io.BytesIO(workbook_content)) as workbook:
        full = sheet_rows(workbook, "Full Data")
        panel = sheet_rows(workbook, "Panel b")

    if full[0]["A"] != "series" or full[0]["B"] != "N" or full[0]["C"] != "Full data":
        raise ValueError("Unexpected Full Data worksheet headers")
    if [panel[0][key] for key in "ABCD"] != ["panel", "series", "x", "y"]:
        raise ValueError("Unexpected Panel b worksheet headers")
    measured = {}
    individual = []
    for row in full[1:]:
        label, size = row["A"], int(row["B"])
        if label not in (WITH_LABEL, WITHOUT_LABEL):
            raise ValueError(f"Unexpected hardware series {label}")
        count = 10 if label == WITH_LABEL else 3
        trials = [row[chr(ord("C") + index)] for index in range(count)]
        if len(row) != count + 2 or not all(0 <= value <= 1 for value in trials):
            raise ValueError(f"Unexpected trial data for {label}, N={size}")
        if (label, size) in measured:
            raise ValueError(f"Duplicate trial data for {label}, N={size}")
        measured[label, size] = trials
        for archive_run, value in enumerate(trials, start=1):
            individual.append({
                "chain_size": size,
                "condition": "with_vibronic_coupling" if label == WITH_LABEL else "without_vibronic_coupling",
                "within_condition_archive_index": archive_run,
                "time_averaged_transfer_probability_0_to_200_fs": value,
            })

    panel_series = defaultdict(dict)
    for row in panel[1:]:
        label, size = row["B"], int(row["C"])
        if label.startswith("Q. Computer"):
            if size in panel_series[label]:
                raise ValueError(f"Duplicate plotted point for {label}, N={size}")
            panel_series[label][size] = row["D"]
    if len(measured) != 16 or len(individual) != 104 or len(panel_series) != 6:
        raise ValueError("Unexpected number of hardware groups or observations")

    outcomes = []
    discrepancy = 0.0
    for size in range(3, 11):
        row = {"chain_size": size}
        for key, label in (("with", WITH_LABEL), ("without", WITHOUT_LABEL)):
            trials = measured[label, size]
            row[f"{key}_count"] = len(trials)
            for statistic, suffix, reducer in (
                ("median", "", statistics.median),
                ("min", "_min", min),
                ("max", "_max", max),
            ):
                value = reducer(trials)
                archived = panel_series[label + suffix][size]
                discrepancy = max(discrepancy, abs(value - archived))
                if not math.isclose(value, archived, rel_tol=0.0, abs_tol=1e-14):
                    raise ValueError(f"Panel b {statistic} mismatch for {label}, N={size}")
                row[f"{key}_{statistic}"] = value
        row["difference_in_medians_percentage_points"] = 100 * (row["with_median"] - row["without_median"])
        row["separation_of_with_min_from_without_max_percentage_points"] = 100 * (
            row["with_min"] - row["without_max"]
        )
        outcomes.append(row)
    return individual, outcomes, discrepancy


def save_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "data" / "upstream" / "gajewski")
    parser.add_argument("--out", type=Path, default=PROJECT / "results" / "gajewski")
    parser.add_argument("--offline", action="store_true", help="Verify and use the existing publisher supplement.")
    options = parser.parse_args()

    payload = archive_bytes(options.data_dir, options.offline)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        workbook = archive.read(WORKBOOK_MEMBER)
    individual, outcomes, discrepancy = reproduce(workbook)
    gains = [row["difference_in_medians_percentage_points"] for row in outcomes]
    comparison = {
        "source": {
            "article_doi": ARTICLE_DOI,
            "version": "Publisher Version of Record supplementary source data linked from the article DOI",
            "archive_url": ARCHIVE_URL,
            "archive_bytes": ARCHIVE_BYTES,
            "archive_sha256": ARCHIVE_SHA256,
            "workbook_member": WORKBOOK_MEMBER,
            "workbook_sha256": hashlib.sha256(workbook).hexdigest(),
            "worksheets": {"individual_values": "Full Data", "published_summary": "Panel b"},
        },
        "observation": (
            "Time-averaged acceptor-side electron-transfer probability over 0 to 200 fs of "
            "simulated time on IBM Aachen. Equation (9) integrates acceptor-side populations "
            "and divides by the observation time."
        ),
        "design": (
            "The authors selected a different vibronic-resonant driving force for each chain size N. "
            "There are ten hardware simulations with vibronic coupling and three without per size. "
            "The coupled circuits use N additional qubits for vibrational modes. Archive indices "
            "number observations within each size and condition. The experiments share IBM Aachen, "
            "with qubit registers and calibration varying across runs."
        ),
        "interpretation": (
            "This compares coupling on versus off at author-selected target resonances. The curves "
            "over detuning in Figure 4a are classical simulations. The tested intervention uses "
            "vibrational pseudomodes whose effective damping comes from intrinsic hardware "
            "dissipation. Testing transport under matched injected spectra on held-out networks "
            "requires a separate spectral intervention and a corresponding endpoint."
        ),
        "hardware_outcomes": len(individual),
        "plotted_hardware_statistics_reproduced": 6 * len(outcomes),
        "maximum_absolute_summary_discrepancy": discrepancy,
        "difference_in_medians_range_percentage_points": [min(gains), max(gains)],
        "sizes_with_all_observed_coupled_outcomes_above_all_uncoupled_outcomes": sum(
            row["with_min"] > row["without_max"] for row in outcomes
        ),
        "summary": outcomes,
    }
    options.out.mkdir(parents=True, exist_ok=True)
    save_table(options.out / "figure4_hardware_runs.csv", individual)
    save_table(options.out / "figure4_size_summary.csv", outcomes)
    (options.out / "figure4_replay.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Reproduced {comparison['plotted_hardware_statistics_reproduced']} plotted statistics "
        f"from {len(individual)} runs. Difference in medians: {min(gains):.2f} to {max(gains):.2f} pp."
    )


if __name__ == "__main__":
    main()
