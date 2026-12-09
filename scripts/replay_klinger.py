"""Verify and analyze the published Klinger et al. FMO normal-mode model."""

from argparse import ArgumentParser
import csv
from hashlib import md5, sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT = Path(__file__).resolve().parents[1]
DOI = "10.5281/zenodo.5110073"
ARTICLE_DOI = "10.1063/5.0027994"
ZENODO_RECORD = "https://zenodo.org/records/5110073"
DATA_FILES = {
    "README.txt": (
        1313, "c0589a1360f25d22f340ff4be61be81b",
        "e73953b5bfe825b1b45bcbf4735d456589ac233f235fa675e5a6e96fa29752c2",
    ),
    "exc_hamiltonian.dat": (
        1362, "b103a93b92470b5c223b907ba09d441d",
        "faa80a996e6fc7df4ffaa3ac8ce1a39f3e723d5081146043e64e209efe195d42",
    ),
    "frequencies.dat": (
        468132, "5999fc399e14b67cb7d219c3634e1f93",
        "030fb99fec00916668d20f26faeb0d43ed986c93aa74f23482c2ccdc7a0eae07",
    ),
    "g_xi.dat": (
        19294176, "dcc71fd50c5090d506fc6e47da0ed0f9",
        "3e86a367d319e4f47f959191cd7d6b2f83adfbce7847be80bd4b9d456c26a8d1",
    ),
}
SITE_COUNT = 24
MODE_COUNT = 59_367
BAND_LIMITS = (10, 20, 25, 40, 100, 500, 1000)
FIGURE_3_SITE_FACTORS = np.array([0.38, 0.60, 0.31, 0.18, 0.15, 0.59, 0.29, 0.26])
TABLE_II_ENERGIES = np.array([21, 30, 14, 12, 10, 24, 14, 13])
TABLE_III_UPPER_TRIANGLE = [
    [12505, -94.8, 5.5, -5.9, 7.1, -15.1, -12.2, 39.5],
    [12425, 29.8, 7.6, 1.6, 13.1, 5.7, 7.9],
    [12195, -58.9, -1.2, -9.3, 3.4, 1.4],
    [12375, -64.1, -17.4, -62.3, -1.6],
    [12600, 89.5, -4.6, 4.4],
    [12515, 35.1, -9.1],
    [12465, -11.1],
    [12700],
]


def download_url(name):
    return f"{ZENODO_RECORD}/files/{name}?download=1"


def verify_file(path, name):
    data = path.read_bytes()
    expected_size, expected_md5, expected_sha256 = DATA_FILES[name]
    checks = len(data), md5(data).hexdigest(), sha256(data).hexdigest()
    if checks != (expected_size, expected_md5, expected_sha256):
        raise ValueError(f"Input does not match the pinned Zenodo record: {name}")
    return {
        "filename": name, "url": download_url(name), "bytes": checks[0],
        "zenodo_md5": checks[1], "sha256": checks[2],
    }


def acquire_inputs(data_dir, offline):
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name in DATA_FILES:
        path = data_dir / name
        if not path.exists() and not offline:
            request = Request(download_url(name), headers={"User-Agent": "FMO-spectral-replay/1.0"})
            with NamedTemporaryFile(dir=data_dir, suffix=".part", delete=False) as temp:
                pending = Path(temp.name)
            try:
                with urlopen(request, timeout=45) as source, pending.open("wb") as target:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        target.write(block)
                verify_file(pending, name)
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)
        manifest.append(verify_file(path, name))
    return manifest


def symmetric_hamiltonian(matrix_path):
    rows = [[float(value) for value in row.split()]
            for row in matrix_path.read_text(encoding="ascii").splitlines() if row.strip()]
    if [len(row) for row in rows] != list(range(SITE_COUNT, 0, -1)):
        raise ValueError("Expected the 24-row upper triangle, with its diagonal included")
    if [row[:8 - index] for index, row in enumerate(rows[:8])] != TABLE_III_UPPER_TRIANGLE:
        raise ValueError("Leading archive block differs from the first domain in published Table III")
    matrix = np.zeros((SITE_COUNT, SITE_COUNT))
    for index, row in enumerate(rows):
        matrix[index, index:] = row
        matrix[index:, index] = row
    return matrix


def load_modes(data_dir):
    wavenumber = np.loadtxt(data_dir / "frequencies.dat", dtype=float, encoding="ascii")
    coupling = np.loadtxt(data_dir / "g_xi.dat", dtype=float, encoding="ascii")
    valid_wavenumbers = (wavenumber.shape == (MODE_COUNT,) and np.all(np.isfinite(wavenumber))
                         and wavenumber[0] > 0 and np.all(np.diff(wavenumber) >= 0))
    if not valid_wavenumbers or coupling.shape != (MODE_COUNT, SITE_COUNT) or not np.all(np.isfinite(coupling)):
        raise ValueError("Expected a sorted list of 59,367 positive modes with 24 finite couplings per mode")
    return wavenumber, coupling


def correlation_measures(gram):
    scale = np.sqrt(np.outer(gram.diagonal(), gram.diagonal()))
    correlation = gram / scale
    upper = correlation[np.triu_indices(SITE_COUNT, 1)]
    return {
        "signed_mean": float(upper.mean()),
        "mean_absolute": float(np.abs(upper).mean()),
        "maximum_absolute": float(np.abs(upper).max()),
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(output, matrix, wavenumber, coupling, manifest):
    # Equation (10) uses the Huang–Rhys spectral convention.
    mode_site_weights = np.square(coupling)
    mode_weights = mode_site_weights.sum(axis=1)
    mode_energy_weights = mode_weights * wavenumber
    site_factors = mode_site_weights.sum(axis=0)
    site_energies = wavenumber @ mode_site_weights
    gram = coupling.T @ coupling
    np.testing.assert_allclose(gram.diagonal(), site_factors, rtol=1e-11)
    if np.linalg.eigvalsh(gram).min() < -1e-12:
        raise ValueError("Mode-summed spectral matrix must be positive semidefinite")

    averaged_factors = site_factors.reshape(3, 8).mean(axis=0)
    averaged_energies = site_energies.reshape(3, 8).mean(axis=0)
    np.testing.assert_allclose(averaged_factors, FIGURE_3_SITE_FACTORS, atol=0.006, rtol=0)
    band_rows = []
    for upper in BAND_LIMITS:
        bands = wavenumber < upper
        band_rows.append({
            "cutoff_exclusive_cm_inv": upper,
            "modes_below_cutoff": int(np.count_nonzero(bands)),
            "fraction_huang_rhys_trace": float(mode_weights[bands].sum() / mode_weights.sum()),
            "fraction_reorganization_trace": float(mode_energy_weights[bands].sum() / mode_energy_weights.sum()),
        })
    site_rows = [{
        "archive_site_one_based": site + 1,
        "archive_domain": site // 8 + 1,
        "position_within_archive_domain": site % 8 + 1,
        "diagonal_exciton_energy_cm_inv": float(matrix[site, site]),
        "huang_rhys_factor": float(site_factors[site]),
        "full_record_reorganization_cm_inv": float(site_energies[site]),
    } for site in range(SITE_COUNT)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "site_spectral_summary.csv", site_rows)
    write_csv(output / "band_spectral_summary.csv", band_rows)
    np.savetxt(output / "hamiltonian_cm_inv.csv", matrix, delimiter=",", fmt="%.1f")
    report = {
        "data_doi": DOI,
        "article_doi": ARTICLE_DOI,
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "study_type": "Computed intermolecular FMO normal-mode data derived from a structural model. The separately measured intrapigment spectral term lies outside the archive's scope.",
        "version_note": "Zenodo 5110073 corrects the g_xi.dat formatting in the publication-cited release 4110066.",
        "inputs": manifest,
        "dimensions": {"sites": SITE_COUNT, "positive_modes": MODE_COUNT, "coupling_shape": list(coupling.shape)},
        "archive_domain_note": "The leading archive 8 by 8 block reproduces Table III including the pigment numbered 24 (8 double prime) in the crystal structure ordering.",
        "mode_wavenumber_range_cm_inv": [float(wavenumber[0]), float(wavenumber[-1])],
        "definitions": {
            "spectral_matrix": "J_mk(omega) = sum_xi g_mxi g_kxi delta(omega - omega_xi), Klinger et al. equation (10).",
            "huang_rhys_factor": "Sum of g_mxi^2 over the archived modes, equations (10) and (45).",
            "full_record_reorganization": "Sum of nu_xi g_mxi^2, where nu is the archived mode wavenumber. This is the intermolecular contribution to equation (41), divided by h c and integrated across the entire corrected archive.",
            "band_fractions": "Fraction of the corresponding all-mode diagonal sum across all 24 sites contributed by modes strictly below the cutoff.",
            "gram_normalization": "The off-diagonal elements of sum_xi g_mxi g_kxi, normalized by the geometric mean of the two diagonal elements. This coefficient describes the temperature-independent, mode-summed weights.",
        },
        "published_hamiltonian_table_iii_reproduced": True,
        "huang_rhys_site_mean": float(site_factors.mean()),
        "huang_rhys_site_min_max": [float(site_factors.min()), float(site_factors.max())],
        "huang_rhys_site_averages_by_position": averaged_factors.tolist(),
        "published_figure_3_rounded_site_averages": FIGURE_3_SITE_FACTORS.tolist(),
        "maximum_absolute_figure_3_rounding_difference": float(np.abs(averaged_factors - FIGURE_3_SITE_FACTORS).max()),
        "full_record_reorganization_site_mean_cm_inv": float(site_energies.mean()),
        "full_record_reorganization_site_min_max_cm_inv": [float(site_energies.min()), float(site_energies.max())],
        "full_record_reorganization_averages_by_position_cm_inv": averaged_energies.tolist(),
        "published_table_ii_energies_cm_inv": TABLE_II_ENERGIES.tolist(),
        "table_ii_comparison_note": "The full-mode archive sum exceeds the published Table II value by 2.52–3.79 cm^-1 by position.",
        "band_cutoffs": band_rows,
        "normalized_gram_all_modes": correlation_measures(gram),
        "normalized_gram_below_40_cm_inv": correlation_measures(coupling[wavenumber < 40].T @ coupling[wavenumber < 40]),
    }
    with (output / "spectral_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False, ensure_ascii=False)
        stream.write("\n")
    print(f"Replayed {MODE_COUNT:,} modes for {SITE_COUNT} sites. Mean Huang–Rhys factor {site_factors.mean():.5f}.")
    print(f"Full-archive energy-weighted mean {site_energies.mean():.5f} cm^-1.")
    print(f"Outputs: {output}")
    return site_factors, mode_weights, mode_energy_weights


def draw_summary(output, wavenumber, site_factors, mode_weights, energy_weights):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlesize": 10, "pdf.fonttype": 42,
    })
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.2, 3.35), layout="constrained")
    blue, orange = "#235e79", "#af4e23"
    x = np.arange(1, 9)
    site_groups = site_factors.reshape(3, 8)
    means = site_groups.mean(axis=0)
    left.vlines(x, site_groups.min(axis=0), site_groups.max(axis=0), color=blue, alpha=0.65,
                label="Range across 3 sites")
    left.scatter(x, means, color=blue, label="Archive replay", zorder=3, s=24)
    left.scatter(x, FIGURE_3_SITE_FACTORS, edgecolors=orange, facecolors="none",
                 marker="s", label="Published values", zorder=4, s=36)
    left.set(title="A  Site-resolved model check", xlabel="Pigment position in subunit",
             ylabel="Huang–Rhys factor", xticks=x, ylim=(0, .98))
    left.legend(loc="upper right", frameon=False, fontsize=8)
    right.plot(wavenumber, np.cumsum(mode_weights) / mode_weights.sum(), color=blue,
               label="Huang–Rhys weight")
    right.plot(wavenumber, np.cumsum(energy_weights) / energy_weights.sum(), color=orange,
               label="Energy-weighted sum")
    right.axvline(40, color="#50555b", linestyle=":", linewidth=1, label="40 cm$^{-1}$")
    right.set(title="B  Frequency weighting changes the spectrum", xlabel="Mode wavenumber (cm$^{-1}$)",
              ylabel="Cumulative fraction", xscale="log", ylim=(0, 1.03))
    right.legend(loc="lower right", frameon=False, fontsize=8)
    for axis in (left, right):
        axis.grid(axis="y", linewidth=0.6, color="#e2e7ed")
        axis.set_axisbelow(True)
    fig.savefig(output / "fmo_spectral_replay.png", dpi=220)
    fig.savefig(output / "fmo_spectral_replay.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "data" / "upstream" / "klinger")
    parser.add_argument("--out", type=Path, default=PROJECT / "results" / "klinger")
    parser.add_argument("--offline", action="store_true", help="Require already downloaded source files.")
    args = parser.parse_args()
    source_manifest = acquire_inputs(args.data_dir, args.offline)
    hamiltonian = symmetric_hamiltonian(args.data_dir / "exc_hamiltonian.dat")
    frequencies, couplings = load_modes(args.data_dir)
    weights = summarize(args.out, hamiltonian, frequencies, couplings, source_manifest)
    draw_summary(args.out, frequencies, *weights)
