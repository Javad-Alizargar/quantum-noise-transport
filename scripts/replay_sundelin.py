"""Replay steady microwave power measurements from the versioned Sundelin archive."""

from argparse import ArgumentParser
import csv
from hashlib import md5, sha256
import io
import json
from pathlib import Path
from urllib.request import urlopen

import matplotlib
import numpy as np
from scipy.integrate import trapezoid

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT = Path(__file__).resolve().parents[1]
ARCHIVE_DOI = "10.6084/m9.figshare.30693494.v1"
ARTICLE_DOI = "10.1038/s41467-025-67751-z"
MEMBERS = {
    "PowerTransfer.npz": (59792522, 2638, "783b9bcaedbf2dc77c4496a7594df875"),
    "PowerTransferDiffBW.npz": (59792525, 3174, "8557ff0397d20a17fee3f32c2b1b006b"),
    "PowerTransferPSD.npz": (59792531, 2406298, "4f7965d6946fd32118ca519e512ea43d"),
}


def read_member(name, directory, offline):
    file_id, size, source_md5 = MEMBERS[name]
    url = f"https://ndownloader.figshare.com/files/{file_id}"
    path = directory / name
    if path.exists() or offline:
        payload = path.read_bytes()
    else:
        with urlopen(url, timeout=25) as response:
            payload = response.read(size + 1)
    if len(payload) != size or md5(payload).hexdigest() != source_md5:
        raise ValueError(f"Size or repository checksum mismatch for {name}")
    if not path.exists():
        path.write_bytes(payload)
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    provenance = {
        "name": name, "figshare_file_id": file_id, "url": url, "bytes": size,
        "md5": source_md5, "sha256": sha256(payload).hexdigest(),
    }
    return arrays, provenance


def integrate_channel(spectra, detuning_mhz, photon_energy_j, exclude_pump_peaks):
    """Match the archive's half-array window and symmetric-channel peak masks."""
    samples = []
    frequency_count = len(detuning_mhz)
    for condition_spectra in spectra:
        start = frequency_count // 2
        traces = condition_spectra[:, start:]
        detuning = detuning_mhz[start:]
        if exclude_pump_peaks:
            mean = traces.mean(axis=0)
            for search in (slice(0, 30), slice(None)):
                index = int(np.argmax(mean[search]))
                mean = np.delete(mean, index)
                detuning = np.delete(detuning, index)
                traces = np.delete(traces, index, axis=1)
        power_aw = trapezoid(traces, x=detuning * 1e6, axis=1) * photon_energy_j * 1e18
        samples.append(power_aw)
    return np.stack(samples)


def replay_spectra(psd, figure):
    np.testing.assert_array_equal(psd["gamma_phi"], figure["dephasing"])
    np.testing.assert_array_equal(psd["freqs"], psd["freqa"])
    dephasing = figure["dephasing"]
    frequency = psd["freqa"]
    data = psd["data"]
    if data.shape != (1200, 250) or frequency.shape != (250,) or len(dephasing) != 8:
        raise ValueError("Unexpected Figure 3 source dimensions")
    channels = {}
    for name, offset, gain, omega, reference, omit_peaks in (
        ("antisymmetric", 2, "G_ASWG", "wa", "power_int", False),
        ("symmetric", 5, "G_SWG", "ws", "power_intS", True),
    ):
        # Interleaved rows are 25 records of 8 settings for each selected channel.
        calibrated = data[offset::6] * psd[gain]
        traces = calibrated.reshape(25, 8, 250).transpose(1, 0, 2)
        samples = integrate_channel(traces, frequency, float(psd["hbar"] * psd[omega]), omit_peaks)
        values = samples.mean(axis=1)
        np.testing.assert_allclose(values, figure[reference], rtol=1e-12, atol=1e-12)
        channels[name] = {
            "power_aw": values,
            "sd_across_archived_spectra_aw": samples.std(axis=1, ddof=1),
            "max_absolute_replay_difference_aw": float(np.max(np.abs(values - figure[reference]))),
        }
    return channels


def compare_bandwidths(inset):
    gamma = inset["gamma_phi"]
    if gamma.shape != (14,) or not np.all(np.diff(gamma) > 0):
        raise ValueError("Unexpected dephasing settings in the bandwidth comparison")
    held_out = inset["data_ASWG_25"]
    predicted = inset["data_ASWG_50"]
    if held_out.shape != gamma.shape or predicted.shape != gamma.shape:
        raise ValueError("Bandwidth comparison carries unmatched arrays")
    differences = held_out - predicted
    constant = predicted.mean()
    return {
        "reference_bandwidth_mhz": 50,
        "comparison_bandwidth_mhz": 25,
        "common_dephasing_settings": len(gamma),
        "predictor": "Use the recorded mean at the matching dephasing setting in the 50 MHz group without adjustment.",
        "rmse_of_matching_reference_aw": float(np.sqrt(np.mean(differences ** 2))),
        "mean_difference_25_minus_50_aw": float(differences.mean()),
        "max_absolute_difference_aw": float(np.max(np.abs(differences))),
        "constant_50_mhz_mean_baseline_aw": float(constant),
        "constant_baseline_rmse_aw": float(np.sqrt(np.mean((held_out - constant) ** 2))),
        "scope": "Separate bandwidth group within one device, with a shared calibrated dephasing axis. Both bands were centered at the hybridized level splitting. The summary is descriptive and does not establish equivalence, budget-matched noise shaping, or performance on a new device.",
    }


def save_table(path, main_x, channels, width):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["measurement", "dephasing_mhz", "power_aw", "archive_spectra_sd_aw"])
        for name, channel in channels.items():
            for gamma, power, sd in zip(main_x, channel["power_aw"],
                                         channel["sd_across_archived_spectra_aw"], strict=True):
                writer.writerow([name, gamma, power, sd])
        for band in (50, 25):
            for gamma, power in zip(width["gamma_phi"], width[f"data_ASWG_{band}"], strict=True):
                writer.writerow([f"antisymmetric_{band}_mhz_bandwidth", gamma, power, ""])


def draw_summary(output, main_x, channels, width):
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), layout="constrained")
    colors = ("#2c6490", "#a34631")
    marks = ("o", "s")
    for color, marker, (name, channel) in zip(colors, marks, channels.items(), strict=True):
        axes[0].plot(main_x, channel["power_aw"], color=color, marker=marker, label=name.title())
    axes[0].set(title="A  Power recovered from archived spectra", ylabel="Emitted power (aW)")
    for band, color, marker in zip((50, 25), colors, marks, strict=True):
        axes[1].plot(width["gamma_phi"], width[f"data_ASWG_{band}"], color=color, marker=marker,
                     label=f"{band} MHz noise bandwidth")
    axes[1].set(title="B  Matched dephasing settings", ylabel="Antisymmetric output (aW)")
    for axis in axes:
        axis.set_xlabel(r"Calibrated dephasing rate $\Gamma_\phi/2\pi$ (MHz)")
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=8, loc="best")
        axis.grid(axis="y", alpha=0.22)
    fig.savefig(output / "measured_power_replay.png", dpi=200)
    fig.savefig(output / "measured_power_replay.pdf")
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "data" / "upstream" / "sundelin")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "results" / "sundelin")
    parser.add_argument("--offline", action="store_true", help="Verify and use the existing input files.")
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    loaded = {}
    manifest = []
    for name in MEMBERS:
        loaded[name], provenance = read_member(name, args.data_dir, args.offline)
        manifest.append(provenance)
    main_trace = loaded["PowerTransfer.npz"]
    width = loaded["PowerTransferDiffBW.npz"]
    channels = replay_spectra(loaded["PowerTransferPSD.npz"], main_trace)
    antisymmetric = channels["antisymmetric"]["power_aw"]
    peak = int(np.argmax(antisymmetric))
    result = {
        "article_doi": ARTICLE_DOI,
        "data_doi": ARCHIVE_DOI,
        "license": {
            "registry": f"https://api.datacite.org/dois/{ARCHIVE_DOI}",
            "recorded": "CC BY 4.0",
            "url": "https://creativecommons.org/licenses/by/4.0/legalcode",
            "note": "The DOI registry declares CC BY 4.0. The Figshare v2 API record's license object has null fields.",
        },
        "input_files": manifest,
        "mapping_reference": {
            "description": "Figure 3 and archive PlotData.ipynb were inspected as source text. We rewrote the integration independently and executed no upstream code.",
            "notebook_url": "https://ndownloader.figshare.com/files/59792528",
            "notebook_sha256": "0973547e4c1088e1a61b3afa57be06aec0bd7ced9d278b4e428363b0071aeb3b",
        },
        "measurement": "Steady emitted microwave power from continuously driven symmetric and antisymmetric waveguides.",
        "scope": "Reanalysis of existing device measurements. These data do not measure transient sink capture, FMO-to-device transfer, quantum memory, or logical error.",
        "figure3_replay": {
            "calibrated_dephasing_mhz": main_trace["dephasing"].tolist(),
            "archive_spectra_per_channel_and_setting": 25,
            "antisymmetric_no_added_noise_aw": float(antisymmetric[0]),
            "antisymmetric_sampled_peak_mhz": float(main_trace["dephasing"][peak]),
            "antisymmetric_sampled_peak_aw": float(antisymmetric[peak]),
            "antisymmetric_largest_tested_dephasing_aw": float(antisymmetric[-1]),
            "channels": {
                name: {key: value.tolist() if isinstance(value, np.ndarray) else value
                       for key, value in channel.items()}
                for name, channel in channels.items()
            },
        },
        "figure3_bandwidth_comparison": compare_bandwidths(width),
    }

    summary = args.output_dir / "measured_power_replay.json"
    summary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    save_table(args.output_dir / "measured_power_replay.csv", main_trace["dephasing"], channels, width)
    draw_summary(args.output_dir, main_trace["dephasing"], channels, width)
    print(summary)


if __name__ == "__main__":
    main()
