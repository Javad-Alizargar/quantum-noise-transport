"""Stress the locked opposite-sign witness with independent static device errors."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from colored_screen import propagator, write_rows
from matched_spectral_transfer import antithetic_average, integrate_basis, line_phases, propagate


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "protocols" / "mismatched_device_witness.json"
LOCKED = ROOT / "results" / "strong_witness" / "design" / "locked_design.json"
OUTPUT = ROOT / "results" / "paper_strengthening" / "mismatch"


def perturbation(rng, h, family):
    delta = np.zeros_like(h)
    if family in ("site_energy", "combined"):
        values = np.sqrt(3) * rng.uniform(-1, 1, len(h))
        np.fill_diagonal(delta, values - values.mean())
    if family in ("hopping", "combined"):
        rows, columns = np.nonzero(np.triu(h, k=1))
        values = np.sqrt(3) * rng.uniform(-1, 1, len(rows)) * h[rows, columns]
        delta[rows, columns] = values
        delta[columns, rows] = values
    return delta


def coherent_ports(h, source, sink, removal, times):
    ports = [source, sink]
    generator = -1j * h - np.diag(removal) / 2
    matrices = expm(times[:, None, None] * generator)
    return matrices[:, ports, :][:, :, ports]


def waveform_phases(trial, seed, trajectories, dt):
    h = np.asarray(trial["hamiltonian_original"])
    frequencies = np.asarray(trial["frequencies"])
    rng = np.random.default_rng(seed)
    independent = rng.standard_normal((trajectories // 2, len(h), 2 * len(frequencies)))
    standard = np.concatenate((independent, -independent))
    basis = integrate_basis(frequencies, round(trial["horizon"] / dt), dt)
    return {
        label: line_phases(standard, np.asarray(mass), basis, trial["lines_per_band"])
        for label, mass in trial["band_masses"].items()
        if label in ("test", "control")
    }


def capture_cached(h, source, sink, dt, diagonal_steps, loss_fractions, sink_fraction):
    """Use the same exact diagonal Strang step with phases cached across devices."""
    hop = propagator(h, dt).T
    wave = np.zeros_like(diagonal_steps[0])
    wave[:, source] = 1
    captured = np.zeros(len(wave))
    lost = np.zeros(len(wave))
    for attenuation in diagonal_steps:
        middle = wave @ hop
        populations = np.abs(middle) ** 2
        captured += sink_fraction * populations[:, sink]
        lost += populations @ loss_fractions
        wave = (middle * attenuation) @ hop
    balance = float(np.max(np.abs(np.sum(np.abs(wave) ** 2, axis=1) + captured + lost - 1)))
    if balance > 2e-10 or np.any((captured < 0) | (captured > 1 + 2e-10)):
        raise ArithmeticError(f"Capture conservation failed with residual {balance:.4g}")
    return captured, balance


def compare_capture(trial, options, h, sign, cache, loss_fractions, sink_fraction):
    results = {}
    for label, diagonal_steps in cache.items():
        results[label] = capture_cached(
            h, trial["source"], trial["sink"], trial["dt"], diagonal_steps,
            loss_fractions, sink_fraction,
        )
    test, test_balance = results["test"]
    control, control_balance = results["control"]
    difference = antithetic_average(100 * (test - control))
    signed = float(sign * difference.mean())
    se = float(difference.std(ddof=1) / np.sqrt(len(difference)))
    return {
        "difference_pp": float(difference.mean()),
        "mc_se_pp": se,
        "signed_difference_pp": signed,
        "signed_mc_lower_pp": signed - options["directional_interval_multiplier"] * se,
        "max_balance_residual": max(test_balance, control_balance),
    }


def summarize(rows, options):
    levels = [("all", None)] + [(str(value), value) for value in options["coherent_calibration_acceptance"]]
    output = []
    family_groups = ["all", *options["families"]]
    for scale in options["nominal_scales"]:
        for family in family_groups:
            group = [r for r in rows if r["scale"] == scale and (family == "all" or r["family"] == family)]
            for label, threshold in levels:
                accepted = [r for r in group if threshold is None or r["coherent_port_discrepancy"] <= threshold]
                resolved = sum(r["both_signs_resolved"] for r in accepted)
                output.append({
                    "family": family,
                    "scale": scale,
                    "port_cutoff": label,
                    "cases": len(group),
                    "accepted": len(accepted),
                    "acceptance_fraction": len(accepted) / len(group),
                    "accepted_both_point_signs": sum(r["both_point_signs"] for r in accepted),
                    "accepted_both_signs_resolved": resolved,
                    "resolved_fraction_among_accepted": resolved / len(accepted) if accepted else "",
                    "weakest_signed_effect_among_accepted_pp": min(
                        (r["minimum_signed_difference_pp"] for r in accepted), default=""
                    ),
                    "weakest_signed_mc_lower_among_accepted_pp": min(
                        (r["minimum_signed_mc_lower_pp"] for r in accepted), default=""
                    ),
                })
    return output


def check_timesteps(trial, options, cases, validation_removal):
    dt = trial["dt"]
    fine = dt / options["timestepping_refinement_factor"]
    phases = {
        step: waveform_phases(
            trial, options["independent_validation_seed"], options["timestepping_validation_trajectories"], step
        )
        for step in (dt, fine)
    }
    results = []
    for key in options["timestepping_validation_cases"]:
        for network, h in enumerate(cases[key]):
            contrasts = {}
            for step in (dt, fine):
                captures = {
                    label: propagate(h, trial["sink"], step, trial["horizon"], trial["kappa"],
                                     trial["loss"], waveform, trial["primary_rms"])[0]
                    for label, waveform in phases[step].items()
                }
                contrasts[step] = 100 * antithetic_average(captures["test"] - captures["control"])
                if step == dt:
                    factors = np.ascontiguousarray(np.exp(
                        -1j * trial["primary_rms"] * phases[step]["test"] - dt * validation_removal[:, None] / 2
                    ).transpose(2, 0, 1))
                    fractions = (-np.expm1(-dt * validation_removal)) / validation_removal
                    cached, _ = capture_cached(
                        h, trial["source"], trial["sink"], dt, factors,
                        trial["loss"] * fractions, trial["kappa"] * fractions[trial["sink"]],
                    )
                    np.testing.assert_allclose(cached, captures["test"], atol=2e-12, rtol=0)
            difference = float(abs((contrasts[dt] - contrasts[fine]).mean()))
            if difference > options["validation_max_mean_change_pp"]:
                raise ArithmeticError(f"Time refinement failed for {key}, orientation {network}")
            results.append({"case": key, "network": network, "coarse_dt": dt, "fine_dt": fine,
                            "coarse_mean_pp": contrasts[dt].mean(), "fine_mean_pp": contrasts[fine].mean(),
                            "absolute_mean_change_pp": difference})
    return results


def draw_diagnostic(rows, summary, options, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, (scatter, acceptance) = plt.subplots(1, 2, figsize=(8.3, 3.3), layout="constrained")
    colors = ("#1B6D87", "#B64124", "#655194")
    markers = ("o", "^", "s")
    thresholds = options["coherent_calibration_acceptance"]
    for scale, color, marker in zip(options["nominal_scales"], colors, markers):
        points = [row for row in rows if row["scale"] == scale]
        label = f"{100 * scale:.0f}%"
        scatter.scatter(
            [row["coherent_port_discrepancy"] for row in points],
            [row["minimum_signed_mc_lower_pp"] for row in points],
            color=color, marker=marker, label=label, s=17, alpha=0.8, linewidths=0,
        )
        accepted = [
            next(row["acceptance_fraction"] for row in summary
                 if row["scale"] == scale and row["family"] == "all" and row["port_cutoff"] == str(cut))
            for cut in thresholds
        ]
        acceptance.plot(range(len(thresholds)), accepted, color=color, marker=marker, label=label)
    scatter.axhline(0, color="#424242", lw=0.9)
    scatter.scatter(rows[0]["coherent_port_discrepancy"], rows[0]["minimum_signed_mc_lower_pp"],
                    color="black", marker="*", s=46, label="Nominal", zorder=5)
    scatter.set(xlabel="Coherent port discrepancy", ylabel="Weaker signed MC lower limit (pp)",
                title="A  Directional margin")
    scatter.legend(title="Perturbation scale", fontsize=8, title_fontsize=8,
                   loc="lower left", facecolor="white", edgecolor="none", framealpha=1)
    acceptance.set(xlabel="Coherent port discrepancy cutoff", ylabel="Pairs accepted",
                   xticks=range(len(thresholds)), xticklabels=[f"{cut:.2f}" for cut in thresholds],
                   title="B  Calibration acceptance", ylim=(-0.05, 1.05))
    acceptance.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    for axis in (scatter, acceptance):
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", color="#dedede", linewidth=0.7)
        axis.set_axisbelow(True)
    fig.savefig(output / "mismatch_diagnostics.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(output / "mismatch_diagnostics.png", dpi=300)
    plt.close(fig)


def run(design, protocol, output):
    design_bytes, protocol_bytes = design.read_bytes(), protocol.read_bytes()
    trial, options = json.loads(design_bytes), json.loads(protocol_bytes)
    design_hash = sha256(design_bytes).hexdigest()
    if design_hash != options["design_sha256"]:
        raise ValueError("Locked Hamiltonians or spectra have changed")
    if options["matched_antithetic_trajectories"] % 2 or options["timestepping_validation_trajectories"] % 2:
        raise ValueError("The trajectory counts must be even")
    dt, horizon, rms = (trial[k] for k in ("dt", "horizon", "primary_rms"))
    source, sink, kappa, loss = (trial[k] for k in ("source", "sink", "kappa", "loss"))
    matrices = np.asarray([trial["hamiltonian_original"], trial["hamiltonian_rotated"]])
    removal = np.full(len(matrices[0]), loss)
    removal[sink] += kappa
    rates = -np.expm1(-dt * removal) / removal
    loss_fractions, sink_fraction = loss * rates, kappa * rates[sink]
    phases = waveform_phases(trial, options["trajectory_seed"], options["matched_antithetic_trajectories"], dt)
    cache = {
        label: np.ascontiguousarray(np.exp(-1j * rms * waveform - dt * removal[:, None] / 2).transpose(2, 0, 1))
        for label, waveform in phases.items()
    }
    del phases
    calibration_size = options["coherent_calibration_time_samples"]
    fine_size = options["coherent_calibration_confirmation_time_samples"]
    if fine_size != 2 * calibration_size - 1:
        raise ValueError("The coherent calibration grids must be nested")
    times = np.linspace(0, horizon, fine_size)
    nominal_ports = coherent_ports(matrices[0], source, sink, removal, times)
    rng = np.random.default_rng(options["perturbation_seed"])
    cases = {"nominal": matrices}
    settings = [("nominal", 0.0, 0, matrices)]
    for family in options["families"]:
        for draw in range(options["pairs_per_family_per_scale"]):
            delta = np.stack([perturbation(rng, h, family) for h in matrices])
            for scale in options["nominal_scales"]:
                perturbed = matrices + scale * delta
                cases[f"{family}/{scale}/{draw}"] = perturbed
                settings.append((family, scale, draw, perturbed))

    rows = []
    for family, scale, draw, pair in settings:
        port_a, port_b = [coherent_ports(h, source, sink, removal, times) for h in pair]
        port_errors = np.abs(port_a - port_b)
        directed = [
            compare_capture(trial, options, h, sign, cache, loss_fractions, sink_fraction)
            for h, sign in zip(pair, trial["orientation_signs"])
        ]
        minimum_signed = min(x["signed_difference_pp"] for x in directed)
        minimum_lower = min(x["signed_mc_lower_pp"] for x in directed)
        row = {
            "family": family,
            "scale": scale,
            "draw": draw,
            "coherent_port_discrepancy": float(port_errors[::2].max()),
            "fine_coherent_port_discrepancy": float(port_errors.max()),
            "original_port_deviation_from_nominal": float(np.max(np.abs(port_a[::2] - nominal_ports[::2]))),
            "rotated_port_deviation_from_nominal": float(np.max(np.abs(port_b[::2] - nominal_ports[::2]))),
            "minimum_signed_difference_pp": minimum_signed,
            "minimum_signed_mc_lower_pp": minimum_lower,
            "both_point_signs": minimum_signed > 0,
            "both_signs_resolved": minimum_lower > 0,
        }
        for orientation, effect in zip(("original", "rotated"), directed):
            row.update({f"{orientation}_{name}": value for name, value in effect.items()})
        rows.append(row)
        if family == "nominal" or (draw + 1) % 4 == 0 and scale == options["nominal_scales"][-1]:
            print(f"{family} pair {draw + 1} complete", flush=True)

    validation = check_timesteps(trial, options, cases, removal)
    output.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows, options)
    write_rows(output / "device_pairs.csv", rows)
    write_rows(output / "calibration_acceptance.csv", summary)
    write_rows(output / "time_refinement.csv", validation)
    cuts = options["coherent_calibration_acceptance"]
    diagnostics = {
        "design_sha256": design_hash,
        "protocol_sha256": sha256(protocol_bytes).hexdigest(),
        "perturbed_pair_count": len(rows) - 1,
        "maximum_probability_balance_residual": max(
            row[key] for row in rows for key in ("original_max_balance_residual", "rotated_max_balance_residual")
        ),
        "maximum_coherent_port_time_grid_change": max(
            row["fine_coherent_port_discrepancy"] - row["coherent_port_discrepancy"] for row in rows
        ),
        "coherent_acceptance_changes_at_finer_grid": sum(
            (row["fine_coherent_port_discrepancy"] <= cut) != (row["coherent_port_discrepancy"] <= cut)
            for row in rows for cut in cuts
        ),
        "maximum_time_refinement_mean_change_pp": max(row["absolute_mean_change_pp"] for row in validation),
    }
    (output / "run_diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    draw_diagnostic(rows, summary, options, output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, default=LOCKED)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--outdir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.design, args.protocol, args.outdir)
