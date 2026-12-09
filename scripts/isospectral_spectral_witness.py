"""Construct and validate equal-gap examples with opposite local-noise responses."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.integrate import solve_ivp

from colored_screen import normalized, write_rows
from matched_spectral_transfer import (
    PROTOCOL,
    ROOT,
    antithetic_average,
    integrate_basis,
    line_phases,
    propagate,
)
from spectral_response import capture_response


GRID = ((0, 1, 2, 3, 4), (-4, -2, -1, 0, 1, 2, 4), (-3, -1, 0, 1, 3))
CONTROLS = ("flat", "centroid")
RMS_LEVELS = (0.20, 0.35)
MC_SEED = 39261209
WALKERS = 4096
SEARCH_STEPS = 128
VALIDATION_STEPS = 512


def endpoint_preserving_pair(energies):
    """Rotate the interior to swap diagonal terms while keeping its bond."""
    sites = 4
    unit_bonds = np.ones(sites - 1)
    original = np.diag(energies) + np.diag(unit_bonds, 1) + np.diag(unit_bonds, -1)
    hamiltonian, scale = normalized(original)
    # tan(theta) = (a-d)/(2*b) for interior block [[a,b],[b,d]].
    # Rotating this way preserves |b| and swaps a,d. Each row of hoppings
    # from an endpoint to the interior also retains its Euclidean norm.
    angle = np.arctan((energies[1] - energies[2]) / 2)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.eye(4)
    rotation[1:3, 1:3] = [[c, -s], [s, c]]
    return hamiltonian, rotation @ hamiltonian @ rotation.T, rotation, scale, angle


def response_for(h, settings, steps):
    coherent, kernel = capture_response(h, 0, len(h) - 1, settings["loss"], settings["kappa"],
                                        settings["horizon"], settings["frequencies"], steps=steps)
    return coherent, kernel.reshape(-1, settings["lines"]).mean(axis=1)


def search(settings, spectra):
    best = {}
    considered = 0
    signs = {control: 0 for control in CONTROLS}
    for e1, e2, e3 in product(*GRID):
        if e1 == e2:
            continue
        energies = (0, e1, e2, e3)
        h, rotated, _, _, _ = endpoint_preserving_pair(energies)
        _, response_a = response_for(h, settings, SEARCH_STEPS)
        _, response_b = response_for(rotated, settings, SEARCH_STEPS)
        considered += 1
        for control in CONTROLS:
            contrast = spectra["fmo"] - spectra[control]
            a, b = float(response_a @ contrast), float(response_b @ contrast)
            if a * b < 0:
                signs[control] += 1
                margin = min(abs(a), abs(b))
                if control not in best or margin > best[control]["minimum_abs_coefficient"] + 1e-12:
                    best[control] = {"energies": energies, "search_coefficients": [a, b],
                                     "minimum_abs_coefficient": margin}
    if best.keys() != signs.keys():
        raise ArithmeticError("No sign reversal for at least one specified control")
    return best, considered, signs


def capture_curve(h, settings, times, noise=None):
    sites = len(h)
    kappa = settings["kappa"]
    loss = np.full(sites, settings["loss"])
    loss[-1] += kappa
    generator = -1j * h - np.diag(loss) / 2
    init = np.zeros(sites + 1, dtype=complex)
    init[0] = 1

    def dynamics(time, state):
        amplitude = generator @ state[:-1]
        if noise is not None:
            amplitude -= 1j * (noise(time) @ state[:-1])
        return np.r_[amplitude, kappa * abs(state[-2]) ** 2]

    result = solve_ivp(dynamics, (0, settings["horizon"]), init, t_eval=times,
                       method="DOP853", rtol=1e-11, atol=2e-13)
    if not result.success:
        raise ArithmeticError(result.message)
    return result.y[-1].real


def co_rotated_noise_check(h, rotated, rotation, settings, times):
    frequencies = settings["frequencies"][::12]
    amplitudes = np.array([0.31, -0.27, 0.09, 0.25])
    phases = np.array([0.0, 0.2, 0.7, 1.1])

    def local(time):
        return np.diag(amplitudes * np.cos(frequencies * time + phases))

    original = capture_curve(h, settings, times, local)
    transformed = capture_curve(rotated, settings, times,
                                lambda time: rotation @ local(time) @ rotation.T)
    error = float(np.max(abs(original - transformed)))
    if error > 2e-10:
        raise ArithmeticError("Co-rotating a noise path should preserve the sink curve")
    return error


def coupling_scale(h):
    return float(np.linalg.norm(h - np.diag(h.diagonal())) / np.sqrt(len(h)))


def moments(values):
    mean = float(values.mean())
    mc_se = float(values.std(ddof=1) / np.sqrt(len(values)))
    return {"mean_pp": 100 * mean, "mc_se_pp": 100 * mc_se,
            "mc_lo_pp":100 * (mean - 1.96 * mc_se), "mc_hi_pp":100 * (mean + 1.96 * mc_se)}


def test_pair(control, winner, settings, spectra, standard):
    h, rotated, rotation, scale, angle = endpoint_preserving_pair(winner["energies"])
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(4), atol=2e-14)
    np.testing.assert_array_equal(rotation[:, (0, 3)], np.eye(4)[:, (0, 3)])
    eigenvalues = [np.linalg.eigvalsh(matrix) for matrix in (h, rotated)]
    np.testing.assert_allclose(eigenvalues[0], eigenvalues[1], atol=3e-14)
    scales = [coupling_scale(matrix) for matrix in (h, rotated)]
    np.testing.assert_allclose(scales, np.ones(2), atol=3e-14)
    times = np.linspace(0, settings["horizon"], 121)
    curves = [capture_curve(matrix, settings, times) for matrix in (h, rotated)]
    curve_discrepancy = float(np.max(abs(curves[0] - curves[1])))
    if curve_discrepancy > 2e-10:
        raise ArithmeticError("Coherent sink curves should be identical")

    delta_mass = spectra["fmo"] - spectra[control]
    band_response = [response_for(matrix, settings, VALIDATION_STEPS)[1] for matrix in (h, rotated)]
    refined_coefficients = [float(response @ delta_mass) for response in band_response]
    if refined_coefficients[0] * refined_coefficients[1] >= 0:
        raise ArithmeticError("Sign reversal did not persist at the refined weak integral")

    records, contrasts = [], []
    maximum_balance = 0
    differences = {}
    for dt in (settings["dt"], settings["dt"] / 2):
        basis = integrate_basis(settings["frequencies"], round(settings["horizon"]/dt), dt)
        phase_by_arm = {arm:line_phases(standard, spectra[arm], basis, settings["lines"])
                        for arm in ("fmo", control)}
        for strength in RMS_LEVELS:
            paired = {}
            for name, matrix, predicted in zip(("original", "rotated"), (h, rotated), refined_coefficients):
                by_arm = {}
                for arm, phase in phase_by_arm.items():
                    values, balance = propagate(matrix, 3, dt, settings["horizon"], settings["kappa"],
                                                settings["loss"], phase, strength)
                    by_arm[arm] = antithetic_average(values)
                    maximum_balance = max(maximum_balance, balance)
                paired[name] = by_arm["fmo"] - by_arm[control]
                if dt == settings["dt"] / 2:
                    records.append({"control":control, "network":name, "noise_rms":strength,
                                    "fmo_capture":float(by_arm["fmo"].mean()),
                                    "control_capture":float(by_arm[control].mean()),
                                    "weak_prediction_pp":100 * strength ** 2 * predicted,
                                    **moments(paired[name])})
            differences[(dt, strength)] = [float(values.mean()) for values in paired.values()]
            if dt == settings["dt"] / 2:
                contrasts.append({"control":control, "noise_rms":strength,
                                  **moments(paired["original"] - paired["rotated"])})

    timestep_change_pp = max(100 * np.max(abs(np.array(differences[(settings["dt"], strength)])
                                              - differences[(settings["dt"]/2, strength)]))
                             for strength in RMS_LEVELS)
    if timestep_change_pp > 0.05:
        raise ArithmeticError("Time-step halving materially changed a witness contrast")
    effect = {
        "site_energies_before_centering_and_scaling":winner["energies"],
        "reference_pre_normalization_hopping_scale":scale,
        "rotation_radians":float(angle), "rotation_matrix":rotation.tolist(),
        "hamiltonians_in_common_scale": {"original":h.tolist(), "rotated":rotated.tolist()},
        "off_diagonal_rms_scales_in_common_units":scales,
        "eigenvalues_in_common_units":[values.tolist() for values in eigenvalues],
        "coherent_capture_time_grid":times.tolist(),
        "coherent_capture_curves": [values.tolist() for values in curves],
        "maximum_coherent_curve_difference":curve_discrepancy,
        "maximum_co_rotated_noise_path_capture_difference":
            co_rotated_noise_check(h, rotated, rotation, settings, times),
        "coherent_capture_at_horizon":float(curves[0][-1]),
        "search_weak_coefficients":winner["search_coefficients"],
        "refined_weak_coefficients":refined_coefficients,
        "band_response_by_network":[values.tolist() for values in band_response],
        "maximum_probability_balance_error":maximum_balance,
        "maximum_timestep_halving_contrast_change_pp":float(timestep_change_pp),
    }
    return records, contrasts, effect


def make_figure(witnesses, records, destination):
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 6.2), layout="constrained")
    palette = {"original":"#16637a", "rotated":"#a74928"}
    coherent_titles = {"flat":"A  Flat comparison", "centroid":"B  Centroid-matched comparison"}
    response_titles = {"flat":"C  FMO minus flat", "centroid":"D  FMO minus matched centroid"}
    for column, control in enumerate(CONTROLS):
        details = witnesses[control]
        upper, lower = axes[:, column]
        for name, curve in zip(palette, details["coherent_capture_curves"]):
            upper.plot(details["coherent_capture_time_grid"], 100 * np.array(curve),
                       lw=1.7, color=palette[name], ls="-" if name == "original" else "--",
                       label=name.capitalize())
        upper.set(xlabel="Time × hopping scale", ylabel="Coherent capture (%)")
        upper.set_title(coherent_titles[control], loc="left", fontsize=11, fontweight="bold")
        upper.legend(frameon=False, loc="upper left")
        for (name, color), offset in zip(palette.items(), (-0.012, 0.012)):
            rows = [r for r in records if r["network"] == name and r["control"] == control]
            x = np.array([r["noise_rms"] for r in rows]) + offset
            lower.errorbar(x, [r["mean_pp"] for r in rows],
                           yerr=[1.96 * r["mc_se_pp"] for r in rows], color=color, fmt="o", capsize=4)
            lower.scatter(x, [r["weak_prediction_pp"] for r in rows], marker="x", color=color, s=35)
        lower.axhline(0, color="#6b717a", lw=0.8)
        lower.set(xlabel="Added per-site RMS / hopping scale", ylabel="FMO minus control (pp)",
                  xticks=list(RMS_LEVELS), xlim=(0.16, 0.39))
        lower.set_title(response_titles[control], loc="left", fontsize=11, fontweight="bold")
    keys = [Line2D([0], [0], color="#353a42", marker=marker, ls="none", label=label)
            for marker, label in (("o", "Monte Carlo, 95% numerical interval"), ("x", "Weak prediction"))]
    fig.legend(handles=keys, loc="outside lower center", ncols=2, frameon=False, fontsize=9)
    fig.savefig(destination / "isospectral_witness.png", dpi=175)
    fig.savefig(destination / "isospectral_witness.pdf",
                metadata={"CreationDate":None, "ModDate":None, "Creator":"isospectral_spectral_witness.py"})
    plt.close(fig)


def main():
    cli = ArgumentParser(description=__doc__)
    primary = ROOT / "results" / "matched_spectral_transfer"
    cli.add_argument("--primary-audit", type=Path, default=primary / "audit_00_12.json")
    cli.add_argument("--output", type=Path, default=primary / "witness")
    args = cli.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    primary_audit = json.loads(args.primary_audit.read_text(encoding="utf-8"))
    protocol_sha = sha256(PROTOCOL.read_bytes()).hexdigest()
    if primary_audit["protocol_sha256"] != protocol_sha:
        raise ValueError("The primary spectral archive and protocol do not match")
    settings = {
        "horizon":protocol["horizon_times_hopping"], "dt":protocol["time_step_times_hopping"],
        "loss":protocol["loss_rate_over_hopping"], "kappa":protocol["sink_rate_over_hopping"],
        "frequencies":np.array(primary_audit["source"]["frequency_nodes"]),
        "lines":protocol["lines_per_band"],
    }
    spectra = {arm:np.array(primary_audit["spectra"][arm]) for arm in ("fmo", *CONTROLS)}
    winners, count, signs = search(settings, spectra)
    records, contrasts, details = [], [], {}
    for index, control in enumerate(CONTROLS):
        rng = np.random.default_rng(np.random.SeedSequence([MC_SEED, index]))
        standard = rng.standard_normal((WALKERS // 2, 4, 2 * len(settings["frequencies"])))
        antithetic = np.concatenate((standard, -standard))
        result, differences, detail = test_pair(control, winners[control], settings, spectra, antithetic)
        records.extend(result)
        contrasts.extend(differences)
        details[control] = detail
    args.output.mkdir(parents=True, exist_ok=True)
    write_rows(args.output / "capture_witnesses.csv", records)
    write_rows(args.output / "difference_in_effects.csv", contrasts)
    audit = {
        "scope": "Constructive existence examples selected by weak response in a finite deterministic grid, not a frequency estimate for candidate devices or an independent experimental result.",
        "candidate_grid_inner_and_sink_energies":GRID, "source_energy":0, "unscaled_bonds":[1,1,1],
        "selection": "For each control separately, keep the opposite-sign pair maximizing the smaller absolute weak perturbation coefficient. Ties use the first candidate. Monte Carlo is not used for selection.",
        "coherent_identity": "Rotation U fixes source and sink. The sink-loss coherent generator transforms by U G U^T, so the source-to-sink amplitude and integrated capture agree for every time. The diagonal noise projectors refer to physical sites and stay fixed.",
        "co_rotated_noise_control": "For every deterministic or random scalar noise path, co-rotating each projector as Q'_j=U Q_j U^T transforms the entire time-dependent generator by U G(t) U^T and leaves capture unchanged pathwise. The reported difference is a numerical check on a smooth deterministic path. The witness instead holds physical site projectors fixed.",
        "scale_identity": "The chosen interior rotation preserves the central bond magnitude and each endpoint-to-interior hopping norm. Both networks therefore share the original off-diagonal RMS hopping scale. The rotated Hamiltonian is not independently normalized.",
        "search_count":count, "sign_reversals_found":signs, "search_steps":SEARCH_STEPS,
        "validation_weak_steps":VALIDATION_STEPS, "propagation_walkers":WALKERS,
        "Monte_Carlo_intervals":"Approximate 95% numerical intervals across independent antithetic pairs. Common draws are reused across arms, amplitudes, timesteps and the two networks in a witness.",
        "MC_seed":MC_SEED, "rms_levels":RMS_LEVELS, "scored_time_step":settings["dt"]/2,
        "protocol_sha256":protocol_sha, "primary_audit_sha256":sha256(args.primary_audit.read_bytes()).hexdigest(),
        "spectra":{arm:mass.tolist() for arm, mass in spectra.items()},
        "witnesses":details,
    }
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n",
                                           encoding="utf-8")
    make_figure(details, records, args.output)
    for row in records:
        print(f"{row['control']:8s} {row['network']:8s} RMS {row['noise_rms']:.2f}: "
              f"{row['mean_pp']:+.4f} pp [{row['mc_lo_pp']:+.4f}, {row['mc_hi_pp']:+.4f}] "
              f"weak {row['weak_prediction_pp']:+.4f} pp", flush=True)


if __name__ == "__main__":
    main()
