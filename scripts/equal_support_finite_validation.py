"""Validate finite common-support witnesses and harmonize the nominal estimates."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from math import erfc, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np

from colored_screen import write_rows
from matched_spectral_transfer import antithetic_average
from two_dose_capture_probe import moments, sample
from verify_strong_witness import compare_ports, independent_capture


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "protocols/equal_support_finite_validation.json"
TWO_DOSE = ROOT / "protocols/two_dose_capture_probe.json"
DESIGN = ROOT / "results/strong_witness/design/locked_design.json"
EARLIER = DESIGN.with_name("finite_noise_validation.csv")
DOSE_RESULTS = ROOT / "results/paper_strengthening/two_dose/dose_forecasts.csv"
OUT = ROOT / "results/acceptance_revision/equal_support"
NETWORKS = ("original", "rotated")
POINTWISE_Z = 1.96


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def draw_paths(model, walkers, seed):
    return np.random.default_rng(seed).standard_normal(
        (walkers // 2, len(model["hamiltonian_original"]), 2 * len(model["frequencies"]))
    )


def interval(contrast, quantile=POINTWISE_Z):
    mean, se = moments(100 * contrast)
    return dict(mean_pp=mean, mc_se_pp=se,
                mc_lo_pp=mean - quantile * se, mc_hi_pp=mean + quantile * se)


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def provenance(paths):
    return {path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in paths}


def matched_support(model, original, rotation, epsilon, bonds):
    modified = original.copy()
    for site, other in bonds:
        modified[site, other] += epsilon
        modified[other, site] += epsilon
    rotated = rotation @ modified @ rotation.T
    support = np.triu(np.abs(modified) > 1e-12, 1)
    np.testing.assert_array_equal(support, np.triu(np.abs(rotated) > 1e-12, 1))
    if support.sum() != 5 or support[model["source"], model["sink"]]:
        raise ValueError("The pair must have five edges and no direct port link")
    eigval_error = np.max(abs(np.linalg.eigvalsh(modified) - np.linalg.eigvalsh(rotated)))
    port_error = compare_ports(modified, rotated, model["source"], model["sink"],
                               model["kappa"], model["loss"], model["horizon"])
    if max(eigval_error, port_error) > 2e-12:
        raise ArithmeticError("Interior conjugation failed the port or spectrum audit")
    return (modified, rotated), dict(max_port_error=float(port_error),
                                    max_eigenvalue_error=float(eigval_error),
                                    edges_one_based=(np.argwhere(support) + 1).tolist(),
                                    hamiltonians=[modified.tolist(), rotated.tolist()])


def rk4_pair_contrasts(model, matrices, spectra, draws, rms):
    signed = np.concatenate((draws, -draws))
    frequency = np.asarray(model["frequencies"])
    arms = [np.repeat(np.asarray(mass) / model["lines_per_band"], model["lines_per_band"])
            for mass in spectra]
    output = []
    for matrix in matrices:
        test, control = [independent_capture(
            matrix, model["sink"], signed, frequency, mass, rms, model["loss"],
            model["kappa"], model["horizon"], model["dt"] / 4
        ) for mass in arms]
        output.append(antithetic_average(test - control))
    return np.asarray(output)


def finite_support(model, options, spectra):
    original = np.asarray(model["hamiltonian_original"])
    rotation = np.asarray(model["interior_rotation"])
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(len(original)), atol=2e-14)
    ports = [model["source"], model["sink"]]
    np.testing.assert_allclose(rotation[ports], np.eye(len(original))[ports], atol=2e-14)
    np.testing.assert_allclose(rotation @ original @ rotation.T, model["hamiltonian_rotated"], atol=2e-14)
    rms = options["rms_over_nominal_hopping"]
    walkers = options["trajectories_per_arm"]
    amplitudes = options["added_bond_amplitudes_over_nominal_hopping"]
    quantile = NormalDist().inv_cdf(1 - 0.05 / (2 * len(amplitudes) * len(NETWORKS)))
    draws = draw_paths(model, walkers, options["seed"])
    rows = []
    notes = []
    for epsilon in amplitudes:
        matrices, note = matched_support(model, original, rotation, epsilon,
                                         options["added_bonds_zero_based"])
        coarse, coarse_error = sample(draws, matrices, [rms], spectra, model, model["dt"])
        fine, fine_error = sample(draws[:512], matrices, [rms], spectra, model, model["dt"] / 2)
        rk4 = rk4_pair_contrasts(model, matrices, spectra, draws[:128], rms)
        contrasts = coarse[:, 0, 0] - coarse[:, 0, 1]
        fine_contrasts = fine[:, 0, 0] - fine[:, 0, 1]
        deltas = 100 * np.mean(fine_contrasts - contrasts[:, :512], axis=1)
        ode_deltas = 100 * np.mean(rk4 - fine_contrasts[:, :128], axis=1)
        if max(np.max(abs(deltas)), np.max(abs(ode_deltas))) > 0.005:
            raise ArithmeticError("Paired integration checks exceeded the precision threshold")
        for index, network in enumerate(NETWORKS):
            marginal = interval(contrasts[index])
            simultaneous = interval(contrasts[index], quantile)
            rows.append(dict(epsilon_over_nominal_hopping=epsilon, rms=rms, network=network,
                             test_capture=float(coarse[index, 0, 0].mean()),
                             control_capture=float(coarse[index, 0, 1].mean()), **marginal,
                             simultaneous_mc_lo_pp=simultaneous["mc_lo_pp"],
                             simultaneous_mc_hi_pp=simultaneous["mc_hi_pp"],
                             paired_timestep_halving_change_pp=float(deltas[index]),
                             paired_rk4_minus_halved_change_pp=float(ode_deltas[index])))
        notes.append(dict(epsilon_over_nominal_hopping=epsilon, **note,
                          max_balance_error=max(coarse_error, fine_error),
                          interaction=interval(contrasts[0] - contrasts[1])))
        print(f"Equal support epsilon={epsilon:g} complete", flush=True)
    write_rows(OUT / "finite_common_support.csv", rows)
    write_json(OUT / "common_support_audit.json",
               dict(inputs=provenance((DESIGN, PROTOCOL)), seed=options["seed"],
                    trajectories_per_arm=walkers, simultaneous_z=quantile, checks=notes))


def harmonize_nominal(model, spectra):
    two_dose = read_json(TWO_DOSE)
    seed = np.random.SeedSequence(two_dose["evaluation_seed"]).spawn(2)[0]
    walkers = two_dose["walkers_per_arm"]
    draws = draw_paths(model, walkers, seed)
    matrices = [np.asarray(model[f"hamiltonian_{network}"]) for network in NETWORKS]
    doses = model["noise_rms_levels"]
    results, balance = sample(draws, matrices, doses, spectra, model, model["dt"])
    direct = [row for row in read_rows(DOSE_RESULTS)
              if row["case"] == "designed" and row["method"] == "known-H quadratic"]
    earlier = read_rows(EARLIER)
    rows, differences, checks = [], [], []
    for index, rms in enumerate(doses):
        contrasts = results[:, index, 0] - results[:, index, 1]
        for net_index, network in enumerate(NETWORKS):
            row = dict(network=network, rms=rms,
                       test_capture=float(results[net_index, index, 0].mean()),
                       control_capture=float(results[net_index, index, 1].mean()),
                       weak_prediction_pp=100 * rms**2 * model["weak_linear_difference"][net_index],
                       **interval(contrasts[net_index]))
            rows.append(row)
            previous = next(r for r in earlier if r["network"] == network and float(r["rms"]) == rms)
            shift = row["mean_pp"] - float(previous["mean_pp"])
            se = np.hypot(row["mc_se_pp"], float(previous["mc_se_pp"]))
            z = shift / se
            checks.append(dict(network=network, rms=rms, earlier_mean_pp=float(previous["mean_pp"]),
                               revised_minus_earlier_pp=shift, combined_independent_mc_se_pp=float(se),
                               pointwise_z=float(z), pointwise_normal_p=erfc(abs(z) / sqrt(2))))
            if rms in two_dose["evaluation_rms"]:
                reference = next(r for r in direct if r["network"] == network and float(r["rms"]) == rms)
                np.testing.assert_allclose(
                    [row["test_capture"], row["control_capture"], row["mean_pp"], POINTWISE_Z * row["mc_se_pp"]],
                    [float(reference[k]) for k in ("direct_capture_test", "direct_capture_control",
                                                  "direct_pp", "direct_mc_halfwidth_pp")],
                    rtol=0, atol=2e-13,
                )
        differences.append(dict(rms=rms, **interval(contrasts[0] - contrasts[1])))
    write_rows(OUT / "finite_noise_validation.csv", rows)
    write_rows(OUT / "difference_in_effects.csv", differences)
    write_json(OUT / "validation_audit.json",
               dict(inputs=provenance((DESIGN, PROTOCOL, EARLIER, TWO_DOSE, DOSE_RESULTS)),
                    quadrature_ranked_single_witness=True, evaluation_seed=two_dose["evaluation_seed"],
                    evaluation_seed_spawn_key=list(seed.spawn_key), trajectories_per_arm=walkers,
                    maximum_probability_balance_error=balance, contrasts=rows,
                    paired_interactions=differences, independent_earlier_run_comparison=checks))
    print("Harmonized direct validation matches Table 3 at RMS 0.35", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("nominal", "support"))
    args = parser.parse_args()
    model, options = read_json(DESIGN), read_json(PROTOCOL)
    spectra = [model["band_masses"][label] for label in ("test", "control")]
    if model["source"] != 0 or model["sink"] != len(model["hamiltonian_original"]) - 1:
        raise ValueError("Current propagation assumes the first and final sites are the ports")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage in (None, "nominal"):
        harmonize_nominal(model, spectra)
    if args.stage in (None, "support"):
        finite_support(model, options, spectra)


if __name__ == "__main__":
    main()
