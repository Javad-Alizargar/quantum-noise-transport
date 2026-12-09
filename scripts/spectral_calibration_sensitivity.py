"""Stress-test locked transport policies under synthetic site-energy error."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from matched_spectral_transfer import (
    PROTOCOL,
    ROOT,
    antithetic_average,
    draw_network,
    integrate_basis,
    line_phases,
    max_response_weights,
    propagate,
    write_rows,
)
from spectral_response import capture_response


RMS = 0.35
ERROR_LEVELS = (0.20, 0.70)
CALIBRATION_SEED = 123291207
UNCERTAINTY_SEED = 839291209
BOOTSTRAP_SEED = 120929413
UNCERTAINTY_DRAWS = 8
BOOTSTRAP_REPETITIONS = 5000
CONTRASTS = (
    ("plugin", "fmo"),
    ("plugin", "flat"),
    ("known", "plugin"),
    ("averaged", "plugin"),
    ("averaged", "flat"),
    ("averaged_fmo", "averaged_flat"),
    ("averaged_fmo", "averaged"),
    ("averaged_flat", "averaged"),
    ("averaged_fmo", "flat"),
    ("averaged_flat", "flat"),
)


def read_primary(primary, protocol):
    expected_sha = sha256(PROTOCOL.read_bytes()).hexdigest()
    frequencies = None
    spectra = None
    inputs = {}
    measured = {}
    ledger = {}
    for path in sorted(primary.glob("audit_[0-9][0-9]_[0-9][0-9].json")):
        audit = json.loads(path.read_text(encoding="utf-8"))
        if audit["protocol_sha256"] != expected_sha:
            raise ValueError(f"Primary protocol mismatch in {path.name}")
        ledger[path.name] = sha256(path.read_bytes()).hexdigest()
        new_frequencies = audit["source"]["frequency_nodes"]
        new_spectra = {arm: audit["spectra"][arm] for arm in ("flat", "fmo")}
        if frequencies is None:
            frequencies, spectra = new_frequencies, new_spectra
        if new_frequencies != frequencies or new_spectra != spectra:
            raise ValueError(f"Primary spectral-grid mismatch in {path.name}")
        for model in audit["network_inputs"]:
            index = model["network_id"]
            if index in inputs:
                raise ValueError(f"Duplicate primary network {index}")
            rng = np.random.default_rng(np.random.SeedSequence([protocol["target_draw_seed"], index]))
            expected = draw_network(rng, model["topology"], model["disorder"])
            np.testing.assert_array_equal(model["hamiltonian_scaled"], expected)
            inputs[index] = model
        csv_path = path.with_name(path.name.replace("audit_", "paired_outcomes_")).with_suffix(".csv")
        ledger[csv_path.name] = sha256(csv_path.read_bytes()).hexdigest()
        with csv_path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                if float(row["noise_rms_over_hopping"]) == RMS:
                    index = int(row["network_id"])
                    measured[index] = {arm: float(row[arm]) for arm in ("flat", "fmo", "response")}

    count = (len(protocol["topologies"]) * len(protocol["disorder_input_sd"])
             * protocol["networks_per_topology_disorder"])
    if sorted(inputs) != list(range(count)) or inputs.keys() != measured.keys():
        raise ValueError("Expected all locked primary runs with the RMS 0.35 endpoint")
    return (np.array(frequencies), {arm: np.array(mass) for arm, mass in spectra.items()},
            [(inputs[index], measured[index]) for index in sorted(inputs)], ledger)


def centered_normals(seed, index, count, sites):
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    values = rng.standard_normal((count, sites))
    return values - values.mean(axis=1, keepdims=True)


def locked_trajectories(protocol, frequencies, index, sites):
    rng = np.random.default_rng(np.random.SeedSequence([protocol["trajectory_seed"], index]))
    standard = rng.standard_normal((protocol["walkers"] // 2, sites, 2 * len(frequencies)))
    return np.concatenate((standard, -standard))


def analyze_network(item, *, protocol, frequencies, base):
    model, primary_capture = item
    index, topology, disorder = (model[name] for name in ("network_id", "topology", "disorder"))
    hamiltonian = np.array(model["hamiltonian_scaled"])
    sites = len(hamiltonian)
    horizon, dt = protocol["horizon_times_hopping"], protocol["time_step_times_hopping"]
    loss, kappa = protocol["loss_rate_over_hopping"], protocol["sink_rate_over_hopping"]
    lines = protocol["lines_per_band"]
    floor, ceiling = protocol["per_band_mass_minimum"], protocol["per_band_mass_maximum"]
    calibration_draw = centered_normals(CALIBRATION_SEED, index, 1, sites)[0]
    uncertainty = centered_normals(UNCERTAINTY_SEED, index, UNCERTAINTY_DRAWS // 2, sites)
    uncertainty = np.concatenate((uncertainty, -uncertainty))
    standard = locked_trajectories(protocol, frequencies, index, sites)
    basis = integrate_basis(frequencies, round(horizon / dt), dt)
    maximum_balance = 0.0

    def response_for(energies):
        _, response = capture_response(hamiltonian + np.diag(energies), 0, sites - 1, loss,
                                       kappa, horizon, frequencies)
        return response.reshape(-1, lines).mean(axis=1)

    def evaluate(mass):
        nonlocal maximum_balance
        np.testing.assert_allclose(np.sum(mass), 1, rtol=0, atol=2e-12)
        if min(mass) < floor - 2e-12 or max(mass) > ceiling + 2e-12:
            raise ArithmeticError("Policy violates the shared band limits")
        phase = line_phases(standard, mass, basis, lines)
        sample, balance = propagate(hamiltonian, sites - 1, dt, horizon, kappa, loss, phase, RMS)
        maximum_balance = max(maximum_balance, balance)
        return antithetic_average(sample)

    known = np.array(model["response_spectrum"])
    reference = {arm: evaluate(mass) for arm, mass in {**base, "known": known}.items()}
    discrepancy = max(abs(reference[arm].mean() - primary_capture[old])
                      for arm, old in (("fmo", "fmo"), ("flat", "flat"), ("known", "response")))
    if discrepancy > 2e-12:
        raise ArithmeticError(f"Primary replay mismatch on network {index}")

    outcomes, policies = [], []
    for level in ERROR_LEVELS:
        nominal = level * calibration_draw
        plugin_response = response_for(nominal)
        averaged_response = np.mean([response_for(nominal + level * draw)
                                     for draw in uncertainty], axis=0)
        plugin = max_response_weights(plugin_response, floor, ceiling)
        averaged = max_response_weights(averaged_response, floor, ceiling)
        new = {
            "plugin": plugin,
            "averaged": averaged,
            "averaged_fmo": (averaged + base["fmo"]) / 2,
            "averaged_flat": (averaged + base["flat"]) / 2,
        }
        arms = {**reference, **{arm: evaluate(mass) for arm, mass in new.items()}}
        row = {"network_id": index, "topology": topology, "disorder": disorder,
               "diag_error_sd": level, "actual_centered_diag_rms": float(np.std(nominal)),
               **{arm: float(values.mean()) for arm, values in arms.items()}}
        for left, right in CONTRASTS:
            delta = arms[left] - arms[right]
            label = f"{left}_minus_{right}"
            row[label] = float(delta.mean())
            row[f"{label}_mc_se"] = float(delta.std(ddof=1) / np.sqrt(len(delta)))
        outcomes.append(row)
        policies.append({"diag_error_sd":level, "nominal_response":plugin_response.tolist(),
                         "averaged_response":averaged_response.tolist(),
                         "mass_by_arm":{arm: mass.tolist() for arm, mass in new.items()}})

    return outcomes, {"network_id":index, "centered_standard_error":calibration_draw.tolist(),
                      "centered_uncertainty_draws":uncertainty.tolist(), "policies":policies,
                      "maximum_primary_replay_discrepancy":float(discrepancy),
                      "maximum_probability_balance_error":maximum_balance}


def summarize(outcomes, protocol):
    summaries = []
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    strata = [(topology, disorder) for topology in protocol["topologies"]
              for disorder in protocol["disorder_input_sd"]]
    labels = [f"{left}_minus_{right}" for left, right in CONTRASTS]
    for level in ERROR_LEVELS:
        level_rows = [row for row in outcomes if row["diag_error_sd"] == level]
        groups = [[row for row in level_rows if (row["topology"], row["disorder"]) == stratum]
                  for stratum in strata]
        if any(len(group) != protocol["networks_per_topology_disorder"] for group in groups):
            raise ValueError("Held-out topology/disorder strata are incomplete")
        draws_by_group = []
        for group in groups:
            values = np.array([[row[label] for label in labels] for row in group])
            pick = rng.integers(0, len(group), size=(BOOTSTRAP_REPETITIONS, len(group)))
            draws_by_group.append(values[pick].mean(axis=1))

        scopes = [("all", "all", level_rows, np.mean(draws_by_group, axis=0))]
        scopes.extend((topology, disorder, group, draws)
                      for (topology, disorder), group, draws in zip(strata, groups, draws_by_group))
        for topology, disorder, group, draws in scopes:
            for column, label in enumerate(labels):
                rows = np.array([row[label] for row in group])
                mc_se = np.linalg.norm([row[f"{label}_mc_se"] for row in group]) / len(group)
                low, high = np.quantile(draws[:, column], [0.025, 0.975])
                summaries.append({"diag_error_sd": level, "topology": topology,
                                  "disorder": disorder, "contrast": label,
                                  "network_count": len(group), "mean_pp": float(100 * rows.mean()),
                                  "bootstrap_lo_pp": float(100 * low),
                                  "bootstrap_hi_pp": float(100 * high),
                                  "mean_capture_mc_se_pp": float(100 * mc_se),
                                  "wins": int(np.count_nonzero(rows > 0))})
    return summaries


def compare_steps(models, details, protocol, frequencies, base):
    """Compare paired contrasts on the true network with greatest H norm."""
    position = int(np.argmax([np.linalg.norm(item[0]["hamiltonian_scaled"], ord=2) for item in models]))
    model = models[position][0]
    detail = details[position]
    hamiltonian = np.array(model["hamiltonian_scaled"])
    index, sites = model["network_id"], len(hamiltonian)
    standard = locked_trajectories(protocol, frequencies, index, sites)
    horizon, dt = protocol["horizon_times_hopping"], protocol["time_step_times_hopping"]
    kappa, loss = protocol["sink_rate_over_hopping"], protocol["loss_rate_over_hopping"]
    differences = {}
    for level in detail["policies"]:
        arms = {**base, **level["mass_by_arm"]}
        coarse, fine = {}, {}
        for resolution, table in ((dt, coarse), (dt / 2, fine)):
            basis = integrate_basis(frequencies, round(horizon / resolution), resolution)
            for arm, mass in arms.items():
                phases = line_phases(standard, np.asarray(mass), basis, protocol["lines_per_band"])
                values, _ = propagate(hamiltonian, sites - 1, resolution, horizon, kappa, loss, phases, RMS)
                table[arm] = float(values.mean())
        differences[str(level["diag_error_sd"])] = {
            f"{left}_minus_{right}":100 * ((fine[left]-fine[right])-(coarse[left]-coarse[right]))
            for left, right in CONTRASTS if left in arms and right in arms
        }
    worst = max(abs(value) for group in differences.values() for value in group.values())
    if worst > 0.1:
        raise ArithmeticError("Time-step halving materially changed a stress-test contrast")
    return {"maximum_norm_network_id":index, "contrast_change_pp":differences,
            "max_absolute_contrast_change_pp":worst}


def main():
    cli = ArgumentParser(description=__doc__)
    primary = ROOT / "results" / "matched_spectral_transfer"
    cli.add_argument("--primary", type=Path, default=primary)
    cli.add_argument("--output", type=Path, default=primary / "calibration")
    cli.add_argument("--jobs", type=int, default=1)
    args = cli.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    frequencies, base, models, ledger = read_primary(args.primary, protocol)
    evaluate = partial(analyze_network, protocol=protocol, frequencies=frequencies, base=base)
    if args.jobs == 1:
        raw = list(map(evaluate, models))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            raw = list(pool.map(evaluate, models))
    outcomes = [row for results, _ in raw for row in results]
    details = [detail for _, detail in raw]
    summaries = summarize(outcomes, protocol)
    audit = {
        "scope": "Exploratory calibration sensitivity on the original synthetic networks",
        "error": "One independent Gaussian site-energy error per network, centered to remove the unobservable global energy shift. Reuse the draw at both scale factors, in angular units of the locked hopping scale.",
        "calibration_prior": "The averaged response uses an illustrative Gaussian uncertainty model around the erroneous Hamiltonian. Four pairs of antithetic, centered standard-normal draws approximate the average response. This uncertainty model is not a device measurement.",
        "constraints": "True hopping, dynamics, topology, sink, normalization, band grid, spectral cap and floor, per-site RMS and trajectory random draws are locked to the primary comparison.",
        "comparators": "Plug-in optimizes the second-order response of the erroneous Hamiltonian. Averaged policy optimizes average response under the illustrative uncertainty model. Both 50/50 mixtures use the same averaged arm. Performance is evaluated with the primary phase-integral splitting method on the true Hamiltonian without refitting.",
        "intervals": "Percentile bootstrap by network, stratified by topology and disorder for the pooled estimate. Intervals are exploratory and unadjusted.",
        "rms":RMS, "calibration_error_levels":ERROR_LEVELS, "uncertainty_draws":UNCERTAINTY_DRAWS,
        "bootstrap_repetitions":BOOTSTRAP_REPETITIONS,
        "calibration_seed":CALIBRATION_SEED, "uncertainty_seed":UNCERTAINTY_SEED,
        "bootstrap_seed":BOOTSTRAP_SEED,
        "primary_archive_sha256":ledger,
        "protocol_sha256":sha256(PROTOCOL.read_bytes()).hexdigest(),
        "time_step_check":compare_steps(models, details, protocol, frequencies, base),
        "maximum_primary_replay_discrepancy":max(d["maximum_primary_replay_discrepancy"] for d in details),
        "maximum_probability_balance_error":max(d["maximum_probability_balance_error"] for d in details),
        "network_policies":details,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    write_rows(args.output / "paired_outcomes.csv", outcomes)
    write_rows(args.output / "contrasts.csv", summaries)
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n",
                                           encoding="utf-8")
    for row in summaries:
        if row["topology"] == "all":
            print(f"{row['diag_error_sd']:4.2f}  {row['contrast']:30s}"
                  f" {row['mean_pp']:+7.3f} pp [{row['bootstrap_lo_pp']:+7.3f},"
                  f" {row['bootstrap_hi_pp']:+7.3f}] wins {row['wins']:2d}/{row['network_count']}",
                  flush=True)


if __name__ == "__main__":
    main()
