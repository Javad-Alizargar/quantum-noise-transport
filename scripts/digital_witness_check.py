"""Emulate the locked four-site witness with ideal gates and a first-click sink.

Run from the repository with ONE BLAS thread for the small matrix products.
This channel simulation has no device measurements or shot sampling.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm


ROOT = Path(__file__).resolve().parents[1]
LOCKED = ROOT / "results" / "strong_witness" / "design" / "locked_design.json"
ARCHIVED = LOCKED.with_name("finite_noise_validation.csv")
OUTPUT = ROOT / "results" / "paper_strengthening" / "digital"
CLOCKS = (0.20, 0.10, 0.05, 0.025, 0.0125, 0.00625)
NETWORKS = ("original", "rotated")
ARMS = ("test", "control")
ODE_PAIRS = 256


def step_count(horizon, dt):
    steps = round(horizon / dt)
    np.testing.assert_allclose(steps * dt, horizon, rtol=0, atol=1e-12)
    return steps


def gate_half_step(matrix, dt):
    """Serialize half an evolution interval as symmetric onsite/exchange gates."""
    site_phase = np.exp(-1j * dt * np.diag(matrix) / 4)
    unitary = np.diag(site_phase)
    edge_indices = np.argwhere(np.triu(matrix != 0, k=1))
    for i, j in np.concatenate((edge_indices, edge_indices[::-1])):
        angle = matrix[i, j] * dt / 4
        left, right = unitary[[i, j]].copy()
        unitary[i] = np.cos(angle) * left - 1j * np.sin(angle) * right
        unitary[j] = -1j * np.sin(angle) * left + np.cos(angle) * right
    return site_phase[:, None] * unitary


def interior_rotation(angle, sites):
    """Build the middle-site real rotation from exchange and a virtual phase."""
    exchange = np.eye(sites, dtype=np.complex128)
    exchange[1:3, 1:3] = [[np.cos(angle), -1j * np.sin(angle)], [-1j * np.sin(angle), np.cos(angle)]]
    phase = np.ones(sites, dtype=np.complex128)
    phase[2] = 1j
    return phase[:, None] * exchange * phase.conj()[None, :]


def exact_intervals(coefficients, frequencies, dt, steps):
    times = (np.arange(steps) + 0.5) * dt
    angles = frequencies[:, None] * times
    widths = dt * np.sinc(frequencies * dt / (2 * np.pi))
    quadratures = np.concatenate((np.cos(angles), np.sin(angles)))
    return coefficients @ (quadratures * np.tile(widths, 2)[:, None])


def first_click(half, phase, source, sink, dt, horizon, kappa, loss):
    """Return exact first-click probabilities, averaged over the within-bin clock."""
    steps = step_count(horizon, dt)
    shot_count = 1 if phase is None else len(phase)
    wave = np.zeros((shot_count, len(half)), dtype=np.complex128)
    wave[:, source] = 1
    no_click_factor = np.exp(-kappa * dt / 2)
    click_fraction = -np.expm1(-kappa * dt)
    weighted_fraction = (kappa / (kappa + loss)) * -np.expm1(-(kappa + loss) * dt)
    weights = np.exp(-loss * dt * np.arange(steps)) * weighted_fraction
    capture = np.zeros(shot_count)
    unweighted_capture = np.zeros(shot_count)
    for n, weight in enumerate(weights):
        wave = wave @ half.T
        if phase is not None:
            wave *= np.exp(-1j * phase[:, :, n])
        sink_population = np.abs(wave[:, sink]) ** 2
        unweighted_capture += click_fraction * sink_population
        capture += weight * sink_population
        wave[:, sink] *= no_click_factor
        wave = wave @ half.T
    survival = np.sum(np.abs(wave) ** 2, axis=1)
    balance = np.max(np.abs(unweighted_capture + survival - 1))
    assert balance < 2e-10
    assert np.all((capture >= 0) & (capture <= unweighted_capture + 1e-14))
    return capture, float(balance)


def direct_ode(matrix, coefficients, frequencies, source, sink, dt, horizon, kappa, loss):
    """Integrate unnormalized amplitudes and instantaneous flux with unsplit RK4."""
    steps = step_count(horizon, dt)
    angles = frequencies[:, None] * ((dt / 2) * np.arange(2 * steps + 1))
    onsite_noise = coefficients @ np.vstack((np.cos(angles), np.sin(angles)))
    # Time-major storage permits contiguous slices of all trajectories.
    onsite_noise = np.ascontiguousarray(np.moveaxis(onsite_noise, -1, 0))
    generator = -1j * matrix - (loss / 2) * np.eye(len(matrix))
    generator[sink, sink] -= kappa / 2
    wave = np.zeros((len(coefficients), len(matrix)), dtype=np.complex128)
    wave[:, source] = 1
    capture = np.zeros(len(coefficients))

    def derivative(state, local_noise):
        return state @ generator.T - 1j * local_noise * state

    for n in range(0, 2 * steps, 2):
        k1 = derivative(wave, onsite_noise[n])
        stage2 = wave + (dt / 2) * k1
        k2 = derivative(stage2, onsite_noise[n + 1])
        stage3 = wave + (dt / 2) * k2
        k3 = derivative(stage3, onsite_noise[n + 1])
        stage4 = wave + dt * k3
        k4 = derivative(stage4, onsite_noise[n + 2])
        capture += kappa * dt / 6 * (
            np.abs(wave[:, sink]) ** 2 + 2 * np.abs(stage2[:, sink]) ** 2
            + 2 * np.abs(stage3[:, sink]) ** 2 + np.abs(stage4[:, sink]) ** 2
        )
        wave += dt / 6 * (k1 + 2 * (k2 + k3) + k4)
    return capture


def coherent_ports(half_steps, endpoints, dt, horizon, kappa, loss):
    propagators = []
    for half in half_steps.values():
        attenuation = np.full(len(half), np.exp(-loss * dt / 2))
        attenuation[endpoints[1]] *= np.exp(-kappa * dt / 2)
        propagators.append(half @ (attenuation[:, None] * half))
    powers = [np.eye(len(half_steps[NETWORKS[0]]), dtype=np.complex128) for _ in NETWORKS]
    maximum_error = 0
    for _ in range(step_count(horizon, dt)):
        powers = [gate @ power for gate, power in zip(propagators, powers)]
        difference = powers[0][np.ix_(endpoints, endpoints)] - powers[1][np.ix_(endpoints, endpoints)]
        maximum_error = max(maximum_error, float(np.max(np.abs(difference))))
    return maximum_error


def paired_mean(samples):
    positive, negative = np.split(samples, 2)
    return (positive + negative) / 2


def mean_se_pp(samples):
    return 100 * float(np.mean(samples)), 100 * float(np.std(samples, ddof=1)) / np.sqrt(len(samples))


def contrasts(arms):
    differences = {name: paired_mean(arms[name]["test"] - arms[name]["control"]) for name in NETWORKS}
    differences["interaction"] = differences["original"] - differences["rotated"]
    return differences


def compare_on_subset(ode, gate, count, dt):
    rows = []
    for label, direct in ode.items():
        delta = gate[label][:count] - direct
        mean, se = mean_se_pp(delta)
        rows.append({
            "contrast": label,
            "gate_clock_Jstar_inv": dt,
            "independent_pairs": count,
            "gate_mean_pp": mean_se_pp(gate[label][:count])[0],
            "ode_mean_pp": mean_se_pp(direct)[0],
            "gate_minus_ode_pp": mean,
            "gate_minus_ode_mc_se_pp": se,
            "maximum_pair_absolute_difference_pp": 100 * float(np.max(np.abs(delta))),
        })
    return rows


def summarize_gates(gate_results, gate_arms, reference, horizon):
    rows = []
    for dt, distributions in gate_results.items():
        for label, estimates in distributions.items():
            mean, se = mean_se_pp(estimates)
            archive_bias, archive_bias_se = mean_se_pp(estimates - reference[label])
            finest_bias, finest_bias_se = mean_se_pp(estimates - gate_results[CLOCKS[-1]][label])
            rows.append({
                "clock_Jstar_inv": dt,
                "capture_collisions": step_count(horizon, dt),
                "contrast": label,
                "test_capture": float(np.mean(gate_arms[dt][label]["test"])) if label in NETWORKS else None,
                "control_capture": float(np.mean(gate_arms[dt][label]["control"])) if label in NETWORKS else None,
                "mean_pp": mean,
                "mc_se_pp": se,
                "mc_lo_pp": mean - 1.96 * se,
                "mc_hi_pp": mean + 1.96 * se,
                "minus_locked_dense_pp": archive_bias,
                "minus_locked_dense_mc_se_pp": archive_bias_se,
                "minus_finest_gate_pp": finest_bias,
                "minus_finest_gate_mc_se_pp": finest_bias_se,
            })
        assert mean_se_pp(distributions["original"])[0] > 0
        assert mean_se_pp(distributions["rotated"])[0] < 0
    return rows


def check_limiting_cases(source, sink, horizon, kappa, loss, dt):
    disconnected = np.zeros((4, 4))
    half = gate_half_step(disconnected, dt)
    isolated_capture, isolated_balance = first_click(half, None, source, sink, dt, horizon, kappa, loss)
    prepared_sink, sink_balance = first_click(half, None, sink, sink, dt, horizon, kappa, loss)
    target = kappa / (kappa + loss) * -np.expm1(-(kappa + loss) * horizon)
    np.testing.assert_equal(isolated_capture[0], 0)
    np.testing.assert_allclose(prepared_sink[0], target, rtol=0, atol=5e-13)
    return {
        "disconnected_source_capture": float(isolated_capture[0]),
        "isolated_populated_sink_absolute_error": float(abs(prepared_sink[0] - target)),
        "maximum_limiting_case_probability_balance_error": max(isolated_balance, sink_balance),
    }


def write_csv(name, rows):
    with (OUTPUT / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    locked = json.loads(LOCKED.read_text(encoding="utf-8"))
    matrices = {name: np.array(locked[f"hamiltonian_{name}"]) for name in NETWORKS}
    frequencies = np.array(locked["frequencies"])
    source, sink, horizon, kappa, loss = (locked[key] for key in ("source", "sink", "horizon", "kappa", "loss"))
    rotation = interior_rotation(locked["interior_rotation_radians"], len(matrices["original"]))
    np.testing.assert_allclose(rotation, locked["interior_rotation"], rtol=0, atol=1e-14)
    # Largest locked drive is the prespecified hardware shot-budget comparison.
    rms = max(locked["noise_rms_levels"])
    pairs = locked["walkers"] // 2
    gaussian = np.random.default_rng(locked["validation_seed"]).standard_normal(
        (pairs, len(matrices["original"]), 2 * len(frequencies))
    )
    standard = np.concatenate((gaussian, -gaussian))
    coefficients = {}
    for arm in ARMS:
        lines = locked["lines_per_band"]
        line_masses = np.repeat(np.array(locked["band_masses"][arm]) / lines, lines)
        coefficients[arm] = rms * standard * np.sqrt(np.tile(line_masses, 2))

    gate_results = {}
    gate_arms = {}
    matched_results = {}
    matched_arms = {}
    noiseless_rows = []
    archived_capture = {}
    archive_reproduction = {}
    maximum_balance = 0
    maximum_unitarity_error = 0
    for dt in CLOCKS:
        steps = step_count(horizon, dt)
        half_steps = {name: gate_half_step(matrix, dt) for name, matrix in matrices.items()}
        matched_half = rotation @ half_steps["original"] @ rotation.conj().T
        for half in half_steps.values():
            deviation = half.conj().T @ half - np.eye(len(half))
            maximum_unitarity_error = max(maximum_unitarity_error, float(np.max(np.abs(deviation))))
        captures = {
            name: float(first_click(half, None, source, sink, dt, horizon, kappa, loss)[0][0])
            for name, half in half_steps.items()
        }
        port_error = coherent_ports(half_steps, (source, sink), dt, horizon, kappa, loss)
        matched_port_error = coherent_ports(
            {"original": half_steps["original"], "rotated": matched_half},
            (source, sink), dt, horizon, kappa, loss,
        )
        matched_capture = first_click(matched_half, None, source, sink, dt, horizon, kappa, loss)[0][0]
        assert matched_port_error < 2e-10
        np.testing.assert_allclose(matched_capture, captures["original"], rtol=0, atol=2e-10)
        noiseless_rows.append({
            "clock_Jstar_inv": dt,
            "capture_collisions": steps,
            "original_capture": captures["original"],
            "rotated_capture": captures["rotated"],
            "original_minus_rotated_capture_pp": 100 * (captures["original"] - captures["rotated"]),
            "maximum_complex_port_block_difference": port_error,
            "matched_rotated_capture": float(matched_capture),
            "original_minus_matched_rotated_capture_pp": 100 * float(captures["original"] - matched_capture),
            "maximum_matched_complex_port_block_difference": matched_port_error,
        })
        by_network = {name: {} for name in NETWORKS}
        matched_rotated = {}
        for arm in ARMS:
            phase = exact_intervals(coefficients[arm], frequencies, dt, steps)
            for name in NETWORKS:
                samples, balance = first_click(half_steps[name], phase, source, sink, dt, horizon, kappa, loss)
                by_network[name][arm] = samples
                maximum_balance = max(maximum_balance, balance)
                if dt == locked["dt"]:
                    dense_half = expm((-1j * dt / 2) * matrices[name])
                    dense, _ = first_click(dense_half, phase, source, sink, dt, horizon, kappa, loss)
                    archived_capture.setdefault(name, {})[arm] = dense
            # Keep the virtual detuning in the physical site basis of the rotated chip.
            matched_rotated[arm], balance = first_click(matched_half, phase, source, sink, dt, horizon, kappa, loss)
            maximum_balance = max(maximum_balance, balance)
            del phase
        gate_results[dt] = contrasts(by_network)
        gate_arms[dt] = by_network
        matched_arms[dt] = {"original": by_network["original"], "rotated": matched_rotated}
        matched_results[dt] = contrasts(matched_arms[dt])
        print(
            f"Clock {dt:g}, {steps} collisions: "
            f"{mean_se_pp(gate_results[dt]['original'])[0]:+.8f} pp and "
            f"{mean_se_pp(gate_results[dt]['rotated'])[0]:+.8f} pp "
            f"({mean_se_pp(matched_results[dt]['rotated'])[0]:+.8f} pp with matched coherent compilation)",
            flush=True,
        )

    reference = contrasts(archived_capture)
    with ARCHIVED.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if float(row["rms"]) != rms:
                continue
            name = row["network"]
            reproduced = mean_se_pp(reference[name])[0]
            errors = {
                f"{arm}_probability_error": abs(float(np.mean(archived_capture[name][arm])) - float(row[f"{arm}_capture"]))
                for arm in ARMS
            }
            errors["contrast_error_pp"] = abs(reproduced - float(row["mean_pp"]))
            assert max(errors.values()) < 5e-10
            archive_reproduction[name] = errors

    rows = summarize_gates(gate_results, gate_arms, reference, horizon)
    matched_rows = summarize_gates(matched_results, matched_arms, reference, horizon)

    indices = np.r_[0:ODE_PAIRS, pairs:pairs + ODE_PAIRS]
    ode_checks = {}
    for dt in CLOCKS[-2:]:
        ode_capture = {name: {} for name in NETWORKS}
        for arm in ARMS:
            for name, matrix in matrices.items():
                ode_capture[name][arm] = direct_ode(
                    matrix, coefficients[arm][indices], frequencies, source, sink, dt, horizon, kappa, loss
                )
        ode_checks[dt] = contrasts(ode_capture)
        print(f"Unsplit RK4 at step {dt:g} completed on {ODE_PAIRS} independent pairs", flush=True)
    ode_reference = ode_checks[CLOCKS[-1]]
    ode_rows = [
        row for dt in CLOCKS for row in compare_on_subset(ode_reference, gate_results[dt], ODE_PAIRS, dt)
    ]
    matched_ode_rows = [
        row for dt in CLOCKS for row in compare_on_subset(ode_reference, matched_results[dt], ODE_PAIRS, dt)
    ]
    ode_refinement = {}
    for label, fine in ode_reference.items():
        difference = ode_checks[CLOCKS[-2]][label] - fine
        ode_refinement[label] = {
            "mean_change_pp": mean_se_pp(difference)[0],
            "maximum_pair_absolute_change_pp": 100 * float(np.max(np.abs(difference))),
        }
        assert ode_refinement[label]["maximum_pair_absolute_change_pp"] < 0.0001
    for row in ode_rows + matched_ode_rows:
        if row["gate_clock_Jstar_inv"] == CLOCKS[-1]:
            assert row["maximum_pair_absolute_difference_pp"] < 0.01
    assert maximum_unitarity_error < 1e-13
    cases = check_limiting_cases(source, sink, horizon, kappa, loss, locked["dt"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv("digital_convergence.csv", rows)
    write_csv("port_matched_digital_convergence.csv", matched_rows)
    write_csv("noiseless_port_convergence.csv", noiseless_rows)
    write_csv("direct_ode_check.csv", ode_rows)
    write_csv("port_matched_direct_ode_check.csv", matched_ode_rows)
    report = {
        "scope": "Ideal number-conserving gates and capture ancilla. Modeled probabilities, no hardware data or shot noise.",
        "timestamp_score": "First-click scores are averaged over the conditional truncated-exponential jump time within the recorded bin and discounted by uniform competing loss.",
        "matched_coherent_compilation": "The rotated coherent half-step is the original compiled half-step conjugated by the locked interior rotation. Virtual onsite phases act in the respective physical site bases.",
        "max_matched_noiseless_complex_port_block_difference": max(
            row["maximum_matched_complex_port_block_difference"] for row in noiseless_rows
        ),
        "units": "Clock in inverse Jstar, strengths in Jstar, all pp columns in percentage points.",
        "locked_design_sha256": hashlib.sha256(LOCKED.read_bytes()).hexdigest(),
        "validation_seed": locked["validation_seed"],
        "standard_normals_sha256_little_endian_f64": hashlib.sha256(standard.astype("<f8", copy=False).tobytes()).hexdigest(),
        "independent_antithetic_pairs": pairs,
        "rms_Jstar": rms,
        "original_dense_clock_Jstar_inv": locked["dt"],
        "max_raw_first_click_probability_balance_error": maximum_balance,
        "maximum_coherent_half_step_unitarity_error": maximum_unitarity_error,
        "replication_error_against_archived_dense_split": archive_reproduction,
        "limiting_cases": cases,
        "unsplit_rk4": {
            "independent_antithetic_pairs": ODE_PAIRS,
            "subset_first_n_pairs_in_locked_array": True,
            "clock_refinement_Jstar_inv": list(CLOCKS[-2:]),
            "coarse_minus_fine": ode_refinement,
        },
        "uncertainty": "Monte Carlo standard errors and normal intervals across independent antithetic pairs, with paired common random numbers across arms and clocks.",
    }
    (OUTPUT / "digital_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
