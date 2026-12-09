"""Recover a locked weak spectral contrast from exact phase-kick capture data."""

import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov


ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "results/strong_witness/design/locked_design.json"
PROTOCOL = ROOT / "protocols/strong_isospectral_witness.json"
OUTPUT = ROOT / "results/paper_strengthening/phase_kick"


def capture(amplitudes, effects):
    return np.einsum("...i,...ij,...j->...", amplitudes.conj(), effects, amplitudes).real


def coherent_schedule(hamiltonian, design, times):
    """Compute exact no-click maps and capture effects, without a split step."""
    sites = len(hamiltonian)
    sink_operator = np.zeros((sites, sites))
    sink_operator[design["sink"], design["sink"]] = design["kappa"]
    generator = -1j * hamiltonian - (design["loss"] * np.eye(sites) + sink_operator) / 2
    adjoint = generator.conj().T
    # Integrate to infinity by the Lyapunov equation, then subtract the tail.
    infinite_effect = solve_continuous_lyapunov(adjoint, -sink_operator)
    np.testing.assert_allclose(adjoint @ infinite_effect + infinite_effect @ generator,
                               -sink_operator, rtol=0, atol=1e-13)
    propagators = np.array([expm(t * generator) for t in times])
    effects = infinite_effect - propagators.conj().swapaxes(1, 2) @ infinite_effect @ propagators
    effects[0] = 0
    return propagators, effects


def phase_kick_response(hamiltonian, design, steps, line_contrast):
    times = np.linspace(0, design["horizon"], steps + 1)
    covariance_contrast = np.cos(times[:, None] * np.asarray(design["frequencies"])) @ line_contrast
    propagators, effects = coherent_schedule(hamiltonian, design, times)
    source = design["source"]
    amplitudes = propagators[:, :, source]
    prior_capture = effects[:, source, source].real
    sites = len(hamiltonian)
    phase = np.exp(-0.5j * np.pi * np.eye(sites))
    phases = (phase, phase.conj())
    kernel = np.zeros_like(times)
    earlier_residual = 0.0
    capture_identity_residual = 0.0
    for lag in range(steps):
        count = steps + 1 - lag
        cross_contrast = np.zeros(count)
        earlier_contrast = np.zeros(count)
        later_contrast = np.zeros(count)
        for first, second in itertools.product(range(2), repeat=2):
            first_kick = amplitudes[:count, None, :] * phases[first]
            pre_second = first_kick @ propagators[lag].T
            early = prior_capture[:count, None] + capture(first_kick, effects[lag])
            late = capture(pre_second * phases[second], effects[:count][::-1, None])
            sign = (-1) ** (first + second) / 4
            cross_contrast += sign * (early + late).sum(axis=1)
            earlier_contrast += sign * early.sum(axis=1)
            later_contrast += sign * late.sum(axis=1)
        earlier_residual = max(earlier_residual, float(np.max(np.abs(earlier_contrast))))
        capture_identity_residual = max(capture_identity_residual,
                                        float(np.max(np.abs(cross_contrast - later_contrast))))
        kernel[lag] = np.trapz(cross_contrast, x=times[:count])
    np.testing.assert_allclose(earlier_residual, 0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(capture_identity_residual, 0, rtol=0, atol=1e-14)
    response = np.trapz(kernel * covariance_contrast, x=times)
    return float(response), earlier_residual, capture_identity_residual


def main():
    design = json.loads(DESIGN.read_text(encoding="utf-8"))
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    protocol_hash = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    if protocol_hash != design["protocol_digest_sha256"]:
        raise ValueError("The witness design and quadrature protocol do not match")

    test = np.asarray(design["band_masses"]["test"])
    control = np.asarray(design["band_masses"]["control"])
    lines_per_band = design["lines_per_band"]
    line_contrast = np.repeat((test - control) / lines_per_band, lines_per_band)
    locked_steps = protocol["verification_quadrature_steps"]
    rows = []
    for label, locked_response in zip(("original", "rotated"), design["weak_linear_difference"]):
        hamiltonian = np.asarray(design[f"hamiltonian_{label}"])
        responses = []
        for steps in (locked_steps // 4, locked_steps // 2, locked_steps, locked_steps * 2):
            response, earlier_error, identity_error = phase_kick_response(hamiltonian, design, steps, line_contrast)
            responses.append(response)
            rows.append({"network": label, "quadrature_steps": steps,
                         "phase_kick_coefficient": response, "locked_coefficient": locked_response,
                         "coefficient_minus_locked": response - locked_response,
                         "max_prior_capture_residual": earlier_error,
                         "max_full_minus_future_residual": identity_error})
            if steps == locked_steps:
                np.testing.assert_allclose(response, locked_response, rtol=0, atol=1e-10)
        if not abs(responses[-1] - responses[-2]) < abs(responses[-2] - responses[-3]):
            raise ArithmeticError("The phase-kick integral did not stabilize with refinement")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "phase_kick_coefficients.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    metadata = {"design_sha256": hashlib.sha256(DESIGN.read_bytes()).hexdigest(),
                "protocol_sha256": protocol_hash,
                "scope": "Ideal phase-kick capture probabilities, with no hardware sampling or overhead model.",
                "units": "Weak contrast in capture probability per squared detuning RMS in common hopping units."}
    (OUTPUT / "phase_kick_audit.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
