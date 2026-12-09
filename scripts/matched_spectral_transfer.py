"""Compare a deposited FMO spectrum with power- and passband-matched controls."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import brentq

from colored_screen import normalized, propagator, write_rows
from replay_klinger import acquire_inputs
from spectral_response import capture_response


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "protocols" / "matched_spectral_transfer.json"
HC_OVER_K = 1.438776877  # K cm


def bounded_weights(weights, floor, ceiling):
    """Allocate mass in proportion to positive weights until individual caps bind."""
    weights = np.array(weights, dtype=float, copy=True)
    weights /= weights.max()
    if np.any(weights <= 0) or not len(weights) * floor < 1 < len(weights) * ceiling:
        raise ValueError("Expected positive weights and a feasible bounded simplex")
    capacity = ceiling - floor

    def total(log_scale):
        return np.sum(floor + np.minimum(capacity, np.exp(log_scale + np.log(weights)))) - 1

    limit = -np.log(weights.min()) + np.log(capacity) + 1.0
    log_scale = brentq(total, min(-40.0, np.log(capacity)-40.0), limit, xtol=1e-13)
    return floor + np.minimum(capacity, np.exp(log_scale + np.log(weights)))


def max_response_weights(response, floor, ceiling):
    mass = np.full(len(response), floor)
    remaining = 1 - mass.sum()
    for band in np.argsort(-response, kind="stable"):
        increment = min(remaining, ceiling - floor)
        mass[band] += increment
        remaining -= increment
    np.testing.assert_allclose(mass.sum(), 1, atol=2e-14)
    return mass


def get_spectra(protocol, data_dir, offline):
    manifest = acquire_inputs(data_dir, offline)
    frequencies = np.loadtxt(data_dir / "frequencies.dat")
    coupling = np.loadtxt(data_dir / "g_xi.dat")
    if len(frequencies) != 59_367 or coupling.shape != (59_367, 24) or frequencies.min() <= 0:
        raise ValueError("Unexpected format for verified FMO normal-mode data")
    fmo = np.loadtxt(ROOT / "data" / "fmo_adolphs_renger.csv", delimiter=",")
    _, scale = normalized(fmo)
    omega = frequencies / scale
    diagonal = np.mean(coupling[:, protocol["source_columns_zero_based"]] ** 2, axis=1)
    variance = diagonal * frequencies ** 2 / np.tanh(HC_OVER_K * frequencies / (2*protocol["source_temperature_K"]))
    lo, hi = protocol["permitted_angular_band_over_hopping"]
    bands, lines = protocol["bands"], protocol["lines_per_band"]
    edges = np.linspace(lo, hi, bands + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    fine_edges = np.linspace(lo, hi, bands * lines + 1)
    represented = (fine_edges[:-1] + fine_edges[1:]) / 2
    native = np.histogram(omega, weights=variance, bins=edges)[0]
    retained = native.sum() / variance.sum()
    native /= native.sum()
    floor, ceiling = protocol["per_band_mass_minimum"], protocol["per_band_mass_maximum"]
    fmo_mass = bounded_weights(native, floor, ceiling)
    flat_mass = np.ones(bands) / bands
    target_centroid = fmo_mass @ centers

    def smooth_mass(slope):
        log_weights = slope * (centers - centers.mean())
        return bounded_weights(np.exp(log_weights - log_weights.max()), floor, ceiling)

    slope = brentq(lambda x: smooth_mass(x) @ centers - target_centroid, -30, 30, xtol=1e-13)
    centroid_mass = smooth_mass(slope)
    np.testing.assert_allclose(centroid_mass @ centers, target_centroid, atol=2e-11)
    source = {
        "source_scale_wavenumber_cm_inverse": float(scale), "source_manifest": manifest,
        "mode_count": len(frequencies), "variance_fraction_retained": float(retained),
        "native_in_band_mass": native.tolist(),
        "frequency_band_centers": centers.tolist(), "frequency_nodes": represented.tolist(),
        "fmo_centroid": float(target_centroid), "smooth_control_slope": float(slope),
        "fmo_effective_bands": float(1 / np.sum(fmo_mass ** 2)),
        "smooth_control_effective_bands": float(1 / np.sum(centroid_mass ** 2)),
    }
    return represented, {"flat": flat_mass, "fmo": fmo_mass, "centroid": centroid_mass}, source


def draw_network(rng, topology, disorder):
    if topology == "chain":
        count = 5
        bonds = [(i, i+1) for i in range(count - 1)]
    elif topology == "two_path":
        count = 6
        bonds = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 5), (1, 2), (3, 4)]
    else:
        raise ValueError(f"Unknown target topology: {topology}")
    h = np.diag(rng.normal(0, disorder, count))
    for (i, j), coupling in zip(bonds, rng.uniform(0.8, 1.2, len(bonds))):
        h[i, j] = h[j, i] = coupling
    result, _ = normalized(h)
    return result


def integrate_basis(frequencies, steps, dt):
    centers = (np.arange(steps) + 0.5) * dt
    angles = frequencies[:, None] * centers
    integrals = dt * np.sinc(frequencies * dt / (2*np.pi))
    return np.vstack((np.cos(angles) * integrals[:, None], np.sin(angles) * integrals[:, None]))


def line_phases(standard, band_mass, basis, lines):
    mass = np.repeat(band_mass / lines, lines)
    return standard @ (basis * np.sqrt(np.tile(mass, 2))[:, None])


def propagate(h, sink, dt, horizon, kappa, loss, phases=None, rms=0.0):
    """Strang splitting using exact loss integrals in the central diagonal step."""
    sites = len(h)
    steps = round(horizon / dt)
    np.testing.assert_allclose(steps * dt, horizon, atol=2e-12)
    walker_count = 1 if phases is None else phases.shape[0]
    if phases is not None and phases.shape != (walker_count, sites, steps):
        raise ValueError("Incorrect phase integral array")
    half = propagator(h, dt)
    decay_rates = np.full(sites, loss)
    decay_rates[sink] += kappa
    attenuation = np.exp(-0.5 * dt * decay_rates)
    budget = -np.expm1(-dt * decay_rates)
    sink_fraction = budget[sink] * kappa / decay_rates[sink]
    loss_fraction = np.divide(budget * loss, decay_rates, out=np.zeros(sites), where=decay_rates > 0)
    wave = np.zeros((walker_count, sites), dtype=complex)
    wave[:, 0] = 1
    capture = np.zeros(walker_count)
    gone = np.zeros(walker_count)
    for step in range(steps):
        middle = wave @ half.T
        population = np.abs(middle) ** 2
        capture += population[:, sink] * sink_fraction
        gone += population @ loss_fraction
        middle *= attenuation
        if phases is not None:
            middle *= np.exp(-1j * rms * phases[:, :, step])
        wave = middle @ half.T
    balance = np.max(abs(np.sum(np.abs(wave) ** 2, axis=1) + capture + gone - 1))
    if balance > 2e-10 or capture.min() < 0 or capture.max() > 1 + 2e-10:
        raise ArithmeticError(f"Capture or probability-balance check failed ({balance:.4g})")
    return capture, float(balance)


def antithetic_average(samples):
    low, high = np.split(samples, 2)
    return (low + high) / 2


def diagnostics(protocol, frequencies, base, basis):
    rng = np.random.default_rng(protocol["validation_draw_seed"])
    h = draw_network(rng, "two_path", 1.8)
    horizon, dt = protocol["horizon_times_hopping"], protocol["time_step_times_hopping"]
    loss, kappa = protocol["loss_rate_over_hopping"], protocol["sink_rate_over_hopping"]
    sink = len(h) - 1
    standard = rng.standard_normal((96, len(h), 2 * len(frequencies)))
    coarse = line_phases(standard, base["fmo"], basis, protocol["lines_per_band"])
    fine_basis = integrate_basis(frequencies, round(2*horizon/dt), dt/2)
    fine = line_phases(standard, base["fmo"], fine_basis, protocol["lines_per_band"])
    np.testing.assert_allclose(coarse, fine[..., ::2] + fine[..., 1::2], atol=2e-15)
    a, _ = propagate(h, sink, dt, horizon, kappa, loss, coarse, 0.9)
    b, _ = propagate(h, sink, dt/2, horizon, kappa, loss, fine, 0.9)

    coherent, _ = propagate(h, sink, dt, horizon, kappa, loss)
    shared = np.broadcast_to(coarse[:, :1], coarse.shape)
    common, _ = propagate(h, sink, dt, horizon, kappa, loss, shared, 0.9)
    np.testing.assert_allclose(common, coherent[0], atol=3e-12)
    disconnected, _ = propagate(np.zeros((2, 2)), 1, dt, horizon, kappa, loss)
    np.testing.assert_equal(disconnected[0], 0.0)
    trapped, _ = propagate(np.zeros((2, 2)), 0, dt, horizon, kappa, loss)
    np.testing.assert_allclose(trapped[0], kappa/(kappa+loss)*(-np.expm1(-(kappa+loss)*horizon)), atol=3e-12)
    drift = float(np.mean(b - a))
    if abs(drift) > 1e-3:
        raise ArithmeticError("Development time-step check failed")
    return {"dt_halving_mean_difference_pp": 100 * drift,
            "dt_halving_max_trajectory_difference_pp": 100 * float(np.max(abs(b-a))),
            "common_mode_difference": float(np.max(abs(common-coherent[0]))),
            "zero_links_and_exact_trap_passed": True}


def run(protocol, frequencies, base, index_start, index_stop):
    horizon, dt = protocol["horizon_times_hopping"], protocol["time_step_times_hopping"]
    kappa, loss = protocol["sink_rate_over_hopping"], protocol["loss_rate_over_hopping"]
    lines = protocol["lines_per_band"]
    basis = integrate_basis(frequencies, round(horizon/dt), dt)
    health = diagnostics(protocol, frequencies, base, basis)
    records = []
    detailed = []
    max_balance = 0.0
    max_coherent_discrepancy = 0.0
    index = -1
    for topology in protocol["topologies"]:
        for disorder in protocol["disorder_input_sd"]:
            for repetition in range(protocol["networks_per_topology_disorder"]):
                index += 1
                if not index_start <= index < index_stop:
                    continue
                model_rng = np.random.default_rng(np.random.SeedSequence([protocol["target_draw_seed"], index]))
                h = draw_network(model_rng, topology, disorder)
                sites = len(h)
                exact_coherent, curve = capture_response(h, 0, sites-1, loss, kappa, horizon, frequencies)
                mean_response = curve.reshape(-1, lines).mean(axis=1)
                policy = {**base, "response": max_response_weights(mean_response,
                          protocol["per_band_mass_minimum"], protocol["per_band_mass_maximum"])}
                cap_without_noise, balance = propagate(h, sites-1, dt, horizon, kappa, loss)
                max_coherent_discrepancy = max(max_coherent_discrepancy, abs(float(cap_without_noise[0] - exact_coherent)))
                rng = np.random.default_rng(np.random.SeedSequence([protocol["trajectory_seed"], index]))
                z = rng.standard_normal((protocol["walkers"]//2, sites, 2*len(frequencies)))
                antithetic = np.concatenate((z, -z))
                by_strength = [dict(coherent=np.full(len(z), cap_without_noise[0]))
                               for _ in protocol["rms_strengths_over_hopping"]]
                for arm, mass in policy.items():
                    np.testing.assert_allclose(np.sum(mass), 1, atol=2e-12)
                    assert min(mass) >= protocol["per_band_mass_minimum"] - 2e-12
                    assert max(mass) <= protocol["per_band_mass_maximum"] + 2e-12
                    phase = line_phases(antithetic, mass, basis, lines)
                    for strength, per_strength in zip(protocol["rms_strengths_over_hopping"], by_strength):
                        sample, balance = propagate(h, sites-1, dt, horizon, kappa, loss, phase, strength)
                        max_balance = max(max_balance, balance)
                        per_strength[arm] = antithetic_average(sample)
                for strength, values in zip(protocol["rms_strengths_over_hopping"], by_strength):
                    line = {"network_id":index, "topology":topology, "disorder":disorder,
                            "draw":repetition, "noise_rms_over_hopping":strength,
                            **{arm:float(values[arm].mean()) for arm in values}}
                    for left, right in (("fmo","flat"), ("fmo","centroid"), ("fmo","response"),
                                        ("fmo","coherent"), ("response","flat"), ("response","coherent")):
                        contrast = values[left] - values[right]
                        pleft = policy.get(left, np.zeros_like(mean_response))
                        pright = policy.get(right, np.zeros_like(mean_response))
                        label = f"{left}_minus_{right}"
                        line[label] = float(contrast.mean())
                        line[f"{label}_mc_se"] = float(contrast.std(ddof=1)/np.sqrt(len(contrast)))
                        line[f"{label}_predicted"] = float(strength**2 * (pleft - pright) @ mean_response)
                    records.append(line)
                detailed.append({"network_id":index, "topology":topology, "disorder":disorder,
                                 "hamiltonian_scaled":h.tolist(), "coherent_exact":float(exact_coherent),
                                 "response_by_band":mean_response.tolist(),
                                 "response_spectrum":policy["response"].tolist()})
                if len(detailed) % 4 == 0:
                    print(f"Completed {len(detailed)} networks in partition {index_start}:{index_stop}", flush=True)
    health.update({"maximum_probability_balance_error":max_balance,
                   "maximum_coherent_time_discretization_difference":max_coherent_discrepancy})
    return records, detailed, health


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=ROOT/"results"/"matched_spectral_transfer")
    cli.add_argument("--data-dir", type=Path, default=ROOT/"data"/"upstream"/"klinger")
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--stop", type=int, default=48)
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    frequencies, base, source = get_spectra(protocol, args.data_dir, args.offline)
    records, inputs, checks = run(protocol, frequencies, base, args.start, args.stop)
    if not records:
        raise ValueError("The selected partition is empty")
    part = f"{args.start:02d}_{args.stop:02d}"
    write_rows(args.output/f"paired_outcomes_{part}.csv", records)
    audit = {"protocol_sha256":sha256(PROTOCOL.read_bytes()).hexdigest(), "source":source,
             "spectra":{name:values.tolist() for name,values in base.items()}, "checks":checks,
             "network_inputs":inputs, "numpy":np.__version__, "scipy":scipy.__version__}
    (args.output/f"audit_{part}.json").write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n", encoding="utf-8")
