"""Fixed-rms classical colored-detuning transport feasibility screen."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
TAUS = (0.08, 0.20, 0.45, 0.90, 1.80, 3.20)
RMS = 1.5
TRAP = 1.0
LOSS = 0.02
HORIZON = 14.0
SEED = 60713


def normalized(h):
    hopping = h - np.diag(h.diagonal())
    scale = np.sqrt(np.sum(abs(hopping) ** 2) / len(h))
    return (h - np.eye(len(h)) * np.trace(h) / len(h)) / scale, scale


def propagator(h, dt):
    eigenvalue, eigenvectors = np.linalg.eigh(h)
    return (eigenvectors * np.exp(-0.5j * dt * eigenvalue)) @ eigenvectors.T.conj()


def ou_noise(rng, count, sites, sigma, tau, dt):
    """Yield exact interval integrals of an independent stationary OU detuning."""
    r = np.exp(-dt / tau)
    one_minus_r = -np.expm1(-dt / tau)
    coef_x = sigma * np.sqrt(-np.expm1(-2 * dt / tau))
    integral_var = 2 * sigma**2 * tau * (
        dt - 2 * tau * one_minus_r + 0.5 * tau * (-np.expm1(-2 * dt / tau))
    )
    covariance = sigma**2 * tau * one_minus_r**2
    coef_a = covariance / coef_x
    coef_b = np.sqrt(max(0, integral_var - coef_a**2))
    x = sigma * rng.standard_normal((count, sites))
    while True:
        z1 = rng.standard_normal(x.shape)
        z2 = rng.standard_normal(x.shape)
        yield tau * one_minus_r * x + coef_a * z1 + coef_b * z2
        x = r * x + coef_x * z1


def transport(h, start, trap, tau, dt, count, seed, coarsen=1):
    """Propagate one excitation and account for loss and capture at every step."""
    sites = len(h)
    steps = round(HORIZON / dt)
    assert abs(steps * dt - HORIZON) < 1e-10 and steps % coarsen == 0
    dt_coarse = dt * coarsen
    half = propagator(h, dt_coarse)
    losses = np.full(sites, LOSS)
    losses[trap] += TRAP
    amplitude_decay = np.exp(-0.5 * dt_coarse * losses)
    lost_fraction = -np.expm1(-dt_coarse * losses)
    trap_fraction = lost_fraction[trap] * TRAP / losses[trap]
    loss_fraction = lost_fraction * LOSS / losses
    wave = np.zeros((count, sites), dtype=np.complex128)
    wave[:, start] = 1
    capture = np.zeros(count)
    loss = np.zeros(count)
    if tau is not None:
        rng = np.random.default_rng(seed)
        noise = ou_noise(rng, count, sites, RMS, tau, dt)
    for _ in range(steps // coarsen):
        center = wave @ half.T
        local_population = abs(center) ** 2
        capture += local_population[:, trap] * trap_fraction
        loss += local_population @ loss_fraction
        phase = sum(next(noise) for _ in range(coarsen)) if tau is not None else 0
        wave = (center * amplitude_decay * np.exp(-1j * phase)) @ half.T
    balance = np.max(abs(np.sum(abs(wave) ** 2, axis=1) + capture + loss - 1))
    if balance > 2e-10 or np.any(capture < 0) or np.any(capture > 1 + 2e-10):
        raise ArithmeticError(f"Probability balance error {balance:.3g}")
    return capture, float(balance)


def summarize(x):
    return {"mean": float(np.mean(x)), "mc_se": float(np.std(x, ddof=1) / np.sqrt(len(x)))}


def paired(x, baseline):
    return summarize(x - baseline)


def median_gap_tau(h):
    """Set the bath-color scale without computing target transport outcomes."""
    adjacent = abs(np.diff(h.diagonal()))
    return np.clip(1 / max(np.median(adjacent), 1e-15), min(TAUS), max(TAUS))


def target_chain(rng, disorder, n=5):
    h = np.diag(rng.normal(0, disorder, n))
    ids = np.arange(n - 1)
    h[ids, ids + 1] = h[ids + 1, ids] = 1.0
    return normalized(h)[0]


def write_rows(destination, rows):
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw_summary(destination, fmo_rows, aggregate, locked_tau):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, (source, target) = plt.subplots(1, 2, figsize=(9.0, 3.55), layout="constrained")
    source_means = [row for row in fmo_rows if row["initial_site"] == "both_mean"]
    capture = [100 * row["mean"] for row in source_means]
    source.axhline(capture[0], color="#656b74", linestyle="--", label="No added noise")
    source.semilogx(TAUS, capture[1:], marker="o", color="#266383", label="FMO transport")
    source.scatter([locked_tau], [capture[1 + TAUS.index(locked_tau)]],
                   color="#bc5533", zorder=5, label="Selected correlation time")
    source.set(title="FMO model", xlabel=r"Detuning correlation time, $\tau J_*$",
               ylabel="Sink capture by the fixed time (%)", ylim=(0, 29))
    source.legend(frameon=False, fontsize=8)
    x = np.arange(len(aggregate))
    for i, (role, color, name) in enumerate((
            ("coherent", "#656b74", "No added noise"),
            ("short_memory", "#266383", "Short-memory control"),
            ("fmo_locked", "#bc5533", "FMO-selected time"),
            ("gap_rule", "#10745a", "Target gap rule"))):
        rows = [group[role] for group in aggregate.values()]
        target.errorbar(x + 0.11 * (i - 1.5), [100 * row["mean"] for row in rows],
                        yerr=[100 * row["chain_sem"] for row in rows], marker="o",
                        color=color, linestyle="none", capsize=3, label=name)
    target.set(title="Engineered 5-site chains", xlabel="Disorder SD / nearest-neighbor coupling",
               ylabel="Mean sink capture (%)", xticks=x, xticklabels=list(aggregate), ylim=(0, 98))
    target.legend(frameon=False, fontsize=8)
    for axis in (source, target):
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    figure.savefig(destination / "colored_transport.pdf",
                   metadata={"CreationDate": None, "ModDate": None})
    figure.savefig(destination / "colored_transport.png", dpi=240)
    plt.close(figure)


def run(source, output, walkers, per_stratum):
    raw = np.loadtxt(source, delimiter=",")
    if raw.shape != (7, 7) or not np.allclose(raw, raw.T):
        raise ValueError("Expected an unlabeled real, symmetric 7 by 7 Hamiltonian CSV")
    fmo, scale = normalized(raw)
    dt = 0.05
    controls = {"disconnected_capture": None, "trapped_initial_capture": None,
                "trapped_initial_exact": TRAP / (TRAP + LOSS) * -np.expm1(-(TRAP + LOSS) * HORIZON)}
    controls["disconnected_capture"] = float(transport(np.zeros((2, 2)), 0, 1, None, dt, 2, 1)[0][0])
    controls["trapped_initial_capture"] = float(transport(np.zeros((2, 2)), 1, 1, None, dt, 2, 1)[0][0])
    assert controls["disconnected_capture"] == 0
    assert abs(controls["trapped_initial_capture"] - controls["trapped_initial_exact"]) < 1e-12

    fmo_rows = []
    max_balance = 0.0
    for tau in (None, *TAUS):
        fmo_p = []
        for start in (0, 5):
            y, balance = transport(fmo, start, 2, tau, dt, walkers, SEED + start)
            max_balance = max(max_balance, balance)
            fmo_rows.append({"initial_site": start + 1, "tau_J": "off" if tau is None else tau, **summarize(y)})
            fmo_p.append(float(y.mean()))
        fmo_rows.append({"initial_site": "both_mean", "tau_J": "off" if tau is None else tau,
                         "mean": float(np.mean(fmo_p)), "mc_se": ""})
    source_rows = [x for x in fmo_rows if x["initial_site"] == "both_mean" and x["tau_J"] != "off"]
    locked_tau = max(source_rows, key=lambda x: x["mean"])["tau_J"]

    target_rows = []
    rng = np.random.default_rng(SEED + 100000)
    convergence = []
    for disorder in (0.5, 1.5, 3.0):
        for case in range(per_stratum):
            h = target_chain(rng, disorder)
            case_seed = SEED + 100 + int(10 * disorder) * 1000 + case
            all_cases = {}
            for tau in (None, *TAUS, float(median_gap_tau(h))):
                if tau in all_cases:
                    continue
                y, balance = transport(h, 0, 4, tau, dt, walkers, case_seed)
                max_balance = max(max_balance, balance)
                all_cases[tau] = y
            gap_tau = float(median_gap_tau(h))
            # The oracle selects with independent noise draws to avoid a winner's-curse
            # from scoring multiple trajectories on the same sample.
            selection = []
            for candidate in TAUS:
                y, balance = transport(h, 0, 4, candidate, dt, walkers, case_seed + 900000)
                max_balance = max(max_balance, balance)
                selection.append(y.mean())
            best_tau = TAUS[int(np.argmax(selection))]
            conditions = (
                ("coherent", None), ("fmo_locked", locked_tau), ("short_memory", min(TAUS)),
                ("gap_rule", gap_tau), ("target_grid_oracle", best_tau),
            )
            for label, tau in conditions:
                y = all_cases[tau]
                target_rows.append({"disorder_W_over_bond": disorder, "case": case, "condition": label,
                                    "tau_J": "off" if tau is None else tau, **summarize(y),
                                    "difference_vs_coherent": paired(y, all_cases[None])["mean"],
                                    "difference_vs_short_memory": paired(y, all_cases[min(TAUS)])["mean"],
                                    "difference_vs_gap_rule": paired(y, all_cases[gap_tau])["mean"]})
            if case == 0:
                fine_y, fine_balance = transport(h, 0, 4, locked_tau, dt / 2, 2 * walkers, case_seed + 777)
                coupled_coarse, coarse_balance = transport(h, 0, 4, locked_tau, dt / 2,
                                                            2 * walkers, case_seed + 777, coarsen=2)
                mc_repeat, repeat_balance = transport(h, 0, 4, locked_tau, dt, 2 * walkers, case_seed + 888)
                max_balance = max(max_balance, fine_balance, coarse_balance, repeat_balance)
                convergence.append({"case": case, "disorder_W_over_bond": disorder,
                                    "fine_minus_coarse_paired": paired(fine_y, coupled_coarse),
                                    "main_result": summarize(all_cases[locked_tau]),
                                    "independent_double_repeat": summarize(mc_repeat)})
    aggregate, paired_comparisons = {}, {}
    for disorder in (0.5, 1.5, 3.0):
        only = [row for row in target_rows if row["disorder_W_over_bond"] == disorder]
        aggregate[str(disorder)] = {}
        for condition, _ in conditions:
            stats = summarize(np.array([row["mean"] for row in only if row["condition"] == condition]))
            aggregate[str(disorder)][condition] = {"mean": stats["mean"], "chain_sem": stats["mc_se"]}
        transfer = [row for row in only if row["condition"] == "fmo_locked"]
        paired_comparisons[str(disorder)] = {}
        for control in ("coherent", "short_memory", "gap_rule"):
            diff = np.array([row[f"difference_vs_{control}"] for row in transfer])
            stats = summarize(diff)
            paired_comparisons[str(disorder)][control] = {
                "mean_difference": stats["mean"], "paired_chain_sem": stats["mc_se"],
                "chains_with_gain": int(np.sum(diff > 0)), "chains": len(diff),
            }
    for start in (0, 5):
        f_y, f_balance = transport(fmo, start, 2, locked_tau, dt / 2, 2 * walkers, SEED + start + 777)
        c_y, c_balance = transport(fmo, start, 2, locked_tau, dt / 2,
                                    2 * walkers, SEED + start + 777, coarsen=2)
        max_balance = max(max_balance, f_balance, c_balance)
        convergence.append({"fmo_initial_site": start + 1, "fine_minus_coarse_paired": paired(f_y, c_y)})

    if max(abs(check["fine_minus_coarse_paired"]["mean"]) for check in convergence) > 0.005:
        raise ArithmeticError("Pilot time step did not pass the 0.5 pp coupled refinement check")
    output.mkdir(exist_ok=True, parents=True)
    write_rows(output / "fmo_sweep.csv", fmo_rows)
    write_rows(output / "chain_outcomes.csv", target_rows)
    audit = {
        "model": "Programmable classical independent site-frequency OU detuning; no quantum detailed balance.",
        "endpoint": "Finite-time integrated irreversible sink capture in one-excitation transport.",
        "units": "Angular-frequency scale J*=sqrt(sum_{i!=j}|Jij|^2/N); all rates in J* and time in 1/J*.",
        "fmo_hamiltonian_sha256": sha256(source.read_bytes()).hexdigest(),
        "fmo_scale_wavenumber_cm_inverse": float(scale),
        "stationary_rms_over_J": RMS, "trap_rate_over_J": TRAP, "loss_rate_over_J": LOSS,
        "horizon_times_J": HORIZON, "step_times_J": dt,
        "candidate_times_J": list(TAUS),
        "fmo_lock_rule": "Maximize the equally weighted site-1 and site-6 finite-time mean over the fixed nonzero-noise grid.",
        "fmo_locked_tau_times_J": locked_tau,
        "target_family": "Five-site nearest-neighbor chains, independent Gaussian on-site energies with the listed SD relative to the unnormalized bond.",
        "walkers": walkers, "chains_per_stratum": per_stratum, "seed": SEED,
        "max_probability_balance_error": max_balance, "analytic_controls": controls,
        "aggregate_target_capture": aggregate,
        "fmo_setting_paired_target_differences": paired_comparisons,
        "aggregate_uncertainty": "chain_sem is the SEM across independently generated chains and reflects both between-chain variation and finite Monte Carlo sampling.",
        "refinement": convergence,
    }
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    draw_summary(output, fmo_rows, aggregate, locked_tau)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hamiltonian", type=Path, default=PROJECT / "data" / "fmo_adolphs_renger.csv")
    parser.add_argument("--output", type=Path, default=PROJECT / "results" / "colored")
    parser.add_argument("--walkers", type=int, default=256)
    parser.add_argument("--chains-per-stratum", type=int, default=8)
    args = parser.parse_args()
    if args.walkers < 2 or args.chains_per_stratum < 2:
        parser.error("At least two walkers and two chains per stratum are required")
    run(args.hamiltonian, args.output, args.walkers, args.chains_per_stratum)

