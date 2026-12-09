"""Design one spectral intervention from weak kernels and verify it on fresh paths."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm
from scipy.optimize import linprog

from colored_screen import normalized, write_rows
from isospectral_spectral_witness import capture_curve, coupling_scale, moments, response_for
from matched_spectral_transfer import PROTOCOL, ROOT, antithetic_average, integrate_basis, line_phases, propagate


DESIGN_PROTOCOL = ROOT / "protocols" / "strong_isospectral_witness.json"
DEFAULT_OUTPUT = ROOT / "results" / "strong_witness" / "design"


def candidate_chains(protocol):
    grid = protocol["four_site_grid"]
    for e1, e2, end, bonds in product(grid["onsite_1"], grid["onsite_2"], grid["sink_onsite"], grid["bonds"]):
        if e1 != e2:
            yield (0, e1, e2, end), bonds, 1
    configs = protocol["larger_chains"]
    rng = np.random.default_rng(configs["seed"])
    for count in configs["sizes"]:
        for _ in range(configs["count_per_size"]):
            energies = np.r_[0, rng.choice(configs["onsite_grid"], size=count-1)]
            bonds = rng.choice(configs["bond_grid"], size=count-1)
            possible = [i for i in range(1, count-2) if energies[i] != energies[i+1]]
            if possible:
                yield tuple(int(x) for x in energies), [float(x) for x in bonds], int(rng.choice(possible))


def construct_pair(energies, bonds, rotated_index):
    chain = np.diag(energies) + np.diag(bonds, 1) + np.diag(bonds, -1)
    h, scale = normalized(chain)
    i = rotated_index
    angle = np.arctan((energies[i] - energies[i+1]) / (2 * bonds[i]))
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.eye(len(energies))
    rotation[i:i+2, i:i+2] = [[c, -s], [s, c]]
    return h, rotation @ h @ rotation.T, rotation, scale, angle


def optimize(responses, centers, flat, floor, cap, signs):
    """Maximize t under t <= sign_i * K_i @ (test - flat), for both i."""
    signed = np.array(signs)[:, None] * responses
    result = linprog(np.r_[np.zeros(len(flat)), -1],
                     A_ub=np.column_stack((-signed, np.ones(2))), b_ub=-signed @ flat,
                     A_eq=[np.r_[np.ones(len(flat)), 0], np.r_[centers, 0]],
                     b_eq=[1, centers @ flat], bounds=[(floor, cap)] * len(flat) + [(None, None)],
                     method="highs")
    if not result.success:
        raise ArithmeticError(result.message)
    mass = result.x[:-1]
    margin = float(min(signed @ (mass-flat)))
    np.testing.assert_allclose(margin, result.x[-1], atol=5e-10)
    return mass, margin


def port_propagator(matrix, horizon, loss, kappa):
    sink = len(matrix) - 1
    rates = np.full(len(matrix), loss)
    rates[sink] += kappa
    generator = -1j * matrix - np.diag(rates)/2
    ids = np.ix_((0, sink), (0, sink))
    return np.array([expm(generator * t)[ids] for t in np.linspace(0, horizon, 121)])


def make_settings(source_protocol):
    lo, hi = source_protocol["permitted_angular_band_over_hopping"]
    bands, lines = source_protocol["bands"], source_protocol["lines_per_band"]
    fine = np.linspace(lo, hi, bands*lines+1)
    frequencies = (fine[:-1]+fine[1:])/2
    centers = frequencies.reshape(bands, lines).mean(axis=1)
    settings = {"frequencies": frequencies, "lines": lines,
                "horizon": source_protocol["horizon_times_hopping"],
                "loss": source_protocol["loss_rate_over_hopping"],
                "kappa": source_protocol["sink_rate_over_hopping"]}
    return settings, centers


def design(protocol, prior, output):
    settings, centers = make_settings(prior)
    flat = np.ones(len(centers))/len(centers)
    floor, cap = prior["per_band_mass_minimum"], prior["per_band_mass_maximum"]
    winner = None
    pool = []
    for index, (energies, bonds, i) in enumerate(candidate_chains(protocol)):
        h, rotated, rotation, scale, angle = construct_pair(energies, bonds, i)
        capture, kernel_a = response_for(h, settings, protocol["search_quadrature_steps"])
        if not protocol["coherent_capture_bounds"][0] <= capture <= protocol["coherent_capture_bounds"][1]:
            continue
        _, kernel_b = response_for(rotated, settings, protocol["search_quadrature_steps"])
        kernels = np.array([kernel_a, kernel_b])
        designs = [(signs, *optimize(kernels, centers, flat, floor, cap, signs))
                   for signs in ((1,-1), (-1,1))]
        signs, mass, margin = max(designs, key=lambda candidate: candidate[-1])
        desc = {"candidate_id":index,"site_count":len(h),"onsites_before_scaling":energies,
                "bonds_before_scaling":bonds,"first_rotated_site_zero_based":i,
                "capture":capture,"orientation_signs":signs,
                "weak_minimum_signed_coefficient":margin}
        pool.append(desc)
        if winner is None or margin > winner[0]+1e-12:
            winner = (margin, desc, h, rotated, rotation, scale, angle, signs, mass)
    if winner is None or winner[0] <= 0:
        raise ArithmeticError("No candidate with a positive opposite-sign margin")
    _, desc, h, rotated, rotation, scale, angle, signs, mass = winner
    captures, curves = zip(*(response_for(matrix, settings, protocol["verification_quadrature_steps"])
                             for matrix in (h, rotated)))
    refined = np.array(curves) @ (mass-flat)
    if np.any(np.asarray(signs) * refined <= 0):
        raise ArithmeticError("The opposite signs did not persist at the refined quadrature")
    np.testing.assert_allclose(coupling_scale(h), coupling_scale(rotated), atol=2e-14)
    np.testing.assert_allclose(np.linalg.eigvalsh(h), np.linalg.eigvalsh(rotated), atol=2e-14)
    np.testing.assert_allclose(captures[0], captures[1], atol=2e-12)
    np.testing.assert_allclose(mass.sum(), 1, atol=2e-12)
    np.testing.assert_allclose(mass @ centers, flat @ centers, atol=2e-12)
    if min(mass)<floor-1e-12 or max(mass)>cap+1e-12:
        raise ArithmeticError("Band mass bound violated")
    port_args = (settings["horizon"],settings["loss"],settings["kappa"])
    discrepancy = float(np.max(abs(port_propagator(h,*port_args)-port_propagator(rotated,*port_args))))
    if discrepancy > 1e-11:
        raise ArithmeticError("Coherent source and sink port blocks should match")
    times = np.linspace(0, settings["horizon"], 121)
    coherent_y = [capture_curve(matrix, settings, times).tolist() for matrix in (h,rotated)]
    dt_coarse = prior["time_step_times_hopping"]
    locked = {
        "protocol_digest_sha256":sha256(DESIGN_PROTOCOL.read_bytes()).hexdigest(),
        "prior_protocol_digest_sha256":sha256(PROTOCOL.read_bytes()).hexdigest(),
        "candidate":desc, "candidates_with_capture_in_bounds":len(pool),
        "candidates_with_positive_weak_margin":sum(x["weak_minimum_signed_coefficient"]>1e-12 for x in pool),
        "hamiltonian_original":h.tolist(), "hamiltonian_rotated":rotated.tolist(),
        "interior_rotation":rotation.tolist(), "interior_rotation_radians":float(angle),
        "unscaled_common_hopping_scale":scale, "post_scaling_hopping_scales":[coupling_scale(h),coupling_scale(rotated)],
        "eigenvalues":np.linalg.eigvalsh(h).tolist(),
        "coherent_port_block_maximum_absolute_difference":discrepancy,
        "coherent_capture":list(captures), "coherent_time":times.tolist(), "coherent_capture_curves":coherent_y,
        "frequencies":settings["frequencies"].tolist(), "band_centers":centers.tolist(),
        "band_masses":{"test":mass.tolist(),"control":flat.tolist()},
        "centroid":float(mass@centers), "band_floor":floor, "band_cap":cap,
        "lines_per_band":settings["lines"], "horizon":settings["horizon"],
        "kappa":settings["kappa"], "loss":settings["loss"], "source":0,"sink":len(h)-1,
        "orientation_signs":list(signs), "weak_band_response":np.array(curves).tolist(),
        "weak_linear_difference":refined.tolist(), "dt":dt_coarse*protocol["fine_step_factor"],
        "dt_coarse":dt_coarse, "validation_seed":protocol["validation_seed"],
        "walkers":protocol["walkers"], "primary_rms":protocol["primary_rms"],
        "noise_rms_levels":protocol["noise_rms_levels"],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output/"locked_design.json").write_text(json.dumps(locked, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    write_rows(output/"kernel_search.csv", pool)
    print(f"Locked candidate {desc['candidate_id']} from {len(pool)} feasible pairs; weak differences {refined}", flush=True)
    return locked


def verify(locked, output):
    protocol = json.loads(DESIGN_PROTOCOL.read_text(encoding="utf-8"))
    if locked["protocol_digest_sha256"] != sha256(DESIGN_PROTOCOL.read_bytes()).hexdigest():
        raise ValueError("The saved design was locked under a different protocol")
    matrices = {key:np.array(locked[f"hamiltonian_{key}"]) for key in ("original","rotated")}
    rng = np.random.default_rng(locked["validation_seed"])
    standard = rng.standard_normal((locked["walkers"]//2, len(matrices["original"]), 2*len(locked["frequencies"])))
    antithetic = np.concatenate((standard,-standard))
    rows, interaction, comparisons = [], [], {}
    max_balance = 0
    levels = locked["noise_rms_levels"]
    for dt in (locked["dt_coarse"],locked["dt"]):
        basis = integrate_basis(np.array(locked["frequencies"]),round(locked["horizon"]/dt),dt)
        phase = {key:line_phases(antithetic,np.array(mass),basis,locked["lines_per_band"])
                 for key,mass in locked["band_masses"].items()}
        for strength in levels:
            pair_differences = []
            for index,(name,matrix) in enumerate(matrices.items()):
                paired = {}
                for arm, values in phase.items():
                    capture, balance = propagate(matrix,locked["sink"],dt,locked["horizon"],locked["kappa"],
                                                 locked["loss"],values,strength)
                    paired[arm] = antithetic_average(capture)
                    max_balance = max(max_balance,balance)
                delta = paired["test"]-paired["control"]
                pair_differences.append(delta)
                if dt==locked["dt"]:
                    rows.append({"network":name,"rms":strength,"test_capture":float(paired["test"].mean()),
                                 "control_capture":float(paired["control"].mean()),
                                 "weak_prediction_pp":100*strength**2*locked["weak_linear_difference"][index],
                                 **moments(delta)})
            comparisons[(dt,strength)] = [float(delta.mean()) for delta in pair_differences]
            if dt==locked["dt"]:
                interaction.append({"rms":strength,**moments(pair_differences[0]-pair_differences[1])})
    timestep_error = max(100*float(np.max(abs(np.array(comparisons[(locked["dt"],strength)]) -
                                         comparisons[(locked["dt_coarse"],strength)]))) for strength in levels)
    if timestep_error > protocol["stricter_time_check_max_pp"]:
        raise ArithmeticError("Timestep refinement exceeded protocol tolerance")
    write_rows(output/"finite_noise_validation.csv",rows)
    write_rows(output/"difference_in_effects.csv",interaction)
    report = {"quadrature_ranked_single_witness":True, "validation_seed":locked["validation_seed"],
              "maximum_probability_balance_error":max_balance,"contrasts":rows,
              "maximum_timestep_halving_contrast_change_pp":timestep_error,
              "difference_in_effects_original_minus_rotated":interaction,
              "interval_scope":"Approximate 95% Monte Carlo numerical interval across independent antithetic pairs. Common paths across arms, strengths, time steps and two networks."}
    (output/"validation_audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for row in rows:
        print(f"{row['network']:8s} RMS {row['rms']:.2f}: {row['mean_pp']:+.4f} pp "
              f"[{row['mc_lo_pp']:+.4f},{row['mc_hi_pp']:+.4f}]",flush=True)
    return rows


def make_figure(locked,rows,output):
    fig, axes = plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    colors = {"original":"#16637a","rotated":"#a74928"}
    times = locked["coherent_time"]
    for name, curve in zip(colors,locked["coherent_capture_curves"]):
        axes[0].plot(times,100*np.array(curve),label=name.title(),color=colors[name],
                     ls="-" if name=="original" else "--",lw=2)
    axes[0].set(title="A   Coherent capture",xlabel="Time × hopping scale",ylabel="Sink capture (%)")
    axes[0].legend(frameon=False)
    centers = locked["band_centers"]
    edges = np.r_[np.array(centers)-0.25,centers[-1]+0.25]
    for arm,color in (("control","#5d6778"),("test","#16637a")):
        axes[1].stairs(locked["band_masses"][arm],edges,baseline=None,label=arm.title(),color=color,lw=2)
    axes[1].set(title="B   Matched noise spectra",xlabel="Angular frequency / hopping scale",ylabel="Band mass")
    axes[1].legend(frameon=False)
    for (name,color),offset in zip(colors.items(),(-0.006,0.006)):
        by_name = [r for r in rows if r["network"]==name]
        x = np.array([r["rms"] for r in by_name])+offset
        axes[2].errorbar(x,[r["mean_pp"] for r in by_name],yerr=[1.96*r["mc_se_pp"] for r in by_name],
                         color=color,fmt="o",capsize=4,label=name.title())
    axes[2].axhline(0,color="#586174",lw=.7)
    axes[2].set(title="C   Opposite capture changes",xlabel="Per-site noise RMS / hopping scale",
                ylabel="Test minus flat (percentage points)",xticks=locked["noise_rms_levels"])
    axes[2].legend(frameon=False)
    for axis in axes:
        axis.spines[["right","top"]].set_visible(False)
        axis.grid(axis="y",alpha=.18); axis.set_axisbelow(True)
    fig.savefig(output/"optimized_spectral_witness.png",dpi=180)
    fig.savefig(output/"optimized_spectral_witness.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output",default=DEFAULT_OUTPUT,type=type(DEFAULT_OUTPUT))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--design-only",action="store_true")
    modes.add_argument("--evaluate-locked",action="store_true")
    args = parser.parse_args()
    if args.evaluate_locked:
        locked = json.loads((args.output/"locked_design.json").read_text(encoding="utf-8"))
    else:
        protocol = json.loads(DESIGN_PROTOCOL.read_text(encoding="utf-8"))
        prior = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        locked = design(protocol,prior,args.output)
    if not args.design_only:
        rows = verify(locked,args.output)
        make_figure(locked,rows,args.output)


if __name__=="__main__":
    main()
