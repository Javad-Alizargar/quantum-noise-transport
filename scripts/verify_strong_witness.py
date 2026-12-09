"""Independently check the stronger witness and test shared setting changes."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm

from colored_screen import write_rows
from matched_spectral_transfer import antithetic_average, integrate_basis, line_phases, propagate


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "protocols" / "strong_witness_robustness.json"
STAGE = ROOT / "results" / "strong_witness"


def compare_ports(a, b, source, sink, kappa, loss, horizon):
    sites = len(a)
    removal = np.full(sites, loss)
    removal[sink] += kappa
    damping = np.diag(removal)/2
    ports = np.array([source, sink])
    return max(float(np.max(np.abs(
        expm((-1j*a-damping)*t)[np.ix_(ports,ports)] -
        expm((-1j*b-damping)*t)[np.ix_(ports,ports)]
    ))) for t in np.linspace(0,horizon,17))


def independent_capture(h, sink, sources, frequencies, mass, rms, loss, kappa, horizon, dt):
    """Integrate amplitude and accumulated sink probability with explicit RK4."""
    steps = round(horizon/dt)
    np.testing.assert_allclose(steps*dt,horizon,atol=2e-12)
    sites = len(h)
    wave = np.zeros((len(sources),sites),dtype=complex)
    wave[:,0] = 1
    capture = np.zeros(len(sources))
    removal = np.full(sites,loss)
    removal[sink] += kappa
    generator = -1j*h - np.diag(removal)/2
    t = np.arange(2*steps+1)*dt/2
    angles = frequencies[:,None] * t
    point_basis = np.vstack((np.cos(angles),np.sin(angles)))
    perturbations = sources @ (np.sqrt(np.tile(mass,2))[:,None]*point_basis)

    def slope(at,state):
        motion = state @ generator.T - 1j*rms*perturbations[:,:,at]*state
        accum = kappa*np.abs(state[:,sink])**2
        return motion,accum

    for step in range(steps):
        i = 2*step
        w1,p1 = slope(i,wave)
        w2,p2 = slope(i+1,wave+dt*w1/2)
        w3,p3 = slope(i+1,wave+dt*w2/2)
        w4,p4 = slope(i+2,wave+dt*w3)
        wave += dt*(w1+2*w2+2*w3+w4)/6
        capture += dt*(p1+2*p2+2*p3+p4)/6
    return capture


def load_inputs(design):
    trial = json.loads(design.read_text(encoding="utf-8"))
    options = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    matrices = [np.asarray(trial[f"hamiltonian_{name}"]) for name in ("original","rotated")]
    frequencies = np.asarray(trial["frequencies"])
    spectra = {key:np.array(trial["band_masses"][key]) for key in ("test","control")}
    if trial["source"] != 0 or trial["sink"] != len(matrices[0])-1:
        raise ValueError("Simulation currently uses the first and final sites as ports")
    centers = frequencies.reshape(-1,trial["lines_per_band"]).mean(1)
    for mass in spectra.values():
        np.testing.assert_allclose(mass.sum(),1,atol=2e-12)
        assert mass.min() > 0
    np.testing.assert_allclose(spectra["control"] @ centers, spectra["test"] @ centers, atol=2e-10)
    np.testing.assert_allclose(np.linalg.eigvalsh(matrices[0]),np.linalg.eigvalsh(matrices[1]),atol=2e-11)
    scales = [np.linalg.norm(h-np.diag(np.diag(h)))/np.sqrt(len(h)) for h in matrices]
    np.testing.assert_allclose(scales[0],scales[1],atol=2e-12)
    return trial,options,matrices,frequencies,spectra


def verification(trial, options, matrices, frequencies, spectra):
    rms, loss, dt, kappa, horizon = (trial[key] for key in ("primary_rms","loss","dt","kappa","horizon"))
    sink, lines = trial["sink"],trial["lines_per_band"]
    rng = np.random.default_rng(options["crosscheck_seed"])
    standard = rng.standard_normal((options["crosscheck_trajectories"],len(matrices[0]),2*len(frequencies)))
    basis = integrate_basis(frequencies,round(horizon/dt),dt)
    errors = []
    for s,h in enumerate(matrices):
        captures = {}
        for label, mass in spectra.items():
            phases = line_phases(standard,mass,basis,lines)
            split, balance = propagate(h,sink,dt,horizon,kappa,loss,phases,rms)
            direct = independent_capture(h,sink,standard,frequencies,np.repeat(mass/lines,lines),
                                         rms,loss,kappa,horizon,options["independent_rk4_dt"])
            captures[label] = (split,direct)
            errors.append({"network":s,"spectrum":label,"probability_balance_error":balance,
                           "maximum_absolute_capture_difference_pp":100*float(np.max(abs(split-direct)))})
        differences = (captures["test"][0]-captures["control"][0])-(captures["test"][1]-captures["control"][1])
        errors.append({"network":s,"spectrum":"matched_contrast",
                       "absolute_mean_contrast_difference_pp":100*float(abs(differences.mean()))})
        if abs(differences.mean()) > 5e-4:
            raise ArithmeticError("Independent integration checks disagree")
    return errors


def robustness(trial, options, matrices, frequencies, spectra):
    loss, dt, lines = (trial[key] for key in ("loss","dt","lines_per_band"))
    source,sink = trial["source"],trial["sink"]
    rng = np.random.default_rng(options["trajectory_seed"])
    z = rng.standard_normal((options["walkers"]//2,len(matrices[0]),2*len(frequencies)))
    standard = np.concatenate((z,-z))
    shifts = options["common_source_minus_sink_detuning_over_hopping"]
    removal = options["sink_rate_over_hopping"]
    clocks = options["deadline_times_hopping"]
    phase_tables = {}
    for time in clocks:
        basis = integrate_basis(frequencies,round(time/dt),dt)
        phase_tables[time] = {label:line_phases(standard,mass,basis,lines) for label,mass in spectra.items()}
    rows = []
    for shift,kappa,time in product(shifts,removal,clocks):
        offset = np.zeros_like(matrices[0])
        offset[source,source],offset[sink,sink] = shift,-shift
        a,b = [h+offset for h in matrices]
        port_error = compare_ports(a,b,source,sink,kappa,loss,time)
        assert port_error < 2e-11
        for (network,h),rms in product(enumerate((a,b)),options["noise_rms_over_hopping"]):
            phase = phase_tables[time]
            test,balance_test = propagate(h,sink,dt,time,kappa,loss,phase["test"],rms)
            control,balance_control = propagate(h,sink,dt,time,kappa,loss,phase["control"],rms)
            delta = 100*antithetic_average(test-control)
            mean = float(delta.mean())
            se = float(delta.std(ddof=1)/np.sqrt(len(delta)))
            low,high = mean-1.96*se,mean+1.96*se
            sign = trial["orientation_signs"][network]
            rows.append({"port_detuning":shift,"sink_rate":kappa,"deadline":time,"network":network,"rms":rms,
                         "ideal_sign":sign,"difference_pp":mean,"mc_se_pp":se,"mc_low_pp":low,"mc_high_pp":high,
                         "expected_sign_resolved":bool(low>0 if sign>0 else high<0),
                         "coherent_port_block_absolute_error":port_error,
                         "maximum_probability_balance_error":max(balance_test,balance_control)})
    return rows


def figure(rows, options, output, rms):
    shifts = options["common_source_minus_sink_detuning_over_hopping"]
    rates = options["sink_rate_over_hopping"]
    deadlines = options["deadline_times_hopping"]
    pooled = np.array([entry["ideal_sign"]*entry["difference_pp"] for entry in rows])
    limit = max(abs(pooled.min()),abs(pooled.max()))
    fig = plt.figure(figsize=(10,6.1),layout="constrained")
    grid = fig.add_gridspec(4,4,height_ratios=[.13,1,.13,1],width_ratios=[1,1,1,.055])
    row_labels = ("Original: Test − Control (pp)", "Rotated: −(Test − Control) (pp)")
    for network in range(2):
        header = fig.add_subplot(grid[2*network,:3])
        header.set_axis_off()
        header.text(.5,.5,row_labels[network],transform=header.transAxes,
                    ha="center",va="center",fontsize=11,fontweight="bold")
        for j,shift in enumerate(shifts):
            axis = fig.add_subplot(grid[2*network+1,j])
            color = np.zeros((len(rates),len(deadlines)))
            for y,rate in enumerate(rates):
                for x,deadline in enumerate(deadlines):
                    group = next(r for r in rows if (r["network"],r["port_detuning"],r["sink_rate"],r["deadline"])==
                                 (network,shift,rate,deadline))
                    v = group["ideal_sign"]*group["difference_pp"]
                    color[y,x] = v
                    axis.text(x,y,f"{v:.2f}",color="white" if abs(v)>0.6*limit else "#152535",
                              ha="center",va="center",fontsize=10)
            im=axis.imshow(color,cmap="RdBu",vmin=-limit,vmax=limit,origin="lower",aspect="auto")
            axis.set(title=f"{'ABCDEF'[3*network+j]}  Detuning {shift:+g}",
                     xticks=range(len(deadlines)),xticklabels=deadlines,yticks=range(len(rates)),yticklabels=rates)
            if network==1: axis.set_xlabel("Deadline × hopping scale")
            if j==0: axis.set_ylabel("Sink rate / hopping scale")
    fig.colorbar(im,cax=fig.add_subplot(grid[1:,3]),label="Oriented capture contrast (pp)")
    qualifier = "weak" if rms == options["noise_rms_over_hopping"][0] else "higher"
    fig.savefig(output/f"shared_settings_{qualifier}_rms.pdf",metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(output/f"shared_settings_{qualifier}_rms.png",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--design",type=Path,default=STAGE/"design"/"locked_design.json")
    cli.add_argument("--output",type=Path,default=STAGE/"robustness")
    args=cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    trial,options,matrices,frequencies,spectra=load_inputs(args.design)
    checks=verification(trial,options,matrices,frequencies,spectra)
    results=robustness(trial,options,matrices,frequencies,spectra)
    write_rows(args.output/"shared_settings_grid.csv",results)
    index={(r["port_detuning"],r["sink_rate"],r["deadline"],r["network"],r["rms"]):r for r in results}
    grid=list(product(options["common_source_minus_sink_detuning_over_hopping"],
                      options["sink_rate_over_hopping"],options["deadline_times_hopping"]))
    summary={"protocol_sha256":sha256(PROTOCOL.read_bytes()).hexdigest(),
             "design_sha256":sha256(args.design.read_bytes()).hexdigest(),
             "settings_per_rms":len(grid),
             "by_rms":[{"rms":rms,
                        "both_expected_signs_resolved":sum(index[(*g,0,rms)]["expected_sign_resolved"] and
                                                           index[(*g,1,rms)]["expected_sign_resolved"] for g in grid),
                        "minimum_mean_effect_in_expected_direction_pp":min(
                            r["difference_pp"]*r["ideal_sign"] for r in results if r["rms"] == rms)}
                       for rms in options["noise_rms_over_hopping"]],
             "max_coherent_port_error":max(r["coherent_port_block_absolute_error"] for r in results),
             "scope":options["scope"],"independent_integrator_checks":checks}
    (args.output/"robustness_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for rms in options["noise_rms_over_hopping"]:
        figure([r for r in results if r["rms"] == rms],options,args.output,rms)
    print(json.dumps(summary,indent=2))
