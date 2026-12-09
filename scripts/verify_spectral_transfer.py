"""Check split-step, spectral and response quadrature on one network per stratum."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from colored_screen import write_rows
from matched_spectral_transfer import antithetic_average, integrate_basis, line_phases, max_response_weights, propagate
from spectral_response import capture_response
from summarize_spectral_transfer import ROOT, PROTOCOL, read_partitions


def verify(location):
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    _, audits, networks = read_partitions(location, protocol)
    time, dt = protocol["horizon_times_hopping"], protocol["time_step_times_hopping"]
    loss, kappa = protocol["loss_rate_over_hopping"], protocol["sink_rate_over_hopping"]
    lines = protocol["lines_per_band"]
    low, high = protocol["permitted_angular_band_over_hopping"]
    frequency = np.array(audits[0]["source"]["frequency_nodes"])
    edges = np.linspace(low, high, 2 * len(frequency) + 1)
    refined_frequency = (edges[1:] + edges[:-1]) / 2
    base = {name: np.array(mass) for name, mass in audits[0]["spectra"].items()}

    steps = round(time / dt)
    basis = integrate_basis(frequency, steps, dt)
    time_basis = integrate_basis(frequency, 2*steps, dt/2)
    frequency_basis = integrate_basis(refined_frequency, steps, dt)
    details = []
    response_checks = []
    for entry in networks[::protocol["networks_per_topology_disorder"]]:
        index = entry["network_id"]
        h = np.asarray(entry["hamiltonian_scaled"])
        sites = len(h)
        balanced_seed = np.random.SeedSequence([protocol["trajectory_seed"],index])
        rng = np.random.default_rng(balanced_seed)
        z = rng.standard_normal((protocol["walkers"]//2, sites, 2*len(frequency)))
        extra = rng.standard_normal(z.shape)
        fine = np.stack((z+extra,z-extra), axis=-1).reshape(z.shape[:2]+(-1,))/np.sqrt(2.0)
        z = np.concatenate((z,-z))
        fine = np.concatenate((fine,-fine))
        archived_response = np.asarray(entry["response_by_band"])
        coherent, kernel = capture_response(h,0,sites-1,loss,kappa,time,frequency,steps=512)
        fine_response = kernel.reshape(-1,lines).mean(1)
        lo = protocol["per_band_mass_minimum"]
        hi = protocol["per_band_mass_maximum"]
        selected = max_response_weights(fine_response,lo,hi)
        response_checks.append({"network_id":index,
                                "coherent_absolute_error":abs(coherent-entry["coherent_exact"]),
                                "maximum_absolute_response_shift":float(np.max(abs(fine_response-archived_response))),
                                "policy_l1_change":float(np.sum(abs(selected-np.asarray(entry["response_spectrum"]))))})
        spectra = {**base, "response":np.asarray(entry["response_spectrum"])}
        for arm, mass in spectra.items():
            phases = line_phases(z,mass,basis,lines)
            phases_dt = line_phases(z,mass,time_basis,lines)
            phases_frequency = line_phases(fine,mass,frequency_basis,2*lines)
            np.testing.assert_allclose(phases,phases_dt[...,0::2]+phases_dt[...,1::2],atol=3e-15)
            for rms in protocol["rms_strengths_over_hopping"]:
                y,_ = propagate(h,sites-1,dt,time,kappa,loss,phases,rms)
                a,_ = propagate(h,sites-1,dt/2,time,kappa,loss,phases_dt,rms)
                b,_ = propagate(h,sites-1,dt,time,kappa,loss,phases_frequency,rms)
                values = antithetic_average(b-y)
                details.append({"network_id":index,"topology":entry["topology"],"disorder":entry["disorder"],
                                "arm":arm,"rms":rms,
                                "dt_halved_difference_pp":float(100*(a-y).mean()),
                                "frequency_nodes_doubled_difference_pp":float(100*values.mean()),
                                "paired_mc_se_frequency_pp":float(100*values.std(ddof=1)/np.sqrt(len(values)))})
    write_rows(location/"numerical_refinement.csv", details)
    maximum = {field: max(abs(row[field]) for row in details)
               for field in ("dt_halved_difference_pp","frequency_nodes_doubled_difference_pp")}
    summary = {"networks_sampled":[r["network_id"] for r in response_checks],
               "cells":len(details),"maximum_absolute_differences":maximum,
               "response_time_quadrature":response_checks,
               "frequency_pairing":"Two independent refined coefficients use the sum and difference of the original coefficient and a new independent normal. Timestep refinement integrates the same line draws.",
               "scope":"One fixed network per design stratum, four spectra, two RMS settings."}
    assert maximum["dt_halved_difference_pp"] < 0.10
    (location/"verification.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--directory",type=Path,default=ROOT/"results"/"matched_spectral_transfer")
    verify(cli.parse_args().directory)
