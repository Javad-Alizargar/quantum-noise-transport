"""Verify partitions, summarize paired comparisons, and render the stage figure."""

from argparse import ArgumentParser
from hashlib import sha256
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from colored_screen import write_rows


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/"protocols"/"matched_spectral_transfer.json"
ARMS = ("coherent", "flat", "fmo", "centroid", "response")
LABELS = ("No added noise", "Flat", "FMO spectrum", "Same centroid", "Destination response")
COLORS = ("#777e88", "#3d6690", "#00947d", "#b96027", "#635084")
CONTRASTS = (
    "fmo_minus_flat", "fmo_minus_centroid", "fmo_minus_response",
    "fmo_minus_coherent", "response_minus_coherent", "response_minus_flat",
)


def read_partitions(directory, protocol):
    audits = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("audit_*.json"))]
    expected = sha256(PROTOCOL.read_bytes()).hexdigest()
    if not audits or any(audit["protocol_sha256"] != expected for audit in audits):
        raise ValueError("Partitions are missing or belong to another protocol")
    for audit in audits[1:]:
        if audit["spectra"] != audits[0]["spectra"] or audit["source"] != audits[0]["source"]:
            raise ValueError("Partition spectra do not agree")
    networks = sorted((n for p in audits for n in p["network_inputs"]), key=lambda n: n["network_id"])
    expected_count = (len(protocol["topologies"]) * len(protocol["disorder_input_sd"])
                      * protocol["networks_per_topology_disorder"])
    assert [net["network_id"] for net in networks] == list(range(expected_count))
    rows = []
    for path in sorted(directory.glob("paired_outcomes_*.csv")):
        with path.open(encoding="utf-8",newline="") as file:
            rows.extend({key:(value if key == "topology" else float(value)) for key,value in row.items()}
                        for row in csv.DictReader(file))
    rows.sort(key=lambda row:(row["noise_rms_over_hopping"],row["network_id"]))
    assert [(row["noise_rms_over_hopping"],row["network_id"]) for row in rows] == [
        (strength, net["network_id"]) for strength in protocol["rms_strengths_over_hopping"] for net in networks
    ]
    for row in rows:
        assert all(0 <= row[arm] <= 1 for arm in ARMS)
        for contrast in CONTRASTS:
            left, right = contrast.split("_minus_")
            np.testing.assert_allclose(row[contrast], row[left]-row[right], atol=1e-12)
    return rows, audits, networks


def aggregate(rows, protocol):
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    group_keys = [("all","all"), *[(top,"all") for top in protocol["topologies"]],
                  *[("all",d) for d in protocol["disorder_input_sd"]],
                  *[(top,d) for top in protocol["topologies"] for d in protocol["disorder_input_sd"]]]
    means, intervals, predictions = [], [], []
    for strength in protocol["rms_strengths_over_hopping"]:
        at_strength = [row for row in rows if row["noise_rms_over_hopping"] == strength]
        for topology, disorder in group_keys:
            group = [r for r in at_strength if topology in (r["topology"],"all") and disorder in (r["disorder"],"all")]
            strata = sorted({(r["topology"],r["disorder"]) for r in group})
            indices = []
            for top, disp in strata:
                eligible = np.array([i for i,r in enumerate(group) if r["topology"]==top and r["disorder"]==disp])
                indices.append(rng.choice(eligible,size=(protocol["bootstrap_repetitions"],len(eligible)),replace=True))
            indices = np.concatenate(indices,axis=1)
            tag = {"rms": strength, "topology":topology, "disorder":disorder, "networks":len(group)}
            means.append({**tag, **{arm:float(100*np.mean([r[arm] for r in group])) for arm in ARMS}})
            for key in CONTRASTS:
                vals = 100*np.array([r[key] for r in group])
                draws = vals[indices].mean(axis=1)
                low, high = np.quantile(draws, [0.025,0.975])
                intervals.append({**tag, "contrast":key, "difference_pp":float(vals.mean()),
                                  "interval_95_low_pp":float(low), "interval_95_high_pp":float(high),
                                  "networks_with_positive_difference":int(np.sum(vals>0)),
                                  "median_paired_mc_se_pp":float(100*np.median([r[f"{key}_mc_se"] for r in group]))})
        for key in CONTRASTS:
            measured = np.array([r[key] for r in at_strength])
            predicted = np.array([r[f"{key}_predicted"] for r in at_strength])
            se = np.array([r[f"{key}_mc_se"] for r in at_strength])
            agrees = np.sign(measured) == np.sign(predicted)
            resolved = abs(measured) > 1.96*se
            predictions.append({"rms":strength,"contrast":key,"networks":len(measured),
                                "sign_matches":int(np.sum(agrees)),"nominally_resolved_mc":int(np.sum(resolved)),
                                "sign_matches_among_nominally_resolved_mc":int(np.sum(agrees & resolved)),
                                "pearson_r":float(np.corrcoef(predicted,measured)[0,1]),
                                "spearman_rho":float(spearmanr(predicted,measured).statistic),
                                "mean_abs_error_pp":float(100*np.mean(abs(measured-predicted)))})
    return means, intervals, predictions


def result_intervals(axis, intervals, strengths, level, keys, names, colors):
    axis.axvline(0, color="#6c7077", linewidth=.8, linestyle=":")
    for h, (key, name, color) in enumerate(zip(keys,names,colors)):
        for i, strength in enumerate(strengths):
            summary = next(r for r in intervals if (r["rms"],r["contrast"],r["disorder"],r["topology"]) ==
                           (strength,key,level,"all"))
            m, left, right = (summary[k] for k in ("difference_pp","interval_95_low_pp","interval_95_high_pp"))
            axis.errorbar(m, i + 0.16*(h-(len(keys)-1)/2), xerr=[[m-left],[right-m]],
                          label=name if i==0 else None, color=color, marker="o", capsize=2.7)
    axis.set(yticks=range(len(strengths)),yticklabels=[str(s) for s in strengths],
             ylabel="Noise RMS / hopping scale",xlabel="Paired capture difference (percentage points)")
    axis.legend(frameon=False,fontsize=8)


def draw(directory, protocol, rows, source, spectra, networks, means, intervals, predictions):
    plt.rcParams.update({"font.size":9.4,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titleweight":"bold","pdf.fonttype":42})
    fig, axes = plt.subplots(3,2,figsize=(10.8,10.0),layout="constrained")
    spectrum, captures, differences, agreement, response, allocation = axes.ravel()
    for ax, title in zip(axes.ravel(), ("A  Spectra under the common passband","B  Capture in held-out networks",
          "C  Effect of the FMO spectrum","D  Predicted versus simulated effect",
          "E  Destination response advantage","F  Spectra selected from destination dynamics")):
        ax.set_title(title, loc="left",pad=7)
        ax.grid(alpha=.19); ax.set_axisbelow(True)
    edges = np.linspace(*protocol["permitted_angular_band_over_hopping"], protocol["bands"]+1)
    spectrum.stairs(source["native_in_band_mass"],edges,baseline=None,color="#b8bfc8",lw=1.6,label="Archived in-band shape")
    for key, label, color in zip(ARMS[1:4],LABELS[1:4],COLORS[1:4]):
        spectrum.stairs(spectra[key],edges,baseline=None,color=color,lw=1.6,label=label)
    spectrum.set(xlim=(0,8),xlabel="Angular frequency / hopping scale",ylabel="Fraction of total noise power")
    spectrum.legend(frameon=False,fontsize=8)
    strengths = protocol["rms_strengths_over_hopping"]
    for ai,(arm,label,color) in enumerate(zip(ARMS,LABELS,COLORS)):
        points = [next(row for row in means if (row["rms"],row["topology"],row["disorder"])==(s,"all","all"))[arm]
                  for s in strengths]
        captures.bar(np.arange(len(strengths))+.155*(ai-2),points,width=.145,color=color,label=label)
    captures.set(xticks=range(len(strengths)),xticklabels=strengths,xlabel="Noise RMS / hopping scale",
                 ylabel="Mean capture (%)",ylim=(0,38))
    captures.legend(loc="upper center",frameon=False,fontsize=7.3,ncol=2)
    result_intervals(differences,intervals,strengths,"all",CONTRASTS[:3],
                     ("FMO − flat","FMO − same centroid","FMO − destination"),COLORS[1:4])
    contrast = "fmo_minus_flat"
    span = []
    for strength,color,marker in zip(strengths,("#286c98","#b05a36"),("o","^")):
        group = [r for r in rows if r["noise_rms_over_hopping"] == strength]
        x,y = (100*np.array([r[contrast+s] for r in group]) for s in ("_predicted",""))
        span.extend(np.r_[x,y])
        sign = next(r["sign_matches"] for r in predictions if (r["rms"],r["contrast"])==(strength,contrast))
        agreement.scatter(x,y,s=21,marker=marker,color=color,alpha=.72,label=f"RMS {strength:g}, {sign}/{len(x)} signs")
    span = (float(min(span)),float(max(span)))
    agreement.plot(span,span,lw=.85,ls=":",color="#82848a")
    agreement.axhline(0,lw=.55,color="#82848a"); agreement.axvline(0,lw=.55,color="#82848a")
    agreement.set(xlabel="Quadratic prediction (percentage points)",ylabel="Simulated FMO − flat (percentage points)")
    agreement.legend(frameon=False,fontsize=8)
    result_intervals(response,intervals,strengths,"all",("response_minus_coherent","response_minus_flat"),
                     ("Destination − no added noise","Destination − flat"),(COLORS[0],COLORS[4]))
    for topology,color in zip(protocol["topologies"],("#286c98","#b05a36")):
        ns=[n["response_spectrum"] for n in networks if n["topology"]==topology]
        mean = np.mean(ns,axis=0)
        allocation.stairs(mean,edges,baseline=None,color=color,lw=1.7,label=topology.replace("_"," ").capitalize())
    allocation.stairs(spectra["fmo"],edges,baseline=None,ls="--",color=COLORS[2],label="FMO spectrum")
    allocation.set(xlim=(0,8),xlabel="Angular frequency / hopping scale",ylabel="Mean fraction of noise power")
    allocation.legend(frameon=False,fontsize=8)
    fig.savefig(directory/"matched_spectral_transfer.pdf",metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(directory/"matched_spectral_transfer.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--directory",type=Path,default=ROOT/"results"/"matched_spectral_transfer")
    args=cli.parse_args()
    protocol=json.loads(PROTOCOL.read_text(encoding="utf-8"))
    rows,audits,networks=read_partitions(args.directory,protocol)
    means,intervals,predictions=aggregate(rows,protocol)
    write_rows(args.directory/"capture_summary.csv",means)
    write_rows(args.directory/"paired_intervals.csv",intervals)
    write_rows(args.directory/"response_prediction.csv",predictions)
    draw(args.directory,protocol,rows,audits[0]["source"],audits[0]["spectra"],networks,means,intervals,predictions)
    main={"paired_comparisons":[r for r in intervals if r["topology"]=="all" and r["disorder"]=="all"],
          "prediction_checks":predictions,
          "source":audits[0]["source"],"checks_across_partitions":[a["checks"] for a in audits],
          "interval_scope":"Percentile bootstrap over paired synthetic networks within each design stratum.",
          "response_scope":"Quadratic prediction uses known Hamiltonian and finite-time loss and sink rates. The simulation supplies evaluation outcomes."}
    (args.directory/"stage_summary.json").write_text(json.dumps(main,indent=2,allow_nan=False)+"\n",encoding="utf-8")
