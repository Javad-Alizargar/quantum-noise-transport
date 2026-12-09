"""Draw manuscript panels for the molecular witness, calibration and hardware plan."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MATCHED = ROOT/"results"/"matched_spectral_transfer"
HARDWARE = ROOT/"results"/"strong_witness"/"hardware"
FIGURES = ROOT/"manuscript"/"opposite_noise_responses"/"figures"
BLUE, ORANGE, GREEN, GREY = "#185e79","#a84b31","#13876c","#78818c"


def records(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def array(rows,key):
    return np.array([float(r[key]) for r in rows])


def setup(titles):
    plt.rcParams.update({"font.size":9.2,"axes.titleweight":"bold","axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42})
    fig,axes=plt.subplots(3,2,figsize=(9.2,8.8),layout="constrained")
    for ax,letter,title in zip(axes.ravel(),"ABCDEF",titles):
        ax.set_title(f"{letter}  {title}",loc="left",pad=7)
        ax.grid(alpha=.19)
        ax.set_axisbelow(True)
    return fig,axes.ravel()


def save(fig,name):
    fig.savefig(FIGURES/f"{name}.pdf",metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(FIGURES/f"{name}.png",dpi=170)
    plt.close(fig)


def molecular():
    witness=MATCHED/"witness"
    audit=json.loads((witness/"audit.json").read_text())
    primary=json.loads((MATCHED/"audit_00_12.json").read_text())
    occurrences=records(witness/"capture_witnesses.csv")
    fig,(a,b,c,d,e,f)=setup(("Flat comparison pair","Centroid comparison pair",
                              "Effect relative to flat","Effect relative to same centroid",
                              "Spectral controls","Numerical invariance checks"))
    for upper,lower,control in ((a,c,"flat"),(b,d,"centroid")):
        entry=audit["witnesses"][control]
        for key,color,curve in zip(("Original","Rotated"),(BLUE,ORANGE),entry["coherent_capture_curves"]):
            upper.plot(entry["coherent_capture_time_grid"],100*np.asarray(curve),color=color,
                       linestyle="--" if key=="Rotated" else "-",label=key)
        upper.set(xlabel=r"Time $\times J_*$",ylabel="Coherent capture (%)")
        upper.legend(frameon=False,fontsize=8)
        for name,color,offset in (("original",BLUE,-.012),("rotated",ORANGE,.012)):
            points=[row for row in occurrences if (row["network"],row["control"])==(name,control)]
            x=array(points,"noise_rms")+offset
            mean,lo,hi=[array(points,key) for key in ("mean_pp","mc_lo_pp","mc_hi_pp")]
            lower.errorbar(x,mean,yerr=(mean-lo,hi-mean),color=color,fmt="o",capsize=3)
            lower.scatter(x,array(points,"weak_prediction_pp"),color=color,marker="x",s=30)
        lower.axhline(0,color=GREY,ls=":",lw=.8)
        lower.set(xlabel=r"Noise RMS / $J_*$",ylabel="Capture difference (percentage points)",
                  xticks=[.20,.35],xlim=(.165,.385))
    widths=primary["source"]["frequency_band_centers"]
    edges=np.linspace(0,8,len(widths)+1)
    for name,color in (("flat",GREY),("fmo",GREEN),("centroid",ORANGE)):
        e.stairs(audit["spectra"][name],edges,baseline=None,label={"fmo":"FMO","flat":"Flat","centroid":"Same centroid"}[name],
                 lw=1.6,color=color)
    e.set(xlabel=r"Angular frequency / $J_*$",ylabel="Fraction of noise power")
    e.legend(frameon=False,fontsize=8)
    for i,(key,label,color) in enumerate((("maximum_coherent_curve_difference","Coherent capture",BLUE),
                                          ("maximum_co_rotated_noise_path_capture_difference","Co-rotated noise path",ORANGE))):
        values=[audit["witnesses"][control][key] for control in ("flat","centroid")]
        f.scatter(np.arange(2)+.12*(i-.5),values,s=34,label=label,color=color)
    f.set(xticks=range(2),xticklabels=("Flat pair","Centroid pair"),yscale="log",ylim=(5e-13,6e-12),
          ylabel="Maximum capture difference")
    f.legend(frameon=False,fontsize=8)
    save(fig,"molecular-witness")


def error_lines(axis,rows,left,topologies,errors):
    for j,(label,color) in enumerate(topologies):
        cases=[next(row for row in rows if (row["diag_error_sd"],row["contrast"],row["topology"],row["disorder"])
               == (strength,left,label,"all")) for strength in errors]
        y=array(cases,"mean_pp")
        axis.errorbar(np.arange(len(errors))+.13*(j-(len(topologies)-1)/2),y,
                      yerr=(y-array(cases,"bootstrap_lo_pp"),array(cases,"bootstrap_hi_pp")-y),
                      fmt="o",capsize=3,color=color,
                      label={"all":"All networks","chain":"Chain","two_path":"Two path"}[label])
    axis.axhline(0,color=GREY,ls=":",lw=.75)
    axis.set(xticks=range(len(errors)),xticklabels=errors,
             xlabel=r"Nominal site-energy error / $J_*$",ylabel="Capture difference (pp)")


def calibration():
    rows=records(MATCHED/"calibration"/"contrasts.csv")
    outcomes=records(MATCHED/"calibration"/"paired_outcomes.csv")
    strengths=("0.2","0.7")
    contrasts=("plugin_minus_fmo","known_minus_plugin","plugin_minus_flat",
               "averaged_minus_plugin","averaged_fmo_minus_averaged_flat")
    rng=np.random.default_rng(87126009)
    for strength in strengths:
        for topology in ("chain","two_path"):
            groups=[[r for r in outcomes if (r["diag_error_sd"],r["topology"],r["disorder"])==
                     (strength,topology,disorder)] for disorder in ("0.6","1.8","3.6")]
            sample_indices=[rng.integers(0,len(group),size=(5000,len(group))) for group in groups]
            for key in contrasts:
                data=[100*array(group,key) for group in groups]
                samples=np.concatenate([values[indices] for values,indices in zip(data,sample_indices)],axis=1)
                lo,hi=np.quantile(samples.mean(axis=1),[.025,.975])
                rows.append({"diag_error_sd":strength,"topology":topology,"disorder":"all","contrast":key,
                             "mean_pp":np.concatenate(data).mean(),"bootstrap_lo_pp":lo,"bootstrap_hi_pp":hi})
    fig,(a,b,c,d,e,f)=setup(("Realized calibration errors","Noisy model versus FMO",
                              "Value of exact site energies","Noisy model versus flat",
                              "Averaged versus plug-in response","FMO versus flat mixture"))
    for i,s in enumerate(strengths):
        selection=[r for r in outcomes if r["diag_error_sd"]==s]
        values=array(selection,"actual_centered_diag_rms")
        x=i+.18*np.linspace(-1,1,len(values))
        a.scatter(x,values,color=(BLUE,ORANGE)[i],s=13,alpha=.76)
        a.scatter(i,values.mean(),color="#1b2933",marker="D",s=33)
    a.set(xticks=range(2),xticklabels=strengths,xlabel=r"Nominal site-energy error / $J_*$",
          ylabel=r"Realized within-network RMS / $J_*$")
    for ax,contrast in zip((b,c,d,e,f),contrasts):
        error_lines(ax,rows,contrast,(("all",GREEN),("chain",BLUE),("two_path",ORANGE)),strengths)
    for ax in (b,f):
        ax.legend(frameon=False,fontsize=7.3)
    save(fig,"calibration-sensitivity")


def measurement():
    gaj=records(ROOT/"results"/"gajewski"/"figure4_size_summary.csv")
    sundelin=records(ROOT/"results"/"sundelin"/"measured_power_replay.csv")
    power=records(HARDWARE/"independent_shot_budget.csv")
    blocks=records(HARDWARE/"interleaved_waveform_budget.csv")
    fig,(a,b,c,d,e,f)=setup(("Vibronic transfer on IBM hardware","Measured circuit emission",
                              "Ideal shots per contrast","Ideal total shot count",
                              "Waveform blocks and bias","Total shots with clustering"))
    for prefix,label,color in (("with_","Coupled",ORANGE),("without_","Uncoupled",BLUE)):
        med=array(gaj,prefix+"median")*100
        a.errorbar(array(gaj,"chain_size")+(0.07 if prefix=="with_" else -0.07),med,
                   yerr=(med-100*array(gaj,prefix+"min"),100*array(gaj,prefix+"max")-med),
                   fmt="o",capsize=3,label=label,color=color)
    a.set(xlabel="Electronic sites",ylabel="Time-averaged acceptor occupancy (%)")
    a.legend(frameon=False,fontsize=8)
    values=[r for r in sundelin if r["measurement"]=="antisymmetric"]
    b.errorbar(array(values,"dephasing_mhz"),array(values,"power_aw"),
               yerr=array(values,"archive_spectra_sd_aw"),fmt="o-",ms=3,
               capsize=2,lw=.9,color=BLUE)
    b.set(xlabel="Added dephasing rate / 2π (MHz)",ylabel="Steady output power (aW)")
    names=("archived_fmo_witness","designed_rms_0.35_point","designed_rms_0.35_nearer_zero_mc_limits")
    short=("FMO pair","Designed pair","Designed CI limit")
    for idx,(label,color) in enumerate((("shots_each_positive_arm",BLUE),("shots_each_negative_arm",ORANGE))):
        points=[next(r for r in power if r["scenario"]==name and float(r["bias_guard_fraction_of_assumed_contrast"])==0)
                for name in names]
        c.bar(np.arange(3)+.31*(idx-.5),array(points,label),width=.28,color=color,
              label=("Positive contrast","Negative contrast")[idx])
    c.set(xticks=range(3),xticklabels=short,yscale="log",ylabel="Shots per arm")
    c.legend(frameon=False,fontsize=8)
    for idx,(guard,color) in enumerate(((0.,BLUE),(.2,ORANGE))):
        points=[next(r for r in power if r["scenario"]==name and
                     float(r["bias_guard_fraction_of_assumed_contrast"])==guard) for name in names]
        d.bar(np.arange(3)+.31*(idx-.5),array(points,"total_pair_specific_balanced_shots"),width=.28,
              color=color,label=f"{100*guard:.0f}% contrast guard")
    d.set(xticks=range(3),xticklabels=short,yscale="log",ylabel="Total shots")
    d.legend(frameon=False,fontsize=8)
    def block_points(shots,guard):
        return sorted([r for r in blocks if r["scenario"]=="designed_rms_0.35_nearer_zero_mc_limits"
                       and int(r["shots_per_arm_per_block"])==shots and float(r["bias_guard_fraction"])==guard],
                      key=lambda r:float(r["waveform_block_contrast_sd_pp"]))
    for guard,color in ((0.,BLUE),(.2,ORANGE)):
        pts=block_points(256,guard)
        e.plot(array(pts,"waveform_block_contrast_sd_pp"),array(pts,"independent_blocks_all_four_arms"),
               "o-",color=color,ms=4,label=f"{100*guard:.0f}% contrast guard")
    e.set(xlabel="Block contrast SD (percentage points)",ylabel="Independent waveform blocks")
    e.legend(frameon=False,fontsize=8)
    for shots,color in ((64,BLUE),(256,ORANGE)):
        pts=block_points(shots,0)
        f.plot(array(pts,"waveform_block_contrast_sd_pp"),array(pts,"total_four_arm_shots"),
               "o-",color=color,ms=4,label=f"{shots} shots / arm / block")
    f.set(xlabel="Block contrast SD (percentage points)",ylabel="Total shots")
    f.legend(frameon=False,fontsize=8)
    save(fig,"hardware-feasibility")


if __name__ == "__main__":
    FIGURES.mkdir(parents=True,exist_ok=True)
    molecular()
    calibration()
    measurement()
