"""Reconcile the working manuscript with verifiable archived results."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import re
from shutil import copyfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "results" / "strong_witness"
SPECTRAL = ROOT / "results" / "matched_spectral_transfer"
MANUSCRIPT = ROOT / "manuscript" / "opposite_noise_responses"


def read_rows(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def tex_escape(text):
    replacements = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                    "−": "-", "‐": "-", "–": "--", "—": "---", "‘": chr(96), "’": "'",
                    "“": chr(96)*2, "”": "''", "×": r"\(\times\)", "ℏ": r"\(\hbar\)",
                    "č": r"\v{c}", "Ž": r"\v{Z}", "ł": r"\l{}", "Ł": r"\L{}"}
    return "".join(replacements.get(character, character) for character in text)


def bibliography(output):
    source = (output/"manuscript.tex").read_text(encoding="utf-8")
    keys = list(dict.fromkeys(key.strip() for group in re.findall(r"\\cite\{([^}]+)\}", source)
                             for key in group.split(",")))
    entries = {row["key"]:row for row in read_rows(ROOT/"literature"/"strong_witness_literature.tsv", "\t")}
    if missing := set(keys)-set(entries):
        raise ValueError(f"Citation keys absent from verified ledger: {sorted(missing)}")
    paragraphs = [r"\begin{thebibliography}{99}\small\raggedright"]
    for key in keys:
        ref = entries[key]
        authors,title,journal = (tex_escape(ref[n]) for n in ("authors","title","journal"))
        volume = r" \textbf{" + tex_escape(ref["volume"]) + "}" if ref["volume"] else ""
        page = ", " + tex_escape(ref["pages_or_article"]) if ref["pages_or_article"] else ""
        paragraphs.append(rf"\bibitem{{{key}}} {authors}, {title}, \emph{{{journal}}}{volume}{page}"
                          rf" ({ref['year']}). \doiref{{{ref['doi']}}}.")
    paragraphs.append(r"\end{thebibliography}")
    (output/"references.tex").write_text("\n".join(paragraphs)+"\n",encoding="utf-8")
    return len(keys)


def expected_rows(rows):
    numeric = [{key:(value if key=="network" else float(value)) for key,value in row.items()} for row in rows]
    strengths = sorted({row["rms"] for row in numeric})
    if len(numeric)!=2*len(strengths) or any(r["mc_lo_pp"]*r["mc_hi_pp"]<=0 for r in numeric):
        raise ValueError("Missing or unresolved designed contrasts")
    return strengths,{(row["rms"],row["network"]):row for row in numeric}


def contrast(value):
    return rf"\({float(value):+.3f}\)"


def interval(row):
    return rf"\([{float(row['mc_lo_pp']):+.3f},{float(row['mc_hi_pp']):+.3f}]\)"


def write_tables(output, design, strengths, lookup, interactions, validation_trajectories):
    plus,minus = (lookup[(max(strengths),key)] for key in ("original","rotated"))
    paired = next(row for row in read_rows(interactions) if float(row["rms"])==max(strengths))
    check = json.loads((STAGE/"robustness"/"robustness_summary.json").read_text())
    weak,strong = check["by_rms"]
    errors = [row["absolute_mean_contrast_difference_pp"] for row in check["independent_integrator_checks"]
              if "absolute_mean_contrast_difference_pp" in row]
    power = {row["scenario"]:int(row["total_pair_specific_balanced_shots"])
             for row in read_rows(STAGE/"hardware"/"independent_shot_budget.csv")
             if float(row["bias_guard_fraction_of_assumed_contrast"])==0}
    total = f"{power['designed_rms_0.35_point']:,}".replace(",",r"\,")
    conservative = f"{power['designed_rms_0.35_nearer_zero_mc_limits']:,}".replace(",",r"\,")
    centers = np.asarray(design["band_centers"])
    normal = np.linalg.qr(np.vstack((np.ones_like(centers),centers)).T)[0]
    matrix = np.asarray(design["weak_band_response"])
    singular = np.linalg.svd(matrix-(matrix@normal)@normal.T,compute_uv=False)
    hardware_basis = ("Using the earlier 4096-trajectory design-validation run at RMS "
                      if validation_trajectories == 8192 else "Using the simulated baselines and effects at RMS ")
    text = {
        "StrongPositive":contrast(plus["mean_pp"]), "StrongNegative":contrast(minus["mean_pp"]),
        "StrongResultsParagraph":(
            f"The coherent capture at the deadline is {100*design['coherent_capture'][0]:.4f}\\pct{{}} in both networks. "
            f"The projected response rows have singular values {singular[0]:.3f} and {singular[1]:.3f}. "
            "The common optimized spectrum balances opposite weak margins under the shared spectral constraints. "
            rf"At RMS \(0.35J_*\), fresh trajectories gave {contrast(plus['mean_pp'])} points "
            rf"{interval(plus)} in the original network and {contrast(minus['mean_pp'])} points "
            rf"{interval(minus)} in the rotated network. The difference between effects was "
            rf"\({float(paired['mean_pp']):.3f}\) percentage points {interval(paired)}. "
            "Both signs were reproduced at the two lower amplitudes (Fig.~\\ref{fig:design} and Table~\\ref{tab:witness}). "
            "The weak calculation overpredicted both magnitudes at the higher RMS."
        ),
        "RobustnessParagraph":(
            rf"The frozen contrast retained both signs with numerical intervals excluding zero in all "
            rf"{check['settings_per_rms']} joint setting combinations at each RMS. "
            rf"At RMS \(0.15J_*\) and \(0.35J_*\), the smallest mean effects in the intended direction "
            rf"were {weak['minimum_mean_effect_in_expected_direction_pp']:.3f} and "
            rf"{strong['minimum_mean_effect_in_expected_direction_pp']:.3f} percentage points. "
            r"The complex coherent port blocks coincided to numerical precision throughout the grid. "
            rf"An independent fourth-order integrator changed the checked mean contrasts by at most {max(errors):.5f} points. "
            r"These results concern shared setting changes on the specified grid (Fig.~\ref{fig:sensitivity})."
        ),
        "HardwareParagraph":(
            rf"{hardware_basis}\(0.35J_*\), independent Bernoulli sampling "
            rf"gives an illustrative budget of \({total}\) shots across four arms. "
            r"This calculation plans two one-sided tests at \(\alpha=0.05\). A marginal power of 90\pct{} per contrast "
            r"gives at least 80\pct{} joint power by the union bound under the design alternatives. "
            rf"Using the simulated interval endpoints closest to zero increases the budget to \({conservative}\). "
            "Waveform clustering, qualification overhead, device drift, detection loss, and systematic bias can increase a real budget. "
            "The companion plan gives an independent waveform-block sensitivity."
        )}
    (output/"result_macros.tex").write_text("".join(rf"\newcommand{{\{key}}}{{{value}}}"+"\n"
                                                  for key,value in text.items()), encoding="utf-8")
    table = [r"\begin{table}[!htbp]",r"\centering\small",
             r"\caption{Observed sign reversal for one coherently equivalent pair. "
             rf"Changes are in percentage points. Intervals describe sampling across "
             rf"{validation_trajectories} trajectories per condition.}}",
             r"\label{tab:witness}",r"\begin{tabular}{@{}r r r@{}}",r"\toprule",
             r"Noise RMS/\(J_*\) & Original change (95\pct{} interval) & Rotated change (95\pct{} interval) \\",
             r"\midrule"]
    for rms in strengths:
        cells=[contrast(lookup[(rms,name)]["mean_pp"])+" "+interval(lookup[(rms,name)])
               for name in ("original","rotated")]
        table.append(f"{rms:.2f} & "+" & ".join(cells)+r" \\")
    table.extend((r"\bottomrule",r"\end{tabular}",r"\end{table}"))
    (output/"designed_witness_table.tex").write_text("\n".join(table)+"\n",encoding="utf-8")


def lead_figure(figures,design,strengths,lookup):
    plt.rcParams.update({"font.size":9.5,"axes.titleweight":"bold","axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42})
    fig,grid=plt.subplots(3,2,figsize=(9.0,8.9),layout="constrained")
    a,b,c,d,e,g=grid.ravel()
    titles=("A  Original network","B  Rotated interior","C  Coherent capture",
            "D  Matched spectral control","E  Weak response by band","F  Change in capture")
    for ax,title in zip(grid.ravel(),titles):
        ax.set_title(title,loc="left",pad=7)
    colors=("#135f77","#a84b31")
    matrices=[np.array(design[k]) for k in ("hamiltonian_original","hamiltonian_rotated")]
    limit=max(np.max(abs(h)) for h in matrices)
    for ax,h in zip((a,b),matrices):
        heat=ax.imshow(h,cmap="RdBu",vmin=-limit,vmax=limit,aspect="auto")
        n=len(h)
        for i in range(n):
            for j in range(n):
                value=h[i,j]
                ax.text(j,i,f"{value:.2f}" if abs(value)>0.004 else "0",
                        color="white" if abs(value)>.60*limit else "#192732",
                        ha="center",va="center",fontsize=8.6)
        ax.set(xticks=range(n),xticklabels=range(1,n+1),yticks=range(n),yticklabels=range(1,n+1),
               xlabel="Site",ylabel="Site")
    fig.colorbar(heat,ax=(a,b),label=r"Hamiltonian entry / $J_*$",fraction=.047)
    for key,color,line,y in zip(("Original","Rotated"),colors,("-","--"),design["coherent_capture_curves"]):
        c.plot(design["coherent_time"],100*np.array(y),color=color,ls=line,label=key)
    c.set(xlabel=r"Time $\times J_*$",ylabel="Capture (%)")
    c.legend(frameon=False,fontsize=8)
    edges=np.linspace(0,8,len(design["band_centers"])+1)
    for key,color in (("test","#147f70"),("control","#6d7581")):
        d.stairs(design["band_masses"][key],edges,baseline=None,color=color,lw=1.6,label=key.title())
    d.set(xlabel=r"Angular frequency / $J_*$",ylabel="Fraction of noise power",ylim=(0,.29))
    d.legend(frameon=False,fontsize=8)
    for key,color,y in zip(("Original","Rotated"),colors,design["weak_band_response"]):
        e.plot(design["band_centers"],y,color=color,label=key)
    e.axhline(0,color="#828993",ls=":",lw=.8)
    e.set(xlabel=r"Angular frequency / $J_*$",ylabel=r"Response per unit $(\sigma/J_*)^2$")
    e.legend(frameon=False,fontsize=8)
    for key,color,offset in zip(("original","rotated"),colors,(-.011,.011)):
        rows=[lookup[(s,key)] for s in strengths]
        mean=np.array([r["mean_pp"] for r in rows])
        lo=np.array([r["mc_lo_pp"] for r in rows])
        hi=np.array([r["mc_hi_pp"] for r in rows])
        x=np.array(strengths)+offset
        g.errorbar(x,mean,yerr=(mean-lo,hi-mean),fmt="o",color=color,capsize=3)
        g.scatter(x,[r["weak_prediction_pp"] for r in rows],marker="x",color=color,s=25)
    g.axhline(0,color="#828993",ls=":",lw=.8)
    g.set(xlabel=r"Noise RMS / $J_*$",ylabel="Capture change (percentage points)",xticks=strengths,
          xlim=(min(strengths)-.045,max(strengths)+.045))
    for ax in (c,d,e,g):
        ax.grid(alpha=.20)
        ax.set_axisbelow(True)
    fig.savefig(figures/"designed-witness.pdf",metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(figures/"designed-witness.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--directory",type=Path,default=MANUSCRIPT)
    cli.add_argument("--validation",type=Path,default=STAGE/"design"/"finite_noise_validation.csv")
    cli.add_argument("--interactions",type=Path,default=STAGE/"design"/"difference_in_effects.csv")
    cli.add_argument("--validation-trajectories",type=int,default=4096)
    cli.add_argument("--robustness-figure",type=Path,default=STAGE/"robustness"/"shared_settings_higher_rms.pdf")
    args=cli.parse_args()
    references=bibliography(args.directory)
    design=json.loads((STAGE/"design"/"locked_design.json").read_text())
    strengths,lookup=expected_rows(read_rows(args.validation))
    write_tables(args.directory,design,strengths,lookup,args.interactions,args.validation_trajectories)
    figures=args.directory/"figures"
    figures.mkdir(parents=True,exist_ok=True)
    lead_figure(figures,design,strengths,lookup)
    destination=figures/"shared-settings.pdf"
    if args.robustness_figure.resolve() != destination.resolve():
        copyfile(args.robustness_figure,destination)
    copyfile(SPECTRAL/"matched_spectral_transfer.pdf",figures/"spectral-benchmark.pdf")
    print(f"Prepared manuscript materials with {references} verified, cited references.")
