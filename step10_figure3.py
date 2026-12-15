"""
================================================================================
STEP 10 -- Figure 3 and Supplementary Figure (phenotypes)          step10_figure3.py

phenotype3 version; PHENOTYPE_RULE selects the anomalous-trajectory rule (see settings).
Self-contained. PyCharm: press Run after STEP 5. Reads only aggregate output of STEP 5.

Figure 3 (layout of the submitted figure, values from the revised analysis, definition A)
  four panels: AUROC and AUPRC change T0.5 -> T1 and T1 -> T2 per CEDIS subgroup, point
  estimates (as in the main tables), bars coloured by the primary phenotype (0.04 / 0.07,
  anomalous trajectory by the rule in PHENOTYPE_RULE)
Supplementary Figure (uncertainty)
  total gain T0.5 -> T2 with 95% CI (patient-level bootstrap) for AUROC and AUPRC, with the
  cut-offs (0.04, 0.07) and the cohort-wide gain marked
Input   OUT/step05/A_table4_CI.csv, OUT/step05/A_table3_CI.csv
Output  OUT/step10/Figure3_subgroup_steps[_point|_ci].png/.pdf, SuppFigure_gain_CI[_point|_ci].png/.pdf
        (no suffix = PHENOTYPE_RULE; both rules are saved until the authors decide)
================================================================================
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
IN = ROOT / "outputs" / "step05"
OUT = ROOT / "outputs" / "step10"
OUT.mkdir(parents=True, exist_ok=True)
CUT_AUROC, CUT_AUPRC = 0.04, 0.07
# anomalous-trajectory rule used to colour the bars (decision of the authors; both are computed in STEP 5):
#   "point" = submitted manuscript (any AUROC fall between consecutive windows, point estimates)
#   "ci"    = fall whose 95% CI lies entirely below 0
PHENOTYPE_RULE = "point"
COLOR = {"Information dependent": "#0072B2", "Precision dependent": "#E69F00", "Triage sufficient": "#009E73",
         "Anomalous trajectory": "#D55E00", "Unclassified": "#9A9A9A"}
NAMES = {"Substance/Tox": "Substance / toxicology", "Endocrine/Metabolic": "Endocrine / metabolic",
         "Trauma/Injury": "Trauma / injury", "GI/Abdominal": "Gastrointestinal / abdominal",
         "Psychiatric/MH": "Psychiatric / mental health", "Hematology/Oncology": "Hematology / oncology"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def parse(s):
    v, rest = s.split(" (")
    lo, hi = rest.rstrip(")").split(" to ")
    return float(v), float(lo), float(hi)


t = pd.read_csv(IN / "A_table4_CI.csv")
t["Phenotype_ci"] = t["Phenotype"]
t["Phenotype_point"] = t["Submitted_rule_phenotype"]
t3 = pd.read_csv(IN / "A_table3_CI.csv").set_index("Window")
t["Name"] = t["Subgroup"].map(lambda s: NAMES.get(s, s))
t["Label"] = [f"{n}  (N={int(v):,})" for n, v in zip(t["Name"], t["N"])]
for m in ("AUROC", "AUPRC"):
    t[f"d{m}_05_10"] = t[f"{m}_1h"] - t[f"{m}_0.5h"]
    t[f"d{m}_10_20"] = t[f"{m}_2h"] - t[f"{m}_1h"]



def draw(rule, suffix):
    """Figure 3 and the supplementary figure with the bars coloured by the phenotype of `rule`."""
    t["Phenotype"] = t[f"Phenotype_{rule}"]
    present = [p for p in COLOR if (t["Phenotype"] == p).any()]
    print(f"rule {rule}: " + ", ".join(f"{k} {v}" for k, v in t["Phenotype"].value_counts().items()))
    # ---- Figure 3 ---------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(20, 15))
    panels = [("dAUROC_05_10", "AUROC — (T0.5 → T1.0)", "ΔAUROC  (T0.5 → T1.0)"),
              ("dAUROC_10_20", "AUROC — (T1.0 → T2.0)", "ΔAUROC  (T1.0 → T2.0)"),
              ("dAUPRC_05_10", "AUPRC — (T0.5 → T1.0)", "ΔAUPRC  (T0.5 → T1.0)"),
              ("dAUPRC_10_20", "AUPRC — (T1.0 → T2.0)", "ΔAUPRC  (T1.0 → T2.0)")]
    lo = min(-0.05, min(t[c].min() for c, _, _ in panels) - 0.02)
    hi = max(t[c].max() for c, _, _ in panels) + 0.06
    for ax, (col, title, xlab) in zip(axes.ravel(), panels):
        x = t.sort_values(col)
        ax.barh(x["Label"], x[col], color=[COLOR.get(p, "#777777") for p in x["Phenotype"]], height=0.6)
        for i, v in enumerate(x[col]):   # negative values are labelled to the right of zero (no overlap with names)
            ax.text(max(v, 0) + 0.004, i, f"{v:+.3f}", va="center", ha="left", fontsize=10, color="#222222")
        ax.axvline(0, color="#888888", lw=1)
        ax.set_xlim(lo, hi)
        ax.set_title(title, fontweight="bold", fontsize=15)
        ax.set_xlabel(xlab, fontsize=13)
        ax.grid(axis="x", alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[p]) for p in present]
    fig.legend(handles, present, loc="lower center", ncol=len(present), fontsize=14, frameon=False, title="Phenotype",
               title_fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Figure3_subgroup_steps{suffix}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- Supplementary Figure: total gain with 95% CI ---------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(18, 8), sharey=True)
    x = t.sort_values("dAUPRC")
    XMAX = {"AUROC": 0.16, "AUPRC": 0.45}   # axis truncated; intervals beyond it end in an arrow with the value
    for ax, m, cut in [(axes[0], "AUROC", CUT_AUROC), (axes[1], "AUPRC", CUT_AUPRC)]:
        vals = [parse(s) for s in x[f"d{m}_CI"]]
        xmax = XMAX[m]
        for i, ((v, l, h), p) in enumerate(zip(vals, x["Phenotype"])):
            c = COLOR.get(p, "#777777")
            ax.plot([l, min(h, xmax)], [i, i], color=c, lw=2.5, solid_capstyle="round")
            if h > xmax:
                ax.plot(xmax, i, ">", color=c, ms=8)
                ax.text(xmax, i + 0.28, f"{v:+.3f} ({l:+.3f} to {h:+.3f})", ha="right", fontsize=9, color="#222222")
            if v <= xmax:
                ax.plot(v, i, "o", color=c, ms=8, markeredgecolor="white", markeredgewidth=1.5)
        ax.set_xlim(right=xmax * 1.03)
        coh = parse(t3.loc["change 0.5h -> 2h", f"{m}_CI"])
        ax.axvspan(coh[1], coh[2], color="#BBBBBB", alpha=0.35, lw=0)
        ax.axvline(coh[0], color="#666666", lw=1.2, ls="-")
        ax.axvline(cut, color="#222222", lw=1.2, ls="--")
        ax.axvline(0, color="#888888", lw=0.8)
        ax.text(cut, len(x) - 0.45, f" cut-off {cut:.2f}", fontsize=10, va="bottom")
        ax.text(coh[2], -0.75, f" cohort {coh[0]:+.3f}", fontsize=10, color="#444444", va="center")
        ax.set_yticks(range(len(x)))
        ax.set_yticklabels(x["Label"])
        ax.set_ylim(-1.3, len(x) - 0.1)
        ax.set_xlabel(f"Δ{m}  T0.5 → T2.0 (95% CI)", fontsize=12)
        ax.grid(axis="x", alpha=0.3)
    handles = [plt.Line2D([], [], color=COLOR[p], marker="o", lw=2.5) for p in present]
    fig.legend(handles, present, loc="lower center", ncol=len(present), fontsize=12, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"SuppFigure_gain_CI{suffix}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)



# both rules are kept until the authors decide; the primary rule is also saved without a suffix
for rule in ("point", "ci"):
    draw(rule, f"_{rule}")
draw(PHENOTYPE_RULE, "")
print(f"saved Figure 3 and the supplementary figure (primary rule '{PHENOTYPE_RULE}', plus _point and _ci) in {OUT}")
