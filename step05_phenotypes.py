"""
================================================================================
STEP 5 -- bootstrap CIs, subgroup phenotypes, heterogeneity test  step05_phenotypes.py

phenotype3 version (CEDIS mapping v2): only the project folder changed; rules and cut-offs unchanged.
Self-contained: no other project file is imported. PyCharm: press Run after STEP 4.
No model is refitted: everything uses the saved XGBoost test-set predictions of STEP 4.

1. Patient-level bootstrap of the test set (B = 2,000, seed 20261125, same resampling scheme as
   the earlier revision code): 95% percentile CIs for
     overall AUROC / AUPRC / Brier / Spec@Sens90 at T0.5, T1, T2 and the gains T0.5 -> T2  (Table 3 CI)
     subgroup AUROC / AUPRC per window, gains T0.5 -> T2, AUROC changes T0.5->T1 and T1->T2 (Table 4 CI)
2. Phenotype (PRIMARY = prespecified rule of the manuscript, cut-offs unchanged)
     Anomalous trajectory  : AUROC falls between consecutive windows with the 95% CI of the fall < 0
     Information dependent : dAUPRC >= 0.07 and dAUROC >= 0.04
     Precision dependent   : dAUPRC >= 0.07 and dAUROC <  0.04
     Triage sufficient     : dAUPRC <  0.07 and dAUROC <  0.04
     UNDEFINED_LABEL       : dAUPRC <  0.07 and dAUROC >= 0.04 (combination not covered by the rule)
   Robustness: share of bootstrap replicates and of 25 cut-off pairs (dAUROC 0.02-0.06 x dAUPRC
   0.05-0.09) giving the same phenotype; the point-estimate rule of the submitted manuscript
   (any point fall = anomalous) is listed for reference.
3. Sensitivity: relative classification without fixed cut-offs (excess gain = subgroup gain -
   cohort gain in the same replicate; above / below / similar by its 95% CI).
4. Global permutation test of heterogeneity of the gains across subgroups (seed 20261126,
   2,000 permutations of the CEDIS labels across test encounters; statistic = size-weighted SD of
   the subgroup gains), all 13 subgroups and subgroups with >= 20 test events.
Definition A is the primary analysis; definition B is repeated when RUN_B = True.

Input   WORK/step04_pred_xgb_{A,B}_{0.5h,1h,2h}.parquet
Output  OUT/step05/{A,B}_table3_CI.csv, {A,B}_table4_CI.csv, {A,B}_threshold_grid.csv,
        {A,B}_bootstrap_shares.csv, heterogeneity_test.csv, step05_log.txt        aggregate only
================================================================================
"""
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

# ----------------------------------------------------------------------------- settings
ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
WORK = ROOT / "work"
OUT = ROOT / "outputs" / "step05"
N_BOOT = int(os.environ.get("N_BOOT", 2000))
N_PERM = int(os.environ.get("N_PERM", 2000))
SEED_BOOT, SEED_PERM = 20261125, 20261126
RUN_B = True
WINDOWS = ["0.5h", "1h", "2h"]
CUT_AUROC, CUT_AUPRC = 0.04, 0.07
GRID_AUROC = [0.02, 0.03, 0.04, 0.05, 0.06]
GRID_AUPRC = [0.05, 0.06, 0.07, 0.08, 0.09]
UNDEFINED_LABEL = "Unclassified"   # name of the dAUROC >= 0.04 / dAUPRC < 0.07 cell (decide before reporting)
MIN_EVENTS = 20
# ----------------------------------------------------------------------------------------

OUT.mkdir(parents=True, exist_ok=True)
LOG = []
T0 = time.time()


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def save_log():
    (OUT / "step05_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")


def auroc(y, p, w=None):
    pos = y.sum() if w is None else (w * y).sum()
    tot = len(y) if w is None else w.sum()
    return roc_auc_score(y, p, sample_weight=w) if 0 < pos < tot else np.nan


def auprc(y, p, w=None):
    pos = y.sum() if w is None else (w * y).sum()
    return average_precision_score(y, p, sample_weight=w) if pos > 0 else np.nan


def brier(y, p, w=None):
    return np.average((p - y) ** 2, weights=w)


def spec90(y, p, w=None):
    fpr, tpr, _ = roc_curve(y, p, sample_weight=w)
    return 1 - fpr[min(np.searchsorted(tpr, 0.90), len(fpr) - 1)]


def ci(a):
    a = np.asarray(a, dtype=float)
    a = a[~np.isnan(a)]
    return (np.percentile(a, 2.5), np.percentile(a, 97.5)) if len(a) else (np.nan, np.nan)


def fmt(v, lo, hi, d=4):
    return f"{v:.{d}f} ({lo:.{d}f} to {hi:.{d}f})"


def boot_weights(subject_ids, n_boot, seed):
    codes, idx = np.unique(subject_ids, return_inverse=True)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))
        yield counts[idx].astype(float)


def primary_rule(dr, dp, anomalous, cut_r=CUT_AUROC, cut_p=CUT_AUPRC):
    if anomalous:
        return "Anomalous trajectory"
    if np.isnan(dr) or np.isnan(dp):
        return "Not estimable"
    if dp >= cut_p and dr >= cut_r:
        return "Information dependent"
    if dp >= cut_p:
        return "Precision dependent"
    if dr < cut_r:
        return "Triage sufficient"
    return UNDEFINED_LABEL


def submitted_rule(a05, a1, a2, p05, p2):
    if not (a05 <= a1 <= a2):
        return "Anomalous trajectory"
    return primary_rule(a2 - a05, p2 - p05, False)


def relative_class(r_ex, p_ex, drops):
    def side(lo, hi):
        return "above" if lo > 0 else ("below" if hi < 0 else "similar")
    if any(hi < 0 for _, hi in drops):
        return "Anomalous trajectory", "-", "-"
    sr, sp = side(*r_ex), side(*p_ex)
    if sr == "above" and sp == "above":
        c = "Information dependent"
    elif sp == "above":
        c = "Precision dependent"
    elif sr == "above":
        c = "Discrimination dependent"
    elif "below" in (sr, sp):
        c = "Limited incremental gain"
    else:
        c = "Indeterminate"
    return c, sr, sp


def load(defn):
    d = None
    for w in WINDOWS:
        x = pl.read_parquet(WORK / f"step04_pred_xgb_{defn}_{w}.parquet").rename({"p_xgb": w})
        d = x if d is None else d.join(x.select(["stay_id", w]), on="stay_id", how="inner")
    assert len(d) == len(pl.read_parquet(WORK / f"step04_pred_xgb_{defn}_2h.parquet")), "windows not aligned"
    return d.to_pandas()


def run(defn):
    log(f"\n{'=' * 90}\nDefinition {defn}\n{'=' * 90}")
    d = load(defn)
    y = d["y"].to_numpy().astype(int)
    P = {w: d[w].to_numpy() for w in WINDOWS}
    groups = {g: np.flatnonzero(d["cc_system"].to_numpy() == g) for g in sorted(d["cc_system"].unique())}
    log(f"test encounters {len(d):,}, patients {d['subject_id'].nunique():,}, events {y.sum():,}; "
        f"{N_BOOT} patient-level bootstrap replicates, seed {SEED_BOOT}")

    def metrics(w):
        out = {}
        for win in WINDOWS:
            out[("ALL", "AUROC", win)] = auroc(y, P[win], w)
            out[("ALL", "AUPRC", win)] = auprc(y, P[win], w)
            out[("ALL", "Brier", win)] = brier(y, P[win], w)
            out[("ALL", "Spec90", win)] = spec90(y, P[win], w)
        for g, ix in groups.items():
            wg = None if w is None else w[ix]
            for win in WINDOWS:
                out[(g, "AUROC", win)] = auroc(y[ix], P[win][ix], wg)
                out[(g, "AUPRC", win)] = auprc(y[ix], P[win][ix], wg)
        return out

    point = metrics(None)
    reps = []
    for b, w in enumerate(boot_weights(d["subject_id"].to_numpy(), N_BOOT, SEED_BOOT)):
        reps.append(metrics(w))
        if (b + 1) % 200 == 0:
            print(f"  bootstrap {b + 1}/{N_BOOT} ({(time.time() - T0) / 60:.1f} min)", flush=True)
    R = pd.DataFrame(reps)

    # ---- Table 3 with CIs ---------------------------------------------------------------
    t3 = []
    for win in WINDOWS:
        row = {"Window": win, "N_test": len(y), "Events": int(y.sum())}
        for m in ["AUROC", "AUPRC", "Brier", "Spec90"]:
            row[m] = point[("ALL", m, win)]
            row[f"{m}_CI"] = fmt(point[("ALL", m, win)], *ci(R[("ALL", m, win)]))
        t3.append(row)
    for a, b_ in [("0.5h", "1h"), ("1h", "2h"), ("0.5h", "2h")]:
        row = {"Window": f"change {a} -> {b_}"}
        for m in ["AUROC", "AUPRC"]:
            v = point[("ALL", m, b_)] - point[("ALL", m, a)]
            row[m] = v
            row[f"{m}_CI"] = fmt(v, *ci(R[("ALL", m, b_)] - R[("ALL", m, a)]))
        t3.append(row)
    t3 = pd.DataFrame(t3)
    t3.to_csv(OUT / f"{defn}_table3_CI.csv", index=False)
    log("\n[1] Overall performance, XGBoost (95% CI)")
    log(t3[["Window"] + [c for c in t3.columns if c.endswith("_CI")]].fillna("").to_string(index=False))

    # ---- subgroups ----------------------------------------------------------------------
    d_all = {m: R[("ALL", m, "2h")] - R[("ALL", m, "0.5h")] for m in ["AUROC", "AUPRC"]}
    pd_all = {m: point[("ALL", m, "2h")] - point[("ALL", m, "0.5h")] for m in ["AUROC", "AUPRC"]}
    rows, shares, grid = [], [], []
    for g, ix in groups.items():
        r = {"Subgroup": g, "N": len(ix), "Events": int(y[ix].sum())}
        ex_ci, dg = {}, {}
        for m in ["AUROC", "AUPRC"]:
            for win in WINDOWS:
                r[f"{m}_{win}"] = point[(g, m, win)]
                r[f"{m}_{win}_CI"] = fmt(point[(g, m, win)], *ci(R[(g, m, win)]))
            dg[m] = R[(g, m, "2h")] - R[(g, m, "0.5h")]
            vg = point[(g, m, "2h")] - point[(g, m, "0.5h")]
            r[f"d{m}"] = vg
            r[f"d{m}_CI"] = fmt(vg, *ci(dg[m]))
            ex = dg[m] - d_all[m]
            ex_ci[m] = ci(ex)
            r[f"excess_d{m}"] = vg - pd_all[m]
            r[f"excess_d{m}_CI"] = fmt(vg - pd_all[m], *ex_ci[m])
        drops = []
        for a, b_ in [("0.5h", "1h"), ("1h", "2h")]:
            dd = R[(g, "AUROC", b_)] - R[(g, "AUROC", a)]
            v = point[(g, "AUROC", b_)] - point[(g, "AUROC", a)]
            r[f"dAUROC_{a}_{b_}"] = v
            r[f"dAUROC_{a}_{b_}_CI"] = fmt(v, *ci(dd))
            drops.append(ci(dd))
        anom = any(hi < 0 for _, hi in drops)
        r["Anomalous_confirmed"] = anom
        r["Phenotype"] = primary_rule(r["dAUROC"], r["dAUPRC"], anom)
        r["Submitted_rule_phenotype"] = submitted_rule(point[(g, "AUROC", "0.5h")], point[(g, "AUROC", "1h")],
                                                       point[(g, "AUROC", "2h")], point[(g, "AUPRC", "0.5h")],
                                                       point[(g, "AUPRC", "2h")])
        r["Relative_phenotype"], r["AUROC_vs_cohort"], r["AUPRC_vs_cohort"] = relative_class(
            ex_ci["AUROC"], ex_ci["AUPRC"], drops)
        bp = pd.Series([primary_rule(a, b, anom) for a, b in zip(dg["AUROC"], dg["AUPRC"])]).value_counts(normalize=True)
        r["Bootstrap_same_phenotype"] = float(bp.get(r["Phenotype"], 0.0))
        shares.append({"Subgroup": g, "Events": r["Events"], "Phenotype": r["Phenotype"], **bp.round(4).to_dict()})
        same = 0
        for cr in GRID_AUROC:
            for cp in GRID_AUPRC:
                ph = primary_rule(r["dAUROC"], r["dAUPRC"], anom, cr, cp)
                grid.append({"Subgroup": g, "cut_dAUROC": cr, "cut_dAUPRC": cp, "Phenotype": ph})
                same += ph == r["Phenotype"]
        r["Grid_same_phenotype"] = same / (len(GRID_AUROC) * len(GRID_AUPRC))
        rows.append(r)
    t4 = pd.DataFrame(rows)
    sp = ROOT / "outputs" / "step04" / "subgroup_performance.csv"
    if sp.exists():   # consistency with STEP 4 point estimates
        s4 = pd.read_csv(sp)
        s4 = s4[s4["Definition"] == defn]
        diff = max(abs(s4.set_index(["Subgroup", "Window"])[m].get((g, w), np.nan) - point[(g, m, w)])
                   for g in groups if (s4["Subgroup"] == g).any() for w in WINDOWS for m in ["AUROC", "AUPRC"])
        log(f"check: max |difference| from STEP 4 subgroup point estimates {diff:.2e} (must be ~0)")
    t4.to_csv(OUT / f"{defn}_table4_CI.csv", index=False)
    pd.DataFrame(shares).fillna(0).to_csv(OUT / f"{defn}_bootstrap_shares.csv", index=False)
    pd.DataFrame(grid).to_csv(OUT / f"{defn}_threshold_grid.csv", index=False)

    log(f"\n[2] Subgroup gains T0.5 -> T2 (95% CI) and primary phenotype (cut-offs {CUT_AUROC} / {CUT_AUPRC}); "
        f"cohort dAUROC {pd_all['AUROC']:+.4f}, dAUPRC {pd_all['AUPRC']:+.4f}")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 40):
        log(t4[["Subgroup", "N", "Events", "dAUROC_CI", "dAUPRC_CI", "Phenotype", "Bootstrap_same_phenotype",
                "Grid_same_phenotype"]].sort_values("Subgroup").to_string(index=False))
        log("\n[3] AUROC change between consecutive windows (anomalous trajectory requires a CI entirely below 0)")
        log(t4[["Subgroup", "dAUROC_0.5h_1h_CI", "dAUROC_1h_2h_CI", "Anomalous_confirmed",
                "Submitted_rule_phenotype"]].to_string(index=False))
        log("\n[4] Sensitivity: gain relative to the cohort gain (excess = subgroup - cohort, 95% CI)")
        log(t4[["Subgroup", "excess_dAUROC_CI", "excess_dAUPRC_CI", "AUROC_vs_cohort", "AUPRC_vs_cohort",
                "Relative_phenotype"]].to_string(index=False))
    log("\nPhenotype counts (primary): " + ", ".join(f"{k} {v}" for k, v in t4["Phenotype"].value_counts().items()))
    log("Phenotype counts (relative): " + ", ".join(f"{k} {v}" for k, v in t4["Relative_phenotype"].value_counts().items()))
    save_log()
    return d


# ---- heterogeneity test -----------------------------------------------------------------
def gains(y, p0, p2, labels, groups):
    out = {"AUROC": [], "AUPRC": []}
    sizes = []
    for g in groups:
        ix = labels == g
        yy = y[ix]
        if yy.sum() == 0 or yy.sum() == len(yy):
            out["AUROC"].append(np.nan)
            out["AUPRC"].append(np.nan)
        else:
            out["AUROC"].append(roc_auc_score(yy, p2[ix]) - roc_auc_score(yy, p0[ix]))
            out["AUPRC"].append(average_precision_score(yy, p2[ix]) - average_precision_score(yy, p0[ix]))
        sizes.append(ix.sum())
    return {k: np.array(v) for k, v in out.items()}, np.array(sizes, dtype=float)


def wvar(gv, n):
    ok = ~np.isnan(gv)
    g, w = gv[ok], n[ok]
    return float(np.average((g - np.average(g, weights=w)) ** 2, weights=w))


def heterogeneity(defn, d, rng):
    y = d["y"].to_numpy().astype(int)
    p0, p2, labels = d["0.5h"].to_numpy(), d["2h"].to_numpy(), d["cc_system"].to_numpy()
    ev = pd.Series(y).groupby(labels).sum()
    rows = []
    for version, groups in [("all 13 subgroups", sorted(set(labels))),
                            (f"subgroups with >= {MIN_EVENTS} events", sorted(ev[ev >= MIN_EVENTS].index))]:
        if len(groups) < 3:
            log(f"  {defn} {version:<30} skipped (fewer than 3 subgroups)")
            continue
        if version != "all 13 subgroups" and len(groups) == len(set(labels)):
            log(f"  {defn} {version:<30} same as all 13 subgroups (every subgroup has >= {MIN_EVENTS} test events); "
                f"not repeated")
            continue
        keep = np.isin(labels, groups)
        yk, p0k, p2k, lk = y[keep], p0[keep], p2[keep], labels[keep]
        obs_g, n = gains(yk, p0k, p2k, lk, groups)
        obs = {m: wvar(obs_g[m], n) for m in obs_g}
        perm = {m: [] for m in obs_g}
        for i in range(N_PERM):
            pg, _ = gains(yk, p0k, p2k, rng.permutation(lk), groups)
            for m in pg:
                perm[m].append(wvar(pg[m], n))
            if (i + 1) % 500 == 0:
                print(f"  {defn} / {version}: permutation {i + 1}/{N_PERM}", flush=True)
        for m in obs:
            pa = np.array(perm[m])
            p = (1 + (pa >= obs[m]).sum()) / (1 + N_PERM)
            rows.append({"Definition": defn, "Subgroups": version, "N_subgroups": len(groups), "Metric": m,
                         "Observed_weighted_SD": np.sqrt(obs[m]), "Null_median_SD": np.sqrt(np.median(pa)),
                         "Null_95th_SD": np.sqrt(np.percentile(pa, 95)), "P_permutation": p})
            log(f"  {defn} {version:<30} {m}: weighted SD of subgroup gains {np.sqrt(obs[m]):.4f} "
                f"(null median {np.sqrt(np.median(pa)):.4f}, 95th pct {np.sqrt(np.percentile(pa, 95)):.4f}); P = {p:.4f}")
    return rows


log("STEP 5 -- bootstrap CIs, phenotypes, heterogeneity")
data = {"A": run("A")}
if RUN_B:
    data["B"] = run("B")
log(f"\n{'=' * 90}\n[5] Permutation test of heterogeneity ({N_PERM} permutations, seed {SEED_PERM})\n{'=' * 90}")
rng = np.random.default_rng(SEED_PERM)
het = []
for defn, d in data.items():
    het += heterogeneity(defn, d, rng)
pd.DataFrame(het).to_csv(OUT / "heterogeneity_test.csv", index=False)
log(f"\ntotal time {(time.time() - T0) / 60:.1f} min")
save_log()
print(f"\nsend the files in {OUT}")
