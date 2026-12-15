"""
================================================================================
STEP 5b -- heterogeneity test and point-rule stability          step05b_heterogeneity.py

phenotype3 version (CEDIS mapping v2): only the project folder changed; rules and cut-offs unchanged.
Self-contained, no refitting. PyCharm: press Run after STEP 5 (about 2-5 min).

Why: the permutation test of STEP 5 shuffles CEDIS labels across encounters. Random groups then
have the cohort's event rate, whereas real subgroups do not (test-set event rates range from
about 1% to 16% across subgroups), so the permutation null does not reproduce the sampling variability of
low-event subgroups and can be anti-conservative. Here heterogeneity is tested with each
subgroup's OWN bootstrap variance:
  1. Cochran's Q test of the subgroup gains (T0.5 -> T2) with inverse-variance weights
       w_i = 1 / Var_boot(gain_i),  Q = sum w_i (gain_i - weighted mean)^2 ~ chi2(k - 1),
       I^2 = max(0, (Q - df) / Q)
     for dAUROC and dAUPRC, all 13 subgroups and subgroups with >= 20 test events.
     Encounters belong to one subgroup each; the few patients with visits in two subgroups make
     the gains only approximately independent.
     Because some patients have encounters in more than one subgroup, the gains can be
     correlated. Therefore also:
     1b. Wald test with the FULL bootstrap covariance matrix Sigma of the k gains:
         H0 all gains equal; C = (k-1) x k contrasts against the mean;
         W = (C g)' (C Sigma C')^-1 (C g) ~ chi2(k - 1)
     1c. bootstrap-calibrated P for Q and W (no chi-square approximation): the statistic is
         recomputed on the centred replicates g_b - g (which satisfy H0) and
         P = (1 + #{stat_b >= stat}) / (1 + B)
     The log also reports how many test patients have encounters in >= 2 subgroups and the
     largest correlation between subgroup gains across replicates.
  2. Point-estimate anomalous rule of the submitted manuscript re-applied in EVERY replicate:
     share of replicates in which each subgroup shows any fall in AUROC between consecutive
     windows, and share of replicates reproducing the full-sample submitted-rule phenotype.
     (The primary rule's anomalous criterion is a CI computed once on the full sample, so it is
     not re-evaluated per replicate.)
Bootstrap: patient-level, B = 2,000, seed 20261125 -- identical replicates to STEP 5; the subgroup
gain CIs are compared with STEP 5 in the log (must agree).

Input   WORK/step04_pred_xgb_{A,B}_{0.5h,1h,2h}.parquet, OUT/step05/{A,B}_table4_CI.csv (check)
Output  OUT/step05b/heterogeneity_Q.csv, point_rule_stability_{A,B}.csv, step05b_log.txt
================================================================================
"""
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
WORK = ROOT / "work"
OUT = ROOT / "outputs" / "step05b"
OUT.mkdir(parents=True, exist_ok=True)
N_BOOT = int(os.environ.get("N_BOOT", 2000))
SEED_BOOT = 20261125
WINDOWS = ["0.5h", "1h", "2h"]
CUT_AUROC, CUT_AUPRC = 0.04, 0.07
MIN_EVENTS = 20
LOG = []
T0 = time.time()


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


class Sorted:
    """Scores sorted once (descending); weighted AUROC / average precision (sklearn definitions) in O(n)."""

    def __init__(self, y, p):
        o = np.argsort(-p, kind="mergesort")
        self.o, self.y = o, y[o].astype(float)
        self.last = np.r_[np.flatnonzero(np.diff(p[o]) != 0), len(p) - 1]

    def metrics(self, w=None):
        w = np.ones(len(self.y)) if w is None else w[self.o]
        tp = np.cumsum(w * self.y)[self.last]
        fp = np.cumsum(w * (1 - self.y))[self.last]
        P, N = tp[-1], fp[-1]
        if P == 0 or N == 0:
            return np.nan, np.nan
        tp_prev = np.r_[0.0, tp[:-1]]
        auc = np.sum(np.diff(np.r_[0.0, fp]) * (tp_prev + 0.5 * (tp - tp_prev))) / (P * N)
        prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        return auc, np.sum((tp - tp_prev) / P * prec)


def submitted_rule(a05, a1, a2, p05, p2):
    if np.isnan([a05, a1, a2, p05, p2]).any():
        return "Not estimable"
    if not (a05 <= a1 <= a2):
        return "Anomalous trajectory"
    dr, dp = a2 - a05, p2 - p05
    if dp >= CUT_AUPRC and dr >= CUT_AUROC:
        return "Information dependent"
    if dp >= CUT_AUPRC:
        return "Precision dependent"
    if dr < CUT_AUROC:
        return "Triage sufficient"
    return "Unclassified"


def cochran(g, v):
    ok = ~np.isnan(g) & ~np.isnan(v) & (v > 0)
    g, w = g[ok], 1 / v[ok]
    m = np.sum(w * g) / np.sum(w)
    q = float(np.sum(w * (g - m) ** 2))
    df = len(g) - 1
    return m, q, df, float(stats.chi2.sf(q, df)), max(0.0, (q - df) / q) if q > 0 else 0.0


def wald(g, cov):
    k = len(g)
    C = np.eye(k)[:-1] - 1.0 / k                       # deviations from the unweighted mean (k-1 rows)
    v = C @ g
    return float(v @ np.linalg.pinv(C @ cov @ C.T) @ v)


def run(defn):
    log(f"\n{'=' * 90}\nDefinition {defn}\n{'=' * 90}")
    d = None
    for w in WINDOWS:
        x = pl.read_parquet(WORK / f"step04_pred_xgb_{defn}_{w}.parquet").rename({"p_xgb": w})
        d = x if d is None else d.join(x.select(["stay_id", w]), on="stay_id", how="inner")
    d = d.to_pandas()
    y = d["y"].to_numpy().astype(int)
    groups = {g: np.flatnonzero(d["cc_system"].to_numpy() == g) for g in sorted(d["cc_system"].unique())}
    S = {(g, w): Sorted(y[ix], d[w].to_numpy()[ix]) for g, ix in groups.items() for w in WINDOWS}
    pt = {(g, w): S[(g, w)].metrics() for g in groups for w in WINDOWS}
    codes, idx = np.unique(d["subject_id"].to_numpy(), return_inverse=True)
    rng = np.random.default_rng(SEED_BOOT)
    rows = []
    for b in range(N_BOOT):
        wt = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))[idx].astype(float)
        r = {}
        for g, ix in groups.items():
            for w in WINDOWS:
                r[(g, w, "AUROC")], r[(g, w, "AUPRC")] = S[(g, w)].metrics(wt[ix])
        rows.append(r)
        if (b + 1) % 500 == 0:
            print(f"  bootstrap {b + 1}/{N_BOOT} ({(time.time() - T0) / 60:.1f} min)", flush=True)
    R = pd.DataFrame(rows)

    # check against STEP 5 (same replicates)
    f5 = ROOT / "outputs" / "step05" / f"{defn}_table4_CI.csv"
    if f5.exists():
        t5 = pd.read_csv(f5).set_index("Subgroup")
        diffs = []
        for g in groups:
            dg = R[(g, "2h", "AUROC")] - R[(g, "0.5h", "AUROC")]
            lo, hi = np.nanpercentile(dg, [2.5, 97.5])
            s = t5.loc[g, "dAUROC_CI"].split("(")[1].rstrip(")").split(" to ")
            diffs.append(max(abs(lo - float(s[0])), abs(hi - float(s[1]))))
        log(f"check: max |difference| of subgroup dAUROC CI limits from STEP 5 {max(diffs):.1e} "
            f"(must be < 1e-4, rounding)")

    ev = {g: int(y[ix].sum()) for g, ix in groups.items()}
    multi = d.groupby("subject_id")["cc_system"].nunique()
    log(f"test patients {len(multi):,}; with encounters in >= 2 subgroups {int((multi >= 2).sum()):,} "
        f"({(multi >= 2).mean():.1%})")
    out, q_rows = [], []
    for g in groups:
        a = {w: pt[(g, w)][0] for w in WINDOWS}
        p = {w: pt[(g, w)][1] for w in WINDOWS}
        full = submitted_rule(a["0.5h"], a["1h"], a["2h"], p["0.5h"], p["2h"])
        rb = {w: R[(g, w, "AUROC")].to_numpy() for w in WINDOWS}
        pb = {w: R[(g, w, "AUPRC")].to_numpy() for w in WINDOWS}
        drop = (rb["1h"] < rb["0.5h"]) | (rb["2h"] < rb["1h"])
        reps = [submitted_rule(rb["0.5h"][i], rb["1h"][i], rb["2h"][i], pb["0.5h"][i], pb["2h"][i]) for i in range(N_BOOT)]
        out.append({"Subgroup": g, "Events": ev[g], "Submitted_rule_full_sample": full,
                    "Share_replicates_any_AUROC_fall": float(np.mean(drop)),
                    "Share_replicates_same_submitted_phenotype": float(np.mean([x == full for x in reps])),
                    **{f"share_{k}": v for k, v in pd.Series(reps).value_counts(normalize=True).round(4).items()}})
    st = pd.DataFrame(out).fillna(0)
    st.to_csv(OUT / f"point_rule_stability_{defn}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        log("\n[1] Submitted point-estimate rule re-applied in every bootstrap replicate")
        log(st[["Subgroup", "Events", "Submitted_rule_full_sample", "Share_replicates_any_AUROC_fall",
                "Share_replicates_same_submitted_phenotype"]].to_string(index=False))

    log("\n[2] Heterogeneity of the gains T0.5 -> T2: Cochran's Q (inverse bootstrap variance) and Wald test "
        "(full bootstrap covariance)")
    for version, gs in [("all 13 subgroups", list(groups)),
                        (f"subgroups with >= {MIN_EVENTS} events", [g for g in groups if ev[g] >= MIN_EVENTS])]:
        if len(gs) < 3:
            log(f"  {version:<30} skipped (fewer than 3 subgroups)")
            continue
        for m in ["AUROC", "AUPRC"]:
            gain = np.array([pt[(g, "2h")][m == "AUPRC"] - pt[(g, "0.5h")][m == "AUPRC"] for g in gs])
            G = np.column_stack([(R[(g, "2h", m)] - R[(g, "0.5h", m)]).to_numpy() for g in gs])
            ok = ~np.isnan(G).any(axis=1)
            G = G[ok]
            var = G.var(axis=0, ddof=1)
            cov = np.cov(G, rowvar=False)
            corr = np.corrcoef(G, rowvar=False)
            max_r = np.max(np.abs(corr[~np.eye(len(gs), dtype=bool)]))
            mean, q, df, pv, i2 = cochran(gain, var)
            w_obs = wald(gain, cov)
            pw = float(stats.chi2.sf(w_obs, df))
            cen = G - gain                                   # centred replicates: H0 holds
            q_b = np.array([np.sum((c - np.sum(c / var) / np.sum(1 / var)) ** 2 / var) for c in cen])
            w_b = np.array([wald(c, cov) for c in cen])
            pq_b = (1 + np.sum(q_b >= q)) / (1 + len(cen))
            pw_b = (1 + np.sum(w_b >= w_obs)) / (1 + len(cen))
            q_rows.append({"Definition": defn, "Subgroups": version, "k": len(gs), "Metric": f"d{m}",
                           "Replicates_used": int(ok.sum()), "Max_abs_corr_between_gains": max_r,
                           "Pooled_gain": mean, "Q": q, "df": df, "P_Q_chi2": pv, "P_Q_boot": pq_b, "I2": i2,
                           "Wald_fullcov": w_obs, "P_Wald_chi2": pw, "P_Wald_boot": pw_b})
            log(f"  {version:<30} d{m}: replicates {ok.sum():,}; max |r| between gains {max_r:.2f}")
            log(f"      Cochran Q {q:.1f} (df {df}): P chi2 {pv:.2g}, P bootstrap {pq_b:.4f}; I2 {i2:.0%}; "
                f"pooled gain {mean:+.4f}")
            log(f"      Wald, full covariance {w_obs:.1f} (df {df}): P chi2 {pw:.2g}, P bootstrap {pw_b:.4f}")
    return q_rows


log("STEP 5b -- heterogeneity (Cochran's Q with bootstrap variances) and point-rule stability")
log(f"{N_BOOT} patient-level replicates, seed {SEED_BOOT}")
Q = []
for defn in ["A", "B"]:
    Q += run(defn)
pd.DataFrame(Q).to_csv(OUT / "heterogeneity_Q.csv", index=False)
log(f"\ntotal time {(time.time() - T0) / 60:.1f} min")
(OUT / "step05b_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
print(f"\nsend the files in {OUT}")
