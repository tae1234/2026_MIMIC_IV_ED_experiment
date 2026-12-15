"""
================================================================================
STEP 4b -- residual MLP, Table 2 and Figure 2                    step04b_resmlp.py

phenotype3 version (CEDIS mapping v2): only the project folder changed.
Self-contained: no other project file is imported. PyCharm: press Run after STEP 4.
Uses the GPU if PyTorch sees one (RTX 3060), otherwise the CPU (slower, same result up to
floating-point differences).

ResMLP settings are those of the submitted manuscript (unchanged):
  input layer 128 units + 2 residual blocks of width 128 (Linear-BatchNorm-GELU-Dropout 0.3)
  BCE with pos_weight = negatives / positives, AdamW lr 1e-3, weight decay 1e-4, batch 1024
  about 10 % of the training set held out for early stopping on validation AUPRC -- split by PATIENT
  (one fold of StratifiedGroupKFold(10) on subject_id, seed 42; the submitted code split encounters),
  maximum 30 epochs, patience 5
  preprocessing as in STEP 4 (median imputation + standardisation, 'Unknown' + one-hot), fitted on
  the 90 % training part only
Note: pos_weight shifts the predicted probabilities upward, so the ResMLP is expected to be poorly
calibrated (as in the submitted model); calibration is reported, not corrected.

Then Table 2 (T2, definition A, test set): LR, RF, ResMLP, XGBoost with DeLong tests against
XGBoost, calibration, and Figure 2 (ROC and precision-recall curves).

Input   WORK/step03_A_2h.parquet, WORK/step04_pred_models_A_2h.parquet
Output  WORK/step04b_pred_resmlp_A_2h.parquet                                      row-level
        OUT/step04b/table2_models_T2.csv, figure2_roc_pr.png, step04b_log.txt     aggregate
================================================================================
"""
import copy
import os
import random
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------- settings
ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))
WORK = ROOT / "work"
OUT = ROOT / "outputs" / "step04b"
SEED = 42
USE_PAIN_UNSCORED = True        # must match STEP 4
MAX_EPOCHS, PATIENCE, BATCH = 30, 5, 1024
FEATURES_CAT = ["gender", "race", "arrival_transport", "cc_system"]
FEATURES_NUM = [
    "age", "triage_acuity", "triage_pain",
    "sbp_min", "sbp_max", "heartrate_max", "resprate_max", "o2sat_min", "temperature_max",
    "wbc", "hb", "plt", "cr", "na", "k", "hco3", "lactate", "glucose",
    "wbc_measured", "hb_measured", "plt_measured", "cr_measured", "lactate_measured",
]
if USE_PAIN_UNSCORED:
    FEATURES_NUM.insert(3, "pain_unscored")
# ----------------------------------------------------------------------------------------

OUT.mkdir(parents=True, exist_ok=True)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
LOG = []
T0 = time.time()


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def save_log():
    (OUT / "step04b_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")


def spec_at_sens90(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return 1 - fpr[min(np.searchsorted(tpr, 0.90), len(fpr) - 1)]


def calibration(y, p):
    """Calibration intercept (slope fixed at 1) and slope, by Newton-Raphson (same as STEP 4)."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    a = 0.0
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(a + lp)))
        step = (y - mu).sum() / (mu * (1 - mu)).sum()
        a += step
        if abs(step) < 1e-10:
            break
    b = np.zeros(2)
    X = np.column_stack([np.ones_like(lp), lp])
    for _ in range(50):
        mu = 1 / (1 + np.exp(-X @ b))
        step = np.linalg.solve(X.T @ (X * (mu * (1 - mu))[:, None]), X.T @ (y - mu))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return a, b[1], y.sum() / p.sum()


def perf(y, p):
    y = np.asarray(y, dtype=float)
    ci, cs, oe = calibration(y, p)
    return {"AUROC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p), "Brier": brier_score_loss(y, p),
            "Spec_at_Sens_90": spec_at_sens90(y, p), "Cal_intercept": ci, "Cal_slope": cs, "Obs_Exp": oe,
            "Mean_pred": float(np.mean(p))}


def delong(y, p1, p2):
    """DeLong test for two correlated AUROCs (Sun & Xu 2014). Returns (AUROC1 - AUROC2, SE, p)."""
    y = np.asarray(y)
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    aucs, v01, v10 = [], [], []
    for p in (np.asarray(p1), np.asarray(p2)):
        tx, ty = stats.rankdata(p[pos]), stats.rankdata(p[neg])
        tz = stats.rankdata(np.concatenate([p[pos], p[neg]]))
        aucs.append(tz[:m].sum() / m / n - (m + 1) / 2 / n)
        v01.append((tz[:m] - tx) / n)
        v10.append(1.0 - (tz[m:] - ty) / m)
    cov = np.cov(np.vstack(v01)) / m + np.cov(np.vstack(v10)) / n
    se = np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    d = aucs[0] - aucs[1]
    return d, se, float(2 * stats.norm.sf(abs(d) / se))


def preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), FEATURES_NUM),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), FEATURES_CAT),
    ])


class ResidualBlock(nn.Module):
    def __init__(self, dim, drop=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.GELU(), nn.Dropout(drop))

    def forward(self, x):
        return self.net(x) + x


class TabularResMLP(nn.Module):
    def __init__(self, in_dim, hid=128, blocks=2, drop=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hid), nn.BatchNorm1d(hid), nn.GELU(), nn.Dropout(drop))
        self.blocks = nn.ModuleList([ResidualBlock(hid, drop) for _ in range(blocks)])
        self.out = nn.Linear(hid, 1)

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        return self.out(h)


def predict(model, X, device):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 8192):
            out.append(torch.sigmoid(model(torch.as_tensor(X[i:i + 8192], device=device))).cpu().numpy().ravel())
    return np.concatenate(out)


# ---- data -------------------------------------------------------------------------------
log("STEP 4b -- residual MLP and Table 2")
# STEP 4 must have finished (Experiment 2 writes the LR/RF/XGBoost test predictions); check before training
if not (WORK / "step04_pred_models_A_2h.parquet").exists():
    raise SystemExit("step04_pred_models_A_2h.parquet not found in WORK: run step04_models.py to the end first "
                     "(it is written after Experiment 2), then run this script.")
df = pl.read_parquet(WORK / "step03_A_2h.parquet").to_pandas()
for c in FEATURES_NUM:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df.loc[(df["triage_pain"] < 0) | (df["triage_pain"] > 10), "triage_pain"] = np.nan
tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
# validation part = one fold of a 10-fold StratifiedGroupKFold on subject_id (about 10 %, no patient in both parts)
fi, vi = next(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
              .split(tr, tr["eci_24h"], groups=tr["subject_id"]))
X_tr_raw, X_va_raw = tr.iloc[fi][FEATURES_NUM + FEATURES_CAT], tr.iloc[vi][FEATURES_NUM + FEATURES_CAT]
y_tr, y_va = tr.iloc[fi]["eci_24h"], tr.iloc[vi]["eci_24h"]
shared = len(set(tr.iloc[fi]["subject_id"]) & set(tr.iloc[vi]["subject_id"]))
prep = preprocessor()
X_tr = prep.fit_transform(X_tr_raw).astype(np.float32)
X_va = prep.transform(X_va_raw).astype(np.float32)
X_te = prep.transform(te[FEATURES_NUM + FEATURES_CAT]).astype(np.float32)
y_tr, y_va, y_te = y_tr.to_numpy().astype(np.float32), y_va.to_numpy(), te["eci_24h"].to_numpy()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log(f"device {device}{' (' + torch.cuda.get_device_name(0) + ')' if device.type == 'cuda' else ''}; torch {torch.__version__}")
log(f"training part {len(y_tr):,} (events {int(y_tr.sum()):,}), validation {len(y_va):,} (events {int(y_va.sum()):,}), "
    f"test {len(y_te):,} (events {int(y_te.sum()):,}); input dimension {X_tr.shape[1]}; patients in both training "
    f"and validation parts: {shared} (must be 0)")

# ---- training ---------------------------------------------------------------------------
model = TabularResMLP(X_tr.shape[1]).to(device)
pos_weight = torch.tensor([(y_tr == 0).sum() / (y_tr == 1).sum()], device=device)
crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
Xt, yt = torch.as_tensor(X_tr, device=device), torch.as_tensor(y_tr, device=device).unsqueeze(1)
gen = torch.Generator(device="cpu").manual_seed(SEED)
log(f"pos_weight {pos_weight.item():.2f}")
best, best_ep, wait, best_wts = -1.0, 0, 0, None
for ep in range(1, MAX_EPOCHS + 1):
    model.train()
    perm = torch.randperm(len(Xt), generator=gen).to(device)
    for i in range(0, len(Xt), BATCH):
        idx = perm[i:i + BATCH]
        if len(idx) < 2:          # BatchNorm needs at least 2 rows
            continue
        opt.zero_grad()
        loss = crit(model(Xt[idx]), yt[idx])
        loss.backward()
        opt.step()
    va = average_precision_score(y_va, predict(model, X_va, device))
    log(f"  epoch {ep:>2}: validation AUPRC {va:.4f}   [{time.time() - T0:.0f}s]")
    if va > best:
        best, best_ep, wait, best_wts = va, ep, 0, copy.deepcopy(model.state_dict())
    else:
        wait += 1
        if wait >= PATIENCE:
            log(f"  early stopping; best epoch {best_ep} (validation AUPRC {best:.4f})")
            break
model.load_state_dict(best_wts)
p_mlp = predict(model, X_te, device)
pl.from_pandas(pd.DataFrame({"stay_id": te["stay_id"].to_numpy(), "y": y_te.astype(np.int8),
                             "p_resmlp": p_mlp})).write_parquet(WORK / "step04b_pred_resmlp_A_2h.parquet")
save_log()

# ---- Table 2 ----------------------------------------------------------------------------
pm = pl.read_parquet(WORK / "step04_pred_models_A_2h.parquet").to_pandas()
assert (pm["stay_id"].to_numpy() == te["stay_id"].to_numpy()).all(), "STEP 4 predictions are not aligned"
assert (pm["y"].to_numpy() == y_te).all()
preds = {"Logistic Regression": pm["p_logistic"].to_numpy(), "Random Forest": pm["p_random"].to_numpy(),
         "ResMLP": p_mlp, "XGBoost": pm["p_xgboost"].to_numpy()}
rows = []
log("")
log("Table 2 -- T2, definition A, test set (DeLong test of AUROC against XGBoost)")
for name, p in preds.items():
    r = perf(y_te, p)
    if name == "XGBoost":
        r.update({"dAUROC_vs_XGB": 0.0, "DeLong_SE": np.nan, "DeLong_p": np.nan})
        dl = "reference"
    else:
        d, se, pv = delong(y_te, p, preds["XGBoost"])
        r.update({"dAUROC_vs_XGB": d, "DeLong_SE": se, "DeLong_p": pv})
        dl = f"dAUROC {d:+.4f} (95% CI {d - 1.96 * se:+.4f} to {d + 1.96 * se:+.4f}), p = {pv:.2g}"
    rows.append({"Model": name, **r})
    log(f"  {name:<20} AUROC {r['AUROC']:.4f} | AUPRC {r['AUPRC']:.4f} | Brier {r['Brier']:.4f} | Spec@Sens90 "
        f"{r['Spec_at_Sens_90']:.4f} | cal. intercept {r['Cal_intercept']:+.3f}, slope {r['Cal_slope']:.3f}, "
        f"O/E {r['Obs_Exp']:.3f} | {dl}")
pd.DataFrame(rows).to_csv(OUT / "table2_models_T2.csv", index=False)

# ---- Figure 2 ---------------------------------------------------------------------------
colors = {"Logistic Regression": "#999999", "Random Forest": "#2ca02c", "ResMLP": "#1f77b4", "XGBoost": "#d62728"}
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for name, p in preds.items():
    fpr, tpr, _ = roc_curve(y_te, p)
    prec, rec, _ = precision_recall_curve(y_te, p)
    ax[0].plot(fpr, tpr, color=colors[name], lw=1.8, label=f"{name} (AUROC = {roc_auc_score(y_te, p):.4f})")
    ax[1].plot(rec, prec, color=colors[name], lw=1.8, label=f"{name} (AUPRC = {average_precision_score(y_te, p):.4f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=1.2, label="Random chance (0.5000)")
ax[1].axhline(y_te.mean(), color="k", ls="--", lw=1.2, label=f"Baseline ({y_te.mean():.4f})")
ax[0].set(xlabel="False positive rate (1 - specificity)", ylabel="True positive rate (sensitivity)",
          title="A. Receiver operating characteristic curve", xlim=(0, 1), ylim=(0, 1))
ax[1].set(xlabel="Recall (sensitivity)", ylabel="Precision (positive predictive value)",
          title="B. Precision-recall curve", xlim=(0, 1), ylim=(0, 1))
for a in ax:
    a.grid(alpha=0.3)
ax[0].legend(loc="lower right", fontsize=8)
ax[1].legend(loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "figure2_roc_pr.png", dpi=300, bbox_inches="tight")
plt.close(fig)
log(f"\nFigure 2 saved; total time {time.time() - T0:.0f}s")
save_log()
print(f"\nsend {OUT / 'step04b_log.txt'}, table2_models_T2.csv and figure2_roc_pr.png")
