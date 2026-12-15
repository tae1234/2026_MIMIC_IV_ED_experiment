"""
================================================================================
run_all.py -- runs the whole phenotype3 analysis in order            PyCharm: press Run

Runs every script of this folder with the same Python interpreter, one after the other, and
stops at the first error. Nothing else is needed: each script reads the previous one's output.

Settings (below)
  START_AT          first script to run (resume after an error: put the failed script here)
  RUN_AUDITS        also run the internal audit scripts after the main analysis (they change
                    nothing; their results are recorded in the authors' internal analysis log)
  BACKUP_BEFORE_RUN copy outputs/ and the derived parquet files of work/ to backups/<time>/ first,
                    so earlier results are never overwritten
Writes
  outputs/run_all/run_all_log_<time>.txt      what ran, how long, exit codes
  outputs/run_all/run_manifest_<time>.json    script SHA-256, package versions, SHA-256 of the key
                                              derived files (cohort, outcome, features, predictions)
  outputs/run_all/console/<script>.txt        full console output of every script
  outputs_for_review_<time>.zip (project folder)  all aggregate outputs, to send for review
Row-level files stay in work/ and are never zipped or shared (PhysioNet DUA).
================================================================================
"""
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

# ----------------------------------------------------------------------------- settings
ROOT = Path(os.environ.get("STEP_ROOT", r"H:\phenotype3"))   # project folder (mimic/, work/, outputs/)
START_AT = os.environ.get("RUN_START", "step00_mapping_audit.py")   # e.g. "step05_phenotypes.py" to resume
RUN_AUDITS = False
BACKUP_BEFORE_RUN = True
# ----------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
PIPELINE = [
    ("step00_mapping_audit.py", "freeze the source CEDIS file; audit of the submitted mapping"),
    ("step01a_cedis_mapping.py", "CEDIS mapping v2 (encounter-level dictionary)"),
    ("step01_cohort.py", "cohort, patient-disjoint split"),
    ("step02_outcomes.py", "24-h ECI outcome, 2-h landmark (incl. arrived intubated)"),
    ("step03_features.py", "predictors by window (drawn and stored by T, ED departure cutoff)"),
    ("step04_models.py", "LR, RF, XGBoost; windows; subgroups; SHAP"),
    ("step04b_resmlp.py", "ResMLP (GPU) and Table 2"),
    ("step04c_model_ci.py", "Table 2 bootstrap CIs"),
    ("step04d_shap_all.py", "SHAP of all predictors (Figure 4b)"),
    ("step05_phenotypes.py", "bootstrap CIs, phenotypes, threshold grid"),
    ("step05b_heterogeneity.py", "Cochran Q / Wald heterogeneity, point-rule stability"),
    ("step06_ablation.py", "ablation: vital-sign updates vs laboratory block"),
    ("step07_tables.py", "Table 1, mapping exclusions (checked against STEP 2)"),
    ("step08_fairness.py", "fairness (Table S4)"),
    ("step09_sensitivity.py", "sensitivity analyses S1 / S2"),
    ("step10_figure3.py", "Figure 3 and supplementary figure (both anomalous rules)"),
    ("step11_subgroup_calibration.py", "calibration by CEDIS subgroup"),
]
AUDITS = [
    ("step00b_mapping_candidates.py", "mapping candidates A / B / B+ (history of the mapping choice)"),
    ("step02b_repeat_audit.py", "one event counted for two ED visits"),
    ("step02c_intubation_audit.py", "intubation markers"),
    ("step02d_intubation_crosscheck.py", "intubation markers vs independent records"),
    ("step03c_checks.py", "information recorded after ED departure"),
    ("step03d_checks.py", "pain entries, zero-length stays"),
    ("audit_p1_checks.py", "code-review edge cases A-D"),
]
KEY_FILES = ["cedis_v2.parquet", "step01_cohort.parquet", "step02_outcomes.parquet", "step03_A_0.5h.parquet",
             "step03_A_2h.parquet", "step04_pred_xgb_A_0.5h.parquet", "step04_pred_xgb_A_2h.parquet",
             "step06_pred_A.parquet"]
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_DIR = ROOT / "outputs" / "run_all"
CONSOLE = RUN_DIR / "console"
LOG = []

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def log(m=""):
    line = f"[{datetime.now():%H:%M:%S}] {m}" if m else ""
    print(line, flush=True)
    LOG.append(line)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def versions():
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("polars", "pandas", "numpy", "scipy", "sklearn", "xgboost", "torch", "shap", "matplotlib"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    return out


def backup():
    dst = ROOT / "backups" / STAMP
    n = 0
    if (ROOT / "outputs").exists():
        shutil.copytree(ROOT / "outputs", dst / "outputs")
        n += 1
    work = ROOT / "work"
    if work.exists():
        files = [p for p in work.glob("*.parquet") if p.name.startswith(("step0", "step1", "cedis_v2"))]
        files += [p for p in work.glob("*.json")]
        for p in files:
            (dst / "work").mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst / "work" / p.name)
            n += 1
    log(f"backup: {'nothing to back up' if n == 0 else dst}")


def run(script, what):
    path = HERE / script
    if not path.exists():
        raise SystemExit(f"{script} not found in {HERE}")
    log(f"START {script} -- {what}")
    t0 = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
    with open(CONSOLE / f"{path.stem}.txt", "w", encoding="utf-8") as fh:
        p = subprocess.Popen([sys.executable, "-u", str(path)], cwd=str(HERE), env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace")
        for line in p.stdout:
            print(line, end="", flush=True)
            fh.write(line)
        code = p.wait()
    dt = time.time() - t0
    log(f"END   {script}: exit code {code}, {dt / 60:.1f} min")
    return {"script": script, "what": what, "sha256": sha(path), "exit_code": code, "minutes": round(dt / 60, 2)}


def review_zip():
    out = ROOT / f"outputs_for_review_{STAMP}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((ROOT / "outputs").rglob("*")):
            if p.is_file() and p.suffix.lower() in (".txt", ".csv", ".png", ".pdf", ".json", ".md"):
                z.write(p, p.relative_to(ROOT))
        cb = ROOT / "docs" / "cedis_codebook_v2.md"
        if cb.exists():
            z.write(cb, cb.relative_to(ROOT))
    return out


def main():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    CONSOLE.mkdir(parents=True, exist_ok=True)
    jobs = PIPELINE + (AUDITS if RUN_AUDITS else [])
    names = [s for s, _ in jobs]
    if START_AT not in names:
        raise SystemExit(f"START_AT = {START_AT!r} is not one of: {', '.join(names)}")
    jobs = jobs[names.index(START_AT):]
    log(f"run_all {STAMP}: {len(jobs)} scripts from {START_AT}; project {ROOT}; python {sys.executable}")
    if BACKUP_BEFORE_RUN:
        backup()
    T0, done, failed = time.time(), [], None
    for script, what in jobs:
        r = run(script, what)
        done.append(r)
        if r["exit_code"] != 0:
            failed = script
            break
    work = ROOT / "work"
    manifest = {"stamp": STAMP, "project": str(ROOT), "start_at": START_AT, "run_audits": RUN_AUDITS,
                "versions": versions(), "scripts": done, "failed": failed,
                "key_files": {f: sha(work / f) for f in KEY_FILES if (work / f).exists()},
                "total_minutes": round((time.time() - T0) / 60, 1)}
    (RUN_DIR / f"run_manifest_{STAMP}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log("")
    if failed:
        log(f"STOPPED at {failed}. See outputs/run_all/console/{Path(failed).stem}.txt; after fixing, set "
            f"START_AT = \"{failed}\" and run again.")
    else:
        log(f"all {len(done)} scripts finished in {manifest['total_minutes']} min")
        log(f"aggregate outputs for review: {ROOT / f'outputs_for_review_{STAMP}.zip'}")
    (RUN_DIR / f"run_all_log_{STAMP}.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    if not failed:
        review_zip()                     # after the log is written, so the log is in the zip
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
