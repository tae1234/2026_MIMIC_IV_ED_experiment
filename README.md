# AI-derived information phenotypes for early ED risk stratification (MIMIC-IV-ED)

Analysis code for the manuscript *"AI-derived Information Phenotypes for Early Risk Stratification in the
Emergency Department: A Retrospective Study"*.

This repository contains **code only**. MIMIC-IV and MIMIC-IV-ED are available from PhysioNet to credentialed users
under a data use agreement; no patient-level data, derived patient-level files or predictions are included.

> Earlier versions of this repository contained the code of the original submission (topic-level CEDIS mapping,
> in-hospital death at any time, laboratory results counted from specimen time). They are kept under the tag
> `original-submission` for reference and are superseded by this version.

## Pipeline

`run_all.py` runs the scripts below in order and writes a run manifest (script SHA-256 hashes, package versions and
hashes of key derived files) to `outputs/run_all/`.

| Step | Script | Content |
|---|---|---|
| 0 | `step00_mapping_audit.py` | Freezes the chief-complaint/topic input file; audit of the original mapping |
| 1a | `step01a_cedis_mapping.py` | Encounter-level CEDIS dictionary mapping (negation, longest match, priority markers, trauma-mechanism rule, topic fallback); 55 unit tests |
| 1 | `step01_cohort.py` | Cohort selection; patient-disjoint train/test split by anchor year |
| 2 | `step02_outcomes.py` | Early critical illness within 24 h (ICU, invasive ventilation, vasopressor, death); 2-h landmark |
| 3 | `step03_features.py` | Predictors at 0.5, 1 and 2 h (results counted only when drawn and stored by the cutoff; cutoff = min(arrival + T, ED departure)); definition A (definition B is an additional check not reported in the manuscript) |
| 4 | `step04_models.py` | Logistic regression, random forest, XGBoost; subgroup performance; SHAP |
| 4b | `step04b_resmlp.py` | Residual MLP (PyTorch, GPU) |
| 4c | `step04c_model_ci.py` | Patient-level bootstrap CIs and paired tests for Table 2 |
| 4d | `step04d_shap_all.py` | SHAP importance of all predictors (Figure 4) |
| 5 | `step05_phenotypes.py` | Subgroup gains with bootstrap CIs, phenotype assignment, 25-pair cut-off grid |
| 5b | `step05b_heterogeneity.py` | Cochran's Q and full-covariance Wald tests; bootstrap stability of the phenotype rule |
| 6 | `step06_ablation.py` | Ablation of vital signs, laboratory values and measurement indicators; two-block Shapley decomposition |
| 7 | `step07_tables.py` | Table 1; included vs excluded encounters |
| 8 | `step08_fairness.py` | Discrimination, calibration and threshold performance by age, sex and race |
| 9 | `step09_sensitivity.py` | Additional checks not reported in the manuscript (central-laboratory analytes; without race) |
| 10 | `step10_figure3.py` | Figure 3 and Supplementary Fig. S1 |
| 11 | `step11_subgroup_calibration.py` | Calibration within CEDIS subgroups |

Internal audit scripts (`step00b_*`, `step02b_*`, `step02c_*`, `step02d_*`, `step03c_*`, `step03d_*`,
`audit_p1_checks.py`) run only when `RUN_AUDITS = True`; they do not change any result.

The CEDIS dictionary, priority markers and rules are documented in `docs/cedis_codebook_v2.md`.

## Requirements

Python 3.10 with the package versions in `requirements.txt` (the versions used for the reported run) and, for
`topic_model/`, the packages in `topic_model/requirements_topic.txt`. STEP 4b uses a
CUDA GPU if available.

## Data and paths

1. Obtain MIMIC-IV (hosp, icu) and MIMIC-IV-ED from PhysioNet and place them under `<project>/mimic/hosp`,
   `<project>/mimic/icu` and `<project>/mimic/ed`.
2. Run the chief-complaint front end in `topic_model/` once (code of the original submission, unchanged; set the
   environment variables `MIMIC_DIR` and `WORK_DIR` as described in `topic_model/paths.py`; extra packages in
   `topic_model/requirements_topic.txt`):

   ```
   python topic_model/00_convert_mimic_to_parquet.py
   python topic_model/01_preprocess_abbrev.py     # abbreviation expansion -> triage_abbr.parquet
   python topic_model/02_hdbscan_grid_search.py   # HDBSCAN grid and composite score (Supplementary Table S3)
   python topic_model/03_topic_modeling.py        # BERTopic -> ed_triage_with_topics_v5.parquet
   python topic_model/04_reassign_cedis.py        # original topic-level mapping -> ed_triage_with_topics_v5_fixed.parquet
   ```

   STEP 0 reads these two files (`SRC_V5`, `SRC_FIXED` at the top of `step00_mapping_audit.py`) and freezes
   read-only copies. `ed_triage_with_topics_v5.parquet` supplies the topic assignments used as a fallback
   (BERTopic with S-PubMedBert-MS-MARCO embeddings, UMAP and HDBSCAN, min_cluster_size = 600, min_samples = 10,
   followed by merging of duplicate topics and re-clustering of oversized topics in `03_topic_modeling.py`; the
   stored fit had 119 topics before and 102 after merging, with no re-clustering).
   `ed_triage_with_topics_v5_fixed.parquet` holds the original submission's mapping and is used only for comparison.
   **Reproducibility note:** refitting the topic model did not reproduce the same topics in our hands. The
   assignments from a single fit were stored and used in all analyses. A new fit can change which complaints
   without a dictionary term receive a topic label or fall in the noise cluster, so cohort counts may differ
   slightly from those reported.
3. Configuration is read from environment variables (defaults in brackets):

   | Variable | Used by | Meaning |
   |---|---|---|
   | `STEP_ROOT` | all STEP scripts, `run_all.py` | project folder containing `mimic/`, `work/`, `outputs/` [`H:\phenotype3`] |
   | `SRC_V5`, `SRC_FIXED` | STEP 0 | the two files written by `topic_model/03` and `04` [`<STEP_ROOT>/work/…`] |
   | `REUSE_WORK` | STEP 3, 9 and audits | folder with parquet conversions of large MIMIC tables to reuse [`<STEP_ROOT>/work`] |
   | `MIMIC_DIR`, `WORK_DIR`, `OUT_DIR` | `topic_model/` | see `topic_model/paths.py`; set `WORK_DIR=<STEP_ROOT>/work` so STEP 0 finds the topic files |

   For the reported run (20261207_215518) the authors used `STEP_ROOT=H:\phenotype3`, with the topic files and the
   parquet conversions in an earlier work folder (`SRC_V5`, `SRC_FIXED` and `REUSE_WORK` pointing to it). After that
   run, the only changes to the scripts were these configurable paths, comments, and label text
   ("Hemoglobin", "T2.0") in `step04d_shap_all.py` (Figure 4) and `step07_tables.py`; the analysis code is unchanged,
   so the script hashes in that run's manifest differ only for those files.

   Supplementary table numbers in code comments follow an earlier numbering. In the current Supplementary
   Information, the HDBSCAN grid is Supplementary Table S3 and the fairness audit is Supplementary Table S8.

## Running

```
python run_all.py
```

The full run takes about 1–1.5 h. If a step stops, fix the cause and set `START_AT` in `run_all.py` to that script.
Outputs are written to `<project>/outputs/<step>/` (aggregate tables and figures only); patient-level intermediate
files stay in `<project>/work/` and must not be shared. Published tables suppress counts of 1–9 (shown as `<10`).

## Citation

To be added: article reference and Zenodo DOI.
