# TeaLeaf Capture-Audit & Evaluation Toolkit

De-identified splits, statistical audit scripts, and reproducible verification package accompanying the manuscript:

> **Frozen Probing Versus Low-Rank Adaptation of DINOv2 for Field Tea Leaf Age Grading**

This toolkit packages our **four-stage capture-grouped evaluation paradigm** for fine-grained agricultural computer vision datasets:

1. **Stage 1 — Capture-Session Grouping & Split-Leakage Auditing** (`tealeaf_audit.capture_audit.build_capture_groups`, `audit_split_integrity`): chains same-camera consecutive captures within configurable time windows (e.g., 3 s / 10 s), leaves unclocked messaging exports unchained (zero proxy timestamps), merges high-cosine embedding near-duplicates, and verifies zero cross-split group leakage.
2. **Stage 2 — Capture-Metadata & Clock-Confound Auditing** (`audit_clock_confound`, `evaluate_clock_metadata_baseline`): quantifies clock-coverage association, AM/PM confounding, nearest recorded train-to-test capture gaps, mixed date-hour test cells, and a pixel-free filename-hour metadata baseline.
3. **Stage 3 — Group-Clustered Paired Bootstrap & Fixed-Weight Occlusion Verification** (`paired_group_bootstrap_metrics`, `verify_occlusion_tables`): computes 10,000-draw group-clustered 95% confidence intervals for Macro-F1, Accuracy, Grade MAE, and QWK, plus matched primary-leaf occlusion contrasts.
4. **Stage 4 — Mechanistic Attention Attribution & Grouped Label-Efficiency Curves** (`tealeaf_audit.attention_attribution`, `tealeaf_audit.grouped_fewshot`, `tealeaf_audit.pego`): provides read-only ViT last-block and rollout CLS-to-patch foreground attribution, strictly nested whole-group subsampling (`10% ⊂ 25% ⊂ 50% ⊂ 100%`), validation-tuned frozen probing, and Q/V LoRA / PEGO modules (including both archived `pego_t` and ECCV 2024 `paper_exact` transpose formulations).

---

## Quick Start (CPU-Only Verification in ~20 Seconds)

No raw photographs, model weights, or PyTorch installation are needed to verify all released splits, audits, and numerical tables:

```bash
pip install -r requirements.txt
python scripts/verify_release.py
pytest -q
```

To regenerate the 600 dpi English figures for the mechanistic attention attribution and grouped label-efficiency studies (requires `matplotlib`):

```bash
pip install matplotlib
python scripts/plot_route1_figures.py --out figures_out
```

---

## Dataset Acquisition (Not Redistributed Here)

This repository intentionally contains **zero raw images, zero segmentation masks, zero model weight checkpoints, and zero private reviewer timestamps**.

Obtain the original public **TeaLeafAgeQuality** dataset directly from Mendeley Data (CC BY 4.0):

- **URL**: https://data.mendeley.com/datasets/7t964jmmy3/1
- **DOI**: `10.17632/7t964jmmy3.1`
- **Pinned v1 archive SHA-256**: `eea2bdfc63b52094043be6bfc442423dfaebc722e4ca62a4de5946caee308b0f` (4,588,949,577 bytes)

Relative paths inside `splits/*.csv` match member paths inside the official v1 archive directly.

---

## Released Splits & Verified Key Numbers

| Split File | Images | Groups | Max Group | Train / Val / Test | SHA-256 (prefix) |
|---|---:|---:|---:|---|---|
| `splits/strict_raw_split.csv` | 2,208 | 2,193 | 2 | 1,545 / 220 / 443 | `c1a3036cffffc12c` |
| `splits/session_3s_split.csv` | 2,208 | 1,968 | 16 | 1,545 / 221 / 442 | `ed6710374f02e00a` |
| `splits/session_10s_split.csv` | 2,208 | 1,102 | 63 | 1,548 / 220 / 440 | `f0d78b6bdc72b61c` |

Key reproducible benchmarks verified by `scripts/verify_release.py`:

- **Clock-confound audit (`strict_raw`)**: 1,776 clocked vs. 432 unclocked images (`chi2 = 237.96`, `df = 3`, `Cramer's V = 0.328`); AM/PM vs. grade (`chi2 = 175.44`, `V = 0.314`); pixel-free filename-hour baseline achieves `59.4%` test macro-F1 (vs. `10.9%` majority-class baseline).
- **Primary-leaf occlusion (`n = 361` accepted masks)**: Rank-4 LoRA macro-F1 drops from `89.64%` (original) to `73.18%` (leaf-only) and `58.16%` (primary leaf occluded; drop `31.48 points`, 95% CI `[27.93, 35.31]`), evidencing mixed target-leaf and background cues.
- **Read-only foreground attention attribution (`n = 361`, 267 10-second groups)**: Last-block CLS-to-patch foreground ratio (`FAR-Last`) increases from `42.57%` (frozen ViT-S/14) to `49.92%` (rank-4 LoRA, `+7.35 points`, 267-group 95% CI `[6.58, 8.17]`, `87.3%` images positive), peaking on Grade T2 (`+11.04 points`) and reaching `+12.29 points` (`[9.32, 15.23]`) on 29 T2/T3 errors corrected by LoRA, whereas multi-layer rollout changes minimally (`+0.09 points` vs. `+3.45 points` for Full FT).
- **Strict 10-second grouped label-efficiency curve (60 runs, 212 test groups)**:
  - Low budgets (`10%` / 78 groups and `25%` / 194 groups): validation-tuned frozen probing (`77.88%` / `82.90%`) slightly exceeds rank-4 LoRA (`76.41%` / `81.99%`, 95% CIs span zero) while leading `MobileNetV3-Small` (`62.02%` at 10%) by `+15.86 points` (`[12.02, 19.53]`).
  - Moderate-to-full budgets (`50%` / 389 groups and `100%` / 779 groups): rank-4 LoRA leads on `5/5` seeds (`87.01%` / `89.83%` vs. `84.64%` / `86.82%`; `+2.37 points` `[-0.19, 5.86]` at 50% and `+3.02 points` `[0.20, 6.91]` at 100%), and `50%` LoRA exceeds `100%` `MobileNetV3-Small` (`83.72%`, `+3.29 points`; fixed-seed 212-group 95% CI `[0.59, 6.36]`, two-level CI `[-0.45, 7.38]`, `5/5` seeds).

---

## Repository Layout

```text
tealeaf-capture-audit-toolkit/
|-- README.md
|-- LICENSE
|-- CITATION.cff
|-- requirements.txt
|-- CHECKSUMS.sha256
|-- splits/
|   |-- strict_raw_split.csv
|   |-- session_3s_split.csv & session_3s.metadata.json
|   `-- session_10s_split.csv & session_10s.metadata.json
|-- data/
|   |-- r24b_coverage.csv & r24b_predictions.csv
|   |-- route1a_per_image_attention.csv
|   |-- route1b_predictions_all.csv & route1b_run_metrics.csv
|   `-- r24_*.csv
|-- expected/
|   |-- r24b_matched_*.csv
|   |-- route1a_*.csv
|   `-- route1b_*.csv
|-- tealeaf_audit/
|   |-- __init__.py
|   |-- capture_audit.py
|   |-- attention_attribution.py
|   |-- grouped_fewshot.py
|   `-- pego.py
|-- scripts/
|   |-- verify_release.py
|   `-- plot_route1_figures.py
`-- tests/
    `-- test_tealeaf_audit.py
```

---

## License

- Toolkit source code, scripts, and split manifests: **MIT License** (see `LICENSE`).
- Underlying TeaLeafAgeQuality photographs (not redistributed here): **CC BY 4.0** via Mendeley Data DOI `10.17632/7t964jmmy3.1`.
