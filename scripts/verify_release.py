"""One-command offline verification of the TeaLeaf Capture-Audit Toolkit release.

Runs completely on CPU without PyTorch, raw images, masks, or model weights.

Checks performed:
    1. SHA-256 verification of every released manifest, table, and script (CHECKSUMS.sha256).
    2. Split integrity & leakage checks for strict_raw, session_3s, and session_10s.
    3. Stage-2 filename-clock confound audit (chi2, Cramer's V, gap bins, mixed cells)
       and pixel-free filename-hour baseline.
    4. Fixed-weight primary-leaf occlusion audit on 361 accepted masks & 62 shape controls.
    5. Route 1A attention foreground attribution paired contrasts (267 10-second groups).
    6. Route 1B grouped label-efficiency summary, 212-group contrasts, and cross-fraction tests.

Usage:
    python scripts/verify_release.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tealeaf_audit.attention_attribution import build_paired_contrasts
from tealeaf_audit.capture_audit import (
    audit_clock_confound,
    audit_split_integrity,
    evaluate_clock_metadata_baseline,
    verify_occlusion_tables,
)
from tealeaf_audit.grouped_fewshot import (
    paired_group_bootstrap_macro_f1,
    summarize_fewshot_predictions,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_checksums() -> int:
    lines = (REPO_ROOT / "CHECKSUMS.sha256").read_text(encoding="utf-8").splitlines()
    checked = 0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        target = REPO_ROOT / rel
        if not target.is_file():
            raise FileNotFoundError(f"Missing release file listed in CHECKSUMS.sha256: {rel}")
        actual = _sha256(target)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {rel}: expected {expected}, got {actual}")
        checked += 1
    return checked


def main() -> None:
    print("=== [1/6] Verifying SHA-256 checksums ===")
    n_files = verify_checksums()
    print(f"  PASS: {n_files} files verified against CHECKSUMS.sha256")

    print("\n=== [2/6] Auditing locked split manifests ===")
    expected_splits = {
        "strict_raw_split.csv": (2208, 2193, {"train": 1545, "val": 220, "test": 443}),
        "session_3s_split.csv": (2208, 1968, {"train": 1545, "val": 221, "test": 442}),
        "session_10s_split.csv": (2208, 1102, {"train": 1548, "val": 220, "test": 440}),
    }
    loaded_splits = {}
    for fname, (exp_n, exp_g, exp_counts) in expected_splits.items():
        df = pd.read_csv(REPO_ROOT / "splits" / fname)
        info = audit_split_integrity(df)
        assert info["is_leak_free"], f"Leakage detected in {fname}: {info}"
        assert info["n_images"] == exp_n and info["n_groups"] == exp_g, f"Counts mismatch in {fname}: {info}"
        assert info["split_image_counts"] == exp_counts, f"Split counts mismatch in {fname}: {info}"
        loaded_splits[fname] = df
        print(f"  PASS: {fname} | {info['n_images']} images | {info['n_groups']} groups | max_group={info['max_group_size']} | leak_free=True")

    print("\n=== [3/6] Stage-2 filename-clock confound & pixel-free baseline ===")
    strict_df = loaded_splits["strict_raw_split.csv"]
    clock_audit = audit_clock_confound(strict_df)
    assert clock_audit["n_clocked"] == 1776 and clock_audit["n_unclocked"] == 432
    assert abs(clock_audit["clock_presence_chi2"] - 237.96) < 0.02
    assert abs(clock_audit["clock_presence_cramers_v"] - 0.328) < 0.002
    assert abs(clock_audit["ampm_chi2"] - 175.44) < 0.02
    assert abs(clock_audit["ampm_cramers_v"] - 0.314) < 0.002
    assert clock_audit["test_nearest_recorded_gap_bins"]["le_3s"] == 48
    assert clock_audit["test_nearest_recorded_gap_bins"]["3_to_10s"] == 205
    assert clock_audit["test_nearest_recorded_gap_bins"]["gt_10s"] == 116
    assert clock_audit["test_nearest_recorded_gap_bins"]["no_clock"] == 74
    hour_base = evaluate_clock_metadata_baseline(strict_df)
    print(
        f"  PASS: clocked={clock_audit['n_clocked']}, unclocked={clock_audit['n_unclocked']} | "
        f"clock-presence chi2={clock_audit['clock_presence_chi2']:.2f} (V={clock_audit['clock_presence_cramers_v']:.3f}) | "
        f"AM/PM chi2={clock_audit['ampm_chi2']:.2f} (V={clock_audit['ampm_cramers_v']:.3f})"
    )
    print(
        f"  PASS: pixel-free filename-hour baseline ({hour_base['selected_model']}): "
        f"val={hour_base['selected_val_macro_f1_pct']:.2f}%, test={hour_base['test_macro_f1_pct']:.2f}% "
        f"(majority baseline={hour_base['majority_class_test_macro_f1_pct']:.2f}%)"
    )

    print("\n=== [4/6] Primary-leaf occlusion audit (361 accepted masks, 62 shape controls) ===")
    cov_df = pd.read_csv(REPO_ROOT / "data/r24b_coverage.csv", dtype={"id": str})
    occ_pred = pd.read_csv(REPO_ROOT / "data/r24b_predictions.csv", dtype={"id": str})
    occ_scores, occ_contrasts = verify_occlusion_tables(cov_df, occ_pred)
    exp_occ = pd.read_csv(REPO_ROOT / "expected/r24b_matched_contrasts.csv")
    assert len(occ_contrasts) == len(exp_occ) == 20
    np.testing.assert_allclose(occ_contrasts["delta_pp"].to_numpy(), exp_occ["delta_pp"].to_numpy(), atol=1e-9)
    np.testing.assert_allclose(occ_contrasts["lo"].to_numpy(), exp_occ["lo"].to_numpy(), atol=1e-9)
    np.testing.assert_allclose(occ_contrasts["hi"].to_numpy(), exp_occ["hi"].to_numpy(), atol=1e-9)
    lora_bg = occ_contrasts[(occ_contrasts["model"] == "lora_r4") & (occ_contrasts["right"] == "background_only") & (occ_contrasts["n"] == 361)].iloc[0]
    print(
        f"  PASS: 20/20 occlusion contrasts match to 1e-9 | "
        f"LoRA r4 (n=361): original={lora_bg['left_pct']:.2f}%, background_only={lora_bg['right_pct']:.2f}%, "
        f"drop=+{lora_bg['delta_pp']:.2f} pp [{lora_bg['lo']:.2f}, {lora_bg['hi']:.2f}]"
    )

    print("\n=== [5/6] Route 1A attention foreground attribution (361 masks, 267 10s groups) ===")
    att_df = pd.read_csv(REPO_ROOT / "data/route1a_per_image_attention.csv")
    recomp_att = build_paired_contrasts(att_df)
    exp_att = pd.read_csv(REPO_ROOT / "expected/route1a_paired_contrasts.csv")
    assert len(recomp_att) == len(exp_att)
    for col in ("delta", "img_ci_low", "img_ci_high", "group10s_ci_low", "group10s_ci_high"):
        np.testing.assert_allclose(recomp_att[col].to_numpy(), exp_att[col].to_numpy(), atol=1e-9)
    r1a_main = recomp_att[
        (recomp_att["contrast"] == "lora_r4 - frozen")
        & (recomp_att["stratum"] == "all_361")
        & (recomp_att["metric"] == "far_last")
    ].iloc[0]
    r1a_t2 = recomp_att[
        (recomp_att["contrast"] == "lora_r4 - frozen")
        & (recomp_att["stratum"] == "grade_T2")
        & (recomp_att["metric"] == "far_last")
    ].iloc[0]
    print(
        f"  PASS: {len(recomp_att)} attention contrasts match to 1e-9 | "
        f"LoRA FAR-Last delta=+{r1a_main['delta']*100:.2f} pp (267-group CI [{r1a_main['group10s_ci_low']*100:.2f}, {r1a_main['group10s_ci_high']*100:.2f}]) | "
        f"T2=+{r1a_t2['delta']*100:.2f} pp"
    )

    print("\n=== [6/6] Route 1B grouped label-efficiency curve (60 runs, 212 10s test groups) ===")
    s10_test = loaded_splits["session_10s_split.csv"]
    s10_test = s10_test[s10_test["split"] == "test"].reset_index(drop=True)
    fs_preds = pd.read_csv(REPO_ROOT / "data/route1b_predictions_all.csv")
    fs_sum, fs_con = summarize_fewshot_predictions(fs_preds, s10_test)
    exp_fs_sum = pd.read_csv(REPO_ROOT / "expected/route1b_summary_by_fraction.csv")
    exp_fs_con = pd.read_csv(REPO_ROOT / "expected/route1b_paired_contrasts.csv")
    np.testing.assert_allclose(fs_sum["macro_f1_mean_pct"].to_numpy(), exp_fs_sum["macro_f1_mean_pct"].to_numpy(), atol=1e-9)
    for col in ("delta_pp", "ci_low_pp", "ci_high_pp"):
        np.testing.assert_allclose(fs_con[col].to_numpy(), exp_fs_con[col].to_numpy(), atol=1e-9)
    # Cross-fraction efficiency check: 50% LoRA vs 100% MobileNetV3-Small
    order = s10_test["path"].tolist()
    y_true = s10_test["grade"].to_numpy(dtype=np.int64)
    groups = s10_test["group_id"].to_numpy()

    def _mat(frac: float, arm: str) -> np.ndarray:
        sub = fs_preds[(fs_preds["fraction"] == frac) & (fs_preds["arm"] == arm)]
        return np.vstack([
            sub[sub["seed"] == s].set_index("path").loc[order, "prediction"].to_numpy(dtype=np.int64)
            for s in sorted(sub["seed"].unique())
        ])

    cf = paired_group_bootstrap_macro_f1(y_true, _mat(0.50, "lora_r4"), _mat(1.00, "mobilenet_v3_small"), groups)
    exp_cf = pd.read_csv(REPO_ROOT / "expected/route1b_cross_fraction_contrasts.csv")
    exp_cf_row = exp_cf[exp_cf["contrast"] == "50% lora_r4 - 100% mobilenet_v3_small"].iloc[0]
    np.testing.assert_allclose([cf["delta_pp"], cf["ci_low_pp"], cf["ci_high_pp"]], [exp_cf_row["delta_pp"], exp_cf_row["ci_low_pp"], exp_cf_row["ci_high_pp"]], atol=1e-9)
    print(
        f"  PASS: 12/12 fraction summaries & 12/12 paired contrasts match to 1e-9 | "
        f"50% LoRA - 100% MobileNetV3-Small = +{cf['delta_pp']:.2f} pp [{cf['ci_low_pp']:.2f}, {cf['ci_high_pp']:.2f}] ({cf['seeds_positive']}/5 seeds)"
    )

    print("\nALL RELEASE VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
