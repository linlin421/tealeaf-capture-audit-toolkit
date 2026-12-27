"""Self-contained unit tests for tealeaf-capture-audit-toolkit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tealeaf_audit.capture_audit import (
    audit_clock_confound,
    audit_split_integrity,
    build_capture_groups,
    evaluate_clock_metadata_baseline,
    paired_group_bootstrap_metrics,
    parse_filename_clock,
)
from tealeaf_audit.grouped_fewshot import FRACTIONS, nested_group_subsamples

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_parse_filename_clock_distinguishes_camera_and_exports() -> None:
    cam = parse_filename_clock("Catagory A(1-2 days)/20231224_160737.jpg")
    assert cam["has_clock"] is True
    assert cam["capture_hour"] == 16
    assert cam["capture_date"] == "20231224"

    wa = parse_filename_clock("Category B(2-4 days)/IMG-20231226-WA0018.jpg")
    assert wa["has_clock"] is False
    assert wa["capture_seconds"] is None
    assert wa["camera_prefix"] == "WA"


def test_build_capture_groups_chains_bursts_without_chaining_exports() -> None:
    df = pd.DataFrame({
        "path": [
            "A/20231224_160000.jpg",
            "A/20231224_160008.jpg",
            "A/20231224_160015.jpg",
            "A/20231224_160100.jpg",
            "A/IMG-20231224-WA0001.jpg",
            "A/IMG-20231224-WA0002.jpg",
        ],
        "grade": [1, 1, 1, 1, 1, 1],
    })
    gids = build_capture_groups(df, window_seconds=10.0, base_group_col=None)
    assert gids.iloc[0] == gids.iloc[1] == gids.iloc[2]
    assert gids.iloc[3] != gids.iloc[0]
    assert gids.iloc[4] != gids.iloc[5]


def test_released_splits_and_clock_audit_reproduce_paper_values() -> None:
    strict = pd.read_csv(REPO_ROOT / "splits/strict_raw_split.csv")
    s10 = pd.read_csv(REPO_ROOT / "splits/session_10s_split.csv")
    assert audit_split_integrity(strict)["is_leak_free"] is True
    assert audit_split_integrity(s10)["n_groups"] == 1102

    ca = audit_clock_confound(strict)
    assert ca["n_clocked"] == 1776 and ca["n_unclocked"] == 432
    assert abs(ca["clock_presence_chi2"] - 237.96) < 0.02

    hb = evaluate_clock_metadata_baseline(strict)
    assert hb["test_macro_f1_pct"] > 55.0

    train_10s = s10[s10["split"] == "train"].reset_index(drop=True)
    subs = nested_group_subsamples(train_10s, fractions=FRACTIONS, seed=42)
    assert set(subs[0.10]["group_id"]).issubset(set(subs[0.25]["group_id"]))
    assert set(subs[0.25]["group_id"]).issubset(set(subs[0.50]["group_id"]))
    assert len(subs[1.00]) == len(train_10s)


def test_paired_group_bootstrap_metrics_basic() -> None:
    y = np.array([1, 2, 3, 4] * 10)
    pa = y.copy()
    pb = y.copy()
    pb[::4] = (pb[::4] % 4) + 1
    groups = np.repeat(np.arange(10), 4)
    res = paired_group_bootstrap_metrics(y, pa, pb, groups, draws=200, seed=42)
    assert res["macro_f1_pct"]["delta"] > 15.0
    assert res["macro_f1_pct"]["ci_low"] > 0.0
    assert res["grade_mae"]["delta"] < 0.0
