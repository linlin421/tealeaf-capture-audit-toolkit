"""Four-stage capture-grouped audit and statistical evaluation toolkit.

Designed for field and agricultural fine-grained image datasets where burst
captures, unclocked messaging exports, or time-of-day collection blocks can
introduce evaluation leakage or background shortcuts.

Stages implemented:
    1. Capture-session grouping & split-leakage auditing (``build_capture_groups``,
       ``audit_split_integrity``).
    2. Capture-metadata & clock-confound auditing with a pixel-free filename-hour
       baseline (``audit_clock_confound``, ``evaluate_clock_metadata_baseline``).
    3. Group-clustered paired bootstrap inference for Macro-F1, Accuracy, Grade
       MAE, and Quadratic Weighted Kappa (``paired_group_bootstrap_metrics``).
    4. Fixed-weight primary-leaf occlusion audit verification from de-identified
       prediction tables (``verify_occlusion_tables``).
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.tree import DecisionTreeClassifier

CAMERA_STAMP_RE = re.compile(r"^(.*?)(\d{8})[_-](\d{6})")
WHATSAPP_EXPORT_RE = re.compile(r"^IMG-(\d{8})-WA(\d{4})")


def parse_filename_clock(path_or_name: str) -> dict:
    """Parse camera prefix, capture date/hour, and Unix timestamp from a filename.

    Messaging exports (e.g., ``IMG-YYYYMMDD-WAxxxx.jpg``) intentionally receive
    ``has_clock=False`` and ``capture_seconds=None`` so no synthetic proxy time
    is injected into capture-session chaining or gap audits.
    """
    name = str(path_or_name).replace("\\", "/").rsplit("/", 1)[-1]
    wa = WHATSAPP_EXPORT_RE.search(name)
    if wa:
        return {
            "filename": name,
            "camera_prefix": "WA",
            "has_clock": False,
            "capture_date": wa.group(1),
            "capture_hour": None,
            "capture_seconds": None,
        }
    match = CAMERA_STAMP_RE.search(name)
    if match:
        prefix, ymd, hms = match.group(1), match.group(2), match.group(3)
        ts = pd.Timestamp(f"{ymd}{hms}")
        return {
            "filename": name,
            "camera_prefix": prefix or "CAM",
            "has_clock": True,
            "capture_date": ymd,
            "capture_hour": int(hms[:2]),
            "capture_seconds": int(ts.value // 10**9),
        }
    return {
        "filename": name,
        "camera_prefix": "UNKNOWN",
        "has_clock": False,
        "capture_date": None,
        "capture_hour": None,
        "capture_seconds": None,
    }


def attach_capture_clocks(manifest: pd.DataFrame, path_col: str = "path") -> pd.DataFrame:
    """Return a copy of ``manifest`` augmented with parsed filename clock fields."""
    if path_col not in manifest.columns:
        raise ValueError(f"Manifest missing required path column: {path_col}")
    parsed = pd.DataFrame([parse_filename_clock(p) for p in manifest[path_col].tolist()])
    out = manifest.reset_index(drop=True).copy()
    for col in parsed.columns:
        out[col] = parsed[col]
    return out


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def build_capture_groups(
    manifest: pd.DataFrame,
    window_seconds: float = 10.0,
    base_group_col: str | None = "group_id",
    cosine_pairs: Iterable[tuple[str, str]] = (),
    same_folder_only: bool = True,
    path_col: str = "path",
    prefix: str = "session",
) -> pd.Series:
    """Chain same-camera captures within ``window_seconds`` into capture groups.

    Unclocked exports are never chained by timestamp. Existing exact/near-duplicate
    groups in ``base_group_col`` and optional high-similarity ``cosine_pairs``
    are merged via transitive union-find. Group IDs are deterministic hashes of
    their sorted member paths.
    """
    if window_seconds < 0:
        raise ValueError("window_seconds must be non-negative")
    df = attach_capture_clocks(manifest, path_col=path_col)
    n = len(df)
    uf = _UnionFind(n)
    path_to_idx = {str(p): i for i, p in enumerate(df[path_col].tolist())}

    if base_group_col and base_group_col in df.columns:
        for _, idxs in df.groupby(base_group_col, sort=False).groups.items():
            idx_list = list(idxs)
            for other in idx_list[1:]:
                uf.union(idx_list[0], other)

    if same_folder_only:
        df["_folder"] = df[path_col].astype(str).str.replace("\\", "/", regex=False).str.rsplit("/", n=1).str[0]
        key_cols = ["_folder", "camera_prefix"]
    else:
        key_cols = ["camera_prefix"]

    clocked = df[df["has_clock"] & df["capture_seconds"].notna()]
    for _, grp in clocked.groupby(key_cols, sort=False):
        ordered = grp.sort_values(["capture_seconds", path_col])
        idxs = ordered.index.to_numpy()
        secs = ordered["capture_seconds"].to_numpy(dtype=np.float64)
        for pos in range(1, len(idxs)):
            if secs[pos] - secs[pos - 1] <= window_seconds:
                uf.union(int(idxs[pos - 1]), int(idxs[pos]))

    for left_path, right_path in cosine_pairs:
        if left_path in path_to_idx and right_path in path_to_idx:
            uf.union(path_to_idx[left_path], path_to_idx[right_path])

    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        clusters[uf.find(idx)].append(idx)

    group_ids = [""] * n
    paths = df[path_col].astype(str).tolist()
    for members in clusters.values():
        key = "\n".join(sorted(paths[i] for i in members)).encode("utf-8")
        gid = f"{prefix}_{hashlib.sha256(key).hexdigest()[:16]}"
        for i in members:
            group_ids[i] = gid
    return pd.Series(group_ids, index=manifest.index, name="group_id")


def audit_split_integrity(
    manifest: pd.DataFrame,
    path_col: str = "path",
    group_col: str = "group_id",
    split_col: str = "split",
    label_col: str = "grade",
) -> dict:
    """Verify zero duplicate paths, zero cross-split group leakage, and split counts."""
    required = {path_col, group_col, split_col, label_col}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Split manifest missing columns: {sorted(missing)}")

    dup_paths = int(manifest[path_col].duplicated().sum())
    cross_split_groups = int((manifest.groupby(group_col)[split_col].nunique() > 1).sum())
    mixed_label_groups = int((manifest.groupby(group_col)[label_col].nunique() > 1).sum())
    group_sizes = manifest.groupby(group_col).size()
    split_counts = {str(k): int(v) for k, v in manifest[split_col].value_counts().sort_index().items()}
    split_groups = {
        str(k): int(g[group_col].nunique())
        for k, g in manifest.groupby(split_col, sort=True)
    }

    return {
        "n_images": int(len(manifest)),
        "n_groups": int(manifest[group_col].nunique()),
        "max_group_size": int(group_sizes.max()) if len(group_sizes) else 0,
        "duplicate_paths": dup_paths,
        "cross_split_groups": cross_split_groups,
        "mixed_label_groups": mixed_label_groups,
        "split_image_counts": split_counts,
        "split_group_counts": split_groups,
        "is_leak_free": bool(dup_paths == 0 and cross_split_groups == 0),
    }


def _cramers_v(chi2: float, n: int, rows: int, cols: int) -> float:
    denom = n * min(rows - 1, cols - 1)
    return float(np.sqrt(chi2 / denom)) if denom > 0 else 0.0


def audit_clock_confound(
    manifest: pd.DataFrame,
    path_col: str = "path",
    label_col: str = "grade",
    split_col: str = "split",
) -> dict:
    """Audit filename-clock availability, AM/PM confounding, and train-test gaps.

    Zero proxy timestamps are assigned to unclocked exports.
    """
    df = attach_capture_clocks(manifest, path_col=path_col)
    classes = sorted(int(c) for c in df[label_col].unique())

    # 1. Clock-presence x class contingency table
    present = [int(((df[label_col] == c) & df["has_clock"]).sum()) for c in classes]
    absent = [int(((df[label_col] == c) & ~df["has_clock"]).sum()) for c in classes]
    table_pres = np.array([present, absent], dtype=float)
    if np.all(table_pres.sum(axis=1) > 0):
        chi2_p, p_p, dof_p, exp_p = chi2_contingency(table_pres, correction=False)
        v_p = _cramers_v(float(chi2_p), int(table_pres.sum()), 2, len(classes))
        exp_min_p = float(exp_p.min())
    else:
        chi2_p, p_p, dof_p, v_p, exp_min_p = 0.0, 1.0, len(classes) - 1, 0.0, 0.0

    # 2. AM (0-11) vs PM (12-23) x class among clocked images
    clocked_df = df[df["has_clock"]].copy()
    am = [int(((clocked_df[label_col] == c) & (clocked_df["capture_hour"] < 12)).sum()) for c in classes]
    pm = [int(((clocked_df[label_col] == c) & (clocked_df["capture_hour"] >= 12)).sum()) for c in classes]
    table_ampm = np.array([am, pm], dtype=float)
    if np.all(table_ampm.sum(axis=1) > 0) and np.all(table_ampm.sum(axis=0) > 0):
        chi2_a, p_a, dof_a, _ = chi2_contingency(table_ampm, correction=False)
        v_a = _cramers_v(float(chi2_a), int(table_ampm.sum()), 2, len(classes))
    else:
        chi2_a, p_a, dof_a, v_a = 0.0, 1.0, len(classes) - 1, 0.0

    # 3. Nearest same-folder same-camera recorded train->test gap (no proxies)
    df["folder_key"] = df[path_col].astype(str).str.replace("\\", "/", regex=False).str.rsplit("/", n=1).str[0]
    gap_bins: dict[str, int] = {"le_3s": 0, "3_to_10s": 0, "gt_10s": 0, "no_clock": 0, "no_train_clock": 0}
    if split_col in df.columns and {"train", "test"}.issubset(set(df[split_col])):
        tr_clocked = df[(df[split_col] == "train") & df["has_clock"]]
        pools = {
            k: g["capture_seconds"].to_numpy(dtype=np.float64)
            for k, g in tr_clocked.groupby(["folder_key", "camera_prefix"], sort=False)
        }
        for row in df[df[split_col] == "test"].itertuples():
            if not row.has_clock or pd.isna(row.capture_seconds):
                gap_bins["no_clock"] += 1
                continue
            pool = pools.get((row.folder_key, row.camera_prefix))
            if pool is None or len(pool) == 0:
                gap_bins["no_train_clock"] += 1
                continue
            gap = float(np.min(np.abs(pool - float(row.capture_seconds))))
            if gap <= 3.0:
                gap_bins["le_3s"] += 1
            elif gap <= 10.0:
                gap_bins["3_to_10s"] += 1
            else:
                gap_bins["gt_10s"] += 1

    # 4. Mixed date-hour cells (cells containing >=2 classes in test set)
    mixed_cells = []
    if split_col in df.columns and "test" in set(df[split_col]):
        te_clocked = df[(df[split_col] == "test") & df["has_clock"]]
        for (date_str, hour), grp in te_clocked.groupby(["capture_date", "capture_hour"], sort=True):
            n_cls = int(grp[label_col].nunique())
            if n_cls >= 2:
                mixed_cells.append({
                    "date": str(date_str),
                    "hour": int(hour),
                    "n_test_images": int(len(grp)),
                    "classes": sorted(int(c) for c in grp[label_col].unique()),
                })

    return {
        "n_images": int(len(df)),
        "n_clocked": int(df["has_clock"].sum()),
        "n_unclocked": int((~df["has_clock"]).sum()),
        "proxy_times_used": 0,
        "clock_presence_by_class": {"clocked": present, "no_clock": absent},
        "clock_presence_chi2": float(chi2_p),
        "clock_presence_df": int(dof_p),
        "clock_presence_p_value": float(p_p),
        "clock_presence_cramers_v": float(v_p),
        "clock_presence_expected_min": float(exp_min_p),
        "ampm_by_class": {"am": am, "pm": pm},
        "ampm_chi2": float(chi2_a),
        "ampm_df": int(dof_a),
        "ampm_p_value": float(p_a),
        "ampm_cramers_v": float(v_a),
        "test_nearest_recorded_gap_bins": gap_bins,
        "mixed_date_hour_test_cells": mixed_cells,
    }


def evaluate_clock_metadata_baseline(
    manifest: pd.DataFrame,
    path_col: str = "path",
    label_col: str = "grade",
    split_col: str = "split",
) -> dict:
    """Pixel-free filename-hour baseline selected strictly on validation macro-F1.

    Uses only one-hot encoded capture hour (with ``missing`` as an explicit level)
    and never reads image pixels, folder names, or file paths.
    """
    df = attach_capture_clocks(manifest, path_col=path_col)
    df["hour_level"] = [
        f"h{int(h):02d}" if (flag and pd.notna(h)) else "missing"
        for flag, h in zip(df["has_clock"], df["capture_hour"])
    ]
    tr = df[df[split_col] == "train"].reset_index(drop=True)
    va = df[df[split_col] == "val"].reset_index(drop=True)
    te = df[df[split_col] == "test"].reset_index(drop=True)

    levels = sorted(tr["hour_level"].unique().tolist())

    def _encode(frame: pd.DataFrame) -> np.ndarray:
        mat = np.zeros((len(frame), len(levels)), dtype=np.float64)
        idx_map = {lvl: j for j, lvl in enumerate(levels)}
        for i, lvl in enumerate(frame["hour_level"].tolist()):
            if lvl in idx_map:
                mat[i, idx_map[lvl]] = 1.0
        return mat

    x_tr, y_tr = _encode(tr), tr[label_col].to_numpy(dtype=np.int64)
    x_va, y_va = _encode(va), va[label_col].to_numpy(dtype=np.int64)
    x_te, y_te = _encode(te), te[label_col].to_numpy(dtype=np.int64)

    candidates = [
        ("logistic_regression", LogisticRegression(max_iter=1000, random_state=42)),
        ("decision_tree_d1", DecisionTreeClassifier(max_depth=1, random_state=42)),
        ("decision_tree_d2", DecisionTreeClassifier(max_depth=2, random_state=42)),
        ("decision_tree_d3", DecisionTreeClassifier(max_depth=3, random_state=42)),
    ]
    best_name, best_val, best_model = "", -1.0, None
    val_scores = {}
    for name, clf in candidates:
        clf.fit(x_tr, y_tr)
        val_f1 = float(f1_score(y_va, clf.predict(x_va), average="macro", zero_division=0))
        val_scores[name] = val_f1 * 100.0
        if val_f1 > best_val:
            best_name, best_val, best_model = name, val_f1, clf

    te_pred = best_model.predict(x_te)
    test_f1 = float(f1_score(y_te, te_pred, average="macro", zero_division=0)) * 100.0
    test_acc = float((te_pred == y_te).mean()) * 100.0

    # Majority-class baseline for reference
    maj_class = int(pd.Series(y_tr).value_counts().idxmax())
    maj_f1 = float(f1_score(y_te, np.full_like(y_te, maj_class), average="macro", zero_division=0)) * 100.0

    return {
        "selected_model": best_name,
        "val_macro_f1_pct_by_candidate": val_scores,
        "selected_val_macro_f1_pct": best_val * 100.0,
        "test_macro_f1_pct": test_f1,
        "test_accuracy_pct": test_acc,
        "majority_class_test_macro_f1_pct": maj_f1,
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_test": int(len(te)),
    }


def _macro_f1_percent(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 4) -> float:
    code = (y_true - 1) * n_classes + (y_pred - 1)
    cm = np.bincount(code, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    tp = np.diagonal(cm)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    f1 = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1), 0.0)
    return float(f1.mean() * 100.0)


def paired_group_bootstrap_metrics(
    y_true: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    group_ids: Sequence,
    n_classes: int = 4,
    draws: int = 10_000,
    seed: int = 20261025,
) -> dict[str, dict]:
    """Group-clustered paired bootstrap for Macro-F1, Accuracy, Grade MAE, and QWK.

    ``preds_a`` and ``preds_b`` have shape ``(S, N)`` or ``(N,)`` with 1-indexed
    integer class labels in ``1..n_classes``. When one arm is deterministic
    (``S=1``) and the other has multiple seeds, the single row is broadcast to
    match seed-paired differences.
    """
    y = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(preds_a, dtype=np.int64)
    pb = np.asarray(preds_b, dtype=np.int64)
    if pa.ndim == 1:
        pa = pa[None, :]
    if pb.ndim == 1:
        pb = pb[None, :]
    if pa.shape[0] == 1 and pb.shape[0] > 1:
        pa = np.repeat(pa, pb.shape[0], axis=0)
    elif pb.shape[0] == 1 and pa.shape[0] > 1:
        pb = np.repeat(pb, pa.shape[0], axis=0)
    if pa.shape != pb.shape or pa.shape[1] != len(y):
        raise ValueError("preds_a, preds_b, and y_true shapes do not align")

    groups = np.asarray(group_ids)
    uniq_groups = pd.unique(groups)
    g_to_idx = [np.flatnonzero(groups == g) for g in uniq_groups]
    n_groups = len(uniq_groups)
    n_seeds = pa.shape[0]

    def _eval_vec(y_sub: np.ndarray, pred_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        f1s = np.array([_macro_f1_percent(y_sub, pred_mat[s], n_classes) for s in range(n_seeds)])
        accs = np.array([(pred_mat[s] == y_sub).mean() * 100.0 for s in range(n_seeds)])
        maes = np.array([np.abs(pred_mat[s] - y_sub).mean() for s in range(n_seeds)])
        return f1s, accs, maes

    pt_f1_a, pt_acc_a, pt_mae_a = _eval_vec(y, pa)
    pt_f1_b, pt_acc_b, pt_mae_b = _eval_vec(y, pb)
    pt_qwk_a = np.array([cohen_kappa_score(y, pa[s], weights="quadratic") for s in range(n_seeds)])
    pt_qwk_b = np.array([cohen_kappa_score(y, pb[s], weights="quadratic") for s in range(n_seeds)])

    rng = np.random.default_rng(seed)
    boot_f1 = np.empty(draws, dtype=np.float64)
    boot_acc = np.empty(draws, dtype=np.float64)
    boot_mae = np.empty(draws, dtype=np.float64)
    for d in range(draws):
        sampled = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([g_to_idx[g] for g in sampled])
        y_s = y[idx]
        fa, aa, ma = _eval_vec(y_s, pa[:, idx])
        fb, ab, mb = _eval_vec(y_s, pb[:, idx])
        boot_f1[d] = float(np.mean(fa - fb))
        boot_acc[d] = float(np.mean(aa - ab))
        boot_mae[d] = float(np.mean(ma - mb))

    def _pack(a_vals: np.ndarray, b_vals: np.ndarray, b_deltas: np.ndarray | None) -> dict:
        diff = a_vals - b_vals
        out = {
            "n_images": int(len(y)),
            "n_groups": int(n_groups),
            "n_seeds": int(n_seeds),
            "mean_a": float(np.mean(a_vals)),
            "sd_a": float(np.std(a_vals, ddof=1)) if n_seeds > 1 else 0.0,
            "mean_b": float(np.mean(b_vals)),
            "sd_b": float(np.std(b_vals, ddof=1)) if n_seeds > 1 else 0.0,
            "delta": float(np.mean(diff)),
            "seeds_positive": int(np.sum(diff > 0)),
        }
        if b_deltas is not None:
            lo, hi = np.quantile(b_deltas, [0.025, 0.975])
            out["ci_low"] = float(lo)
            out["ci_high"] = float(hi)
        return out

    return {
        "macro_f1_pct": _pack(pt_f1_a, pt_f1_b, boot_f1),
        "accuracy_pct": _pack(pt_acc_a, pt_acc_b, boot_acc),
        "grade_mae": _pack(pt_mae_a, pt_mae_b, boot_mae),
        "qwk": _pack(pt_qwk_a, pt_qwk_b, None),
    }


def verify_occlusion_tables(
    coverage_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    draws: int = 10_000,
    seed: int = 20261025,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recompute matched primary-leaf occlusion scores and paired CIs from CSVs.

    Mirrors ``scripts/verify_tealeaf_r24b.py`` using strictly de-identified tables
    (``id``, ``grade``, ``decision``, ``shape_available``, ``view``, ``model``,
    ``seed``, ``prediction``) with zero access to raw images or masks.
    """
    models = ["dinov2_linear", "lora_r4", "full_ft", "mobilenet_v2", "tuned_probe"]
    views = ["original", "leaf_only", "background_only", "shape_control"]
    contrasts = [(0, 1), (0, 2), (0, 3), (2, 3)]
    seeds_default = [7, 42, 1234, 2025, 3407]

    def _boot_f1(grade: np.ndarray, preds: np.ndarray, idx_draws: np.ndarray) -> np.ndarray:
        n = len(grade)
        offsets = (np.arange(len(idx_draws)) * 16)[:, None]
        code = (grade - 1) * 4 + preds - 1
        cm = np.bincount((code[idx_draws] + offsets).ravel(), minlength=len(idx_draws) * 16).reshape(-1, 4, 4)
        return (200.0 * np.diagonal(cm, axis1=1, axis2=2) / np.maximum(cm.sum(1) + cm.sum(2), 1)).mean(1)

    cov = coverage_df.copy()
    cov["id"] = cov["id"].astype(str)
    pred = predictions_df.copy()
    pred["id"] = pred["id"].astype(str)

    records, effects = [], []
    for arm in models:
        part = pred[pred["model"] == arm]
        seeds = [0] if arm == "tuned_probe" else seeds_default
        view_mats = [part[part["view"] == v].pivot(index="id", columns="seed", values="prediction") for v in views]
        for control in (False, True):
            flag = cov["shape_available"].eq(True) if control else cov["decision"].eq("accept")
            eligible = cov[flag].sort_values("id")
            y = eligible["grade"].to_numpy(dtype=np.int64)
            n = len(y)
            idx_draws = np.vstack([np.arange(n), np.random.default_rng(seed).integers(0, n, size=(draws, n))])
            measures = {}
            for i in ([0, 2, 3] if control else [0, 1, 2]):
                mat = view_mats[i]
                scores = np.stack(
                    [_boot_f1(y, mat.loc[eligible["id"], s].to_numpy(dtype=np.int64), idx_draws) for s in seeds],
                    axis=1,
                )
                measures[i] = scores
                for s, val in zip(seeds, scores[0]):
                    records.append({"model": arm, "n": n, "view": views[i], "seed": s, "macro_f1_pct": float(val)})
            for i, j in (contrasts[2:] if control else contrasts[:2]):
                delta = measures[i] - measures[j]
                lo, hi = np.quantile(delta[1:].mean(1), [0.025, 0.975])
                effects.append({
                    "model": arm,
                    "n": n,
                    "left": views[i],
                    "right": views[j],
                    "left_pct": float(measures[i][0].mean()),
                    "right_pct": float(measures[j][0].mean()),
                    "delta_pp": float(delta[0].mean()),
                    "lo": float(lo),
                    "hi": float(hi),
                    "positive": int((delta[0] > 0).sum()),
                    "runs": len(seeds),
                })

    return pd.DataFrame(records), pd.DataFrame(effects)
