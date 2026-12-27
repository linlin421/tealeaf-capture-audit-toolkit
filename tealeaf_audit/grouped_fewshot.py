"""Strict capture-grouped label-efficiency (few-shot) learning curve for TeaLeafAgeQuality (Route 1B).

Protocol locked in:
    docs/experiment_records/2026-12-20-route1-mechanism-and-fewshot-preregistration.md

Key guarantees:
    - Operates exclusively on the locked ``session_10s.csv`` partition (SHA-256 verified).
    - Training subsampling is stratified by grade on whole capture groups and strictly nested
      per seed (10% ⊂ 25% ⊂ 50% ⊂ 100%).
    - Validation (220 images) and test (440 images, 212 groups) remain completely fixed and
      isolated from training across all fractions.
    - Model selection and probe C / representation selection use validation macro-F1 only;
      test evaluation occurs exactly once per finished run.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


STUDY_NAME = "tealeaf_route1_grouped_fewshot_v1"
SESSION_10S_SHA256 = "f0d78b6bdc72b61c71f32df55c407e88f85616dd19c5d1ddf5abc64929d786ea"
FRACTIONS: tuple[float, ...] = (0.10, 0.25, 0.50, 1.00)
SEEDS: tuple[int, ...] = (7, 42, 1234, 2025, 3407)
ARMS: tuple[str, ...] = ("tuned_probe", "lora_r4", "mobilenet_v3_small")
PROBE_C_VALUES: tuple[float, ...] = tuple(float(v) for v in np.logspace(-3, 2, 11))
PROBE_TIE_MARGIN = 0.001  # 0.1 percentage point preference for CLS over CLS+mean
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261025


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_verified_session_10s(csv_path: Path) -> pd.DataFrame:
    """Load and SHA-256-verify the locked 10-second capture-grouped split manifest."""
    raw = Path(csv_path).read_bytes()
    digest = sha256_bytes(raw)
    if digest != SESSION_10S_SHA256:
        raise ValueError(
            f"session_10s.csv SHA-256 mismatch: expected {SESSION_10S_SHA256}, got {digest}"
        )
    frame = pd.read_csv(csv_path)
    required = {"path", "grade", "split", "group_id"}
    if not required <= set(frame.columns):
        raise ValueError(f"Manifest missing columns: {sorted(required - set(frame.columns))}")
    if len(frame) != 2208 or not frame["path"].is_unique:
        raise ValueError("Unexpected row count or duplicate paths in session_10s.csv")
    if frame.groupby("group_id")["split"].nunique().max() != 1:
        raise ValueError("A capture group crosses subset boundaries in session_10s.csv")
    counts = (
        int(frame["split"].eq("train").sum()),
        int(frame["split"].eq("val").sum()),
        int(frame["split"].eq("test").sum()),
        int(frame["group_id"].nunique()),
    )
    if counts != (1548, 220, 440, 1102):
        raise ValueError(f"Unexpected split counts in session_10s.csv: {counts}")
    return frame


def nested_group_subsamples(
    train_df: pd.DataFrame,
    fractions: tuple[float, ...] = FRACTIONS,
    seed: int = 42,
    min_groups_per_grade: int = 2,
) -> dict[float, pd.DataFrame]:
    """Create strictly nested, grade-stratified training subsets on whole capture groups.

    Every group in ``train_df`` is included either completely or not at all, and for sorted
    fractions ``f1 < f2`` the selected group sets strictly satisfy ``G(f1) ⊆ G(f2)``.
    """
    if not fractions:
        raise ValueError("fractions must be non-empty")
    sorted_fracs = tuple(sorted(float(f) for f in fractions))
    if any(f <= 0.0 or f > 1.0 for f in sorted_fracs):
        raise ValueError(f"All fractions must lie in (0, 1], got {sorted_fracs}")

    group_grades = train_df.groupby("group_id")["grade"].nunique()
    if (group_grades != 1).any():
        raise ValueError("Each capture group in train_df must belong to a single grade")

    unique_groups = (
        train_df[["group_id", "grade"]]
        .drop_duplicates()
        .sort_values(["grade", "group_id"])
        .reset_index(drop=True)
    )

    permuted_by_grade: dict[int, list[str]] = {}
    for grade in sorted(unique_groups["grade"].unique()):
        g_ids = unique_groups.loc[unique_groups["grade"] == grade, "group_id"].tolist()
        if len(g_ids) < min_groups_per_grade:
            raise ValueError(
                f"Grade {grade} has only {len(g_ids)} training groups (< {min_groups_per_grade})"
            )
        rng = np.random.default_rng(int(seed) * 1009 + int(grade) * 37)
        order = rng.permutation(len(g_ids))
        permuted_by_grade[int(grade)] = [g_ids[i] for i in order]

    subsets: dict[float, pd.DataFrame] = {}
    prev_groups: set[str] = set()
    for frac in sorted_fracs:
        chosen: set[str] = set()
        for grade, ordered_groups in permuted_by_grade.items():
            if abs(frac - 1.0) <= 1e-12:
                k = len(ordered_groups)
            else:
                k = max(min_groups_per_grade, int(round(frac * len(ordered_groups))))
                k = min(k, len(ordered_groups))
            chosen.update(ordered_groups[:k])
        if not prev_groups.issubset(chosen):
            raise RuntimeError("Nesting invariant violated")
        prev_groups = chosen
        sub = train_df[train_df["group_id"].isin(chosen)].reset_index(drop=True)
        subsets[frac] = sub

    return subsets


def fit_validation_tuned_probe(
    train_cls: np.ndarray,
    train_cls_mean: np.ndarray,
    train_y: np.ndarray,
    val_cls: np.ndarray,
    val_cls_mean: np.ndarray,
    val_y: np.ndarray,
    test_cls: np.ndarray,
    test_cls_mean: np.ndarray,
    c_values: tuple[float, ...] = PROBE_C_VALUES,
    tie_margin: float = PROBE_TIE_MARGIN,
) -> dict:
    """Fit class-balanced standardized logistic probes on training data and select strictly on val."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import StandardScaler

    candidates = [
        ("cls", train_cls, val_cls, test_cls),
        ("cls_mean", train_cls_mean, val_cls_mean, test_cls_mean),
    ]
    best_per_rep: dict[str, dict] = {}
    for rep_name, x_tr, x_va, x_te in candidates:
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_tr)
        x_va_s = scaler.transform(x_va)
        best_c = None
        best_val = -1.0
        best_clf = None
        for c_val in c_values:
            clf = LogisticRegression(
                C=float(c_val),
                class_weight="balanced",
                max_iter=5000,
                solver="lbfgs",
            )
            clf.fit(x_tr_s, train_y)
            val_pred = clf.predict(x_va_s)
            score = float(f1_score(val_y, val_pred, average="macro", zero_division=0))
            if score > best_val + 1e-12:
                best_val = score
                best_c = float(c_val)
                best_clf = clf
        best_per_rep[rep_name] = {
            "representation": rep_name,
            "selected_c": best_c,
            "val_macro_f1": best_val,
            "scaler": scaler,
            "clf": best_clf,
            "x_te": x_te,
        }

    # Prefer CLS over CLS+mean when within 0.1 percentage point (matching r24 protocol)
    cls_val = best_per_rep["cls"]["val_macro_f1"]
    cm_val = best_per_rep["cls_mean"]["val_macro_f1"]
    chosen_key = "cls" if (cm_val - cls_val) < tie_margin else "cls_mean"
    winner = best_per_rep[chosen_key]

    x_te_s = winner["scaler"].transform(winner["x_te"])
    test_pred = winner["clf"].predict(x_te_s).astype(int)
    val_pred = winner["clf"].predict(
        winner["scaler"].transform(val_cls if chosen_key == "cls" else val_cls_mean)
    ).astype(int)
    return {
        "representation": chosen_key,
        "selected_c": winner["selected_c"],
        "val_macro_f1": winner["val_macro_f1"],
        "val_cls_macro_f1": cls_val,
        "val_cls_mean_macro_f1": cm_val,
        "val_predictions": val_pred.tolist(),
        "test_predictions": test_pred.tolist(),
    }


def _macro_f1_weighted_batch(
    y_true: np.ndarray,
    preds_by_seed: np.ndarray,
    weights: np.ndarray,
    labels: tuple[int, ...] = (1, 2, 3, 4),
) -> np.ndarray:
    """Compute macro-F1 (%) across bootstrap weight matrix ``(D, N)`` and seed predictions ``(S, N)``."""
    lbl = np.asarray(labels, dtype=np.int64)
    y = np.asarray(y_true, dtype=np.int64)
    scores = []
    for pred in preds_by_seed:
        p = np.asarray(pred, dtype=np.int64)
        correct = ((p == y)[:, None] & (y[:, None] == lbl[None, :])).astype(np.float64)
        count = (y[:, None] == lbl[None, :]).astype(np.float64) + (
            p[:, None] == lbl[None, :]
        ).astype(np.float64)
        num = 200.0 * (weights @ correct)  # (D, C)
        den = weights @ count              # (D, C)
        valid = den > 0
        per_class = np.divide(num, den, out=np.zeros_like(num), where=valid)
        denom_classes = np.maximum(valid.sum(axis=1), 1)
        scores.append(per_class.sum(axis=1) / denom_classes)
    return np.stack(scores, axis=1)  # (D, S)


def paired_group_bootstrap_macro_f1(
    y_true: np.ndarray,
    preds_a_by_seed: np.ndarray,
    preds_b_by_seed: np.ndarray,
    group_ids: np.ndarray,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Paired capture-group bootstrap for macro-F1 difference ``mean_seed(A) - mean_seed(B)``."""
    y = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(preds_a_by_seed, dtype=np.int64)
    pb = np.asarray(preds_b_by_seed, dtype=np.int64)
    if pa.ndim != 2 or pb.ndim != 2 or pa.shape != pb.shape or pa.shape[1] != len(y):
        raise ValueError("preds_a_by_seed and preds_b_by_seed must have shape (n_seeds, n_images)")
    groups = np.asarray(group_ids)
    if len(groups) != len(y):
        raise ValueError("group_ids must match y_true length")

    unique_groups, inverse = np.unique(groups, return_inverse=True)
    n_groups = len(unique_groups)
    n_images = len(y)

    # Row 0 = original sample (all weights 1); Rows 1..draws = group-resampled weights
    w = np.zeros((draws + 1, n_images), dtype=np.float64)
    w[0, :] = 1.0
    rng = np.random.default_rng(seed)
    group_draws = rng.integers(0, n_groups, size=(draws, n_groups))
    # Count how many times each group appears per draw, then map to images
    group_counts = np.zeros((draws, n_groups), dtype=np.float64)
    np.add.at(group_counts, (np.arange(draws)[:, None], group_draws), 1.0)
    w[1:, :] = group_counts[:, inverse]

    f1_a = _macro_f1_weighted_batch(y, pa, w)  # (D+1, S)
    f1_b = _macro_f1_weighted_batch(y, pb, w)  # (D+1, S)
    seed_diffs = f1_a[0] - f1_b[0]
    boot_delta = (f1_a[1:] - f1_b[1:]).mean(axis=1)
    lo, hi = np.percentile(boot_delta, [2.5, 97.5])

    return {
        "n_images": int(n_images),
        "n_groups": int(n_groups),
        "n_seeds": int(pa.shape[0]),
        "mean_a_pct": float(f1_a[0].mean()),
        "sd_a_pct": float(f1_a[0].std(ddof=1)) if pa.shape[0] > 1 else 0.0,
        "mean_b_pct": float(f1_b[0].mean()),
        "sd_b_pct": float(f1_b[0].std(ddof=1)) if pb.shape[0] > 1 else 0.0,
        "delta_pp": float(seed_diffs.mean()),
        "ci_low_pp": float(lo),
        "ci_high_pp": float(hi),
        "seeds_positive": int((seed_diffs > 0).sum()),
    }


def summarize_fewshot_predictions(
    predictions_df: pd.DataFrame,
    test_manifest: pd.DataFrame,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-fraction summary stats and paired 212-group bootstrap contrasts."""
    required = {"fraction", "arm", "seed", "path", "grade", "prediction"}
    missing = required - set(predictions_df.columns)
    if missing:
        raise ValueError(f"predictions_df missing columns: {sorted(missing)}")

    test_ref = (
        test_manifest[["path", "grade", "group_id"]]
        .drop_duplicates("path")
        .sort_values("path")
        .reset_index(drop=True)
    )
    paths = test_ref["path"].tolist()
    y_true = test_ref["grade"].to_numpy(dtype=np.int64)
    groups = test_ref["group_id"].to_numpy()

    summary_rows = []
    contrast_rows = []

    for frac in sorted(predictions_df["fraction"].unique()):
        sub_f = predictions_df[predictions_df["fraction"] == frac]
        arm_mats: dict[str, tuple[list[int], np.ndarray]] = {}
        for arm in sorted(sub_f["arm"].unique()):
            sub_a = sub_f[sub_f["arm"] == arm]
            piv = sub_a.pivot(index="path", columns="seed", values="prediction").loc[paths]
            if piv.isna().any().any():
                raise ValueError(f"Missing predictions for fraction={frac}, arm={arm}")
            seeds_sorted = sorted(piv.columns.tolist())
            mat = piv[seeds_sorted].to_numpy(dtype=np.int64).T  # (S, N)
            arm_mats[arm] = (seeds_sorted, mat)
            w1 = np.ones((1, len(y_true)), dtype=np.float64)
            f1s = _macro_f1_weighted_batch(y_true, mat, w1)[0]
            accs = (mat == y_true[None, :]).mean(axis=1) * 100.0
            summary_rows.append({
                "fraction": float(frac),
                "arm": arm,
                "n_seeds": len(seeds_sorted),
                "macro_f1_mean_pct": float(f1s.mean()),
                "macro_f1_sd_pct": float(f1s.std(ddof=1)) if len(seeds_sorted) > 1 else 0.0,
                "accuracy_mean_pct": float(accs.mean()),
                "accuracy_sd_pct": float(accs.std(ddof=1)) if len(seeds_sorted) > 1 else 0.0,
            })

        for left, right in [("lora_r4", "tuned_probe"), ("lora_r4", "mobilenet_v3_small"), ("tuned_probe", "mobilenet_v3_small")]:
            if left in arm_mats and right in arm_mats:
                seeds_l, mat_l = arm_mats[left]
                seeds_r, mat_r = arm_mats[right]
                if seeds_l != seeds_r:
                    raise ValueError(f"Seed mismatch between {left} and {right} at fraction {frac}")
                res = paired_group_bootstrap_macro_f1(
                    y_true, mat_l, mat_r, groups, draws=draws, seed=seed
                )
                res["fraction"] = float(frac)
                res["contrast"] = f"{left} - {right}"
                contrast_rows.append(res)

    return pd.DataFrame(summary_rows), pd.DataFrame(contrast_rows)
