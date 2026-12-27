"""Regenerate Route 1A & Route 1B publication-grade English figures from released CSVs.

Usage:
    python scripts/plot_route1_figures.py --out figures_out
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def plot_route1b_curve(out_dir: Path) -> None:
    summary_df = pd.read_csv(REPO_ROOT / "expected/route1b_summary_by_fraction.csv")
    contrasts_df = pd.read_csv(REPO_ROOT / "expected/route1b_paired_contrasts.csv")
    run_metrics = pd.read_csv(REPO_ROOT / "data/route1b_run_metrics.csv")
    group_counts = run_metrics.groupby("fraction")["train_groups"].first().astype(int).to_dict()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.75), dpi=300)

    style_map = {
        "lora_r4": ("Rank-4 LoRA (ViT-S/14)", "#1f77b4", "o", "-"),
        "tuned_probe": ("Tuned frozen probe (ViT-S/14)", "#ff7f0e", "s", "--"),
        "mobilenet_v3_small": ("MobileNetV3-Small", "#2ca02c", "^", ":"),
    }
    fracs = sorted(summary_df["fraction"].unique())
    fracs_pct = [f * 100.0 for f in fracs]
    xtick_labels = [f"{int(round(f * 100))}%\n({group_counts[f]} grp)" for f in fracs]

    for arm, (label, color, marker, ls) in style_map.items():
        sub = summary_df[summary_df["arm"] == arm].sort_values("fraction")
        ax1.errorbar(
            sub["fraction"] * 100.0,
            sub["macro_f1_mean_pct"],
            yerr=sub["macro_f1_sd_pct"],
            label=label, color=color, marker=marker, linestyle=ls, capsize=3, linewidth=1.7,
        )
    ax1.grid(axis="y", linestyle=":", alpha=0.35, color="#888888")
    ax1.set_xticks(fracs_pct)
    ax1.set_xticklabels(xtick_labels)
    ax1.set_xlabel("Training capture groups used")
    ax1.set_ylabel("10-second grouped test macro-F1 (%)")
    ax1.set_title("(a) Grouped label-efficiency curve (mean ± SD)", fontweight="bold", loc="left")
    ax1.legend(frameon=False, loc="lower right")

    for contrast, label, color, marker, off in [
        ("lora_r4 - tuned_probe", "LoRA - Tuned probe", "#1f77b4", "o", -1.4),
        ("lora_r4 - mobilenet_v3_small", "LoRA - MobileNetV3-Small", "#2ca02c", "^", 1.4),
    ]:
        sub = contrasts_df[contrasts_df["contrast"] == contrast].sort_values("fraction")
        x = sub["fraction"].to_numpy() * 100.0 + off
        y = sub["delta_pp"].to_numpy()
        yerr = np.vstack([y - sub["ci_low_pp"].to_numpy(), sub["ci_high_pp"].to_numpy() - y])
        ax2.errorbar(x, y, yerr=yerr, label=label, color=color, marker=marker, capsize=3, linewidth=1.6)
    ax2.axhline(0.0, color="#333333", linestyle=":", linewidth=1.0)
    ax2.grid(axis="y", linestyle=":", alpha=0.35, color="#888888")
    ax2.set_xticks(fracs_pct)
    ax2.set_xticklabels(xtick_labels)
    ax2.set_xlabel("Training capture groups used")
    ax2.set_ylabel("Paired macro-F1 gain (pp)")
    ax2.set_title("(b) Paired gain with 95% 212-group CIs", fontweight="bold", loc="left")
    ax2.legend(frameon=False, loc="upper right")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_dir / "fig_route1_fewshot_curve.png", dpi=600, bbox_inches="tight")
    fig.savefig(out_dir / "fig_route1_fewshot_curve.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_route1a_summary(out_dir: Path) -> None:
    per_img = pd.read_csv(REPO_ROOT / "data/route1a_per_image_attention.csv")
    contrasts = pd.read_csv(REPO_ROOT / "expected/route1a_paired_contrasts.csv")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.75), dpi=300)

    models = ["frozen", "lora_r4", "full_ft"]
    labels = ["Frozen\nViT-S/14", "Rank-4\nLoRA", "Full FT"]
    x = np.arange(len(models))
    w = 0.34
    last_means, roll_means = [], []
    for m in models:
        sub = per_img[per_img["model"] == m].groupby("id", as_index=False)[["far_last", "far_rollout"]].mean()
        last_means.append(sub["far_last"].mean() * 100.0)
        roll_means.append(sub["far_rollout"].mean() * 100.0)

    ax1.bar(x - w / 2, last_means, width=w, label="Last-block CLS->patch (FAR-Last)", color="#1f77b4")
    ax1.bar(x + w / 2, roll_means, width=w, label="Multi-layer rollout (FAR-Rollout)", color="#ff7f0e")
    ax1.axhline(per_img.drop_duplicates("id")["leaf_area_224"].mean() * 100.0, color="#555555", linestyle="--", linewidth=1.0, label="Mean leaf area (36.8%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 68)
    ax1.set_ylabel("Primary-leaf foreground attention (%)")
    ax1.set_title("(a) Last-block vs. rollout foreground attention", fontweight="bold", loc="left")
    ax1.legend(frameon=False, loc="upper left", fontsize=7.5)
    ax1.grid(axis="y", linestyle=":", alpha=0.35, color="#888888")

    strata = ["grade_T1", "grade_T2", "grade_T3", "grade_T4", "t2_t3_lora_corrected"]
    s_labels = ["T1\n(n=61)", "T2\n(n=107)", "T3\n(n=100)", "T4\n(n=93)", "T2/T3\ncorr. (29)"]
    sub = contrasts[(contrasts["contrast"] == "lora_r4 - frozen") & (contrasts["metric"] == "far_last")].set_index("stratum").loc[strata]
    pts = sub["delta"].to_numpy() * 100.0
    lo = pts - sub["group10s_ci_low"].to_numpy() * 100.0
    hi = sub["group10s_ci_high"].to_numpy() * 100.0 - pts
    sx = np.arange(len(strata))
    colors = ["#4c78a8", "#d62728", "#4c78a8", "#4c78a8", "#2ca02c"]
    ax2.bar(sx, pts, color=colors, width=0.58)
    ax2.errorbar(sx, pts, yerr=[lo, hi], fmt="none", ecolor="#222222", capsize=3, linewidth=1.2)
    ax2.axhline(0.0, color="#333333", linestyle=":", linewidth=1.0)
    ax2.set_xticks(sx)
    ax2.set_xticklabels(s_labels)
    ax2.set_ylabel("LoRA - Frozen FAR-Last gain (pp)")
    ax2.set_title("(b) Grade-wise & T2/T3-corrected shift (95% group CI)", fontweight="bold", loc="left")
    ax2.grid(axis="y", linestyle=":", alpha=0.35, color="#888888")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_dir / "fig_route1_attention_summary.png", dpi=600, bbox_inches="tight")
    fig.savefig(out_dir / "fig_route1_attention_summary.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "figures_out")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plot_route1a_summary(args.out)
    plot_route1b_curve(args.out)
    print(f"Saved publication-grade English figures to {args.out}")


if __name__ == "__main__":
    main()
