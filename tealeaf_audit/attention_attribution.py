"""Read-only ViT self-attention attribution inside accepted SAM main-leaf masks (Route 1A).

Extracts exact CLS-to-patch attention maps and multi-layer residual attention rollout from
DINOv2 ViT encoders (both frozen and Q/V-adapted LoRA / Full FT) without modifying forward
outputs, retraining, or altering any split/checkpoint.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261025


@dataclass(frozen=True)
class AttentionBatchOutput:
    """Spatial CLS-to-patch attention summaries for a batch of images."""

    last_cls_to_patch: np.ndarray        # (B, G, G), sums to 1 over G*G
    rollout_cls_to_patch: np.ndarray     # (B, G, G), sums to 1 over G*G
    last_per_head_patch: np.ndarray      # (B, H, G, G), each head sums to 1 over G*G
    last_cls_self: np.ndarray            # (B,), head-mean CLS->CLS self-attention
    features: np.ndarray                 # (B, D), unmodified encoder output


def _normalize_patch_weights(weights):
    """Normalize positive spatial weights along the last dimension to sum to 1."""
    total = weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return weights / total


def extract_vit_attention_maps(
    encoder,
    images,
    batch_size: int = 32,
    device: str = "cpu",
) -> AttentionBatchOutput:
    """Extract exact last-block and rollout CLS-to-patch attention maps via read-only hooks.

    Hooks read the output of each Transformer block's ``attn.qkv`` module without altering it,
    so the encoder forward pass and returned CLS representations remain completely unchanged.
    Works identically on frozen ``nn.Linear`` and LoRA-wrapped ``qkv`` modules.
    """
    import torch

    return _extract_vit_attention_maps_torch(torch, encoder, images, batch_size, device)


def _extract_vit_attention_maps_torch(torch, encoder, images, batch_size: int, device: str) -> AttentionBatchOutput:
    with torch.inference_mode():
        return _extract_vit_attention_maps_body(torch, encoder, images, batch_size, device)


def _extract_vit_attention_maps_body(torch, encoder, images, batch_size: int, device: str) -> AttentionBatchOutput:
    blocks = getattr(encoder, "blocks", None)
    if blocks is None or len(blocks) == 0:
        raise ValueError("Encoder must expose a non-empty .blocks sequence")

    encoder = encoder.to(device).eval()
    last_maps: list[np.ndarray] = []
    rollout_maps: list[np.ndarray] = []
    per_head_maps: list[np.ndarray] = []
    cls_self_list: list[np.ndarray] = []
    feature_list: list[np.ndarray] = []

    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size].to(device)
        captured_attn: list[torch.Tensor] = []
        handles = []

        def _make_hook(num_heads: int, scale: float):
            def _hook(_module, _inp, output: torch.Tensor) -> None:
                bsz, num_tokens, fused_dim = output.shape
                if fused_dim % 3 != 0:
                    raise ValueError(f"Expected fused QKV dim divisible by 3, got {fused_dim}")
                embed_dim = fused_dim // 3
                head_dim = embed_dim // num_heads
                qkv = output.reshape(bsz, num_tokens, 3, num_heads, head_dim)
                q, k, _ = qkv.unbind(dim=2)
                q = q.transpose(1, 2).float()  # (B, H, N, Dh)
                k = k.transpose(1, 2).float()
                attn = torch.softmax((q * scale) @ k.transpose(-2, -1), dim=-1)
                captured_attn.append(attn.cpu())
            return _hook

        try:
            for block in blocks:
                attn_mod = getattr(block, "attn", None)
                qkv_mod = getattr(attn_mod, "qkv", None)
                if attn_mod is None or qkv_mod is None:
                    raise ValueError("Transformer block is missing attn.qkv")
                num_heads = int(attn_mod.num_heads)
                scale = float(getattr(attn_mod, "scale", (attn_mod.dim // num_heads) ** -0.5))
                handles.append(qkv_mod.register_forward_hook(_make_hook(num_heads, scale)))

            feats = encoder(batch)
        finally:
            for handle in handles:
                handle.remove()

        if len(captured_attn) != len(blocks):
            raise RuntimeError(
                f"Expected {len(blocks)} captured attention tensors, got {len(captured_attn)}"
            )

        num_tokens = captured_attn[-1].shape[-1]
        num_patches = num_tokens - 1
        grid = int(round(math.sqrt(num_patches)))
        if grid * grid != num_patches:
            raise ValueError(
                f"Expected 1 CLS token + square patch grid, got {num_tokens} total tokens"
            )

        # Last-block CLS -> patches (head-averaged and per-head)
        last_attn = captured_attn[-1]  # (B, H, N, N)
        cls_self = last_attn[:, :, 0, 0].mean(dim=1)  # (B,)
        per_head_patch = _normalize_patch_weights(last_attn[:, :, 0, 1:])  # (B, H, P)
        head_mean_patch = _normalize_patch_weights(last_attn[:, :, 0, 1:].mean(dim=1))  # (B, P)

        # Multi-layer residual attention rollout (Abnar & Zuidema, 2020)
        eye = torch.eye(num_tokens, dtype=torch.float32).unsqueeze(0)
        rollout = eye.expand(batch.shape[0], -1, -1).clone()
        for layer_attn in captured_attn:
            mean_attn = layer_attn.mean(dim=1)  # (B, N, N)
            aug = 0.5 * mean_attn + 0.5 * eye
            aug = aug / aug.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            rollout = aug @ rollout
        rollout_patch = _normalize_patch_weights(rollout[:, 0, 1:])  # (B, P)

        last_maps.append(head_mean_patch.reshape(-1, grid, grid).numpy())
        rollout_maps.append(rollout_patch.reshape(-1, grid, grid).numpy())
        per_head_maps.append(per_head_patch.reshape(-1, last_attn.shape[1], grid, grid).numpy())
        cls_self_list.append(cls_self.numpy())
        feature_list.append(feats.detach().float().cpu().numpy())

    return AttentionBatchOutput(
        last_cls_to_patch=np.concatenate(last_maps, axis=0),
        rollout_cls_to_patch=np.concatenate(rollout_maps, axis=0),
        last_per_head_patch=np.concatenate(per_head_maps, axis=0),
        last_cls_self=np.concatenate(cls_self_list, axis=0),
        features=np.concatenate(feature_list, axis=0),
    )


def mask_to_patch_grid(mask: np.ndarray, grid_size: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Map a 2D binary foreground mask onto the ViT patch grid.

    Returns:
        patch_fraction: ``(grid_size, grid_size)`` float32 array in ``[0, 1]`` giving the exact
            fraction of leaf pixels inside each patch.
        patch_binary: ``(grid_size, grid_size)`` bool array where ``patch_fraction >= 0.5``.
    """
    mask_bool = np.asarray(mask, dtype=bool)
    if mask_bool.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask_bool.shape}")
    height, width = mask_bool.shape
    if height != width or height % grid_size != 0:
        raise ValueError(
            f"Mask shape {mask_bool.shape} is not divisible by grid_size={grid_size}"
        )
    patch_px = height // grid_size
    patch_fraction = (
        mask_bool.astype(np.float32)
        .reshape(grid_size, patch_px, grid_size, patch_px)
        .mean(axis=(1, 3))
    )
    patch_binary = patch_fraction >= 0.5
    return patch_fraction, patch_binary


def compute_attention_metrics(
    attn_map: np.ndarray,
    patch_mask_frac: np.ndarray,
    patch_mask_bin: np.ndarray,
    per_head_maps: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute foreground attention ratio (FAR), area-normalized lift, and entropy."""
    a = np.asarray(attn_map, dtype=np.float64)
    m_frac = np.asarray(patch_mask_frac, dtype=np.float64)
    m_bin = np.asarray(patch_mask_bin, dtype=np.float64)
    if a.shape != m_frac.shape or a.shape != m_bin.shape:
        raise ValueError(f"Shape mismatch: attn={a.shape}, mask={m_frac.shape}")
    a_sum = float(a.sum())
    if a_sum <= 0 or not np.isfinite(a_sum):
        raise ValueError("Attention map must have positive finite sum")
    a = a / a_sum

    leaf_area_frac = float(m_frac.mean())
    if leaf_area_frac <= 0.0:
        raise ValueError("Leaf mask has zero area")

    far = float((a * m_frac).sum())
    far_binary = float((a * m_bin).sum())
    lift = float(far / leaf_area_frac)
    entropy_nats = float(-(a * np.log(np.clip(a, 1e-12, 1.0))).sum())

    out = {
        "far": far,
        "far_binary": far_binary,
        "leaf_area_frac": leaf_area_frac,
        "lift": lift,
        "entropy_nats": entropy_nats,
    }
    if per_head_maps is not None:
        h_maps = np.asarray(per_head_maps, dtype=np.float64)
        if h_maps.ndim != 3 or h_maps.shape[1:] != a.shape:
            raise ValueError(f"Expected per_head_maps shape (H, {a.shape[0]}, {a.shape[1]})")
        h_sums = np.clip(h_maps.sum(axis=(1, 2), keepdims=True), 1e-12, None)
        h_norm = h_maps / h_sums
        head_fars = (h_norm * m_frac[None, :, :]).sum(axis=(1, 2))
        out["head_max_far"] = float(head_fars.max())
        out["head_min_far"] = float(head_fars.min())
    return out


def paired_bootstrap_mean_delta(
    values_a: np.ndarray,
    values_b: np.ndarray,
    unit_ids: np.ndarray | None = None,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Paired percentile bootstrap for ``mean(values_a - values_b)``.

    When ``unit_ids`` is provided, resamples unique capture groups with replacement and averages
    over all images contained in the resampled groups (weighted by group size, matching the
    manuscript's capture-group bootstrap protocol).
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or len(a) == 0:
        raise ValueError("values_a and values_b must be non-empty 1D arrays of equal length")
    diff = a - b
    point = float(diff.mean())
    rng = np.random.default_rng(seed)

    if unit_ids is None:
        n = len(diff)
        idx = rng.integers(0, n, size=(draws, n))
        boot = diff[idx].mean(axis=1)
        n_units = n
    else:
        units = np.asarray(unit_ids)
        if len(units) != len(diff):
            raise ValueError("unit_ids must have the same length as values")
        unique_units, inverse = np.unique(units, return_inverse=True)
        n_units = len(unique_units)
        group_sums = np.bincount(inverse, weights=diff, minlength=n_units)
        group_counts = np.bincount(inverse, minlength=n_units).astype(np.float64)
        idx = rng.integers(0, n_units, size=(draws, n_units))
        total_sum = group_sums[idx].sum(axis=1)
        total_cnt = group_counts[idx].sum(axis=1)
        boot = total_sum / total_cnt

    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "n_images": int(len(diff)),
        "n_units": int(n_units),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "delta": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "frac_positive_images": float((diff > 0).mean()),
    }


def build_paired_contrasts(
    per_image_df: pd.DataFrame,
    metrics: tuple[str, ...] = ("far_last", "lift_last", "far_rollout", "lift_rollout", "far_last_binary", "entropy_last"),
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Summarize paired contrasts (model 5-seed mean minus frozen) across strata and bootstrap units."""
    required = {"id", "grade", "group_10s", "model", "seed", *metrics}
    missing = required - set(per_image_df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    # Average each neural model across its training seeds per image before pairing with frozen
    agg_cols = {m: "mean" for m in metrics}
    meta_cols = [c for c in ("grade", "group_10s", "probe_correct", "lora_majority_correct", "t2_t3_lora_corrected") if c in per_image_df.columns]
    meta = per_image_df.drop_duplicates("id").set_index("id")[meta_cols]

    per_model = (
        per_image_df.groupby(["model", "id"], as_index=False)[list(metrics)]
        .mean()
    )
    frozen = per_model[per_model["model"] == "frozen"].set_index("id")
    if frozen.empty:
        raise ValueError("per_image_df must include model == 'frozen'")

    strata: list[tuple[str, pd.Index]] = [("all_361", meta.index)]
    for g in sorted(meta["grade"].unique()):
        strata.append((f"grade_T{int(g)}", meta.index[meta["grade"] == g]))
    if "t2_t3_lora_corrected" in meta.columns:
        corr_idx = meta.index[meta["t2_t3_lora_corrected"].astype(bool)]
        if len(corr_idx) > 0:
            strata.append(("t2_t3_lora_corrected", corr_idx))

    rows = []
    other_models = [m for m in sorted(per_model["model"].unique()) if m != "frozen"]
    for model_name in other_models:
        target = per_model[per_model["model"] == model_name].set_index("id")
        common_all = frozen.index.intersection(target.index)
        for stratum_name, stratum_ids in strata:
            ids = common_all.intersection(stratum_ids)
            if len(ids) == 0:
                continue
            groups = meta.loc[ids, "group_10s"].to_numpy()
            for metric in metrics:
                va = target.loc[ids, metric].to_numpy()
                vb = frozen.loc[ids, metric].to_numpy()
                img_res = paired_bootstrap_mean_delta(va, vb, unit_ids=None, draws=draws, seed=seed)
                grp_res = paired_bootstrap_mean_delta(va, vb, unit_ids=groups, draws=draws, seed=seed)
                rows.append({
                    "contrast": f"{model_name} - frozen",
                    "stratum": stratum_name,
                    "metric": metric,
                    "n_images": img_res["n_images"],
                    "n_groups_10s": grp_res["n_units"],
                    "model_mean": img_res["mean_a"],
                    "frozen_mean": img_res["mean_b"],
                    "delta": img_res["delta"],
                    "img_ci_low": img_res["ci_low"],
                    "img_ci_high": img_res["ci_high"],
                    "group10s_ci_low": grp_res["ci_low"],
                    "group10s_ci_high": grp_res["ci_high"],
                    "frac_positive_images": img_res["frac_positive_images"],
                })
    return pd.DataFrame(rows)
