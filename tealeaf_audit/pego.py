"""Parameter-efficient grouped Q/V LoRA and PEGO orthogonal regularization for ViT encoders.

Implements Q/V low-rank adapters for merged QKV projections in Vision Transformers
(e.g., DINOv2 ViT-S/14 and ViT-B/14), optional weight merging for zero-overhead
inference, and both PEGO regularization formulations:
    - ``"pego_t"``: ``W_0 @ Delta_W^T`` and ``Delta_W_g @ Delta_W_h^T`` (archived runs).
    - ``"paper_exact"``: ``W_0^T @ Delta_W`` and ``Delta_W_g^T @ Delta_W_h`` (Hu et al., ECCV 2024).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.nn as nn


class GroupedLoRAQKV(nn.Module):
    """Wrap a merged ViT QKV linear projection with grouped Q/V LoRA branches."""

    def __init__(
        self,
        qkv: nn.Linear,
        rank: int,
        groups: int = 1,
        alpha: float | None = None,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be a positive integer")
        if groups <= 0:
            raise ValueError("LoRA groups must be a positive integer")
        if qkv.out_features != qkv.in_features * 3:
            raise ValueError("QKV linear layer out_features must equal 3 * in_features")

        self.qkv = qkv
        self.dim = qkv.in_features
        self.rank = rank
        self.groups = groups
        self.alpha = float(rank if alpha is None else alpha)
        self.scale = self.alpha / rank
        kwargs = {"device": qkv.weight.device, "dtype": qkv.weight.dtype}
        self.linear_a_q = nn.ModuleList(
            [nn.Linear(self.dim, rank, bias=False, **kwargs) for _ in range(groups)]
        )
        self.linear_b_q = nn.ModuleList(
            [nn.Linear(rank, self.dim, bias=False, **kwargs) for _ in range(groups)]
        )
        self.linear_a_v = nn.ModuleList(
            [nn.Linear(self.dim, rank, bias=False, **kwargs) for _ in range(groups)]
        )
        self.linear_b_v = nn.ModuleList(
            [nn.Linear(rank, self.dim, bias=False, **kwargs) for _ in range(groups)]
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize A with Kaiming uniform and B with zeros for identity start."""
        for layer in list(self.linear_a_q) + list(self.linear_a_v):
            nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
        for layer in list(self.linear_b_q) + list(self.linear_b_v):
            nn.init.zeros_(layer.weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base = self.qkv(inputs)
        update_q = torch.zeros_like(base[..., : self.dim])
        update_v = torch.zeros_like(base[..., -self.dim :])
        for index in range(self.groups):
            update_q = update_q + self.linear_b_q[index](self.linear_a_q[index](inputs))
            update_v = update_v + self.linear_b_v[index](self.linear_a_v[index](inputs))
        zeros_k = torch.zeros_like(update_q)
        update = torch.cat((update_q, zeros_k, update_v), dim=-1)
        return base + self.scale * update

    def delta_q(self, group: int) -> torch.Tensor:
        return self.scale * (self.linear_b_q[group].weight @ self.linear_a_q[group].weight)

    def delta_v(self, group: int) -> torch.Tensor:
        return self.scale * (self.linear_b_v[group].weight @ self.linear_a_v[group].weight)

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        """Fold grouped Q/V LoRA weights into a plain ``nn.Linear`` for deployment."""
        merged = nn.Linear(
            self.qkv.in_features,
            self.qkv.out_features,
            bias=(self.qkv.bias is not None),
            device=self.qkv.weight.device,
            dtype=self.qkv.weight.dtype,
        )
        merged.weight.copy_(self.qkv.weight)
        if self.qkv.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.qkv.bias)
        for index in range(self.groups):
            merged.weight[: self.dim].add_(self.delta_q(index))
            merged.weight[-self.dim :].add_(self.delta_v(index))
        return merged


def _transformer_blocks(encoder: nn.Module) -> list[nn.Module]:
    blocks = getattr(encoder, "blocks", None)
    if blocks is not None:
        return list(blocks)
    transformer = getattr(encoder, "transformer", None)
    residual_blocks = getattr(transformer, "resblocks", None)
    if residual_blocks is not None:
        return list(residual_blocks)
    raise ValueError("Unable to locate Transformer blocks in encoder")


def inject_grouped_lora(
    encoder: nn.Module,
    rank: int,
    groups: int = 1,
    alpha: float | None = None,
) -> int:
    """Freeze ``encoder`` and inject Q/V LoRA into every attention block."""
    for parameter in encoder.parameters():
        parameter.requires_grad = False

    injected = 0
    for block in _transformer_blocks(encoder):
        attention = getattr(block, "attn", None)
        qkv = getattr(attention, "qkv", None)
        if isinstance(qkv, GroupedLoRAQKV):
            raise ValueError("GroupedLoRAQKV already injected into encoder")
        if not isinstance(qkv, nn.Linear):
            raise ValueError("Attention block missing a merged nn.Linear qkv layer")
        attention.qkv = GroupedLoRAQKV(qkv=qkv, rank=rank, groups=groups, alpha=alpha)
        injected += 1
    return injected


def merge_grouped_lora(encoder: nn.Module) -> int:
    """Replace every injected ``GroupedLoRAQKV`` with its merged ``nn.Linear``."""
    merged = 0
    for block in _transformer_blocks(encoder):
        attention = getattr(block, "attn", None)
        qkv = getattr(attention, "qkv", None)
        if isinstance(qkv, GroupedLoRAQKV):
            attention.qkv = qkv.merge_to_linear()
            merged += 1
    return merged


def iter_grouped_lora(module: nn.Module) -> Iterator[GroupedLoRAQKV]:
    for child in module.modules():
        if isinstance(child, GroupedLoRAQKV):
            yield child


@dataclass(frozen=True)
class PegoOrthogonalComponents:
    """Separate preservation and inter-group diversity orthogonal regularization terms."""

    preservation: torch.Tensor
    diversity: torch.Tensor


VALID_PEGO_FORMULATIONS = ("pego_t", "paper_exact")


def pego_orthogonal_components(
    module: nn.Module,
    formulation: str = "pego_t",
) -> PegoOrthogonalComponents:
    """Compute preservation and inter-group diversity regularization components."""
    if formulation not in VALID_PEGO_FORMULATIONS:
        raise ValueError(
            f"Unsupported PEGO formulation {formulation!r}; expected one of {VALID_PEGO_FORMULATIONS}"
        )
    adapters = list(iter_grouped_lora(module))
    if not adapters:
        raise ValueError("No GroupedLoRAQKV modules found for PEGO regularization")

    first_delta = adapters[0].delta_q(0)
    preservation = first_delta.new_zeros(())
    diversity = first_delta.new_zeros(())
    for adapter in adapters:
        weight = adapter.qkv.weight
        pretrained_q = weight[: adapter.dim]
        pretrained_v = weight[-adapter.dim :]
        deltas_q = [adapter.delta_q(index) for index in range(adapter.groups)]
        deltas_v = [adapter.delta_v(index) for index in range(adapter.groups)]
        for index in range(adapter.groups):
            if formulation == "pego_t":
                preservation = preservation + (pretrained_q @ deltas_q[index].T).abs().sum()
                preservation = preservation + (pretrained_v @ deltas_v[index].T).abs().sum()
            else:
                preservation = preservation + (pretrained_q.T @ deltas_q[index]).abs().sum()
                preservation = preservation + (pretrained_v.T @ deltas_v[index]).abs().sum()
            for other in range(index + 1, adapter.groups):
                if formulation == "pego_t":
                    diversity = diversity + (deltas_q[index] @ deltas_q[other].T).abs().sum()
                    diversity = diversity + (deltas_v[index] @ deltas_v[other].T).abs().sum()
                else:
                    diversity = diversity + (deltas_q[index].T @ deltas_q[other]).abs().sum()
                    diversity = diversity + (deltas_v[index].T @ deltas_v[other]).abs().sum()
    return PegoOrthogonalComponents(preservation=preservation, diversity=diversity)


def pego_orthogonal_loss(module: nn.Module, formulation: str = "pego_t") -> torch.Tensor:
    """Return unscaled L1-summed PEGO orthogonal regularization loss."""
    parts = pego_orthogonal_components(module, formulation=formulation)
    return parts.preservation + parts.diversity


def parameter_counts(module: nn.Module) -> dict[str, int]:
    total = sum(parameter.numel() for parameter in module.parameters())
    trainable = sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
    return {"total": total, "trainable": trainable}
