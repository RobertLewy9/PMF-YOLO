#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PMF-YOLO reviewer-response variants for the Ultralytics 8.3.0 fork.

Importing this module registers the classes below in the Ultralytics model
parser globals.  It is deliberately a thin extension of the submitted model:
C3k2 receives the same tensor interface, and only its internal bottleneck bodies
are replaced.

The "PMF" implementation reproduces the submitted block:
  * one full-resolution C -> C projection;
  * 4x4 and 8x8 adaptive-average-pooled C -> 32 branches;
  * 3x3 depthwise convolution in each pooled branch;
  * bilinear resize, followed by E(U) = U + sigmoid(BN(1x1(U - AvgPool(U))));
  * content-dependent softmax scalar branch weights;
  * 128 -> C fusion projection;
  * Y = X + alpha * fused, with alpha zero-initialised.

All deviations are explicit named variants.  Nothing is changed silently.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.block import C3k2 as OriginalC3k2, SPPF
from ultralytics.nn.modules.conv import Conv


TRACE_ENABLED = False


def set_trace_enabled(enabled: bool = True) -> None:
    """Enable lightweight branch-weight/residual trace accumulation."""
    global TRACE_ENABLED
    TRACE_ENABLED = bool(enabled)


def _activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "sigmoid":
        return nn.Sigmoid()
    if name == "identity":
        return nn.Identity()
    if name == "silu":
        return nn.SiLU()
    raise ValueError("Unsupported residual activation: %s" % name)


def _replicate_pad_2d(value: torch.Tensor, padding: int = 1) -> torch.Tensor:
    """Replicate-pad NCHW without relying on newer F.pad mode support."""
    if padding <= 0:
        return value
    left = value[..., :1].expand(*value.shape[:-1], padding)
    right = value[..., -1:].expand(*value.shape[:-1], padding)
    value = torch.cat((left, value, right), dim=-1)
    top = value[..., :1, :].expand(*value.shape[:-2], padding, value.shape[-1])
    bottom = value[..., -1:, :].expand(*value.shape[:-2], padding, value.shape[-1])
    return torch.cat((top, value, bottom), dim=-2)


class PMFLocalResidual(nn.Module):
    """E(U) = U + g(BN(1x1(U - local_average(U)))).

    ``padding='zeros'`` reproduces the submitted ``AvgPool2d(3, 1, 1)``.
    ``padding='replicate'`` is the requested border-control variant.
    """

    def __init__(self, channels: int, padding: str = "zeros", activation: str = "sigmoid"):
        super().__init__()
        if padding not in {"zeros", "replicate"}:
            raise ValueError("padding must be 'zeros' or 'replicate'")
        self.channels = int(channels)
        self.padding = padding
        self.pool = nn.AvgPool2d(3, stride=1, padding=0 if padding == "replicate" else 1)
        self.out_conv = Conv(channels, channels, 1, act=_activation(activation))
        self.last_nonzero_fraction = float("nan")

    def compute_residual(self, x: torch.Tensor) -> torch.Tensor:
        """Return R(U) under the configured border convention."""
        if self.padding == "replicate":
            x_pad = _replicate_pad_2d(x, 1)
            pooled = self.pool(x_pad)
        else:
            pooled = self.pool(x)
        return x - pooled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.compute_residual(x)
        if TRACE_ENABLED:
            self.last_nonzero_fraction = float((residual.detach().abs() > 1e-7).float().mean().item())
        return x + self.out_conv(residual)


class PMFBlock(nn.Module):
    """Configurable PMF body with the submitted architecture as the default."""

    def __init__(
        self,
        channels: int,
        bins: Sequence[int] = (4, 8),
        active: Sequence[int] = (0, 4, 8),
        residual_stage: str = "post",
        residual_padding: str = "zeros",
        residual_activation: str = "sigmoid",
        local_residual_mode: str = "full",
        branch_weighting: str = "adaptive",
        alpha_init: float = 0.0,
    ):
        super().__init__()
        if residual_stage not in {"pre", "post"}:
            raise ValueError("residual_stage must be 'pre' or 'post'")
        if branch_weighting not in {"adaptive", "uniform"}:
            raise ValueError("branch_weighting must be 'adaptive' or 'uniform'")
        if local_residual_mode not in {"full", "bypass", "delete"}:
            raise ValueError("local_residual_mode must be full, bypass or delete")
        if channels % len(bins) != 0:
            raise ValueError("channels must be divisible by number of pooled bins")

        self.channels = int(channels)
        self.bins = tuple(int(v) for v in bins)
        self.active = tuple(int(v) for v in active)
        if not set(self.active).issubset({0, *self.bins}):
            raise ValueError("active must contain 0 and/or one of %s" % (self.bins,))
        if not self.active:
            raise ValueError("At least one branch must be active")

        self.residual_stage = residual_stage
        self.local_residual_mode = local_residual_mode
        self.branch_weighting = branch_weighting
        self.base = Conv(channels, channels, 1) if 0 in self.active else None

        pooled = [b for b in self.bins if b in self.active]
        branch_channels = channels // len(self.bins)
        self.branch = nn.ModuleList()
        self.enhance = nn.ModuleList()
        for _ in pooled:
            self.branch.append(
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(_),
                    Conv(channels, branch_channels, 1),
                    Conv(branch_channels, branch_channels, 3, g=branch_channels),
                )
            )
            if local_residual_mode != "delete":
                self.enhance.append(
                    PMFLocalResidual(branch_channels, residual_padding, residual_activation)
                )

        self.gap = nn.AdaptiveAvgPool2d(1)
        self._n_outputs = len(self.active)
        out_channels = (channels if 0 in self.active else 0) + branch_channels * len(pooled)
        if branch_weighting == "adaptive" and self._n_outputs > 1:
            widths = ([channels] if 0 in self.active else []) + [branch_channels] * len(pooled)
            self.heads = nn.ModuleList(nn.Linear(width, 1) for width in widths)
        else:
            self.heads = nn.ModuleList()

        self.final_conv = Conv(out_channels, channels, 1)
        self.alpha = nn.Parameter(torch.full((channels,), float(alpha_init)))

        self._weight_sum: Optional[torch.Tensor] = None
        self._weight_count = 0
        self._residual_sum = 0.0
        self._residual_count = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        outputs: List[torch.Tensor] = []

        if self.base is not None:
            outputs.append(self.base(x))

        for branch_index, f in enumerate(self.branch):
            low_resolution = f(x)
            if self.local_residual_mode == "full" and self.residual_stage == "pre":
                enhancer = self.enhance[branch_index]
                low_resolution = enhancer(low_resolution)
            upsampled = F.interpolate(
                low_resolution, size=(height, width), mode="bilinear", align_corners=True
            )
            if self.local_residual_mode == "full" and self.residual_stage == "post":
                enhancer = self.enhance[branch_index]
                upsampled = enhancer(upsampled)
            outputs.append(upsampled)

        if self.branch_weighting == "adaptive" and len(self.heads) == len(outputs):
            logits = [head(self.gap(value).flatten(1)) for head, value in zip(self.heads, outputs)]
            weights = torch.softmax(torch.cat(logits, dim=1), dim=1)
        else:
            weights = torch.full(
                (x.shape[0], len(outputs)),
                1.0 / len(outputs),
                device=x.device,
                dtype=x.dtype,
            )

        weighted = [
            value * weights[:, index : index + 1, None, None]
            for index, value in enumerate(outputs)
        ]
        fused = self.final_conv(torch.cat(weighted, dim=1))
        output = x + self.alpha.view(1, -1, 1, 1) * fused

        if TRACE_ENABLED:
            weight_sum = weights.detach().sum(dim=0)
            if self._weight_sum is None or self._weight_sum.numel() != weight_sum.numel():
                self._weight_sum = weight_sum.clone()
            else:
                self._weight_sum = self._weight_sum + weight_sum
            self._weight_count += int(weights.shape[0])
            for enhancer in self.enhance:
                value = float(enhancer.last_nonzero_fraction)
                if math.isfinite(value):
                    self._residual_sum += value
                    self._residual_count += 1
        return output

    def take_trace(self) -> Dict[str, float]:
        """Return and reset branch-weight and residual diagnostics."""
        result: Dict[str, float] = {}
        if self._weight_sum is not None and self._weight_count:
            means = (self._weight_sum / float(self._weight_count)).detach().cpu().tolist()
            for index, value in enumerate(means):
                result["w%d" % index] = float(value)
        result["weight_samples"] = float(self._weight_count)
        result["residual_nonzero_fraction"] = (
            float(self._residual_sum / self._residual_count)
            if self._residual_count
            else float("nan")
        )
        result["residual_samples"] = float(self._residual_count)
        self._weight_sum = None
        self._weight_count = 0
        self._residual_sum = 0.0
        self._residual_count = 0
        return result


class C3k2PMFBase(OriginalC3k2):
    """C3k2 wrapper whose repeated bottleneck bodies are PMF blocks."""

    block_kwargs: Dict[str, object] = {}

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, c3k, e, g, shortcut)
        self.m = nn.ModuleList(PMFBlock(self.c, **self.block_kwargs) for _ in range(n))


class C3k2PMF(C3k2PMFBase):
    block_kwargs = {}


class C3k2PMFFullOnly(C3k2PMFBase):
    block_kwargs = {"active": (0,)}


class C3k2PMFPool4Only(C3k2PMFBase):
    block_kwargs = {"active": (4,)}


class C3k2PMFPool8Only(C3k2PMFBase):
    block_kwargs = {"active": (8,)}


class C3k2PMFPreUpsample(C3k2PMFBase):
    block_kwargs = {"residual_stage": "pre"}


class C3k2PMFReplicatePadding(C3k2PMFBase):
    block_kwargs = {"residual_padding": "replicate"}


class C3k2PMFIdentityActivation(C3k2PMFBase):
    block_kwargs = {"residual_activation": "identity"}


class C3k2PMFSiLUActivation(C3k2PMFBase):
    block_kwargs = {"residual_activation": "silu"}


class C3k2PMFFixedWeights(C3k2PMFBase):
    block_kwargs = {"branch_weighting": "uniform"}


class C3k2PMFAlphaOne(C3k2PMFBase):
    block_kwargs = {"alpha_init": 1.0}


class CBAMResidual(nn.Module):
    """Representative channel+spatial attention insertion at P4/16."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.shared = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.shared(x.mean(dim=(2, 3), keepdim=True))
        max_value = self.shared(x.amax(dim=(2, 3), keepdim=True))
        channel_gate = torch.sigmoid(avg + max_value)
        value = x * channel_gate
        spatial_gate = torch.sigmoid(
            self.spatial(torch.cat((value.mean(dim=1, keepdim=True), value.amax(dim=1, keepdim=True)), dim=1))
        )
        return x + value * spatial_gate


class GhostResidual(nn.Module):
    """Ghost-style cheap feature expansion with a residual connection."""

    def __init__(self, channels: int):
        super().__init__()
        hidden = max(1, channels // 2)
        self.primary = Conv(channels, hidden, 1)
        self.cheap = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False)
        self.project = Conv(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        primary = self.primary(x)
        return x + self.project(torch.cat((primary, self.cheap(primary)), dim=1))


class PlainResidual(nn.Module):
    """A one-convolution plain residual insertion at the same position."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = Conv(channels, channels, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(x)


class NarrowBottleneck(nn.Module):
    """Standard two-convolution residual body with a tuned hidden width."""

    def __init__(self, channels: int, hidden: int, shortcut: bool = True):
        super().__init__()
        hidden = max(1, int(hidden))
        self.cv1 = Conv(channels, hidden, 3)
        self.cv2 = Conv(hidden, channels, 3)
        self.add = bool(shortcut)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value = self.cv2(self.cv1(x))
        return value + x if self.add else value


class C3k2Attention(OriginalC3k2):
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, c3k, e, g, shortcut)
        self.m = nn.ModuleList(CBAMResidual(self.c) for _ in range(n))


class C3k2SPPFBody(OriginalC3k2):
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, c3k, e, g, shortcut)
        self.m = nn.ModuleList(SPPF(self.c, self.c, 5) for _ in range(n))


class C3k2GhostBody(OriginalC3k2):
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, c3k, e, g, shortcut)
        self.m = nn.ModuleList(GhostResidual(self.c) for _ in range(n))


class C3k2PlainResidualBody(OriginalC3k2):
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, c3k, e, g, shortcut)
        self.m = nn.ModuleList(PlainResidual(self.c) for _ in range(n))


PMF_VARIANT_SPECS = {
    "pmf_full": {},
    "pmf_full_only": {"active": (0,)},
    "pmf_pool4_only": {"active": (4,)},
    "pmf_pool8_only": {"active": (8,)},
    "pmf_pre_upsample": {"residual_stage": "pre"},
    "pmf_replicate_padding": {"residual_padding": "replicate"},
    "pmf_identity_activation": {"residual_activation": "identity"},
    "pmf_silu_activation": {"residual_activation": "silu"},
    "pmf_fixed_weights": {"branch_weighting": "uniform"},
    "pmf_alpha_one": {"alpha_init": 1.0},
    "pmf_residual_bypass": {"local_residual_mode": "bypass"},
    "pmf_residual_delete": {"local_residual_mode": "delete"},
}

ALTERNATIVE_BODY_CLASSES = {
    "attention": CBAMResidual,
    "sppf": SPPF,
    "ghost": GhostResidual,
    "plain_residual": PlainResidual,
}


class C3k2Dispatch(OriginalC3k2):
    """Recognised by parse_model as C3k2, with an optional final variant tag.

    YAML usage for a target layer:
      C3k2 [c2, c3k, e, g, shortcut, "pmf_full_only"]

    parse_model inserts ``n`` after c2, so the constructor receives the variant
    as ``variant``.  Layers without the tag retain the exact submitted C3k2
    behaviour.
    """

    def __init__(
        self,
        c1,
        c2,
        n=1,
        c3k=False,
        e=0.5,
        g=1,
        shortcut=True,
        variant: Optional[str] = None,
    ):
        super().__init__(c1, c2, n, c3k, e, g, shortcut)
        if variant is None:
            return
        if variant in PMF_VARIANT_SPECS:
            self.m = nn.ModuleList(
                PMFBlock(self.c, **PMF_VARIANT_SPECS[variant]) for _ in range(n)
            )
            return
        if variant == "attention":
            self.m = nn.ModuleList(CBAMResidual(self.c) for _ in range(n))
            return
        if variant == "sppf":
            self.m = nn.ModuleList(SPPF(self.c, self.c, 5) for _ in range(n))
            return
        if variant == "ghost":
            self.m = nn.ModuleList(GhostResidual(self.c) for _ in range(n))
            return
        if variant == "plain_residual":
            self.m = nn.ModuleList(PlainResidual(self.c) for _ in range(n))
            return
        if variant.startswith("equal_mac_"):
            try:
                hidden = int(variant.rsplit("_", 1)[1])
            except (IndexError, ValueError) as exc:
                raise ValueError("Invalid equal_mac variant: %s" % variant) from exc
            self.m = nn.ModuleList(
                NarrowBottleneck(self.c, hidden, shortcut) for _ in range(n)
            )
            return
        raise ValueError("Unknown C3k2 dispatch variant: %s" % variant)


CUSTOM_CLASSES = {
    name: value
    for name, value in list(globals().items())
    if name.startswith("C3k2")
}
CUSTOM_CLASSES["C3k2Dispatch"] = C3k2Dispatch


def register() -> None:
    """Expose custom classes to Ultralytics' parse_model() globals."""
    import ultralytics.nn.modules as modules_package
    import ultralytics.nn.modules.block as block_module
    import ultralytics.nn.tasks as tasks_module

    for name, cls in CUSTOM_CLASSES.items():
        setattr(block_module, name, cls)
        setattr(modules_package, name, cls)
        setattr(tasks_module, name, cls)
    # parse_model's repeat-module sets compare against the module-level C3k2
    # symbol.  The dispatcher is a subclass with the same state-dict structure;
    # untagged C3k2 layers behave exactly as the original class.
    setattr(block_module, "C3k2", C3k2Dispatch)
    setattr(modules_package, "C3k2", C3k2Dispatch)
    setattr(tasks_module, "C3k2", C3k2Dispatch)


def iter_pmf_blocks(module: nn.Module) -> Iterable[Tuple[str, PMFBlock]]:
    for name, value in module.named_modules():
        if isinstance(value, PMFBlock):
            yield name, value


register()

