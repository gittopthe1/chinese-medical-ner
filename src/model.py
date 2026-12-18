"""Span NER models: RoPE Efficient GlobalPointer (2026) and legacy GlobalPointer compatibility."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

import torch
from torch import nn
from transformers import AutoConfig, AutoModel

from .data import TYPES

INNER = 64
Architecture = Literal["efficient_gp", "legacy_gp"]


class RotaryPositionEmbedding(nn.Module):
    """Sinusoidal Rotary Position Embedding (RoPE) for span boundary representations."""

    def __init__(self, dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"RoPE dim must be even, got {dim}")
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, ..., dim]
        seq_len = x.shape[1]
        positions = torch.arange(seq_len, device=x.device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq.to(device=x.device, dtype=torch.float32))
        cos = freqs.cos().unsqueeze(0)
        sin = freqs.sin().unsqueeze(0)
        while cos.ndim < x.ndim:
            cos = cos.unsqueeze(-2)
            sin = sin.unsqueeze(-2)
        x_float = x.float()
        x1 = x_float[..., 0::2]
        x2 = x_float[..., 1::2]
        rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
        return rotated.to(dtype=x.dtype)


class SpanModel(nn.Module):
    """Multi-label nested-entity span model supporting RoPE Efficient GlobalPointer & legacy checkpoints."""

    def __init__(
        self,
        model_name: str | Path | None = None,
        config: AutoConfig | None = None,
        architecture: Architecture = "efficient_gp",
        use_rope: bool = True,
        inner_dim: int = INNER,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if model_name:
            self.encoder = AutoModel.from_pretrained(model_name)
        elif config is not None:
            self.encoder = AutoModel.from_config(config)
        else:
            raise ValueError("必须传入预训练模型或配置")
        if architecture not in ("efficient_gp", "legacy_gp"):
            raise ValueError(f"Unsupported architecture: {architecture}")

        self.architecture = architecture
        self.use_rope = bool(use_rope) if architecture == "efficient_gp" else False
        self.inner_dim = int(inner_dim)
        hidden_size = int(self.encoder.config.hidden_size)
        self.dropout = nn.Dropout(dropout)

        if architecture == "legacy_gp":
            self.projection = nn.Linear(hidden_size, len(TYPES) * self.inner_dim * 2)
        else:
            self.qk_proj = nn.Linear(hidden_size, self.inner_dim * 2)
            self.type_proj = nn.Linear(hidden_size, len(TYPES) * 2)
            self.rope = RotaryPositionEmbedding(self.inner_dim) if self.use_rope else None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        batch, length, _ = hidden.shape
        hidden_drop = self.dropout(hidden)

        if self.architecture == "legacy_gp":
            head = self.projection(hidden_drop).reshape(batch, length, len(TYPES), 2, self.inner_dim)
            starts, ends = head[..., 0, :], head[..., 1, :]
            logits = torch.einsum("blcd,bmcd->bclm", starts, ends) / math.sqrt(self.inner_dim)
        else:
            qk = self.qk_proj(hidden_drop)
            q, k = qk.split(self.inner_dim, dim=-1)
            if self.rope is not None:
                q = self.rope(q)
                k = self.rope(k)
            base_logits = torch.einsum("bld,bmd->blm", q, k) / math.sqrt(self.inner_dim)
            type_scores = self.type_proj(hidden_drop).reshape(batch, length, len(TYPES), 2)
            start_bias = type_scores[..., 0].permute(0, 2, 1).unsqueeze(-1)
            end_bias = type_scores[..., 1].permute(0, 2, 1).unsqueeze(-2)
            logits = base_logits.unsqueeze(1) + start_bias + end_bias

        valid_token = (offsets[..., 1] > offsets[..., 0]) & attention_mask.bool()
        valid = valid_token[:, None, :, None] & valid_token[:, None, None, :]
        triu = torch.ones(length, length, device=logits.device, dtype=torch.bool).triu()[None, None]
        valid = valid & triu
        mask_value = -1e4 if logits.dtype in (torch.float16, torch.bfloat16) else -1e9
        return logits.masked_fill(~valid, mask_value)


def span_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-bounded Multi-label Log-Sum-Exp (ZLPR) loss in float32 for AMP stability."""
    logits_f = logits.float()
    y = labels.bool()
    negative = logits_f.masked_fill(y, -1e9)
    positive = (-logits_f).masked_fill(~y, -1e9)
    zero = logits_f.new_zeros((*logits_f.shape[:2], 1))
    negative = torch.cat([negative.flatten(2), zero], dim=-1)
    positive = torch.cat([positive.flatten(2), zero], dim=-1)
    per_sample_class = torch.logsumexp(negative, -1) + torch.logsumexp(positive, -1)
    if class_weights is not None:
        weights = class_weights.to(device=per_sample_class.device, dtype=per_sample_class.dtype)
        per_sample_class = per_sample_class * weights.unsqueeze(0)
    return per_sample_class.mean()


def rdrop_loss(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Symmetric KL divergence across Bernoulli span logits for R-Drop regularization."""
    p = torch.sigmoid(logits_a.float()).clamp(1e-6, 1.0 - 1e-6)
    q = torch.sigmoid(logits_b.float()).clamp(1e-6, 1.0 - 1e-6)
    kl_pq = p * torch.log(p / q) + (1.0 - p) * torch.log((1.0 - p) / (1.0 - q))
    kl_qp = q * torch.log(q / p) + (1.0 - q) * torch.log((1.0 - q) / (1.0 - p))
    loss = 0.5 * (kl_pq + kl_qp)
    if valid_mask is not None:
        mask = valid_mask.to(dtype=loss.dtype)
        return (loss * mask).sum() / mask.sum().clamp_min(1.0)
    return loss.mean()


def _detect_architecture(state: dict[str, torch.Tensor], run_meta: dict | None = None) -> tuple[Architecture, bool, int]:
    if "projection.weight" in state:
        out_dim = int(state["projection.weight"].shape[0])
        inner_dim = max(1, out_dim // (len(TYPES) * 2))
        return "legacy_gp", False, inner_dim
    if "qk_proj.weight" in state:
        inner_dim = int(state["qk_proj.weight"].shape[0] // 2)
        use_rope = bool(run_meta.get("use_rope", True)) if run_meta else True
        return "efficient_gp", use_rope, inner_dim
    arch = (run_meta or {}).get("architecture", "legacy_gp")
    use_rope = bool((run_meta or {}).get("use_rope", arch == "efficient_gp"))
    inner_dim = int((run_meta or {}).get("inner_dim", INNER))
    return arch, use_rope, inner_dim


def load_model(path: str | Path, device: str | torch.device) -> SpanModel:
    root = Path(path)
    pt_path = root / "model.pt"
    sf_path = root / "model.safetensors"
    if not pt_path.exists() and not sf_path.exists():
        raise FileNotFoundError(f"未找到模型文件 {pt_path}，请先训练")

    if sf_path.exists() and not pt_path.exists():
        from safetensors.torch import load_file

        state = load_file(str(sf_path), device="cpu")
    else:
        state = torch.load(pt_path, map_location="cpu", weights_only=True)

    run_meta = None
    run_file = root / "run.json"
    if run_file.exists():
        try:
            run_meta = json.loads(run_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            run_meta = None

    architecture, use_rope, inner_dim = _detect_architecture(state, run_meta)
    config = AutoConfig.from_pretrained(root, local_files_only=True)
    model = SpanModel(
        config=config,
        architecture=architecture,
        use_rope=use_rope,
        inner_dim=inner_dim,
        dropout=0.0,
    )
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
