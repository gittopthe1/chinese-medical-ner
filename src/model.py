"""Span classifier: independent type/start/end scores retain nested entities."""
import math
import torch
from torch import nn
from transformers import AutoConfig, AutoModel
from .data import TYPES

INNER = 64


class SpanModel(nn.Module):
    def __init__(self, model_name=None, config=None):
        super().__init__()
        if model_name:
            self.encoder = AutoModel.from_pretrained(model_name)
        elif config is not None:
            self.encoder = AutoModel.from_config(config)
        else:
            raise ValueError("必须传入预训练模型或配置")
        self.projection = nn.Linear(self.encoder.config.hidden_size, len(TYPES) * INNER * 2)

    def forward(self, input_ids, attention_mask, offsets):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        batch, length, _ = hidden.shape
        head = self.projection(hidden).reshape(batch, length, len(TYPES), 2, INNER)
        starts, ends = head[..., 0, :], head[..., 1, :]
        logits = torch.einsum("blcd,bmcd->bclm", starts, ends) / math.sqrt(INNER)
        valid_token = (offsets[..., 1] > offsets[..., 0]) & attention_mask.bool()
        valid = valid_token[:, None, :, None] & valid_token[:, None, None, :]
        valid = valid & torch.ones(length, length, device=logits.device, dtype=torch.bool).triu()[None, None]
        return logits.masked_fill(~valid, -1e12)


def span_loss(logits, labels):
    # Multilabel log-sum-exp loss, balanced across all valid negative spans.
    y = labels.bool()
    negative = logits.masked_fill(y, -1e12)
    positive = (-logits).masked_fill(~y, -1e12)
    zero = logits.new_zeros((*logits.shape[:2], 1))
    negative = torch.cat([negative.flatten(2), zero], dim=-1)
    positive = torch.cat([positive.flatten(2), zero], dim=-1)
    return (torch.logsumexp(negative, -1) + torch.logsumexp(positive, -1)).mean()


def load_model(path, device):
    from pathlib import Path
    path = Path(path)
    if not (path / "model.pt").exists():
        raise FileNotFoundError(f"未找到模型文件 {path / 'model.pt'}，请先训练")
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    model = SpanModel(config=config)
    state = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()

