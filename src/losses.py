"""
losses.py — Xây dựng hàm loss từ config (cfg.loss_cfg).

Ví dụ trong CFG:

    loss_cfg = [
        dict(type='CrossEntropy', weight=1.0),
        dict(type='Dice',         weight=0.5),
    ]

Mỗi phần tử là một dict gồm:
    type   : tên loss (xem _REGISTRY bên dưới)
    weight : hệ số nhân của loss này trong tổng (mặc định 1.0)
    ...    : các tham số riêng của loss đó (gamma, thresh, ...)

Loss cuối cùng = sum(weight_i * loss_i(logits, masks)).
"""

from typing import Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from segmentation_models_pytorch.losses import (
    DiceLoss, FocalLoss, LovaszLoss, TverskyLoss,
)

# Loss mặc định, giống hệt cách tính cũ của SegmentationModule (CE + 0.5 * Dice).
DEFAULT_LOSS_CFG = [
    dict(type="CrossEntropy", weight=1.0),
    dict(type="Dice", weight=0.5),
]


class OHEMCrossEntropy(nn.Module):
    """CrossEntropy chỉ tính trên các pixel "khó" (xác suất đúng thấp).

    Giữ pixel có p(gt) < thresh, và luôn giữ ít nhất `min_kept` pixel khó nhất.
    """

    def __init__(self, ignore_index: int = 255, thresh: float = 0.7,
                 min_kept: int = 100000, weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.ignore_index = ignore_index
        self.thresh = thresh
        self.min_kept = min_kept
        self.register_buffer("weight", weight)

    def forward(self, logits, target):
        target = target.long()
        pixel_loss = F.cross_entropy(
            logits, target, weight=self.weight,
            ignore_index=self.ignore_index, reduction="none",
        )                                                   # (B, H, W)
        valid = target != self.ignore_index
        if not valid.any():
            return logits.sum() * 0.0

        with torch.no_grad():
            prob = F.softmax(logits.float(), dim=1)
            safe_t = target.clone()
            safe_t[~valid] = 0
            gt_prob = prob.gather(1, safe_t.unsqueeze(1)).squeeze(1)   # (B, H, W)
            sorted_prob, _ = gt_prob[valid].sort()
            k = min(self.min_kept, sorted_prob.numel() - 1)
            thr = torch.clamp(sorted_prob[k], min=self.thresh)
            keep = valid & (gt_prob <= thr)

        return pixel_loss[keep].mean()


def _build_cross_entropy(ignore_index, class_weights, class_weights_override=None, **kw):
    cw = class_weights_override if class_weights_override is not None else class_weights
    cw = torch.tensor(cw, dtype=torch.float) if cw is not None else None
    return nn.CrossEntropyLoss(weight=cw, ignore_index=ignore_index, **kw)


def _build_ohem(ignore_index, class_weights, class_weights_override=None, **kw):
    cw = class_weights_override if class_weights_override is not None else class_weights
    cw = torch.tensor(cw, dtype=torch.float) if cw is not None else None
    return OHEMCrossEntropy(ignore_index=ignore_index, weight=cw, **kw)


def _smp(cls):
    def _builder(ignore_index, class_weights, **kw):
        return cls(mode="multiclass", ignore_index=ignore_index, **kw)
    return _builder


# Thêm loss mới: viết một builder(ignore_index, class_weights, **kw) -> nn.Module rồi đăng ký ở đây.
_REGISTRY = {
    "CrossEntropy":     _build_cross_entropy,   # kw: class_weights_override, label_smoothing
    "OHEMCrossEntropy": _build_ohem,            # kw: thresh, min_kept, class_weights_override
    "Dice":             _smp(DiceLoss),         # kw: smooth, log_loss, ...
    "Focal":            _smp(FocalLoss),        # kw: gamma, alpha, ...
    "Lovasz":           _smp(LovaszLoss),       # kw: per_image
    "Tversky":          _smp(TverskyLoss),      # kw: alpha, beta, gamma
}


class CombinedLoss(nn.Module):
    """Tổng có trọng số của nhiều loss: sum(weight_i * loss_i)."""

    def __init__(self, names: List[str], weights: List[float], losses: List[nn.Module]):
        super().__init__()
        self.names = names
        self.weights = weights
        self.losses = nn.ModuleList(losses)

    def forward(self, logits, target):
        total = 0.0
        for w, fn in zip(self.weights, self.losses):
            total = total + w * fn(logits, target)
        return total

    def extra_repr(self):
        return ", ".join(f"{w}*{n}" for w, n in zip(self.weights, self.names))


def build_loss(
    loss_cfg: Union[Dict, Sequence[Dict]],
    ignore_index: int = 255,
    class_weights: Optional[Sequence[float]] = None,
) -> CombinedLoss:
    """Tạo CombinedLoss từ dict hoặc list[dict]."""
    if isinstance(loss_cfg, dict):
        loss_cfg = [loss_cfg]

    names, weights, losses = [], [], []
    for item in loss_cfg:
        item = dict(item)                       # không sửa cfg gốc
        name = item.pop("type")
        weight = float(item.pop("weight", 1.0))
        if name not in _REGISTRY:
            raise KeyError(f"Loss '{name}' không hợp lệ. Hỗ trợ: {sorted(_REGISTRY)}")
        losses.append(_REGISTRY[name](ignore_index, class_weights, **item))
        names.append(name)
        weights.append(weight)
    return CombinedLoss(names, weights, losses)
