"""
distill.py — Knowledge distillation cho SegmentationModule.

Cách dùng trong CFG:

    teacher = my_teacher_model            # nn.Module (smp / mymmseg / efficientvit ...), hoặc None
    kd_cfg  = dict(
        teacher_ckpt = "/path/teacher.pt",   # tuỳ chọn, xem build_teacher()
        losses = [
            dict(type="PixelKL", weight=1.0, temperature=2.0),
            # dict(type="CWD", weight=3.0, temperature=4.0),
        ],
    )

KD được bật khi build_teacher(cfg) trả về teacher (khác None).
"""

import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_KD_LOSSES = [dict(type="PixelKL", weight=1.0, temperature=2.0)]


# ─────────────────────────────────────────────────────────────────────────────
# Teacher
# ─────────────────────────────────────────────────────────────────────────────
def _clean_state_dict(sd: Dict) -> Dict:
    """Bỏ prefix của Lightning ('model.') hoặc DDP ('module.')."""
    if any(k.startswith("model.") for k in sd):
        sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
    return {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items()}


def build_teacher(cfg) -> Optional[nn.Module]:
    """Trả về teacher đã freeze + eval, hoặc None nếu không dùng KD.

    - cfg.teacher       : nn.Module (kiến trúc teacher), tuỳ chọn.
    - cfg.kd_cfg['teacher_ckpt'] : đường dẫn file, tuỳ chọn. Hỗ trợ:
        * file .pt chứa cả model (torch.save(model, ...), như project này đang lưu)
          -> dùng luôn model đó, không cần cfg.teacher.
        * state_dict, hoặc Lightning .ckpt (có 'state_dict')
          -> nạp vào cfg.teacher (bắt buộc phải có cfg.teacher).
    """
    teacher = getattr(cfg, "teacher", None)
    kd_cfg = getattr(cfg, "kd_cfg", None) or {}
    path = kd_cfg.get("teacher_ckpt")

    if path:
        print(f"[KD] Loading teacher from: {path}")
        obj = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(obj, nn.Module):
            teacher = obj
        else:
            if teacher is None:
                raise ValueError(
                    "teacher_ckpt là state_dict/.ckpt nên cần gán cfg.teacher = <nn.Module> "
                    "(kiến trúc teacher) để nạp trọng số vào.")
            sd = _clean_state_dict(obj.get("state_dict", obj))
            missing, unexpected = teacher.load_state_dict(sd, strict=False)
            if missing or unexpected:
                warnings.warn(f"[KD] teacher load_state_dict: {len(missing)} missing, "
                              f"{len(unexpected)} unexpected keys. missing[:5]={missing[:5]}")
            else:
                print("[KD] Teacher: all keys matched.")

    if teacher is None:
        return None
    if not path:
        warnings.warn("[KD] Không có teacher_ckpt: teacher dùng trọng số hiện tại của cfg.teacher. "
                      "Teacher cần được train trước thì KD mới có tác dụng.")

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


# ─────────────────────────────────────────────────────────────────────────────
# Distillation losses:  forward(student_logits, teacher_logits, masks) -> scalar
# ─────────────────────────────────────────────────────────────────────────────
def _downscale(s, t, masks, scale: float):
    """Giảm độ phân giải trước khi tính KD để tiết kiệm VRAM (scale < 1)."""
    if scale == 1.0:
        return s, t, masks
    s = F.interpolate(s, scale_factor=scale, mode="bilinear", align_corners=False)
    t = F.interpolate(t, scale_factor=scale, mode="bilinear", align_corners=False)
    if masks is not None:
        masks = F.interpolate(masks[:, None].float(), size=s.shape[-2:], mode="nearest")[:, 0].long()
    return s, t, masks


class PixelKL(nn.Module):
    """KL(teacher || student) tại từng pixel (logit distillation, Hinton et al.).

    Bỏ qua pixel có nhãn ignore_index. Nhân T^2 để giữ độ lớn gradient.
    """

    def __init__(self, temperature: float = 2.0, ignore_index: int = 255, scale: float = 1.0):
        super().__init__()
        self.T, self.ignore_index, self.scale = temperature, ignore_index, scale

    def forward(self, s_logits, t_logits, masks):
        s_logits, t_logits, masks = _downscale(s_logits, t_logits, masks, self.scale)
        T = self.T
        s = F.log_softmax(s_logits.float() / T, dim=1)
        t = F.softmax(t_logits.float() / T, dim=1)
        kl = F.kl_div(s, t, reduction="none").sum(dim=1)            # (B, H, W)
        valid = masks != self.ignore_index
        if not valid.any():
            return s_logits.sum() * 0.0
        return kl[valid].mean() * (T * T)


class CWD(nn.Module):
    """Channel-wise distillation (Shu et al., ICCV 2021).

    Với mỗi kênh (lớp), softmax theo không gian rồi KL(teacher || student).
    Paper dùng temperature=4, weight=3.
    """

    def __init__(self, temperature: float = 4.0, ignore_index: int = 255, scale: float = 1.0):
        super().__init__()
        self.T, self.scale = temperature, scale

    def forward(self, s_logits, t_logits, masks=None):
        s_logits, t_logits, _ = _downscale(s_logits, t_logits, None, self.scale)
        N, C = s_logits.shape[:2]
        T = self.T
        s = F.log_softmax(s_logits.float().reshape(N * C, -1) / T, dim=1)
        t = F.softmax(t_logits.float().reshape(N * C, -1) / T, dim=1)
        return F.kl_div(s, t, reduction="sum") * (T * T) / (N * C)


_KD_REGISTRY = {
    "PixelKL": PixelKL,   # kw: temperature, scale
    "CWD":     CWD,       # kw: temperature, scale
}


class DistillLoss(nn.Module):
    """Tổng có trọng số của các KD loss. forward trả về (total, {name: giá trị})."""

    def __init__(self, names: List[str], weights: List[float], losses: List[nn.Module]):
        super().__init__()
        self.names, self.weights = names, weights
        self.losses = nn.ModuleList(losses)

    def forward(self, s_logits, t_logits, masks) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        total, parts = 0.0, {}
        for name, w, fn in zip(self.names, self.weights, self.losses):
            v = fn(s_logits, t_logits, masks)
            parts[name] = v.detach()
            total = total + w * v
        return total, parts


def build_kd_loss(kd_losses: Sequence[Dict], ignore_index: int = 255) -> DistillLoss:
    if isinstance(kd_losses, dict):
        kd_losses = [kd_losses]
    names, weights, losses = [], [], []
    for item in kd_losses:
        item = dict(item)
        name = item.pop("type")
        weight = float(item.pop("weight", 1.0))
        if name not in _KD_REGISTRY:
            raise KeyError(f"KD loss '{name}' không hợp lệ. Hỗ trợ: {sorted(_KD_REGISTRY)}")
        losses.append(_KD_REGISTRY[name](ignore_index=ignore_index, **item))
        names.append(name)
        weights.append(weight)
    return DistillLoss(names, weights, losses)