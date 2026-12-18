"""EfficientViT backbone — bọc efficientvit.models.efficientvit.backbone cho mymmseg.

    backbone=dict(type='EfficientViT', variant='l2', pretrained='/path/l2.pt')

Output là tuple feature, đánh index giống ResNet:

    index   stage    stride   b0    b1    b2    b3 / l0 / l1 / l2   l3
    0       stage1   4        16    32    48    64                  128
    1       stage2   8        32    64    96    128                 256
    2       stage3   16       64    128   192   256                 512
    3       stage4   32       128   256   384   512                 1024
"""

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ...utils.registry import BACKBONES

VARIANTS = ("b0", "b1", "b2", "b3", "l0", "l1", "l2", "l3")


def load_efficientvit_weights(path: str, prefix: str) -> Dict[str, torch.Tensor]:
    """Lấy phần trọng số có `prefix` ('backbone.' hoặc 'head.') từ checkpoint EfficientViT.

    Hỗ trợ state_dict, {'state_dict': ...} và file .pt chứa cả model.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, nn.Module):
        ckpt = ckpt.state_dict()
    ckpt = ckpt.get("state_dict", ckpt)
    weights = {k[len(prefix):]: v for k, v in ckpt.items() if k.startswith(prefix)}
    if not weights:
        raise KeyError(f"Không tìm thấy key nào bắt đầu bằng '{prefix}' trong {path}")
    return weights


@BACKBONES.register_module()
class EfficientViT(nn.Module):
    """EfficientViT backbone.

    Args:
        variant:     Một trong VARIANTS.
        out_indices: Các stage trả về (xem bảng ở đầu file).
        pretrained:  Path checkpoint EfficientViT (cls hoặc seg), None = random init.
    """

    def __init__(
        self,
        variant: str = "l2",
        out_indices: Sequence[int] = (0, 1, 2, 3),
        pretrained: Optional[str] = None,
    ):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant '{variant}' không hợp lệ. Chọn trong: {VARIANTS}")

        # Import tại đây để mymmseg vẫn dùng được khi không có package efficientvit
        from efficientvit.models.efficientvit import backbone as zoo
        from efficientvit.models.nn.norm import set_norm_eps

        self.out_indices = tuple(out_indices)
        self.net = getattr(zoo, f"efficientvit_backbone_{variant}")()
        # cùng eps với seg_model_zoo: b* = 1e-5, l* = 1e-7
        set_norm_eps(self.net, 1e-5 if variant.startswith("b") else 1e-7)
        # width_list[0] là stem (stage0)
        self.out_channels = [self.net.width_list[i + 1] for i in self.out_indices]

        if pretrained:
            self.net.load_state_dict(load_efficientvit_weights(pretrained, "backbone."))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        feats = self.net(x)
        return tuple(feats[f"stage{i + 1}"] for i in self.out_indices)
