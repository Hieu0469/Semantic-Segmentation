"""SegHead gốc của EfficientViT, bọc lại theo interface decode head của mymmseg."""

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ...utils.registry import DECODE_HEADS
from ..backbones.efficientvit import load_efficientvit_weights


@DECODE_HEADS.register_module()
class EfficientViTSegHead(nn.Module):
    """Fuse nhiều stage (1x1 conv + upsample + cộng) → các MBConv/FusedMBConv → phân loại.

    Args:
        in_channels:  Số channel của từng feature, cùng thứ tự với in_index.
        in_index:     Index feature của backbone. Giữ thứ tự (3, 2, 1) để khớp
                      trọng số pretrained.
        in_strides:   Stride của từng feature, cùng thứ tự với in_index.
        channels:     head_width của SegHead.
        depth:        head_depth của SegHead.
        expand_ratio, middle_op, final_expand, act_func: như SegHead
                      (giá trị từng variant: efficientvit/models/efficientvit/seg.py).
        norm_eps:     1e-5 cho b*, 1e-7 cho l*.
        pretrained:   Path checkpoint EfficientViT-Seg, None = random init.
    """

    def __init__(
        self,
        in_channels: Sequence[int] = (512, 256, 128),
        in_index: Sequence[int] = (3, 2, 1),
        in_strides: Sequence[int] = (32, 16, 8),
        channels: int = 256,
        depth: int = 5,
        expand_ratio: float = 1,
        middle_op: str = "fmbconv",
        final_expand: Optional[float] = None,
        act_func: str = "relu6",
        dropout_ratio: float = 0.0,
        num_classes: int = 19,
        norm_eps: float = 1e-7,
        pretrained: Optional[str] = None,
    ):
        super().__init__()
        if not len(in_channels) == len(in_index) == len(in_strides):
            raise ValueError("in_channels, in_index và in_strides phải có cùng độ dài")

        from efficientvit.models.efficientvit.seg import SegHead
        from efficientvit.models.nn.norm import set_norm_eps

        self.in_index = tuple(in_index)
        self.num_classes = num_classes
        self.head = SegHead(
            fid_list=[f"feat{i}" for i in self.in_index],
            in_channel_list=list(in_channels),
            stride_list=list(in_strides),
            head_stride=min(in_strides),
            head_width=channels,
            head_depth=depth,
            expand_ratio=expand_ratio,
            middle_op=middle_op,
            final_expand=final_expand,
            n_classes=num_classes,
            dropout=dropout_ratio,
            act_func=act_func,
        )
        set_norm_eps(self.head, norm_eps)

        if pretrained:
            self.head.load_state_dict(load_efficientvit_weights(pretrained, "head."))

    @property
    def cls_seg(self) -> nn.Module:
        """Lớp phân loại cuối — src/prune.py dùng tên này để không prune nó."""
        return self.head.output_ops

    def forward(
        self,
        inputs: List[torch.Tensor],
        img_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        # Giống BaseDecodeHead: trả logits ở độ phân giải của head, caller tự upsample
        return self.head({f"feat{i}": inputs[i] for i in self.in_index})["segout"]
