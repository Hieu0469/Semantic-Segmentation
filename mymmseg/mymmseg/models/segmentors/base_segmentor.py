"""Abstract base class for all segmentors (full models)."""

from abc import abstractmethod
from typing import Dict, List, Optional, Tuple
from ...utils.base_module import BaseModule


import torch


class BaseSegmentor(BaseModule):
    """Abstract base class for segmentation models."""

    def __init__(self, init_cfg: Optional[dict] = None):
        super().__init__(init_cfg)

    # ── Must-implement API ────────────────────────────────────────────────────

    @abstractmethod
    def encode_decode(
        self,
        img: torch.Tensor,
        img_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Run backbone + decode head.

        Args:
            img:      (B, 3, H, W)
            img_size: Target size for upsample; None = no upsample.

        Returns:
            Logit map (B, num_classes, h, w).
        """
        ...

    @abstractmethod
    def forward_train(
        self,
        img: torch.Tensor,
        gt_semantic_seg: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Training forward.

        Returns:
            Dict of named losses, e.g. {'loss_seg': tensor}.
        """
        ...

    @abstractmethod
    def forward_test(
        self,
        img: torch.Tensor,
    ) -> torch.Tensor:
        """Inference forward.

        Returns:
            Logit map (B, num_classes, H, W) — full image resolution.
        """
        ...

    # ── Shared helpers ────────────────────────────────────────────────────────

    def extract_feat(self, img: torch.Tensor) -> List[torch.Tensor]:
        """Run the backbone only. Subclasses override if a neck is present."""
        return self.backbone(img)

    # ── Unified forward ───────────────────────────────────────────────────────

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self.encode_decode(img, img_size=(img.shape[2], img.shape[3]))