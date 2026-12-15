# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Coordinate Spatial Attention (CSA) and the P2/no-P5 building blocks of PC-YOLO11s.

Reimplementation, for our own architecture-comparison sweep, of:
    Z. Wang, Y. Su, F. Kang, L. Wang, Y. Lin, Q. Wu, H. Li, and Z. Cai,
    "PC-YOLO11s: A Lightweight and Effective Feature Extraction Method for
    Small Target Image Detection," Sensors, 25(2):348, 2025.
    https://doi.org/10.3390/s25020348

CSA chains two independently published attention mechanisms rather than
introducing a new primitive: SAM's channel-pooled spatial-attention gate
(Woo et al., CBAM, ECCV 2018 -- already implemented in this codebase as
``ultralytics.nn.modules.conv.SpatialAttention``), followed by a
Coordinate-Attention-style directional-pooling stage (Hou et al., CVPR 2021)
that uses max- rather than average-pooling along each spatial axis, per the
original paper's stated rationale: max-pooling is more sensitive to the
edge/texture activations of small, low-contrast targets and better
suppresses background noise than average-pooling does.

Per the original paper's own ablation (their Table 7), CSA is only added to
a C3k2 block's internal Bottleneck when that block is *not* using C3k
sub-blocks (``c3k=False``): adding it inside the deeper, C3k-based blocks
was found to hurt accuracy via redundant attention on already-abstract
features. ``C3k2_CSA`` mirrors that: it substitutes ``CSA_Bottleneck`` for
the plain ``Bottleneck`` only on the ``c3k=False`` path, and is otherwise
identical to the stock ``C3k2``.
"""

import torch
import torch.nn as nn

from .block import Bottleneck, C3k2, SPPF
from .conv import Conv, SpatialAttention

__all__ = ("CSA", "CSA_Bottleneck", "C3k2_CSA", "CSA_SPPF")


class CSA(nn.Module):
    """Coordinate Spatial Attention: a SAM spatial gate followed by max-pooled coordinate attention.

    Attributes:
        sam (SpatialAttention): Channel-pooled spatial-attention gate (SAM), applied first.
        pool_h (nn.AdaptiveMaxPool2d): Max-pools the gated feature map along the width axis.
        pool_w (nn.AdaptiveMaxPool2d): Max-pools the gated feature map along the height axis.
        conv1 (Conv): Shared 1x1 conv (+BN+act) reducing channels before the directional split.
        conv_h (nn.Conv2d): Restores channel count for the height-direction attention gate.
        conv_w (nn.Conv2d): Restores channel count for the width-direction attention gate.
    """

    def __init__(self, c1: int, reduction: int = 32, kernel_size: int = 7):
        """Initialize CSA.

        Args:
            c1 (int): Number of input/output channels (attention does not change channel count).
            reduction (int): Channel-reduction ratio for the coordinate-attention bottleneck.
            kernel_size (int): Kernel size for the SAM spatial-attention convolution (3 or 7).
        """
        super().__init__()
        self.sam = SpatialAttention(kernel_size)
        mip = max(8, c1 // reduction)
        self.pool_h = nn.AdaptiveMaxPool2d((None, 1))
        self.pool_w = nn.AdaptiveMaxPool2d((1, None))
        self.conv1 = Conv(c1, mip, 1, 1)
        self.conv_h = nn.Conv2d(mip, c1, 1, 1, 0)
        self.conv_w = nn.Conv2d(mip, c1, 1, 1, 0)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply SAM gating, then max-pooled coordinate attention, to the input tensor."""
        f = self.sam(x)
        _, _, h, w = f.shape
        x_h = self.pool_h(f)  # (n, c, h, 1)
        x_w = self.pool_w(f).permute(0, 1, 3, 2)  # (n, c, w, 1)
        y = self.conv1(torch.cat([x_h, x_w], dim=2))  # (n, mip, h+w, 1)
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)  # (n, mip, 1, w)
        a_h = self.act(self.conv_h(x_h))  # (n, c, h, 1)
        a_w = self.act(self.conv_w(x_w))  # (n, c, 1, w)
        return f * a_h * a_w


class CSA_Bottleneck(Bottleneck):
    """Standard bottleneck with a CSA stage applied after the residual addition."""

    def __init__(
        self, c1: int, c2: int, shortcut: bool = True, g: int = 1, k: tuple[int, int] = (3, 3), e: float = 0.5
    ):
        """Initialize CSA_Bottleneck (same signature as Bottleneck)."""
        super().__init__(c1, c2, shortcut, g, k, e)
        self.csa = CSA(c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the bottleneck, its optional shortcut, then CSA."""
        y = self.cv2(self.cv1(x))
        y = x + y if self.add else y
        return self.csa(y)


class C3k2_CSA(C3k2):
    """C3k2 with CSA_Bottleneck on the c3k=False path (CSA is skipped when c3k=True, per the source paper)."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        g: int = 1,
        shortcut: bool = True,
    ):
        """Initialize C3k2_CSA (same signature as C3k2, minus the PSABlock-attention option)."""
        super().__init__(c1, c2, n, c3k, e, False, g, shortcut)
        if not c3k:
            self.m = nn.ModuleList(CSA_Bottleneck(self.c, self.c, shortcut, g) for _ in range(n))


class CSA_SPPF(SPPF):
    """SPPF with CSA applied right after the first convolution, before the pooling cascade."""

    def __init__(self, c1: int, c2: int, k: int = 5, n: int = 3, shortcut: bool = False):
        """Initialize CSA_SPPF (same signature as SPPF)."""
        super().__init__(c1, c2, k, n, shortcut)
        self.csa = CSA(c1 // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply CSA-gated first conv, then the cascaded max-pooling SPPF pipeline."""
        y = [self.csa(self.cv1(x))]
        y.extend(self.m(y[-1]) for _ in range(self.n))
        out = self.cv2(torch.cat(y, 1))
        return out + x if self.add else out
