"""
Paper-faithful CCP-YOLO modules.

Reference:
    L. Xiao, P. Li, C. Wang, H. Zheng, and Y. Xu, "CCP-YOLO: An Improved YOLOv11n
    Algorithm for Steel Surface Defect Detection," Sensors, vol. 26, no. 15, p. 4920,
    2026, doi: 10.3390/s26154920.

ccp.py holds an earlier version that departs from the paper (DRB kernels of size 1-3
without dilation, PSWCA looped three times, no C3k mode, ...). It is kept unchanged because
trained checkpoints reference its classes by name; use the modules below for new runs.

Choices the paper leaves open:
    - PSWCA (Eq. 19) does not mention normalization or activation. Each step here is
      Conv -> BN -> ReLU, with one BN per dilation rate and the kernel theta shared.
    - IAFM's "adaptive alignment" is the optional 1x1 Conv of Fig. 6, mapping X0 to X1's
      channel count, used only when the two differ.
    - Two MSD units inside each C3k_MSD, as in YOLO11's C3k.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import C2f
from .conv import Conv

__all__ = ("DRB", "MSD", "C3k_MSD", "C3k2_MSDRep", "PSWCA_Seq", "IAFM_SE")


class DRB(nn.Module):
    """Dilated Reparameterization Block: parallel depthwise Conv-BN branches, fusable into one K x K conv."""

    BRANCHES = {  # K: ((kernel, dilation), ...), Section 3.1
        5: ((5, 1), (3, 1), (3, 2)),
        7: ((7, 1), (5, 1), (3, 2), (3, 3)),
    }

    def __init__(self, c: int, k: int):
        """Initialize a DRB with c channels and target kernel size k (5 or 7)."""
        super().__init__()
        self.c, self.k = c, k
        self.branches = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(c, c, ki, padding=d * (ki - 1) // 2, dilation=d, groups=c, bias=False),
                nn.BatchNorm2d(c),
            )
            for ki, d in self.BRANCHES[k]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Sum the branches, or apply the single equivalent conv once fused."""
        if hasattr(self, "conv"):
            return self.conv(x)
        return sum(b(x) for b in self.branches)

    @torch.no_grad()
    def fuse(self):
        """Merge all branches into one depthwise K x K conv (idempotent)."""
        if hasattr(self, "conv"):
            return
        ref = self.branches[0][0].weight
        kernel = torch.zeros(self.c, 1, self.k, self.k, device=ref.device, dtype=ref.dtype)
        bias = torch.zeros(self.c, device=ref.device, dtype=ref.dtype)
        for conv, bn in self.branches:
            ki, d = conv.kernel_size[0], conv.dilation[0]
            gain = bn.weight / (bn.running_var + bn.eps).sqrt()
            span = d * (ki - 1) + 1
            p = (self.k - span) // 2
            kernel[:, :, p : p + span : d, p : p + span : d] += conv.weight * gain.view(-1, 1, 1, 1)
            bias += bn.bias - bn.running_mean * gain
        fused = nn.Conv2d(self.c, self.c, self.k, padding=self.k // 2, groups=self.c, bias=True)
        fused = fused.to(device=ref.device, dtype=ref.dtype).requires_grad_(False)
        fused.weight.copy_(kernel)
        fused.bias.copy_(bias)
        self.conv = fused
        del self.branches


class MSD(nn.Module):
    """Multi-Scale Dilated unit (Fig. 4): 3x3 reduction, {3x3, DRB5, DRB7} branches, 1x1 fusion, residual."""

    def __init__(self, c: int):
        """Initialize an MSD unit preserving c channels."""
        super().__init__()
        h = c // 2
        self.reduce = nn.Conv2d(c, h, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(h)
        self.branch3 = nn.Conv2d(h, c, 3, padding=1, bias=False)
        self.branch5 = DRB(h, 5)
        self.branch7 = DRB(h, 7)
        self.bn2 = nn.BatchNorm2d(c + 2 * h)
        self.project = nn.Conv2d(c + 2 * h, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the multi-scale branches with a residual connection."""
        y = F.relu(self.bn1(self.reduce(x)))
        y = torch.cat((self.branch3(y), self.branch5(y), self.branch7(y)), 1)
        return x + self.project(self.bn2(y))


class C3k_MSD(nn.Module):
    """C3k with MSD units (Fig. 3, bottom)."""

    def __init__(self, c1: int, c2: int, n: int = 2, e: float = 0.5):
        """Initialize with n cascaded MSD units on one of the two projected sub-branches."""
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(*(MSD(c_) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Concatenate the MSD path with the bypass path."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3k2_MSDRep(C2f):
    """C3k2_MSD (Fig. 3): C3k2 with MSD units (c3k=False) or C3k_MSD blocks (c3k=True)."""

    def __init__(self, c1: int, c2: int, n: int = 1, c3k: bool = False, e: float = 0.5):
        """Initialize with the same leading arguments as C3k2."""
        super().__init__(c1, c2, n, True, 1, e)
        self.m = nn.ModuleList(C3k_MSD(self.c, self.c) if c3k else MSD(self.c) for _ in range(n))


class PSWCA_Seq(nn.Module):
    """PSWCA (Fig. 7, Eq. 19): one shared 3x3 kernel applied in sequence at dilations 1, 3, 5."""

    dilations = (1, 3, 5)

    def __init__(self, c1: int, c2: int):
        """Initialize with a C -> C/2 reduction and a 1x1 output projection."""
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1)
        self.shared = nn.Conv2d(c_, c_, 3, padding=1, bias=False)  # theta
        self.bns = nn.ModuleList(nn.BatchNorm2d(c_) for _ in self.dilations)
        self.cv2 = Conv(c_ * (len(self.dilations) + 1), c2, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Concatenate y0..y3 and project."""
        y = [self.cv1(x)]
        for d, bn in zip(self.dilations, self.bns):
            # Calling the module (rather than F.conv2d) lets FLOPs counters see every application.
            self.shared.dilation = self.shared.padding = (d, d)
            y.append(F.relu(bn(self.shared(y[-1]))))
        return self.cv2(torch.cat(y, 1))


class IAFM_SE(nn.Module):
    """IAFM (Fig. 6, Eqs. 13-18): SE weights on the concatenation, then cross-branch residual fusion.

    Outputs 2 * c1 channels, c1 being the channel count of the second input.
    """

    def __init__(self, c0: int, c1: int, r: int = 16):
        """Initialize for inputs with c0 and c1 channels and SE reduction r."""
        super().__init__()
        self.align = Conv(c0, c1, 1, 1) if c0 != c1 else nn.Identity()
        self.fc1 = nn.Conv2d(2 * c1, max(2 * c1 // r, 1), 1)
        self.fc2 = nn.Conv2d(max(2 * c1 // r, 1), 2 * c1, 1)

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """Fuse two same-resolution feature maps."""
        x0, x1 = self.align(x[0]), x[1]
        z = torch.cat((x0, x1), 1).mean((2, 3), keepdim=True)
        w0, w1 = self.fc2(F.relu(self.fc1(z))).sigmoid().chunk(2, 1)
        return torch.cat((x0 + x1 * w1, x1 + x0 * w0), 1)
