"""
GL_PSWCA: single-pass, dilated-conv variant of PSWCA (see ccp.py), used by the
GLCCP architecture in place of CCP's recursive weight-shared PSWCA.

GLMultiScaleDilatedModule / C3k2_GLMSD below apply the same single-pass,
single-dilation reformulation to C3k2_MSD's MultiScaleDilatedModule (see
ccp.py): C3k2_MSD's three parallel branches (one dense 3x3, and two
depthwise dilated-reparameterization blocks) are replaced by GL_PSWCA's own
blue/yellow/green/orange topology -- one dilated 3x3 conv instead of three
parallel multi-branch paths -- carried over from the P5 bottleneck into the
backbone's repeated block.

PSWCA reference:
    L. Xiao, P. Li, C. Wang, H. Zheng, and Y. Xu, "CCP-YOLO: An Improved YOLOv11n
    Algorithm for Steel Surface Defect Detection," Sensors, vol. 26, no. 15, p. 4920,
    2026, doi: 10.3390/s26154920.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv

class ConvBNAct(nn.Module):
    """Bloc utilitaire : Conv2d + BatchNorm2d + Activation"""
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1, act_layer=nn.SiLU):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, 
            out_channels, 
            kernel_size=kernel_size, 
            stride=stride, 
            padding=padding, 
            dilation=dilation, 
            bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = act_layer() if act_layer is not None else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class HS_Conv_BN(nn.Module):
    """Sous-bloc composé de : Hardswish (HS) -> Conv 1x1 -> BatchNorm"""
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        # Functional (non in-place) Hardswish: Ultralytics' initialize_weights forces
        # inplace=True on nn.Hardswish modules, which corrupts tensors reused elsewhere
        # (e.g. `blue` and `green` in GL_PSWCA are also consumed by other branches).
        return self.bn(self.conv(F.hardswish(x, inplace=False)))


class GL_PSWCA(nn.Module):
    """Parse-model compatible progressive shared-weight context block.

    Ultralytics calls custom modules with the signature ``(c1, c2, *args, **kwargs)``;
    this class previously only accepted a single ``channels`` argument, which caused the
    YAML loader to pass extra positional arguments and crash during model build.
    """

    def __init__(self, c1: int, c2: int = None, k: int = 5, *args, **kwargs):
        super().__init__()

        # Keep compatibility with both legacy direct use and Ultralytics YAML parsing.
        c2 = c1 if c2 is None else c2
        c_mid = c2 // 2

        # 1. Conv 1x1 d'entrée : C -> c/2
        self.in_proj = nn.Conv2d(c1, c_mid, kernel_size=1, stride=1, padding=0, bias=False)

        # 2. Bloc vertical gauche : BN -> ReLU -> Conv 1x1 -> BN
        self.left_block = nn.Sequential(
            nn.BatchNorm2d(c_mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_mid, c_mid, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(c_mid)
        )

        # 3. D-3 Conv 3x3 (Dilatation = 3, Padding = 3 pour conserver la taille H x W)
        self.d3_conv = nn.Conv2d(c_mid, c_mid, kernel_size=3, stride=1, padding=3, dilation=3, bias=False)

        # 4. Bloc HS -> Conv 1x1 -> BN sur la branche bleue
        self.branch_blue = HS_Conv_BN(c_mid)

        # 5. Bloc HS -> Conv 1x1 -> BN sur la branche verte (donne la feature orange)
        self.branch_green = HS_Conv_BN(c_mid)

        # 6. Projection finale : Concat (2C) -> C
        self.out_proj = nn.Conv2d(c_mid * 4, c2, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x):
        # Entrée : (B, C, H, W)

        # Tenseur bleu (c/2)
        blue = self.in_proj(x)

        # Tenseur jaune (c/2)
        yellow = self.left_block(blue)

        # Tenseur vert (c/2)
        green = self.d3_conv(yellow)

        # Branche bleue transformée (c/2)
        blue_trans = self.branch_blue(blue)

        # Tenseur orange (c/2)
        orange = self.branch_green(green)

        # Concaténation des 4 features (c/2 * 4 = 2c)
        concat_feat = torch.cat([blue_trans, yellow, green, orange], dim=1)

        # Projection de sortie vers C canaux
        out = self.out_proj(concat_feat)

        return out


class GLMultiScaleDilatedModule(nn.Module):
    """Single-pass, single-dilation replacement for ccp.py's MultiScaleDilatedModule.

    Reuses GL_PSWCA's own blue/yellow/green/orange topology (in_proj -> left_block ->
    one dilated 3x3 conv -> branch_blue/branch_green side projections -> concat -> out_proj),
    channel-preserving (c -> c, with a residual add) instead of GL_PSWCA's c1 -> c2, since
    this replaces MultiScaleDilatedModule inside C3k2_GLMSD's repeated stack rather than a
    single P5 bottleneck module.
    """

    def __init__(self, channels: int, dilation: int = 2):
        """Initialize with `channels` in/out and a single dilation rate for d_conv."""
        super().__init__()
        c_mid = channels // 2

        self.in_proj = nn.Conv2d(channels, c_mid, kernel_size=1, stride=1, padding=0, bias=False)
        self.left_block = nn.Sequential(
            nn.BatchNorm2d(c_mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_mid, c_mid, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(c_mid),
        )
        self.d_conv = nn.Conv2d(
            c_mid, c_mid, kernel_size=3, stride=1, padding=dilation, dilation=dilation, bias=False
        )
        self.branch_blue = HS_Conv_BN(c_mid)
        self.branch_green = HS_Conv_BN(c_mid)
        self.out_proj = nn.Conv2d(c_mid * 4, channels, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass, residual add at the end (like MultiScaleDilatedModule)."""
        blue = self.in_proj(x)
        yellow = self.left_block(blue)
        green = self.d_conv(yellow)
        blue_trans = self.branch_blue(blue)
        orange = self.branch_green(green)
        out = self.out_proj(torch.cat([blue_trans, yellow, green, orange], dim=1))
        return x + out


class C3k2_GLMSD(nn.Module):
    """C3k2_MSD with GLMultiScaleDilatedModule in place of MultiScaleDilatedModule.

    Same CSP wrapper as C3k2_MSD (two separate 1x1 projections, concat of the processed
    and skip branches, 1x1 fusion) -- only the repeated inner block changes.
    """

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, e: float = 0.5, dilation: int = 2):
        """Initialize C3k2_GLMSD (same signature as C3k2_MSD, plus `dilation`)."""
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(*[GLMultiScaleDilatedModule(c_, dilation=dilation) for _ in range(n)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass, identical structure to C3k2_MSD.forward."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))