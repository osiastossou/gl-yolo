"""Soft-SPPF: SPPF with a smooth, temperature-controlled generalization of max-pooling.

A drop-in replacement for SPPF at the P5/32 bottleneck. See the class
docstrings for the mathematical argument.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv

__all__ = ("LogSumExpPool2d", "SoftSPPF")


class LogSumExpPool2d(nn.Module):
    """Smooth pooling operator that recovers exact max-pooling as a limit.

    For a window of values x_1..x_m, this computes

        LSE_tau(x) = tau * log( mean_i exp((x_i - m) / tau) ) + m,

    where m = max_i x_i is subtracted first purely for numerical stability
    (the standard log-sum-exp trick; it does not change the value). As
    tau -> 0+, LSE_tau(x) -> max_i x_i exactly: this is a strict
    generalization of max-pooling, not an ad hoc alternative to it.

    Unlike max-pooling, whose gradient is exactly zero at every position
    that is not its window's arg-max (d max(x)/d x_i = 1[i = argmax]), this
    operator's gradient is the softmax of x/tau and is strictly positive at
    every position in the window for any finite tau. A signal that is not
    locally dominant is down-weighted, not discarded outright.

    Caveat (documented, not hidden): unlike max, LSE_tau is not exactly
    associative over overlapping windows, so cascading this operator n
    times with kernel k is only an approximation (good for small tau) of a
    single LSE_tau with window 1 + n*(k - 1) -- the identity SPPF relies on
    for MaxPool2d does not carry over exactly here.

    Padding is filled with a large negative constant (not zero) before
    unfolding, so border windows behave like max-pooling's implicit
    padding: padded positions never win the max and contribute
    approximately zero softmax weight.

    Adaptive temperature (``adaptive_tau=True``): a fixed, absolute tau is scale-fragile,
    since what the operator actually reacts to is ``(x_i - m_q) / tau`` -- the same tau
    means something different on a window with activations spread over a wide range than
    on one that is nearly flat. Instead, each window gets its own
    ``tau(q) = tau_scale * std_{i in W(q)}(x_i)``, floored at ``tau_min`` (a perfectly flat
    window would otherwise collapse tau to 0 and blow up the division). ``tau_scale`` is
    the only hyperparameter left to sweep in this mode; the fixed ``tau`` argument is
    ignored. The std is computed ignoring padded positions (via a separately unfolded
    validity mask), since the -1e4 padding fill value would otherwise inflate it at the
    borders.
    """

    def __init__(
        self,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        tau: float = 1.0,
        adaptive_tau: bool = False,
        tau_scale: float = 1.0,
        tau_min: float = 1e-2,
    ):
        """Initialize the pooling operator.

        Args:
            kernel_size (int): Pooling window size (square window).
            stride (int): Pooling stride.
            padding (int): Symmetric zero-equivalent padding (see class docstring).
            tau (float): Fixed temperature, used when ``adaptive_tau`` is False. tau -> 0+
                recovers exact max-pooling; larger tau spreads weight over more of the window.
            adaptive_tau (bool): If True, ignore ``tau`` and compute a per-window
                std-scaled temperature instead (see class docstring).
            tau_scale (float): Multiplier ``c`` in ``tau(q) = c * std_{i in W(q)}(x_i)``,
                only used when ``adaptive_tau`` is True.
            tau_min (float): Floor on the adaptive tau, only used when ``adaptive_tau`` is True.
        """
        super().__init__()
        self.k = kernel_size
        self.stride = stride
        self.padding = padding
        self.tau = tau
        self.adaptive_tau = adaptive_tau
        self.tau_scale = tau_scale
        self.tau_min = tau_min

    def _unfold(self, x: torch.Tensor):
        """Pad and unfold `x` into (b, c, k*k, h_out*w_out) patches plus the window max,
        and -- in adaptive mode -- the validity mask unfolded the same way (used to keep
        the padding fill value out of the per-window std).
        """
        k, s, p = self.k, self.stride, self.padding
        mask = torch.ones(1, 1, x.shape[2], x.shape[3], device=x.device, dtype=x.dtype) if self.adaptive_tau else None
        if p > 0:
            x = F.pad(x, [p, p, p, p], mode="constant", value=-1e4)
            if mask is not None:
                mask = F.pad(mask, [p, p, p, p], mode="constant", value=0.0)
        b, c, h, w = x.shape
        h_out = (h - k) // s + 1
        w_out = (w - k) // s + 1

        m = F.max_pool2d(x, kernel_size=k, stride=s)  # (b, c, h_out, w_out), stability anchor
        patches = F.unfold(x, kernel_size=k, stride=s).reshape(b, c, k * k, h_out * w_out)
        m_flat = m.reshape(b, c, 1, h_out * w_out)
        if mask is not None:
            mask = F.unfold(mask, kernel_size=k, stride=s).reshape(1, 1, k * k, h_out * w_out)
        return patches, m_flat, mask, h_out, w_out

    def _tau(self, patches: torch.Tensor, mask: torch.Tensor):
        """Scalar tau in fixed mode, or a per-window (b, c, 1, h_out*w_out) tau in adaptive mode."""
        if not self.adaptive_tau:
            return self.tau
        count = mask.sum(dim=2, keepdim=True).clamp_min(1.0)
        mean = (patches * mask).sum(dim=2, keepdim=True) / count
        var = (patches.pow(2) * mask).sum(dim=2, keepdim=True) / count - mean.pow(2)
        std = var.clamp_min(0.0).sqrt()
        return (self.tau_scale * std).clamp_min(self.tau_min)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply smooth pooling to a (B, C, H, W) tensor."""
        b, c = x.shape[0], x.shape[1]
        patches, m_flat, mask, h_out, w_out = self._unfold(x)
        tau = self._tau(patches, mask)
        lse = torch.log(torch.mean(torch.exp((patches - m_flat) / tau), dim=2))  # (b, c, h_out*w_out)
        tau_flat = tau.squeeze(2) if self.adaptive_tau else tau  # match lse's rank in adaptive mode
        out = tau_flat * lse + m_flat.squeeze(2)
        return out.reshape(b, c, h_out, w_out)

    def window_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Return, for every output position, the full k*k softmax weight vector over
        its input window (same padding/window convention as ``forward``), as
        (b, c, k, k, h_out, w_out).

        Used to measure how much of each input position's information survives this
        pooling stage, as a continuous counterpart to max-pooling's binary "is it the
        window argmax" question.
        """
        k = self.k
        patches, m_flat, mask, h_out, w_out = self._unfold(x)
        tau = self._tau(patches, mask)
        weights = torch.softmax((patches - m_flat) / tau, dim=2)  # (b, c, k*k, h_out*w_out)
        return weights.reshape(x.shape[0], x.shape[1], k, k, h_out, w_out)

    def center_weight(self, x: torch.Tensor) -> torch.Tensor:
        """Softmax weight each output position's window-center input position receives."""
        k = self.k
        weights = self.window_weights(x)  # (b, c, k, k, h_out, w_out)
        return weights[:, :, k // 2, k // 2, :, :]


class SoftSPPF(nn.Module):
    """SPPF with its MaxPool2d cascade replaced by a LogSumExpPool2d cascade.

    Same cv1 -> pool -> pool -> pool -> concat -> cv2 structure as plain SPPF
    (see ``ultralytics.nn.modules.block.SPPF``); only the pooling primitive
    changes. At ``tau -> 0`` this module's forward pass converges to plain
    SPPF's; with ``adaptive_tau=False`` (default), ``tau`` is a fixed hyperparameter
    (not learned), to keep the tau -> 0 limit comparison exact for ablation purposes.
    With ``adaptive_tau=True``, each window instead gets its own std-scaled tau (see
    ``LogSumExpPool2d``), which breaks that exact tau -> 0 identity but removes the
    scale-fragility of a single absolute tau shared across every layer/dataset.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 5,
        n: int = 3,
        tau: float = 1.0,
        adaptive_tau: bool = False,
        tau_scale: float = 1.0,
        tau_min: float = 1e-2,
    ):
        """Initialize SoftSPPF.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Pooling window size.
            n (int): Number of cascaded pooling stages.
            tau (float): LogSumExpPool2d temperature, used when ``adaptive_tau`` is False.
            adaptive_tau (bool): If True, use a per-window std-scaled tau instead of the
                fixed ``tau`` (see ``LogSumExpPool2d``).
            tau_scale (float): Multiplier in the adaptive tau, only used when
                ``adaptive_tau`` is True.
            tau_min (float): Floor on the adaptive tau, only used when ``adaptive_tau`` is True.
        """
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1, act=False)
        self.cv2 = Conv(c_ * (n + 1), c2, 1, 1)
        self.m = LogSumExpPool2d(
            kernel_size=k, stride=1, padding=k // 2, tau=tau,
            adaptive_tau=adaptive_tau, tau_scale=tau_scale, tau_min=tau_min,
        )
        self.n = n

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass identical in structure to SPPF.forward, smooth pooling only."""
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(self.n))
        return self.cv2(torch.cat(y, 1))
