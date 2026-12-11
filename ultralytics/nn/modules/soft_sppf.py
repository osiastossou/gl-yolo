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
    """

    def __init__(self, kernel_size: int, stride: int = 1, padding: int = 0, tau: float = 1.0):
        """Initialize the pooling operator.

        Args:
            kernel_size (int): Pooling window size (square window).
            stride (int): Pooling stride.
            padding (int): Symmetric zero-equivalent padding (see class docstring).
            tau (float): Temperature. tau -> 0+ recovers exact max-pooling; larger tau
                spreads weight over more of the window.
        """
        super().__init__()
        self.k = kernel_size
        self.stride = stride
        self.padding = padding
        self.tau = tau

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply smooth pooling to a (B, C, H, W) tensor."""
        k, s, p, tau = self.k, self.stride, self.padding, self.tau
        if p > 0:
            x = F.pad(x, [p, p, p, p], mode="constant", value=-1e4)
        b, c, h, w = x.shape
        h_out = (h - k) // s + 1
        w_out = (w - k) // s + 1

        m = F.max_pool2d(x, kernel_size=k, stride=s)  # (b, c, h_out, w_out), stability anchor
        patches = F.unfold(x, kernel_size=k, stride=s)  # (b, c*k*k, h_out*w_out)
        patches = patches.reshape(b, c, k * k, h_out * w_out)
        m_flat = m.reshape(b, c, 1, h_out * w_out)

        out = tau * torch.log(torch.mean(torch.exp((patches - m_flat) / tau), dim=2)) + m_flat.squeeze(2)
        return out.reshape(b, c, h_out, w_out)

    def window_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Return, for every output position, the full k*k softmax weight vector over
        its input window (same padding/window convention as ``forward``), as
        (b, c, k, k, h_out, w_out).

        Used to measure how much of each input position's information survives this
        pooling stage, as a continuous counterpart to max-pooling's binary "is it the
        window argmax" question.
        """
        k, s, p, tau = self.k, self.stride, self.padding, self.tau
        if p > 0:
            x = F.pad(x, [p, p, p, p], mode="constant", value=-1e4)
        b, c, h, w = x.shape
        h_out = (h - k) // s + 1
        w_out = (w - k) // s + 1

        m = F.max_pool2d(x, kernel_size=k, stride=s)
        patches = F.unfold(x, kernel_size=k, stride=s).reshape(b, c, k * k, h_out * w_out)
        m_flat = m.reshape(b, c, 1, h_out * w_out)
        weights = torch.softmax((patches - m_flat) / tau, dim=2)  # (b, c, k*k, h_out*w_out)
        return weights.reshape(b, c, k, k, h_out, w_out)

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
    SPPF's; ``tau`` is a fixed hyperparameter here (not learned), to keep the
    tau -> 0 limit comparison exact for ablation purposes.
    """

    def __init__(self, c1: int, c2: int, k: int = 5, n: int = 3, tau: float = 1.0):
        """Initialize SoftSPPF.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Pooling window size.
            n (int): Number of cascaded pooling stages.
            tau (float): LogSumExpPool2d temperature (see ``LogSumExpPool2d``).
        """
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1, act=False)
        self.cv2 = Conv(c_ * (n + 1), c2, 1, 1)
        self.m = LogSumExpPool2d(kernel_size=k, stride=1, padding=k // 2, tau=tau)
        self.n = n

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass identical in structure to SPPF.forward, smooth pooling only."""
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(self.n))
        return self.cv2(torch.cat(y, 1))
