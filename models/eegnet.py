"""
Model 2 — EEGNet (alternative / published architecture).

Reference:
  Lawhern et al., "EEGNet: A Compact Convolutional Neural Network for
  EEG-based Brain–Computer Interfaces", J. Neural Eng., 2018.

Why EEGNet as the alternative?
───────────────────────────────
EEGNet was specifically designed for EEG signals and uses far fewer
parameters than a general-purpose CNN. It serves as an excellent
comparison because:
  1. It is a well-known baseline in the BCI literature.
  2. Its design is driven by domain knowledge (temporal + spatial filters).
  3. We can directly compare it against our hand-crafted CNN1D.

Architecture overview
──────────────────────
Input : (batch, 1, num_channels, num_timepoints) = (batch, 1, 16, 500)

Step 1 – Temporal convolution (1 × 64):
  Learns frequency-domain features along the time axis.

Step 2 – Depthwise convolution (num_channels × 1):
  Each filter is applied to exactly one temporal feature map.
  This is the "spatial filter" — it learns which electrode locations
  are most informative for each temporal feature.

Step 3 – Separable convolution (1 × 16):
  Efficiently combines spatial and temporal information with few parameters.

After each block: BatchNorm + ELU + AvgPool + Dropout.
AvgPool (instead of MaxPool) is standard for EEG to smooth the signal.

Output: raw logits of shape (batch, num_classes)
"""

import torch
import torch.nn as nn


class EEGNet(nn.Module):
    def __init__(
        self,
        num_classes:    int   = 14,
        num_channels:   int   = 16,
        num_timepoints: int   = 500,
        F1:             int   = 8,    # temporal filters
        D:              int   = 2,    # depth multiplier
        F2:             int   = 16,   # separable filters
        dropout:        float = 0.5,
    ):
        super().__init__()

        # ── Block 1: Temporal convolution ─────────────────────────────────
        # Kernel size = num_timepoints // 2 → captures half-second patterns
        # padding keeps time dimension unchanged
        self.temporal_conv = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, num_timepoints // 2),
                      padding=(0, num_timepoints // 4), bias=False),
            nn.BatchNorm2d(F1),
        )

        # ── Block 2: Depthwise spatial convolution ────────────────────────
        # (num_channels × 1) collapses the electrode dimension
        self.depthwise = nn.Sequential(
            nn.Conv2d(F1, F1 * D, kernel_size=(num_channels, 1),
                      groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),    # time: 500 → 125
            nn.Dropout(dropout),
        )

        # ── Block 3: Separable convolution ───────────────────────────────
        self.separable = nn.Sequential(
            nn.Conv2d(F1 * D, F2, kernel_size=(1, 16),
                      padding=(0, 8), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),    # time: 125 → 15
            nn.Dropout(dropout),
        )

        # Compute flattened size dynamically via a dummy forward pass
        self._flat_size = self._get_flat_size(num_channels, num_timepoints, F1, D, F2)

        # ── Classifier ────────────────────────────────────────────────────
        self.classifier = nn.Linear(self._flat_size, num_classes)

    # ── helpers ───────────────────────────────────────────────────────────────

    def _get_flat_size(self, C, T, F1, D, F2):
        """Run a dummy tensor through the conv blocks to find the flat size."""
        with torch.no_grad():
            x = torch.zeros(1, 1, C, T)
            x = self.temporal_conv(x)
            x = self.depthwise(x)
            x = self.separable(x)
            return x.numel()

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 16, 500)  — same format as CNN1D input
        Returns:
            logits: (batch, num_classes)
        """
        # Add the "image channel" dimension EEGNet expects: (batch, 1, 16, 500)
        x = x.unsqueeze(1)

        x = self.temporal_conv(x)
        x = self.depthwise(x)
        x = self.separable(x)

        x = x.flatten(1)
        x = self.classifier(x)
        return x
