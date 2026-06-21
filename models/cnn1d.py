"""
Model 1 — 1D Convolutional Neural Network (built from scratch).

════════════════════════════════════════════════════════════════
JUSTIFICATION OF ALL DESIGN DECISIONS
════════════════════════════════════════════════════════════════

──────────────────────────────────────────────────────────────
1. WHY A 1D CNN?
──────────────────────────────────────────────────────────────
EEG data is a time-series: 500 consecutive snapshots of 16 electrodes.
A 1D convolution slides a small window along the time axis and learns
local temporal patterns — exactly the kind of structure present in brain
signals (e.g., rhythmic bursts, sharp spikes, wave oscillations).

Alternatives considered:
  • LSTM/RNN : captures long dependencies but is slow and hard to train
               on 7 000+ samples without overfitting
  • 2D CNN   : would treat time like a spatial image — not appropriate here
  • MLP      : ignores temporal order entirely, loses all sequential structure
→ 1D CNN is the best fit for fixed-length time-series EEG classification.

──────────────────────────────────────────────────────────────
2. ARCHITECTURE — 4 convolutional blocks + classifier head
──────────────────────────────────────────────────────────────
Input shape : (batch, 16 channels, 500 time steps)

Block 1 : Conv1d(16 → 32,  kernel=25) → BN → ELU → MaxPool(2) → Dropout
Block 2 : Conv1d(32 → 64,  kernel=15) → BN → ELU → MaxPool(2) → Dropout
Block 3 : Conv1d(64 → 128, kernel=7)  → BN → ELU → MaxPool(5) → Dropout
Block 4 : Conv1d(128→ 256, kernel=5)  → BN → ELU → MaxPool(5) → Dropout
Head    : Flatten → Linear(1280→256) → ELU → Dropout → Linear(256→num_classes)

The number of filters doubles every block (16→32→64→128→256). This is
a standard practice: early layers detect simple patterns and need fewer
filters; deeper layers combine them into complex patterns and need more.

Shrinking kernel sizes (25→15→7→5):
  Large kernels in early blocks capture slow brain oscillations (alpha waves
  ~8-13 Hz, beta waves ~13-30 Hz). Smaller kernels in later blocks capture
  finer, faster patterns. This mirrors how the human visual cortex works —
  coarse features first, fine details later.

4 blocks were chosen as a balance between depth (more expressive power)
and risk of overfitting on a dataset of ~7 000 samples.

──────────────────────────────────────────────────────────────
3. LAYERS
──────────────────────────────────────────────────────────────
• Conv1d  : the core learnable unit. Each filter learns a specific temporal
            pattern. padding = kernel_size // 2 keeps the time dimension
            unchanged after the convolution, so pooling controls downsampling.

• BatchNorm1d : normalises the output of each conv layer to have mean ≈ 0
            and std ≈ 1 within each mini-batch. Benefits:
            (a) stabilises and speeds up training,
            (b) reduces sensitivity to the choice of learning rate,
            (c) acts as a mild regulariser.

• MaxPool1d : halves (or fifths) the time dimension, making subsequent
            layers see a larger effective receptive field. Also makes
            the network faster and forces it to extract higher-level features.

• Flatten + Linear : two fully-connected layers collapse the learned
            feature maps into a single prediction vector. The intermediate
            size of 256 was chosen to avoid an abrupt jump from 1280 to
            num_classes (which would lose information).

──────────────────────────────────────────────────────────────
4. ACTIVATION FUNCTION — ELU
──────────────────────────────────────────────────────────────
ELU (Exponential Linear Unit):
    f(x) = x           if x > 0
    f(x) = α(e^x - 1)  if x ≤ 0   (α = 1 by default)

Why ELU over the more common ReLU?
  • EEG signals are zero-centred and contain meaningful negative values.
    ReLU hard-clips all negatives to 0, permanently discarding that
    information. ELU preserves negative activations smoothly.
  • ELU outputs have a mean closer to zero, which speeds up learning
    (similar benefit to BatchNorm).
  • Smooth gradient everywhere — no "dying neuron" problem that ReLU has.

Why not Sigmoid/Tanh?
  • Both saturate at large values (gradient → 0), causing vanishing
    gradients in deep networks. ELU avoids this for positive inputs.

──────────────────────────────────────────────────────────────
5. LOSS FUNCTION — CrossEntropyLoss
──────────────────────────────────────────────────────────────
(Defined in train.py; justified here for completeness.)

CrossEntropyLoss = Softmax + Negative Log-Likelihood in one step.
It is the standard choice for multi-class classification because:
  • It penalises the model heavily when it is confident but wrong.
  • It naturally handles any number of classes (both 14 and 2).
  • The gradient is numerically stable (computed together with softmax).

For the binary task CrossEntropyLoss with 2 outputs is equivalent to
BCEWithLogitsLoss, but using the same loss for both tasks keeps the
code consistent and avoids special-casing.

──────────────────────────────────────────────────────────────
6. OPTIMIZER — Adam  (lr=1e-3, weight_decay=1e-4)
──────────────────────────────────────────────────────────────
(Defined in train.py; justified here for completeness.)

Adam (Adaptive Moment Estimation):
  • Maintains a per-parameter adaptive learning rate, which is especially
    useful when different layers need different update magnitudes.
  • Combines momentum (smooths updates) and RMSProp (scales updates by
    recent gradient magnitude). Both reduce oscillation and speed
    convergence compared to plain SGD.
  • Requires less tuning than SGD with momentum.

weight_decay=1e-4 adds L2 regularisation to all weights (penalises
very large weights), helping prevent overfitting on the ~7 000 samples.

A learning rate scheduler (CosineAnnealingLR) is applied in train.py:
it starts at lr=1e-3, smoothly decreases to near-zero over all epochs.
This avoids getting stuck near the end of training when a fixed LR
would cause the loss to oscillate around the minimum.

──────────────────────────────────────────────────────────────
7. HYPERPARAMETERS
──────────────────────────────────────────────────────────────
• dropout = 0.5
    During training, randomly zeros 50% of activations. This forces the
    network to not rely on any single feature, improving generalisation.
    0.5 is the standard starting value; higher values would slow learning.

• Filter counts: 32 → 64 → 128 → 256
    Doubling at each block is a well-established heuristic (also used in
    VGG, ResNet). Each doubling compensates for the halved time dimension
    after pooling, keeping the total amount of "information" roughly constant.

• Kernel sizes: 25 → 15 → 7 → 5
    Chosen relative to the sampling rate: for 500 time steps representing
    ~2 seconds of EEG, a kernel of 25 covers ~100ms — enough to capture
    one full alpha wave cycle (~10 Hz → 100ms period).

• Batch size = 32
    Large enough to get stable gradient estimates; small enough that the
    model trains on a variety of examples in each update. 32 is a common
    default that works well across a wide range of datasets.

• Epochs = 40
    Enough for the cosine scheduler to complete one full decay cycle.
    Early stopping via best-val-acc checkpoint ensures we do not overfit
    even if training continues beyond the optimal point.

• Hidden size in classifier: 1280 → 256 → num_classes
    256 was chosen as a smooth reduction from 1280. Going directly to
    14 (or 2) would force too much compression in one step, losing the
    nuanced feature combinations learned by the conv blocks.
════════════════════════════════════════════════════════════════
"""

import torch
import torch.nn as nn


class CNN1D(nn.Module):
    def __init__(self, num_classes: int = 14, dropout: float = 0.5):
        super().__init__()

        # ── Feature extractor ─────────────────────────────────────────────
        self.features = nn.Sequential(
            # Block 1 — large kernel (25) captures slow oscillations (~100ms)
            nn.Conv1d(16, 32, kernel_size=25, padding=12),   # → (32, 500)
            nn.BatchNorm1d(32),
            nn.ELU(),
            nn.MaxPool1d(2),                                  # → (32, 250)
            nn.Dropout(dropout),

            # Block 2 — medium-large kernel, more filters
            nn.Conv1d(32, 64, kernel_size=15, padding=7),    # → (64, 250)
            nn.BatchNorm1d(64),
            nn.ELU(),
            nn.MaxPool1d(2),                                  # → (64, 125)
            nn.Dropout(dropout),

            # Block 3 — medium kernel, higher-level features
            nn.Conv1d(64, 128, kernel_size=7, padding=3),    # → (128, 125)
            nn.BatchNorm1d(128),
            nn.ELU(),
            nn.MaxPool1d(5),                                  # → (128,  25)
            nn.Dropout(dropout),

            # Block 4 — fine-grained features, maximum filter count
            nn.Conv1d(128, 256, kernel_size=5, padding=2),   # → (256,  25)
            nn.BatchNorm1d(256),
            nn.ELU(),
            nn.MaxPool1d(5),                                  # → (256,   5)
            nn.Dropout(dropout),
        )

        # ── Classifier head ───────────────────────────────────────────────
        # 256 filters × 5 time steps = 1280 flattened features
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280, 256),   # smooth compression, not abrupt
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),  # raw logits → CrossEntropyLoss
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 16, 500)  — channels-first EEG signal
        Returns:
            logits: (batch, num_classes)  — raw scores, no softmax applied
                    (CrossEntropyLoss applies softmax internally)
        """
        x = self.features(x)
        x = self.classifier(x)
        return x
