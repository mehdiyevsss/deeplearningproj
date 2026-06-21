"""
EEG Dataset loader.

Each CSV file contains 500 rows (time steps) × 16 columns (EEG channels).
The file name encodes everything we need to know about the recording.

File naming convention:
  S{subject}R{run}{type}{task}_{trial}.csv          <- tasks 1-7
  S{subject}R{run}{type}8_{subtask}_{trial}.csv     <- task 8 sub-tasks

  type  : M (real movement) or I (imagined movement)
  task  : 1-7 or 8
  trial : repetition number (1-5)

Labels:
  multiclass  → which task/exercise (0-13, 14 classes total)
                tasks 1-7  → labels 0-6
                task 8_1   → label 7
                task 8_2   → label 8
                ...
                task 8_7   → label 13

  binary      → was it real or imagined?
                I (imagined)       → 0
                M (real movement)  → 1
"""

import os
import re
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


# Human-readable class names for the 14 multi-class labels
MULTICLASS_NAMES = [
    "Task 1", "Task 2", "Task 3", "Task 4",
    "Task 5", "Task 6", "Task 7",
    "Task 8.1", "Task 8.2", "Task 8.3", "Task 8.4",
    "Task 8.5", "Task 8.6", "Task 8.7",
]

BINARY_NAMES = ["Imagined", "Real Movement"]


class EEGDataset(Dataset):
    """
    PyTorch Dataset for EEG motor imagery recordings.

    Args:
        root_dir (str): Path to the dataset root (contains S1/, S2/, ... folders).
        task     (str): 'multiclass' or 'binary'.
    """

    def __init__(self, root_dir: str, task: str = "multiclass"):
        assert task in ("multiclass", "binary"), \
            "task must be 'multiclass' or 'binary'"

        self.root_dir = root_dir
        self.task     = task
        self.samples  = []   # list of (filepath, label)

        self._build_index()

    # ── internal helpers ──────────────────────────────────────────────────────

    def _parse_filename(self, fname: str):
        """
        Returns (movement_type, task_label) or (None, None) if unparseable.

        movement_type : 'M' or 'I'
        task_label    : int 0-13
        """
        # Task 8 sub-tasks:  ...{type}8_{subtask}_{trial}.csv
        m = re.match(r"S\d+R\d+([MI])8_(\d+)_\d+\.csv$", fname)
        if m:
            movement_type = m.group(1)
            subtask       = int(m.group(2))    # 1-7
            task_label    = 6 + subtask         # 7-13
            return movement_type, task_label

        # Tasks 1-7:  ...{type}{task}_{trial}.csv
        m = re.match(r"S\d+R\d+([MI])(\d+)_\d+\.csv$", fname)
        if m:
            movement_type = m.group(1)
            task_num      = int(m.group(2))    # 1-7
            task_label    = task_num - 1        # 0-6
            return movement_type, task_label

        return None, None

    def _build_index(self):
        """Walk the dataset folder and collect (path, label) pairs."""
        for subj in sorted(os.listdir(self.root_dir)):
            subj_path = os.path.join(self.root_dir, subj)
            if not os.path.isdir(subj_path):
                continue
            for fname in os.listdir(subj_path):
                if not fname.endswith(".csv"):
                    continue
                movement_type, task_label = self._parse_filename(fname)
                if movement_type is None:
                    continue

                if self.task == "multiclass":
                    label = task_label
                else:
                    label = 0 if movement_type == "I" else 1

                self.samples.append(
                    (os.path.join(subj_path, fname), label)
                )

    # ── Dataset interface ─────────────────────────────────────────────────────

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filepath, label = self.samples[idx]

        # Read CSV: first column is the row index, skip it
        df   = pd.read_csv(filepath, index_col=0, header=0)
        data = df.values.astype(np.float32)  # shape: (500, 16)

        # Per-channel z-score normalisation
        mu  = data.mean(axis=0, keepdims=True)
        std = data.std(axis=0,  keepdims=True) + 1e-8
        data = (data - mu) / std

        # Reshape to (channels, time) = (16, 500) — expected by Conv1d
        data = data.T

        return torch.from_numpy(data), torch.tensor(label, dtype=torch.long)

    # ── Utility ───────────────────────────────────────────────────────────────

    def class_names(self):
        if self.task == "multiclass":
            return MULTICLASS_NAMES
        return BINARY_NAMES

    def num_classes(self):
        return 14 if self.task == "multiclass" else 2

    def label_counts(self):
        """Returns a dict {label: count} for inspection."""
        from collections import Counter
        return dict(Counter(label for _, label in self.samples))
