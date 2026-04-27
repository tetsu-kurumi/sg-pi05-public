"""Canonical seed utility for SG-pi0.5 reproducibility.

Must be called at the top of every training and evaluation script.
Sets random seeds for Python, NumPy, PyTorch, and CUDA.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Set random seeds for reproducibility across all backends.

    Sets seeds for: Python random, NumPy, PyTorch CPU, PyTorch CUDA.
    Optionally enables fully deterministic mode for CUDA operations.

    Args:
        seed: Integer seed value. Standard seeds: 42, 123, 456.
        deterministic: If True, enables:
            - torch.backends.cudnn.deterministic = True
            - torch.backends.cudnn.benchmark = False
            - torch.use_deterministic_algorithms(True)
            - CUBLAS_WORKSPACE_CONFIG=:4096:8
            This may reduce performance but ensures reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
