"""Tests for the set_seed utility."""

import random

import numpy as np
import pytest
import torch

from sg_pi05.utils.seed import set_seed


class TestSetSeed:
    """Tests for set_seed reproducibility."""

    def test_torch_reproducibility(self) -> None:
        """Two calls with same seed produce identical torch.randn outputs."""
        set_seed(42, deterministic=False)
        a = torch.randn(10)

        set_seed(42, deterministic=False)
        b = torch.randn(10)

        torch.testing.assert_close(a, b)

    def test_numpy_reproducibility(self) -> None:
        """Two calls with same seed produce identical numpy random outputs."""
        set_seed(42, deterministic=False)
        a = np.random.randn(10)

        set_seed(42, deterministic=False)
        b = np.random.randn(10)

        np.testing.assert_array_equal(a, b)

    def test_python_random_reproducibility(self) -> None:
        """Two calls with same seed produce identical random.random outputs."""
        set_seed(42, deterministic=False)
        a = [random.random() for _ in range(10)]

        set_seed(42, deterministic=False)
        b = [random.random() for _ in range(10)]

        assert a == b

    def test_different_seeds_differ(self) -> None:
        """Different seeds produce different outputs."""
        set_seed(42, deterministic=False)
        a = torch.randn(10)

        set_seed(123, deterministic=False)
        b = torch.randn(10)

        assert not torch.allclose(a, b)

    def test_deterministic_mode_sets_flags(self) -> None:
        """Deterministic mode sets cudnn and cublas flags."""
        import os

        # Save original state
        orig_det = torch.backends.cudnn.deterministic
        orig_bench = torch.backends.cudnn.benchmark
        orig_det_algo = torch.are_deterministic_algorithms_enabled()

        try:
            set_seed(42, deterministic=True)

            assert torch.backends.cudnn.deterministic is True
            assert torch.backends.cudnn.benchmark is False
            assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
        finally:
            # Restore to avoid polluting other tests
            torch.use_deterministic_algorithms(orig_det_algo)
            torch.backends.cudnn.deterministic = orig_det
            torch.backends.cudnn.benchmark = orig_bench
