"""SG-pi0.5 experiment logging utilities.

Provides W&B integration with TensorBoard fallback for experiment tracking.
"""

from __future__ import annotations

import logging
import subprocess
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_backend_lock = threading.Lock()
_backend: str | None = None  # "wandb" or "tensorboard" or None
_wandb_run: Any = None
_tb_fallback: TensorBoardFallback | None = None


def get_git_hash() -> str:
    """Get short git hash of current commit.

    Returns:
        Short git hash string, or "unknown" if git is unavailable.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return "unknown"


def get_system_info() -> dict[str, str]:
    """Collect system info: GPU name, CUDA version, torch version, package versions.

    Returns:
        Dictionary of system information key-value pairs.
    """
    info: dict[str, str] = {}
    info["git_hash"] = get_git_hash()

    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_version"] = str(torch.version.cuda) if torch.version.cuda else "N/A"
        try:
            info["gpu_name"] = torch.cuda.get_device_name(0)
        except (RuntimeError, AssertionError):
            info["gpu_name"] = "N/A (no GPU)"
    except ImportError:
        info["torch_version"] = "N/A"
        info["cuda_version"] = "N/A"
        info["gpu_name"] = "N/A"

    try:
        import torch_geometric

        info["torch_geometric_version"] = torch_geometric.__version__
    except ImportError:
        info["torch_geometric_version"] = "N/A"

    return info


class TensorBoardFallback:
    """Minimal W&B-compatible interface backed by TensorBoard.

    Provides ``log()``, ``finish()``, and a ``config`` attribute so that
    callers can treat it like a ``wandb.Run``.
    """

    def __init__(self, log_dir: str | Path, config: dict[str, Any] | None = None) -> None:
        from torch.utils.tensorboard import SummaryWriter

        self._writer = SummaryWriter(log_dir=str(log_dir))
        self.config: dict[str, Any] = config or {}
        self.name: str = Path(log_dir).name
        self.id: str = self.name
        logger.info("TensorBoard fallback initialized at %s", log_dir)

    def log(self, data: dict[str, Any], step: int | None = None) -> None:
        """Log scalar metrics to TensorBoard.

        Args:
            data: Dict of metric_name -> value.
            step: Global step number.
        """
        for key, value in data.items():
            if isinstance(value, (int, float)):
                self._writer.add_scalar(key, value, global_step=step)

    def finish(self) -> None:
        """Close the TensorBoard writer."""
        self._writer.close()
        logger.info("TensorBoard writer closed.")


def _get_active_backend() -> tuple[str | None, Any]:
    """Return the active backend type and run object (thread-safe).

    Returns:
        Tuple of (backend_name, run_object). Both are None if uninitialised.
    """
    with _backend_lock:
        if _backend == "wandb":
            return _backend, _wandb_run
        if _backend == "tensorboard":
            return _backend, _tb_fallback
        return None, None


def init_wandb(
    config: dict[str, Any],
    project: str = "deeprob-rat/sg-pi05",
    name: str | None = None,
    tags: list[str] | None = None,
    resume: str | None = None,
) -> Any:
    """Initialize a W&B run with full system metadata.

    Logs: full config YAML, git hash, GPU type, CUDA version, package versions.
    Falls back to TensorBoard logging if W&B is unavailable.

    Args:
        config: Experiment configuration dict (from YAML).
        project: W&B project name.
        name: Run name. If None, auto-generated.
        tags: Optional tags for the run.
        resume: W&B run ID to resume, or None.

    Returns:
        wandb.Run or a TensorBoardFallback object with the same interface.
    """
    global _backend, _wandb_run, _tb_fallback  # noqa: PLW0603

    system_info = get_system_info()
    merged_config = {**config, "system": system_info}

    with _backend_lock:
        # Try W&B first
        try:
            import wandb

            run = wandb.init(
                project=project,
                name=name,
                config=merged_config,
                tags=tags,
                resume="allow" if resume else None,
                id=resume,
            )
            _backend = "wandb"
            _wandb_run = run
            logger.info("W&B run initialized: %s (project=%s)", run.name, project)
            return run

        except ImportError:
            logger.warning("wandb not installed -- falling back to TensorBoard.")
        except Exception:
            logger.warning("wandb.init() failed -- falling back to TensorBoard.", exc_info=True)

        # TensorBoard fallback
        log_dir = Path("results") / "tensorboard" / (name or "default")
        log_dir.mkdir(parents=True, exist_ok=True)
        fallback = TensorBoardFallback(log_dir=log_dir, config=merged_config)
        _backend = "tensorboard"
        _tb_fallback = fallback
        return fallback


def log_metrics(metrics: dict[str, float], step: int) -> None:
    """Log scalar metrics to the active tracking backend.

    Args:
        metrics: Dict of metric_name -> value.
        step: Global step number.
    """
    backend_type, run = _get_active_backend()
    if backend_type is None:
        logger.warning("log_metrics called but no logging backend is initialized.")
        return

    if backend_type == "wandb":
        run.log(metrics, step=step)
    elif backend_type == "tensorboard":
        run.log(metrics, step=step)


def log_checkpoint(path: str | Path, aliases: list[str] | None = None) -> None:
    """Log a model checkpoint as a W&B artifact.

    No-op when using TensorBoard fallback (TensorBoard does not support artifacts).

    Args:
        path: Path to the checkpoint file or directory.
        aliases: Optional aliases (e.g., ["best", "latest"]).
    """
    backend_type, run = _get_active_backend()
    if backend_type is None:
        logger.warning("log_checkpoint called but no logging backend is initialized.")
        return

    if backend_type == "wandb":
        import wandb

        artifact = wandb.Artifact(name="checkpoint", type="model")
        ckpt_path = Path(path)
        if ckpt_path.is_dir():
            artifact.add_dir(str(ckpt_path))
        else:
            artifact.add_file(str(ckpt_path))
        run.log_artifact(artifact, aliases=aliases or [])
        logger.info("Checkpoint artifact logged: %s", path)
    else:
        logger.info("Checkpoint logging skipped (TensorBoard does not support artifacts): %s", path)


def log_config_yaml(config_path: str | Path) -> None:
    """Log a config YAML file as a W&B artifact.

    No-op when using TensorBoard fallback.

    Args:
        config_path: Path to the YAML config file.
    """
    backend_type, run = _get_active_backend()
    if backend_type is None:
        logger.warning("log_config_yaml called but no logging backend is initialized.")
        return

    if backend_type == "wandb":
        import wandb

        artifact = wandb.Artifact(name="config", type="config")
        artifact.add_file(str(config_path))
        run.log_artifact(artifact)
        logger.info("Config YAML artifact logged: %s", config_path)
    else:
        logger.info("Config YAML logging skipped (TensorBoard does not support artifacts): %s", config_path)


def finish() -> None:
    """Finalize the current tracking run."""
    global _backend, _wandb_run, _tb_fallback  # noqa: PLW0603

    with _backend_lock:
        if _backend == "wandb" and _wandb_run is not None:
            _wandb_run.finish()
            logger.info("W&B run finished.")
        elif _backend == "tensorboard" and _tb_fallback is not None:
            _tb_fallback.finish()
        elif _backend is None:
            logger.warning("finish() called but no logging backend is initialized.")

        _backend = None
        _wandb_run = None
        _tb_fallback = None
