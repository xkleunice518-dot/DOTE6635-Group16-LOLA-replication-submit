from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def set_global_seed(seed: int) -> None:
    """Set RNG seeds for python/random, numpy, and (if available) torch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch  # noqa

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        # Make CUDA kernels as deterministic as possible.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        # torch not installed or no CUDA; ignore
        pass


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


@dataclass
class Paths:
    raw_dir: Path
    processed_dir: Path
    outputs_dir: Path

    @classmethod
    def from_root(cls, root: str | Path) -> "Paths":
        root = resolve_path(root)
        return cls(
            raw_dir=root / "data" / "raw",
            processed_dir=root / "data" / "processed",
            outputs_dir=root / "outputs",
        )
