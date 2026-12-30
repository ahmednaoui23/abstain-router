"""Pick the right tool among K options, or answer that none of them fits."""

import os

# Use the standard PyTorch layers: no optional kernels are fetched at run time.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

from .model import AbstainRouter  # noqa: E402
from .router import Decision, Router  # noqa: E402

__all__ = ["AbstainRouter", "Decision", "Router"]
__version__ = "0.1.0"
