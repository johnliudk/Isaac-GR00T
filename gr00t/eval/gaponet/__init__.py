from pathlib import Path

from .corrector import GapONetCorrector

# Directory where JIT weights can be placed
WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
# Default weights file used by open-loop eval when --gaponet_model is not set
DEFAULT_GAPONET_WEIGHTS = WEIGHTS_DIR / "model_51000.pt"

__all__ = ["GapONetCorrector", "WEIGHTS_DIR", "DEFAULT_GAPONET_WEIGHTS"]
