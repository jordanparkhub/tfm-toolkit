"""Backend contract and built-in adapters."""

from ..core.protocols import Backend, PredictBatch
from .causilo import Causilo

__all__ = ["Backend", "Causilo", "PredictBatch"]
