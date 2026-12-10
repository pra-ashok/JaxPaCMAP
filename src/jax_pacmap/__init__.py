"""PaCMAP dimensionality reduction with JAX-compiled optimization."""

from ._estimator import PaCMAP
from ._optim import pacmap_loss, phase_weights

JaxPaCMAP = PaCMAP
__version__ = "0.1.0"

__all__ = ["PaCMAP", "JaxPaCMAP", "pacmap_loss", "phase_weights", "__version__"]
