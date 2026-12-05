"""qphy - tools for simulating quantum dynamics on a finite dynamical toral phase space

Conventions: an N-dimensional Hilbert space with
quasi-periodicity angles ``alpha`` (boundary phase in p) and ``beta``
(boundary phase in q); position eigenvalues are ``(alpha + n)/N`` and
momentum eigenvalues ``(beta + m)/N`` for ``n, m = 0..N-1``.
Two-dimensional (bipartite) systems take ``alpha``/``beta`` as length-2 sequences.
"""

import importlib

from .transform import q2pTransform, p2qTransform, q2pPhase, p2qPhase
from .translate import TqMatrix, TpMatrix, qTranslate, pTranslate

__version__ = "0.1.0"

_SUBMODULES = {"transform", "translate", "husimi", "state", "floquet", "entropy"}

__all__ = [
    *_SUBMODULES,
    
    # Top-level convenience functions
    "q2pTransform",
    "p2qTransform",
    "q2pPhase",
    "p2qPhase",
    "TqMatrix",
    "TpMatrix",
    "qTranslate",
    "pTranslate"
]


def __getattr__(name: str):
    if name in _SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module  # Cache it so subsequent calls are instant
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
