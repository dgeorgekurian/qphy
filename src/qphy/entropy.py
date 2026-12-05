"""Von Neumann and Shannon entropies (natural logarithm)."""
import numpy as np
import scipy.linalg

__all__ = ["neumann", "shannon"]


def neumann(rho, base=None):
    """Von Neumann entropy ``-Tr(rho ln rho)`` of a density matrix.

    ``rho`` is symmetrised to remove numerical non-Hermiticity; eigenvalues are
    clipped to [0, 1] and those <= 1e-15 are dropped. ``rho`` is assumed to have
    unit trace (not enforced).
    """
    rho = np.asarray(rho)
    rho = (rho + rho.conj().T) / 2
    eigval = scipy.linalg.eigvalsh(rho)
    eigval = np.clip(eigval, 0, 1)
    eigval = eigval[eigval > 1e-15]

    if base is None:
        return -np.sum(eigval * np.log(eigval))
    else:
        return -np.sum(eigval * np.log(eigval) / np.log(base))


def shannon(x, base=None):
    """Shannon entropy ``-sum(x ln x)`` of a probability array ``x`` (any shape).

    Entries <= 1e-15 are ignored. ``x`` is assumed to be normalised (sum 1);
    this is not enforced, so normalise e.g. a Husimi grid first.
    """
    x = np.asarray(x)
    x = x[x > 1e-15]

    if base is None:
        return -np.sum(x * np.log(x))
    else:
        return -np.sum(x * np.log(x) / np.log(base))
