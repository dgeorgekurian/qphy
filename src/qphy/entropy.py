"""Compute information-theoretic entropies for quantum and classical states.

This module provides functions for various entropy measures. All functions
use natural logarithm (base e) by default and support an optional logarithm base.
Normalization of input probability / density is assumed, but not enforced.
"""


import numpy as np
import scipy.linalg

__all__ = ["neumann", "shannon"]



def neumann(rho, base=None):
    """
    Compute the von Neumann entropy of a density matrix.

    Parameters
    ----------
    rho : ndarray of shape (N, N)
        Density matrix of the quantum system.

    base : float or None, optional
        Logarithm base. If None, use the natural logarithm.
        Use base=2 for entropy in bits.

    Returns
    -------
    float
        Von Neumann entropy, S(ρ) = −Tr(ρ log ρ), evaluated using
        the eigenvalues of the density matrix.

    Notes
    -----
    The input density matrix is symmetrized before diagonalization to
    suppress small numerical deviations from Hermiticity.

    Eigenvalues are clipped to the interval [0, 1], and values below
    a numerical threshold are discarded.

    The density matrix is assumed to be normalized, positive
    semidefinite, and square.

    Examples
    --------
    >>> rho = np.diag([0.5, 0.5])
    >>> qphy.entropy.neumann(rho, base=2)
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
    """
    Compute the Shannon entropy of a probability distribution.

    Parameters
    ----------
    x : ndarray
        Probability distribution. Can have any shape.

    base : float or None, optional
        Logarithm base. If None, use the natural logarithm.
        Use base=2 for entropy in bits.

    Returns
    -------
    float
        Shannon entropy, H(x) = −Σᵢ xᵢ log(xᵢ).

    Notes
    -----
    Values less than or equal to the numerical threshold are discarded
    before evaluating the entropy.

    The input is assumed to contain non-negative, normalized
    probabilities. Normalization is not performed internally.

    Examples
    --------
    >>> x = np.array([0.5, 0.5])
    >>> qphy.entropy.shannon(x, base=2)
    """

    x = np.asarray(x)
    x = x[x > 1e-15]

    if base is None:
        return -np.sum(x * np.log(x))
    else:
        return -np.sum(x * np.log(x) / np.log(base))
