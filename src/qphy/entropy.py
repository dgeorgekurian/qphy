"""Compute information-theoretic entropies for quantum and classical states.

This module provides functions for various entropy measures. All functions
use natural logarithm (base e) by default and support an optional logarithm base.
Normalization of input probability / density is assumed, but not enforced.
"""


import numpy as np
import scipy.linalg

__all__ = ["neumann", "shannon", "renyi", "linear"]



def neumann(rho, base=None):
    """
    Compute the von Neumann entropy of a density matrix.

    Parameters
    ----------
    rho : ndarray of shape ``(N, N)``
        Density matrix of the quantum system.

    base : float or None, optional
        Logarithm base. If None, use the natural logarithm. Use base=2 for entropy in bits.

    Returns
    -------
    float
        Von Neumann entropy, ``S(ρ) = −Tr(ρ log ρ)``, evaluated using the eigenvalues of the density matrix.

    Notes
    -----
    - The input density matrix is symmetrized before diagonalization to suppress small numerical deviations from hermiticity.
    - The density matrix is assumed to be normalized, positive semidefinite and square.

    Examples
    --------
    >>> rho = np.diag([0.5, 0.5])
    >>> qphy.entropy.neumann(rho, base=2)
    """

    rho = np.asarray(rho)
    rho = (rho + rho.conj().T) / 2
    eigval = scipy.linalg.eigvalsh(rho)
    return shannon(x=eigval, base=base)



def shannon(x, base=None):
    """
    Compute the Shannon entropy of a probability distribution.

    Parameters
    ----------
    x : ndarray
        Probability distribution. Can have any shape.

    base : float or None, optional
        Logarithm base. If None, use the natural logarithm. Use base=2 for entropy in bits.

    Returns
    -------
    float
        Shannon entropy, ``H(x) = −Σᵢ xᵢ log(xᵢ)``

    Notes
    -----
    - Values less than or equal to the numerical threshold are discarded before evaluating the entropy.
    - The input is assumed to contain non-negative, normalized probabilities. Normalization is not performed internally.

    Examples
    --------
    >>> x = np.array([0.5, 0.5])
    >>> qphy.entropy.shannon(x, base=2)
    """

    x = np.asarray(x)
    x = x[x > 1e-15]
    logBase = 1 if base is None else np.log(base)
    return -np.sum(x * np.log(x)) / logBase



def renyi(x, order=2, base=None):
    """
    Compute the Renyi-n entropy of a probability distribution.

    Parameters
    ----------
    x : ndarray
        shape ``(N,)`` - Probability distribution (all positive and normalized)
        shape ``(N,N)`` - Positive, Hermitian (density) matrix

    order : float, optional
        Should be ``≥ 0``
        Order of Renyi entropy to compute. Renyi-2 entropy is computed by default if left unspecified

    base : float or None, optional
        Logarithm base. If None, use the natural logarithm. Use base=2 for entropy in bits.

    Returns
    -------
    float
        Renyi-n entropy, ``Hₙ(P) = (1 / (1 − n)) ln(∑ᵢ pᵢⁿ)``

    Notes
    -----
    - Values less than or equal to the numerical threshold are discarded before evaluating the entropy.
    - The input is assumed to contain non-negative, normalized probabilities. Normalization is not performed internally.

    Examples
    --------
    >>> x = np.array([0.5, 0.5])
    >>> qphy.entropy.renyi(x, base=2)
    >>> qphy.entropy.renyi(x, order=3)
    >>> qphy.entropy.renyi(x=rho)
    """

    x = np.asarray(x)
    logBase = 1 if base is None else np.log(base)

    if x.ndim == 1:                                 # x is a probability distribution
        if np.isclose(order, 1.0):
            return shannon(x=x, base=base)
        if order == 0:
            x = x[x > 1e-15]
            return np.log(np.count_nonzero(x)) / logBase
        return 1/(1-order) * np.log(np.sum(x**order)) / logBase

    if x.ndim == 2 and x.shape[0] == x.shape[1]:     # x is a density matrix
        if order == 2:  # fast algorithm for Renyi-2
            return -np.log(np.vdot(x, x).real) / logBase
            # return -np.log(np.sum(np.abs(x)**2)) / logBase
        x = (x + x.conj().T) / 2
        eigval = scipy.linalg.eigvalsh(x)
        return renyi(x=eigval, order=order, base=base)
        
    raise ValueError(f"qphy.entropy.renyi : input x has to be an ndarray of shape (N,) or (N,N), got : {x.shape}")



def linear(x):
    """
    Compute the linear entropy of a probability distribution.

    Parameters
    ----------
    x : ndarray
        shape ``(N,)`` - Probability distribution (all positive and normalized)
        shape ``(N,N)`` - Positive, Hermitian (density) matrix

    Returns
    -------
    float
        Linear entropy, ``Hₗ(p) = 1 − ∑ᵢ pᵢ²``

    Notes
    -----
    - The input is assumed to contain non-negative, normalized probabilities. Normalization is not performed internally.

    Examples
    --------
    >>> x = np.array([0.5, 0.5])
    >>> qphy.entropy.linear(x)
    >>> qphy.entropy.linear(x=rho)
    """

    x = np.asarray(x)
    if x.ndim == 1:                                 # x is a probability distribution
        return 1 - np.sum(x**2)

    if x.ndim == 2 and x.shape[0] == x.shape[1]:     # x is a density matrix
        x = (x + x.conj().T) / 2
        return 1 - np.vdot(x, x).real
        
    raise ValueError(f"qphy.entropy.linear : input x has to be an ndarray of shape (N,) or (N,N), got : {x.shape}")