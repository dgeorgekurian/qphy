"""
Compute Husimi distributions of quantum states on finite-dimensional phase space.

Supports both pure states and density matrices.
"""

import warnings

import numpy as np
import scipy.sparse

from .state import coherent
from .translate import qtranslate, ptranslate

__all__ = ["husimi", "kernel"]



def kernel(N, ker=None, alpha=0, beta=0, qBasis=True, sample=1, q_idx=None, p_idx=None):
    r"""
    Generate a matrix of coherent states centred at each (sampled) phase-space point.

    Parameters
    ----------
    N : int
        Hilbert space dimension

    ker : ndarray of shape ``(N,)``, optional
        Fiducial (coherent) state centred at ``q=0, p=0``

    alpha, beta : float, optional
        Quasiperiodic boundary phases associated with the position
        and momentum representations, respectively. Both are
        dimensionless and lie in the interval [0, 1).

    qBasis : bool, optional
        If True, interpret the input state in the position basis.
        Otherwise, interpret it in the momentum basis.

    sample : int or list of two int, optional
        Sampling stride for the phase-space grid. A value of 1 uses
        the full grid.

    q_idx, p_idx : array_like, optional
        Explicit position and momentum grid indices at which to
        evaluate the Husimi distribution. If supplied, these determine
        the phase-space sampling and override sample.

    Returns
    -------
    kerGrid : scipy.sparse matrix of shape ``(Ns_p * Ns_q, N)``
        matrix of coherent states centred at each (sampled) phase-space point

    Notes
    -----
    This function is purely designed to pre-compute kernel for use in ``husimi.husimi``
    function, thus speeding up execution that involves multiple ``husimi.husimi`` calls.

    Examples
    --------
    >>> kerGrid = kernel(N, alpha=0.2, beta=0.1)

    Reuse the precomputed fiducial state in subsequent calculations:

    >>> kerGrid = kernel(N, ker=ker, alpha=0.2, beta=0.1)

    Restrict the calculation to a downsampled phase-space grid:

    >>> kerGrid = kernel(N, alpha=0.2, beta=0.1, sample=5)

    Restrict the calculation to an explicitly specified grid:
    
    >>> kerGrid = kernel(N, alpha=0.2, beta=0.1,
    ...     q_idx=np.arange(0, N, 5), p_idx=np.arange(0, N, 3))
    """

    if isinstance(sample, (int, float)):
        sample_q = int(sample)
        sample_p = sample_q
    elif isinstance(sample, (list, tuple)) and len(sample)==2:
        sample_q = int(sample[0])   # BUG: int() fails if sample[0] is a list/tuple/array
        sample_p = int(sample[1])   # BUG: int() fails if sample[0] is a list/tuple/array
    else:
        raise ValueError("sample must either be an integer or a list of two integers")

    q_idx = np.arange(0, N, sample_q) if q_idx is None else np.asarray(q_idx, dtype=int).ravel()
    p_idx = np.arange(0, N, sample_p) if p_idx is None else np.asarray(p_idx, dtype=int).ravel()
    Ns_q = len(q_idx)
    Ns_p = len(p_idx)
    dtype = np.complex64
    sparseThreshold = 1e-3

    if ker is None:
        ker = coherent(N, alpha, beta, dtype=dtype, qBasis=qBasis)

    k_idx = np.where(np.abs(ker) > sparseThreshold)[0]
    k = k_idx[None, None, :]
    m = p_idx[:, None, None]            # p translations (axis 0)
    n = q_idx[None, :, None]            # q translations (axis 1)
    kerGrid = ker[k_idx][None, None, :]

    if qBasis:
        shifted_idx = k + n
        col = shifted_idx % N
        qPhase = np.exp(-2j * np.pi * beta * (shifted_idx // N))
        pPhase = np.exp(2j * np.pi * (alpha + col) * m / N)
    else:
        shifted_idx = k + m
        col = shifted_idx % N
        qPhase = np.exp(-2j * np.pi * (beta + k) * n / N)
        pPhase = np.exp(2j * np.pi * alpha * (shifted_idx // N))

    data = (kerGrid * qPhase * pPhase).astype(dtype, copy=False)    # (Ns_p, Ns_q, K)
    rows = np.broadcast_to(np.arange(Ns_p)[:, None, None] * Ns_q
                            + np.arange(Ns_q)[None, :, None], data.shape)
    cols = np.broadcast_to(col, data.shape)

    return scipy.sparse.coo_array((data.ravel(), (rows.ravel(), cols.ravel())), shape=(Ns_p * Ns_q, N), dtype=dtype).tocsr()



def husimi(psi, ker=None, alpha=0, beta=0, qBasis=True, sample=1, q_idx=None, p_idx=None):
    r"""
    Compute the Husimi distribution of a quantum state.

    Parameters
    ----------
    psi : ndarray of shape ``(N,)`` or ``(N, N)``
        Quantum state vector or density matrix.

    ker : ndarray or scipy.sparse matrix, optional
        Fiducial (coherent) state or precomputed sparse set of translated
        fiducial states used as kernels for the Husimi distribution.
        Supported representations include:

        - ndarray of shape ``(N,)``: a single fiducial state.
        - Sparse matrix of shape ``(Ns_p * Ns_q, N)``: sparse translated fiducial states.

    alpha, beta : float, optional
        Quasiperiodic boundary phases associated with the position
        and momentum representations, respectively. Both are
        dimensionless and lie in the interval [0, 1).

    qBasis : bool, optional
        If True, interpret the input state in the position basis.
        Otherwise, interpret it in the momentum basis.

    sample : int or list of two int, optional
        Sampling stride for the phase-space grid. A value of 1 uses
        the full grid.

    q_idx, p_idx : array_like, optional
        Explicit position and momentum grid indices at which to
        evaluate the Husimi distribution. If supplied, these determine
        the phase-space sampling and override sample.

    Returns
    -------
    Hpq : ndarray of shape ``(Ns_p, Ns_q)``
        Husimi distribution, with momentum indices along rows and
        position indices along columns

    Notes
    -----
    For a pure state ```|ψ⟩```, the Husimi distribution is constructed from
    the squared overlaps with translated fiducial states ```|p,q⟩```:

        ```H(p, q) = |⟨p,q|ψ⟩|²```

    For a density matrix ρ, the corresponding expression is:

        ```H(p, q) = ⟨p,q|ρ|p,q⟩```

    The output convention is Hpq[p_index, q_index]

    Examples
    --------
    Compute the Husimi distribution of psi:

    >>> Hpq = husimi(psi, alpha=0.2, beta=0.1)

    Reuse the precomputed fiducial states in subsequent calculations:

    >>> kerGrid = kernel(N, alpha=0.2, beta=0.1)
    >>> Hpq = husimi(psi, ker=kerGrid)
    """

    # determine input type for psi
    if psi.ndim == 1:
        N = psi.shape[0]
        inputType = 'state'
    elif psi.ndim == 2 and psi.shape[0] == psi.shape[1]:
        N = psi.shape[0]
        inputType = 'density'
    else:
        raise ValueError("psi must have shape (N,) for state vectors or (N,N) for density matrices.")

    
    if isinstance(sample, (int, float)):
        sample_q = int(sample)
        sample_p = sample_q
    elif isinstance(sample, (list, tuple)) and len(sample)==2:
        sample_q = int(sample[0])   # BUG: int() fails if sample[0] is a list/tuple/array
        sample_p = int(sample[1])   # BUG: int() fails if sample[0] is a list/tuple/array
    else:
        raise ValueError("sample must either be an integer or a list of two integers")
    
    q_idx = np.arange(0, N, sample_q) if q_idx is None else np.asarray(q_idx, dtype=int).ravel()
    p_idx = np.arange(0, N, sample_p) if p_idx is None else np.asarray(p_idx, dtype=int).ravel()
    Ns_q = len(q_idx)
    Ns_p = len(p_idx)
    dtype = np.complex64

    # check supplied fiducial states
    findKernel = True
    ker0 = None
    if ker is not None:
        if isinstance(ker, np.ndarray) and ker.shape == (N,):   # BUG: .shape fails if ker is not an numpy or scipy array
            ker0 = np.asarray(ker, dtype=dtype)
        elif scipy.sparse.issparse(ker) and ker.shape == (Ns_p * Ns_q, N):  # BUG: .shape fails if ker is not an numpy or scipy array
            findKernel = False
        else:
            warnings.warn('Input ker has an incompatible shape or datatype. Recomputing fiducial states.')

    # generate translated fiducial states (q shift first, then p shift)
    if findKernel:
        ker = kernel(N=N, ker=ker0, alpha=alpha, beta=beta, qBasis=qBasis, sample=[sample_q, sample_p], q_idx=q_idx, p_idx=p_idx)

    # compute Husimi function
    if inputType == 'state':
        Hpq = ker @ psi.conj()
        return (Hpq.real ** 2 + Hpq.imag ** 2).reshape(Ns_p, Ns_q)
    else:
        Hpq = ker.conjugate() @ psi
        return np.asarray(ker.multiply(Hpq).sum(axis=1)).reshape(Ns_p, Ns_q)