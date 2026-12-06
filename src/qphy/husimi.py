"""
Compute Husimi distributions of quantum states on finite-dimensional phase space.

Supports pure states and density matrices, with dense or sparse
representations of translated fiducial (coherent) states.
"""

import warnings

import numpy as np
import scipy.sparse

from .state import coherent
from .translate import qtranslate, ptranslate

__all__ = ["husimi"]



def husimi(psi, psiH=None, alpha=0, beta=0, qBasis=True, useSparse=True,
               sparseThreshold=1e-3, sample=1, q_idx=None, p_idx=None):
    r"""
    Compute the Husimi distribution of a quantum state.

    Parameters
    ----------
    psi : ndarray of shape (N,) or (N, N)
        Quantum state vector or density matrix.

    psiH : ndarray or scipy.sparse matrix, optional
        Fiducial (coherent) state or precomputed set of translated
        fiducial states used as kernels for the Husimi distribution.
        Supported representations include:

        - ndarray of shape (N,): a single fiducial state.
        - ndarray of shape (Ns_p, Ns_q, N): dense translated fiducial states.
        - Sparse matrix of shape (Ns_p * Ns_q, N): sparse translated fiducial states.

    alpha, beta : float, optional
        Quasiperiodic boundary phases associated with the position
        and momentum representations, respectively. Both are
        dimensionless and lie in the interval [0, 1).

    qBasis : bool, optional
        If True, interpret the input state in the position basis.
        Otherwise, interpret it in the momentum basis.

    useSparse : bool, optional
        If True, use sparse representations for the translated
        fiducial states where appropriate.

    sparseThreshold : float, optional
        Threshold used to discard sufficiently small components when
        constructing sparse fiducial states.

    sample : int, optional
        Sampling stride for the phase-space grid. A value of 1 uses
        the full grid.

    q_idx, p_idx : array_like, optional
        Explicit position and momentum grid indices at which to
        evaluate the Husimi distribution. If supplied, these determine
        the phase-space sampling and override sample.

    Returns
    -------
    Hpq : ndarray of shape (Ns_p, Ns_q)
        Husimi distribution, with momentum indices along rows and
        position indices along columns.

    psiH : ndarray or scipy.sparse matrix
        Translated fiducial states used in the calculation.

    Notes
    -----
    For a pure state ```|ψ⟩```, the Husimi distribution is constructed from
    the squared overlaps with translated fiducial states ```|p,q⟩```:

        ```H(p, q) = |⟨p,q|ψ⟩|²```

    For a density matrix ρ, the corresponding expression is:

        ```H(p, q) = ⟨p,q|ρ|p,q⟩```

    The output convention is Hpq[p_index, q_index]

    Precomputed fiducial states are checked for compatible dimensions.
    Their compatibility with alpha, beta, qBasis, and the requested
    sampling grid cannot be inferred from their shape alone.

    For sufficiently large N, sparse representations may be selected
    automatically.

    Examples
    --------
    Compute the Husimi distribution of psi:

    >>> Hpq, psiH = husimi(psi, alpha=0.2, beta=0.1)

    Reuse the precomputed fiducial states in subsequent calculations:

    >>> Hpq, _ = husimi(psi, psiH=psiH, alpha=0.2, beta=0.1)

    Restrict the calculation to a downsampled phase-space grid:

    >>> Hpq, _ = husimi(psi, alpha=0.2, beta=0.1, sample=5)

    Evaluate the Husimi distribution on explicitly specified grids:
    
    >>> Hpq, _ = husimi(psi, alpha=0.2, beta=0.1,
    ...     q_idx=np.arange(0, N, 5), p_idx=np.arange(0, N, 3))
    """

    psi = np.asarray(psi, dtype=complex)

    if psi.ndim == 1:
        N = psi.shape[0]
        inputType = 'state'
    elif psi.ndim == 2 and psi.shape[0] == psi.shape[1]:
        N = psi.shape[0]
        inputType = 'density'
    else:
        raise ValueError("psi must have shape (N,) for state vectors or (N,N) for density matrices.")

    if not isinstance(sample, (int, np.integer)) or isinstance(sample, (bool, np.bool_)) or sample < 1:
        raise ValueError("sample must be a positive integer.")

    q_idx = np.arange(0, N, sample) if q_idx is None else np.asarray(q_idx, dtype=int).ravel()
    p_idx = np.arange(0, N, sample) if p_idx is None else np.asarray(p_idx, dtype=int).ravel()
    Ns_q = len(q_idx)
    Ns_p = len(p_idx)
    dtype = np.complex64

    if N > 300 and not useSparse:
        useSparse = True
        warnings.warn('Dense matrices are not recommended for N>300. Switching to useSparse=True.')

    # --- check supplied fiducial states -------------------------------------
    findPsiHMatrix = True
    psiH0 = None

    if psiH is not None:
        if isinstance(psiH, np.ndarray) and psiH.shape == (N,):
            psiH0 = np.asarray(psiH, dtype=dtype)
        elif scipy.sparse.issparse(psiH) and psiH.shape == (Ns_p * Ns_q, N):
            if not useSparse:
                psiH = psiH.toarray().reshape(Ns_p, Ns_q, N)
            findPsiHMatrix = False
        elif isinstance(psiH, np.ndarray) and psiH.shape == (Ns_p, Ns_q, N):
            if useSparse:
                psiH = scipy.sparse.csr_array(psiH.reshape(Ns_p * Ns_q, N))
            findPsiHMatrix = False
        else:
            warnings.warn('Input psiH has an incompatible shape or datatype. Recomputing fiducial states.')

    if findPsiHMatrix and psiH0 is None:
        psiH0 = coherent(N, alpha, beta, dtype=dtype, qBasis=qBasis)

    # --- generate translated fiducial states (q shift first, then p shift) ---
    if findPsiHMatrix:
        if useSparse:
            k_idx = np.where(np.abs(psiH0) > sparseThreshold)[0]

            k = k_idx[None, None, :]
            m = p_idx[:, None, None]            # p translations (axis 0)
            n = q_idx[None, :, None]            # q translations (axis 1)
            psiH_val = psiH0[k_idx][None, None, :]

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

            data = (psiH_val * qPhase * pPhase).astype(dtype, copy=False)    # (Ns_p, Ns_q, K)
            rows = np.broadcast_to(np.arange(Ns_p)[:, None, None] * Ns_q
                                   + np.arange(Ns_q)[None, :, None], data.shape)
            cols = np.broadcast_to(col, data.shape)

            psiH = scipy.sparse.coo_array((data.ravel(), (rows.ravel(), cols.ravel())),
                                          shape=(Ns_p * Ns_q, N), dtype=dtype).tocsr()
        else:
            psiH = np.empty((Ns_p, Ns_q, N), dtype=dtype)
            for j, n in enumerate(q_idx):
                Tq_psiH = qtranslate(psiH0, beta, r=int(n), qBasis=qBasis)
                for i, m in enumerate(p_idx):
                    psiH[i, j] = ptranslate(Tq_psiH, alpha, r=int(m), qBasis=qBasis)

    # --- Husimi function -----------------------------------------------------
    if useSparse:
        if inputType == 'state':
            Hpq = psiH @ psi.conj()
            Hpq = (Hpq.real ** 2 + Hpq.imag ** 2).reshape(Ns_p, Ns_q)
        else:
            Hpq = psiH.conjugate() @ psi
            Hpq = np.asarray(psiH.multiply(Hpq).sum(axis=1)).real.reshape(Ns_p, Ns_q)
    else:
        if inputType == 'state':
            Hpq = np.einsum('mnj,j->mn', psiH, psi.conj(), optimize=True)
            Hpq = Hpq.real ** 2 + Hpq.imag ** 2
        else:
            Hpq = np.einsum('mni,ij,mnj->mn', psiH.conjugate(), psi, psiH, optimize=True).real

    return Hpq, psiH
