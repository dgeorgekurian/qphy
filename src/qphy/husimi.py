"""Husimi function on toral phase space."""
import warnings

import numpy as np
import scipy.sparse

from .state import coherent
from .translate import qTranslate, pTranslate

__all__ = ["husimi"]


def husimi(psi, psiH=None, alpha=0, beta=0, qBasis=True, useSparse=True,
               sparseThreshold=1e-3, sample=1, q_idx=None, p_idx=None):
    """Husimi function ``|<psiH(q,p)|psi>|^2`` (or ``<psiH|rho|psiH>``) on the phase-space grid.

    Parameters
    ----------
    psi : array_like
        State vector, shape (N,), or density matrix, shape (N,N), in the basis given by ``qBasis``.
    psiH : ndarray or scipy sparse, optional
        Fiducial information. One of:

        * single fiducial state, shape (N,)
        * dense translated states, shape (Ns_p, Ns_q, N)
        * sparse translated states, shape (Ns_p*Ns_q, N)

        Pre-computed translated states (returned by a previous call) are reused
        as-is, so they must match the current ``alpha``, ``beta``, ``qBasis``,
        ``sample`` / ``q_idx`` / ``p_idx``; only the shape is checked. An
        incompatible shape triggers a warning and recomputation.
    alpha, beta : float
        Quasi-periodicity angles in p and q.
    qBasis : bool
        Whether ``psi`` is in the q basis (``True``) or p basis (``False``).
    useSparse : bool
        Truncate the fiducial state to entries with ``|psiH| > sparseThreshold``
        and use sparse matrices (forced on for N > 300).
    sparseThreshold : float
        Cut-off for ``useSparse``. Larger = faster but less accurate.
    sample : int
        Evaluate every ``sample``-th phase-space point (ignored if ``q_idx`` / ``p_idx`` given).
    q_idx, p_idx : array_like of int, optional
        Explicit q / p grid indices to evaluate.

    Returns
    -------
    Hpq : ndarray of shape (Ns_p, Ns_q)
        Husimi values; rows index p, columns index q.
    psiH : ndarray or scipy sparse matrix
        Translated fiducial states, reusable in later calls with the same grid.

    Notes
    -----
    Translated states are stored in single precision (complex64) to save memory,
    so results are accurate to ~1e-6 relative.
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
                Tq_psiH = qTranslate(psiH0, beta, r=int(n), qBasis=qBasis)
                for i, m in enumerate(p_idx):
                    psiH[i, j] = pTranslate(Tq_psiH, alpha, r=int(m), qBasis=qBasis)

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
