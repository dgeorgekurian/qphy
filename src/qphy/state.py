"""Special states: Harper fiducial (coherent-like) state and Haar random states."""
import warnings

import numpy as np
import scipy.sparse
import scipy.sparse.linalg

__all__ = ["coherent", "haar"]


def coherent(N, alpha=0, beta=0, qBasis=True, dn=0, dm=0, dtype=np.complex128, geo=0):
    """Ground state of the Harper Hamiltonian on the torus (the fiducial state).

    The state is centred at phase-space point ``(dn, dm)``: shifted ``dn`` units
    in q first, then ``dm`` units in p.

    Parameters
    ----------
    N : int
        Hilbert-space dimension (must be >= 3).
    alpha, beta : float
        Quasi-periodicity angles in p and q.
    qBasis : bool
        Return the state in the q basis (``True``) or p basis (``False``).
    dn, dm : int
        Shifts in q and p (in units of 1/N).
    dtype : numpy dtype
        Complex dtype used when building the diagonal of the Hamiltonian.
    geo : {0, 1}
        Phase-space geometry: 0 = torus, 1 = cylinder. The cylinder is only
        defined in the p representation, so ``qBasis`` is forced to ``False``
        (with a warning) and ``alpha`` is set to 0.

    Returns
    -------
    ndarray of shape (N,)
        Normalised ground state (global phase is arbitrary).
    """
    if N < 3:
        raise ValueError("coherent requires N >= 3")
    if geo not in (0, 1):
        raise ValueError("geo must be 0 (torus) or 1 (cylinder)")

    n = np.linspace(0, 1, N, endpoint=False)    # index divided by N

    if geo == 1:
        if qBasis:
            warnings.warn("coherent() operates in cylindrical phase space (geo=1) "
                          "only with momentum representation; using qBasis=False.")
            qBasis = False
        alpha = 0

    if qBasis:
        phase = -beta + dm / N
        pq = (alpha - dn) / N + n               # position eigenvalues q/Q
        dx = -dm
    else:
        phase = alpha - dn / N
        pq = (beta - dm) / N + n                # momentum eigenvalues p/P
        dx = dn

    main_diag = 2 - np.cos(2 * np.pi * pq, dtype=dtype)
    uppr_diag = np.full(N - 1, -0.5 * np.exp(2j * np.pi * dx / N))
    lowr_diag = np.full(N - 1, -0.5 * np.exp(-2j * np.pi * dx / N))

    if geo == 1:
        diagonals, offsets = [lowr_diag, main_diag, uppr_diag], [-1, 0, 1]
    else:
        cornr_ele = -0.5 * np.exp(2j * np.pi * phase)
        diagonals = [np.conj(cornr_ele), lowr_diag, main_diag, uppr_diag, cornr_ele]
        offsets = [-N + 1, -1, 0, 1, N - 1]

    Hh = scipy.sparse.diags(diagonals=diagonals, offsets=offsets, shape=(N, N),
                            dtype=np.complex128, format="csr")
    _, psiH = scipy.sparse.linalg.eigsh(Hh, k=1, which="SA")   # smallest eigenpair only
    return psiH[:, 0]


def haar(N, rng=None, seed=None):
    """Haar-random pure state in dimension ``N``.

    Draws 2N real Gaussians and normalises them, i.e. a uniform point on the
    unit sphere in C^N.

    Parameters
    ----------
    N : int
        Hilbert-space dimension.
    rng : numpy.random.Generator, optional
        Generator to draw from. Pass one (and reuse it) to get different states
        on successive calls.
    seed : int, optional
        Used only when ``rng`` is ``None``.

    Notes
    -----
    If neither ``rng`` nor ``seed`` is given, the seed defaults to **42**, so
    repeated calls return the *same* state (reproducible by design).
    """
    if rng is None:
        rng = np.random.default_rng(seed=42 if seed is None else seed)
    z = rng.standard_normal(2 * N)
    z /= np.linalg.norm(z)
    return z[:N] + 1j * z[N:]
