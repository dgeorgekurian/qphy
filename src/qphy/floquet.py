"""
Construct and evolve quantum Floquet operators for kicked maps.

Provides functions for constructing the Floquet operator of a
kicked quantum map and evolving quantum states under its dynamics.
"""

import numpy as np

from .transform import q2p, p2q, q2p_phase, p2q_phase

__all__ = ["kickedmap_optr", "kickedmap_evolve"]



def kickedmap_optr(N, V, f, K=1, T=1, alpha=0, beta=0, Q=1, P=1, qBasis=True, kickAfterFree=True):
    """
    Construct the Floquet operator of a kicked quantum map.

    Parameters
    ----------
    N : int
        Hilbert-space dimension.

    V : callable
        Position-dependent potential function ``V(q, K)``

    f : callable
        Momentum-dependent kinetic energy function ``f(p)``

    K : float, optional
        Kick strength.

    T : float, optional
        Time interval between successive kicks.

    alpha, beta : float, optional
        Quasiperiodic boundary phases associated with the position
        and momentum representations, respectively.
        ``0 ≤ alpha, beta < 1``

    Q, P : float, optional
        Maximum position and momentum coordinates on torus. Minimum
        coordinate value is assumed to be 0.

    qBasis : bool, optional
        If True, return the Floquet operator in the position basis.
        Otherwise, return it in the momentum basis.

    kickAfterFree : bool, optional
        If True, apply the kick after free evolution.
        If False, apply the kick before free evolution.

    Returns
    -------
    ndarray of shape ``(N, N)``
        Floquet operator in the selected basis.

    Notes
    -----
    - The floquet operator is constructed from the diagonal kick and free-evolution operators.
    - The kick operator is diagonal in the position basis, whereas the free-evolution operator is diagonal in the momentum basis.
    - The order of the two operations is determined by kickAfterFree.

    Examples
    --------
    >>> Uq = kickedmap_optr(N, V, f, K=1, T=1, qBasis=True)
    """

    n = np.linspace(0, 1, N, endpoint=False)    # index divided by N
    q = ((alpha / N + n) % 1) * Q               # position eigenvalues
    p = ((beta / N + n) % 1) * P                # momentum eigenvalues

    Uq = np.exp(-2j * np.pi * N * T * V(q, K))  # diagonal of kick (q basis)
    Up = np.exp(-2j * np.pi * N * T * f(p))     # diagonal of free evolution (p basis)

    # diag(a) @ M == a[:, None] * M   and   M @ diag(a) == M * a[None, :]  (avoids O(N^3) products)
    if qBasis:
        Free = p2q(x=np.diag(Up), alpha=alpha, beta=beta, optr=True, n_sys=1)
        return Uq[:, None] * Free if kickAfterFree else Free * Uq[None, :]
    else:
        Kick = q2p(x=np.diag(Uq), alpha=alpha, beta=beta, optr=True, n_sys=1)
        return Kick * Up[None, :] if kickAfterFree else Up[:, None] * Kick



def kickedmap_evolve(psi0, Uq, Up, dt=1, alpha=0, beta=0, phase=None, kickAfterFree=True):
    r"""
    Evolve a quantum state under repeated applications of a kicked map.

    Parameters
    ----------
    psi0 : ndarray of shape ``(N,)`` or ``(N, N)``
        Initial quantum state in the position basis. A two-dimensional
        array represents a bipartite state.

    Uq : ndarray of shape ``(N,)`` or ``(N, N)``
        Diagonal elements of kick evolution operator in position basis.
         A two-dimensional array represents a bipartite state.

    Up : ndarray of shape ``(N,)`` or ``(N, N)```
        Diagonal elements of free evolution operator in momentum basis.
        A two-dimensional array represents a bipartite state.

    dt : int, optional
        Number of evolution steps. Positive values correspond to
        forward evolution and negative values to backward evolution.

    alpha, beta : float, optional
        Quasiperiodic boundary phases associated with the position
        and momentum representations, respectively.
        ``0 ≤ alpha, beta < 1``

    phase : sequence of ndarray or None, optional
        Precomputed transformation phases used for changing between
        position and momentum representations. The expected order is
        ``[q2p_pre, q2p_post, p2q_pre, p2q_post]``. Use functions,
        ``q2p_phase`` and ``p2q_phase`` to compute these.

    kickAfterFree : bool, optional
        Determines the order of free evolution and kick application.

    Returns
    -------
    ndarray
        Evolved quantum state. The output has the same shape as ``psi0``

    Notes
    -----
    - The evolution is performed in the position representation, using momentum-space evolution where required.
    - For bipartite states, the evolution acts on the corresponding subsystem representation while preserving the array dimensions.
    - Precomputed transformation phases can be supplied through phase to avoid repeatedly evaluating them.

    Examples
    --------
    Evolve an initial state psi0 for 10 steps:

    >>> psi = kickedmap_evolve(psi0, Uq, Up, dt=10,
    ...                        alpha=0.3, beta=0.1)

    Precompute the transformation phases and reuse them:
    
    >>> phase = [
    ...     \*q2p_phase(N=100, alpha=0.3, beta=0.1),
    ...     \*p2q_phase(N=100, alpha=0.3, beta=0.1)
    ... ]
    >>> psi = psi0.copy()
    >>> for _ in range(10):
    ...     psi = kickedmap_evolve(psi, Uq, Up, phase=phase)
    """

    dt = int(dt)
    psi = np.asarray(psi0)
    n_sys = psi.ndim

    if phase is None:
        phase = [None] * 4
        phase[0], phase[1] = q2p_phase(Uq.shape, alpha=alpha, beta=beta)
        phase[2], phase[3] = p2q_phase(Uq.shape, alpha=alpha, beta=beta)

    def to_p(s):
        return q2p(s, pre=phase[0], post=phase[1], n_sys=n_sys)

    def to_q(s):
        return p2q(s, pre=phase[2], post=phase[3], n_sys=n_sys)

    for _ in range(abs(dt)):
        if dt > 0:        
            if kickAfterFree:
                psi = Uq * to_q(Up * to_p(psi))
            else:
                psi = to_q(Up * to_p(Uq * psi))
        elif dt < 0:
            if kickAfterFree:
                psi = to_q(Up.conj() * to_p(Uq.conj() * psi))
            else:
                psi = Uq.conj() * to_q(Up.conj() * to_p(psi))
        else:
            break
    return psi
