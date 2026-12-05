"""Kicked-map Floquet operator and time evolution on toral phase space."""
import numpy as np

from .transform import q2pTransform, p2qTransform, q2pPhase, p2qPhase

__all__ = ["KickedMapOptr", "evolveKickedMap"]


def KickedMapOptr(N, V, f, K=1, T=1, alpha=0, beta=0, Q=1, P=1, qBasis=True, kickAfterFree=True):
    """Floquet operator of a kicked map, as an (N, N) matrix.

    ``U = exp(-2j*pi*N*T*V(q,K)) . exp(-2j*pi*N*T*f(p))`` (kick after free evolution)
    or the reverse order, with the free part diagonal in p and the kick diagonal in q.

    Parameters
    ----------
    N : int
        Hilbert-space dimension.
    V : callable
        Potential, ``V(q, K)``; depends on q and the kick strength only.
    f : callable
        Kinetic energy, ``f(p)``; depends on p only.
    K : float
        Kick strength passed to ``V``.
    T : float
        Time between kicks (scales the effective Planck constant).
    alpha, beta : float
        Quasi-periodicity angles in p and q.
    Q, P : float
        Phase-space extents (q in [0, Q), p in [0, P)).
    qBasis : bool
        Return ``U`` in the q basis (``True``) or p basis (``False``).
    kickAfterFree : bool
        ``True``: kick acts after the free evolution; ``False``: before it.

    Returns
    -------
    ndarray of shape (N, N)
        Unitary Floquet matrix.
    """
    n = np.linspace(0, 1, N, endpoint=False)    # index divided by N
    q = ((alpha / N + n) % 1) * Q               # position eigenvalues
    p = ((beta / N + n) % 1) * P                # momentum eigenvalues

    Uq = np.exp(-2j * np.pi * N * T * V(q, K))  # diagonal of kick (q basis)
    Up = np.exp(-2j * np.pi * N * T * f(p))     # diagonal of free evolution (p basis)

    # diag(a) @ M == a[:, None] * M   and   M @ diag(a) == M * a[None, :]  (avoids O(N^3) products)
    if qBasis:
        Free = p2qTransform(np.diag(Up), alpha, beta, optr=True)
        return Uq[:, None] * Free if kickAfterFree else Free * Uq[None, :]
    Kick = q2pTransform(np.diag(Uq), alpha, beta, optr=True)
    return Kick * Up[None, :] if kickAfterFree else Up[:, None] * Kick


def evolveKickedMap(psi0, Uq, Up, dt=1, alpha=0, beta=0, phase=None, kickAfterFree=True):
    """Evolve a state ``dt`` kicks forward (``dt > 0``) or backward (``dt < 0``).

    Input and output states are in the q basis.

    Parameters
    ----------
    psi0 : ndarray
        Initial state, shape (N,) or (N1,N2).
    Uq : ndarray
        Diagonal of the kick propagator in the q basis (same shape as ``psi0``).
    Up : ndarray
        Diagonal of the free propagator in the p basis (same shape as ``psi0``).
    dt : int
        Number of periods; negative evolves backward (uses the inverse map).
    alpha, beta : float or length-2 sequence
        Quasi-periodicity angles (only used when ``phase`` is ``None``).
    phase : list, optional
        Pre-computed ``[q2p_pre, q2p_post, p2q_pre, p2q_post]`` from
        :func:`q2pPhase` / :func:`p2qPhase` (for speed in long runs).
    kickAfterFree : bool
        Whether the stroboscopic map is "kick after free" (``True``) or
        "free after kick" (``False``).

    Returns
    -------
    ndarray
        Evolved state, same shape as ``psi0``.
    """
    dt = int(dt)
    psi = np.asarray(psi0)

    if phase is None:
        phase = [None] * 4
        phase[0], phase[1] = q2pPhase(Uq.shape, alpha=alpha, beta=beta)
        phase[2], phase[3] = p2qPhase(Uq.shape, alpha=alpha, beta=beta)

    def to_p(s):
        return q2pTransform(s, pre=phase[0], post=phase[1])

    def to_q(s):
        return p2qTransform(s, pre=phase[2], post=phase[3])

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
