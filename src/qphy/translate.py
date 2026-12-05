"""Position (Tq) and momentum (Tp) translations on toral phase space.

``Tq**r`` shifts q by r units (1/N each); ``Tp**r`` shifts p by r units.
Shifting past the boundary picks up the quasi-periodic phase set by
``beta`` (for Tq) or ``alpha`` (for Tp). Negative ``r`` is allowed.
"""
import numpy as np

__all__ = ["TqMatrix", "TpMatrix", "qTranslate", "pTranslate"]


def _wrap_phase(N, r, theta, dtype, target):
    """Phase of each element under a cyclic shift by ``r``.

    ``theta`` is the phase accumulated per full wrap-around. Elements that wrap
    one extra time get one more factor. ``target=True`` indexes by the position
    after the roll, ``False`` by the position before it.
    """
    phase = np.full(N, np.exp(1j * theta * (r // N)), dtype=dtype)
    wrapped = np.exp(1j * theta * (r // N + 1))
    if target:
        phase[:r % N] = wrapped
    else:
        phase[N - (r % N):] = wrapped
    return phase


def _index_phase(N, theta_shift, sign, r, dtype):
    """exp(sign*2j*pi*(theta_shift/N + n) * r) with n = m/N, m = 0..N-1."""
    n = np.linspace(0, 1, N, endpoint=False)
    return np.exp(sign * 2j * np.pi * (theta_shift / N + n) * r).astype(dtype, copy=False)


def TqMatrix(N, beta=0, r=1, qBasis=True, dtype=np.complex128):
    """Matrix of the spatial translation ``Tq**r`` (N x N).

    Parameters
    ----------
    N : int
        Hilbert-space dimension.
    beta : float
        Quasi-periodicity angle in q.
    r : int
        Number of units to translate by (may be negative or >= N).
    qBasis : bool
        Return the matrix in the q basis (``True``) or p basis (``False``).
    dtype : numpy dtype
        Complex dtype of the result.
    """
    if qBasis:
        phase = _wrap_phase(N, r, -2 * np.pi * beta, dtype, target=False)
        return np.roll(np.diag(phase), r, axis=0)
    return np.diag(_index_phase(N, beta, -1, r, dtype))


def TpMatrix(N, alpha=0, r=1, qBasis=True, dtype=np.complex128):
    """Matrix of the momentum translation (boost) ``Tp**r`` (N x N).

    Same arguments as :func:`TqMatrix`, with ``alpha`` the quasi-periodicity
    angle in p.
    """
    if qBasis:
        return np.diag(_index_phase(N, alpha, +1, r, dtype))
    phase = _wrap_phase(N, r, 2 * np.pi * alpha, dtype, target=False)
    return np.roll(np.diag(phase), r, axis=0)


def qTranslate(x, beta=0, r=1, qBasis=True, dtype=np.complex128):
    """Translate a state or operator in q by ``r`` units without building ``Tq``.

    Parameters
    ----------
    x : ndarray
        State of shape (N,) or operator of shape (N,N), in the basis given by ``qBasis``.
        Operators are conjugated: ``Tq x Tq^dagger``.
    beta : float
        Quasi-periodicity angle in q.
    r : int
        Units to translate by.
    qBasis : bool
        Whether ``x`` is in the q basis (``True``) or p basis (``False``).
    dtype : numpy dtype
        Complex dtype of the phase factors.

    Raises
    ------
    ValueError
        If ``x`` is not 1D or 2D.
    """
    x = np.asarray(x)
    N = len(x)
    if x.ndim not in (1, 2):
        raise ValueError("Argument x in qTranslate should either be of shape (N,) or (N,N)")

    if qBasis:
        phase = _wrap_phase(N, r, -2 * np.pi * beta, dtype, target=True)
        if x.ndim == 1:
            return np.roll(x, r) * phase
        return np.roll(x, r, axis=(0, 1)) * phase.reshape(-1, 1) * phase.reshape(1, -1).conj()

    if x.ndim == 1:
        return x * _index_phase(N, beta, -1, r, dtype)
    n = np.linspace(0, 1, N, endpoint=False)
    delta_n = n.reshape(1, -1) - n.reshape(-1, 1)
    return np.exp(2j * np.pi * delta_n * r).astype(dtype, copy=False) * x


def pTranslate(x, alpha=0, r=1, qBasis=True, dtype=np.complex128):
    """Translate a state or operator in p (boost) by ``r`` units.

    Same arguments as :func:`qTranslate`, with ``alpha`` the quasi-periodicity
    angle in p.
    """
    x = np.asarray(x)
    N = len(x)
    if x.ndim not in (1, 2):
        raise ValueError("Argument x in pTranslate should either be of shape (N,) or (N,N)")

    if qBasis:
        if x.ndim == 1:
            return x * _index_phase(N, alpha, +1, r, dtype)
        n = np.linspace(0, 1, N, endpoint=False)
        delta_n = n.reshape(-1, 1) - n.reshape(1, -1)
        return np.exp(2j * np.pi * delta_n * r).astype(dtype, copy=False) * x

    phase = _wrap_phase(N, r, 2 * np.pi * alpha, dtype, target=True)
    if x.ndim == 1:
        return np.roll(x, r) * phase
    return np.roll(x, r, axis=(0, 1)) * phase.reshape(-1, 1) * phase.reshape(1, -1).conj()
