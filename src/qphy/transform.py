"""Q <-> P basis transformations on toral phase space.

All transforms are unitary (orthonormal FFTs) sandwiched between diagonal
phase factors (``pre`` before the FFT, ``post`` after it) that implement the
quasi-periodic boundary conditions set by ``alpha`` and ``beta``.
The phase factors depend only on the shape and (alpha, beta), so for repeated
calls compute them once with :func:`q2pPhase` / :func:`p2qPhase` and pass them
back via ``pre=`` / ``post=``.
"""
import numpy as np

__all__ = ["q2pTransform", "p2qTransform", "q2pPhase", "p2qPhase"]


def _grid(n):
    """Array with m-th element m/n (faster than ``np.arange(n)/n``)."""
    return np.linspace(0, 1, n, endpoint=False)


def _params(alpha, beta, dim):
    """Normalise alpha/beta: floats for dim=1, length-2 arrays for dim=2
    (a scalar is broadcast to both axes)."""
    if dim == 1:
        return float(alpha), float(beta)
    return (np.broadcast_to(np.asarray(alpha, dtype=float), (2,)),
            np.broadcast_to(np.asarray(beta, dtype=float), (2,)))


def _dims(x, optr, name):
    """Return the list of subsystem dimensions of ``x`` and validate its shape."""
    if not optr:
        if x.ndim in (1, 2):
            return x.shape
        raise ValueError(f"{name}: x must have shape (N,) or (N1,N2) when optr=False, got {x.shape}")
    if x.ndim == 2 and x.shape[0] == x.shape[1]:
        return x.shape[:1]
    if x.ndim == 4 and x.shape[:2] == x.shape[2:]:
        return x.shape[:2]
    raise ValueError(f"{name}: x must have shape (N,N) or (N1,N2,N1,N2) when optr=True, got {x.shape}")


def q2pPhase(N, alpha=0, beta=0, optr=False):
    """Pre-compute the phase factors used by :func:`q2pTransform`.

    Parameters
    ----------
    N : sequence of int
        Hilbert-space dimensions of the subsystems: ``[N1]`` (1D) or ``[N1, N2]`` (2D).
        A state's ``.shape`` can be passed directly.
    alpha, beta : float or length-2 sequence
        Quasi-periodicity angles (length-2 for 2D; a scalar is broadcast).
    optr : bool
        ``False`` for state vectors, ``True`` for operators (density matrices).

    Returns
    -------
    pre, post : ndarray or int
        Phase factors (the scalar ``1`` when the phase is trivial).
    """
    N = tuple(int(n) for n in np.atleast_1d(N))
    dim = len(N)
    if dim not in (1, 2):
        raise ValueError("q2pPhase() only supports 1 or 2 dimensions at the moment")
    a, b = _params(alpha, beta, dim)
    tau = -2j * np.pi

    if dim == 1:
        n = _grid(N[0])
        if not optr:
            pre = np.exp(tau * b * n) if b != 0 else 1
            post = np.exp(tau * a * (b / N[0] + n)) if a != 0 else 1
        else:
            dn = n.reshape(-1, 1) - n.reshape(1, -1)          # (m - m')/N
            pre = np.exp(tau * b * dn) if b != 0 else 1
            post = np.exp(tau * a * dn) if a != 0 else 1
    else:
        n1, n2 = _grid(N[0]), _grid(N[1])
        if not optr:
            n1, n2 = n1.reshape(-1, 1), n2.reshape(1, -1)
            pre = np.exp(tau * (b[0] * n1 + b[1] * n2)) if (b[0] != 0 or b[1] != 0) else 1
            post = (np.exp(tau * (a[0] * (b[0] / N[0] + n1) + a[1] * (b[1] / N[1] + n2)))
                    if (a[0] != 0 or a[1] != 0) else 1)
        else:
            dn1 = n1.reshape(-1, 1, 1, 1) - n1.reshape(1, 1, -1, 1)
            dn2 = n2.reshape(1, -1, 1, 1) - n2.reshape(1, 1, 1, -1)
            pre = np.exp(tau * (b[0] * dn1 + b[1] * dn2)) if (b[0] != 0 or b[1] != 0) else 1
            post = np.exp(tau * (a[0] * dn1 + a[1] * dn2)) if (a[0] != 0 or a[1] != 0) else 1
    return pre, post


def p2qPhase(N, alpha=0, beta=0, optr=False):
    """Pre-compute the phase factors used by :func:`p2qTransform`.

    Same arguments and return values as :func:`q2pPhase`. The p->q phases are the
    complex conjugates of the q->p phases with ``alpha`` and ``beta`` swapped.
    """
    pre, post = q2pPhase(N, beta, alpha, optr)
    return np.conj(pre), np.conj(post)


def q2pTransform(x, alpha=0, beta=0, optr=False, pre=None, post=None):
    """Transform a state or operator from the q basis to the p basis.

    Parameters
    ----------
    x : ndarray
        ``optr=False``: state of shape (N,) or (N1,N2).
        ``optr=True`` : operator of shape (N,N) or (N1,N2,N1,N2).
    alpha, beta : float or length-2 sequence
        Quasi-periodicity angles (see package docstring).
    optr : bool
        Treat ``x`` as an operator (``F x F^dagger``) instead of a state (``F x``).
    pre, post : ndarray, optional
        Pre-computed phase factors from :func:`q2pPhase`. Any that are ``None``
        are computed here.

    Returns
    -------
    ndarray
        Transformed state/operator, same shape as ``x``.

    Raises
    ------
    ValueError
        If the shape of ``x`` is incompatible with ``optr``.
    """
    x = np.asarray(x)
    N = _dims(x, optr, "q2pTransform")
    if pre is None or post is None:
        pre0, post0 = q2pPhase(N, alpha, beta, optr)
        pre = pre0 if pre is None else pre
        post = post0 if post is None else post

    if not optr:
        fft = np.fft.fft if x.ndim == 1 else np.fft.fft2
        return fft(x * pre, norm="ortho") * post
    if x.ndim == 2:
        y = np.fft.fft(x * pre, norm="ortho", axis=0)        # FFT on each column
        return np.fft.ifft(y, norm="ortho", axis=1) * post   # inverse FFT on each row
    y = np.fft.fft2(x * pre, axes=(0, 1), norm="ortho")
    return np.fft.ifft2(y, axes=(2, 3), norm="ortho") * post


def p2qTransform(x, alpha=0, beta=0, optr=False, pre=None, post=None):
    """Transform a state or operator from the p basis to the q basis.

    Exact inverse of :func:`q2pTransform` for the same ``alpha``, ``beta``.
    Arguments are as in :func:`q2pTransform`, except that ``pre``/``post``
    come from :func:`p2qPhase`.
    """
    x = np.asarray(x)
    N = _dims(x, optr, "p2qTransform")
    if pre is None or post is None:
        pre0, post0 = p2qPhase(N, alpha, beta, optr)
        pre = pre0 if pre is None else pre
        post = post0 if post is None else post

    if not optr:
        ifft = np.fft.ifft if x.ndim == 1 else np.fft.ifft2
        return ifft(x * pre, norm="ortho") * post
    if x.ndim == 2:
        y = np.fft.ifft(x * pre, norm="ortho", axis=0)
        return np.fft.fft(y, norm="ortho", axis=1) * post
    y = np.fft.ifft2(x * pre, axes=(0, 1), norm="ortho")
    return np.fft.fft2(y, axes=(2, 3), norm="ortho") * post
