"""
Transform quantum states and operators between position and momentum representations.

Implements discrete Fourier transformations using FFT with quasiperiodic
boundary phases for finite-dimensional quantum systems.
"""

import numpy as np

__all__ = ["q2p", "p2q", "q2p_phase", "p2q_phase"]



def _params(alpha, beta, dim):
    """Normalise alpha/beta: floats for dim=1, length-2 arrays for dim=2
    (a scalar is broadcast to both axes)."""
    if dim == 1:
        return float(alpha), float(beta)
    return (np.broadcast_to(np.asarray(alpha, dtype=float), (2,)),
            np.broadcast_to(np.asarray(beta, dtype=float), (2,)))



def _dims(x, optr, name, n_sys):
    """Return the list of subsystem dimensions of ``x`` and validate its shape."""
    if not optr:                # x is a state vector
        if n_sys == 1:          # single-partite state vector
            if x.ndim == 1:     # only one state is provided
                return x.shape
            if x.ndim == 2:     # multiple states are provided as columns in a matrix
                return x.shape[:1]
            raise ValueError(f"{name}: x must have dimension 1 or 2 when n_sys=1 and optr=False, got {x.ndim}")
        elif x.ndim == n_sys:   # multipartite state vector
            return x.shape
        raise ValueError(f"{name}: x must have same dimension as n_sys when optr=False, got {x.ndim}")
    
    if x.ndim != 2*n_sys:
        raise ValueError(f"{name}: x must have dimension equal to  2*n_sys when optr=True, got {x.shape}")
    if x.ndim == 2 and x.shape[0] == x.shape[1]:
        return x.shape[:1]
    if x.ndim == 4 and x.shape[:2] == x.shape[2:]:
        return x.shape[:2]
    raise ValueError(f"{name}: x must have shape (N,N) or (N1,N2,N1,N2) when optr=True, got {x.shape}")



def q2p_phase(N, alpha=0, beta=0, optr=False):
    """
    Compute the phase factors required for transforming from position to momentum representation.

    Parameters
    ----------
    N : int or sequence of int
        Hilbert-space dimensions of subsystems: ``N`` or ``(N1,)`` for 1D,
        and ``(N1, N2)`` for 2D. A state's ``.shape`` can be passed directly.

    alpha, beta : float or sequence of float, optional
        Quasiperiodic boundary phases associated with the position and momentum
        representations, respectively (``0 ≤ alpha, beta < 1``). For 2D systems,
        pass a length-2 sequence or a scalar (which broadcasts to both axes).

    optr : bool, optional
        If True, construct phase factors for operator transformations.

    Returns
    -------
    pre, post : ndarray or int
        Pre-FFT and post-FFT phase factors. Each is returned as the scalar 
        ``1`` when it's an identity matrix; otherwise, an array of shape:
        - ``(N,)`` when ``optr=False`` & dim=1
        - ``(N1, N2)`` when ``optr=False`` & dim=2
        - ``(N, N)`` when ``optr=True`` & dim=1
        - ``(N1, N2, N1, N2)`` when ``optr=True`` & dim=2

    Notes
    -----
    These phase factors account for the quasiperiodic boundary
    conditions in the discrete Fourier transformation.
    """
    
    N = tuple(int(n) for n in np.atleast_1d(N))
    dim = len(N)
    if dim not in (1, 2):
        raise ValueError("q2p_phase() & p2q_phase() only supports single/bi-partite systems at the moment")
    a, b = _params(alpha, beta, dim)
    tau = -2j * np.pi

    if dim == 1:
        n = np.linspace(0, 1, N[0], endpoint=False)
        if not optr:
            pre = np.exp(tau * b * n) if b != 0 else 1
            post = np.exp(tau * a * (b / N[0] + n)) if a != 0 else 1
        else:
            dn = n.reshape(-1, 1) - n.reshape(1, -1)          # (m - m')/N
            pre = np.exp(tau * b * dn) if b != 0 else 1
            post = np.exp(tau * a * dn) if a != 0 else 1
    else:
        n1, n2 = np.linspace(0, 1, N[0], endpoint=False), np.linspace(0, 1, N[1], endpoint=False)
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


def p2q_phase(N, alpha=0, beta=0, optr=False):
    """
    Compute the phase factors required for transforming from momentum to position representation.

    Parameters
    ----------
    N : int or sequence of int
        Hilbert-space dimensions of subsystems: ``N`` or ``(N1,)`` for 1D,
        and ``(N1, N2)`` for 2D. A state's ``.shape`` can be passed directly.

    alpha, beta : float or sequence of float, optional
        Quasiperiodic boundary phases associated with the position and momentum
        representations, respectively (``0 ≤ alpha, beta < 1``). For 2D systems,
        pass a length-2 sequence or a scalar (which broadcasts to both axes).

    optr : bool, optional
        If True, construct phase factors for operator transformations.

    Returns
    -------
    pre, post : ndarray or int
        Pre-FFT and post-FFT phase factors. Each is returned as the scalar 
        ``1`` when it's an identity matrix; otherwise, an array of shape:
        - ``(N,)`` when ``optr=False`` & dim=1
        - ``(N1, N2)`` when ``optr=False`` & dim=2
        - ``(N, N)`` when ``optr=True`` & dim=1
        - ``(N1, N2, N1, N2)`` when ``optr=True`` & dim=2

    Notes
    -----
    These phase factors account for the quasiperiodic boundary
    conditions in the discrete Fourier transformation.
    """

    pre, post = q2p_phase(N=N, alpha=beta, beta=alpha, optr=optr)
    return np.conj(pre), np.conj(post)


def q2p(x, alpha=0, beta=0, optr=False, pre=None, post=None, n_sys=1):
    """
    Transform a quantum state or operator from position to momentum representation.

    Parameters
    ----------
    x : ndarray
        Input state or operator in a single or multi-partite system.
        ``n_sys=1, optr=False``: state of shape ``(N,)`` or ``(N,M)``
        ``n_sys=1, optr=True`` : operator of shape ``(N,N)``
        ``n_sys=2, optr=False``: state of shape ``(N1,N2)``
        ``n_sys=2, optr=True`` : operator of shape ``(N1,N2,N1,N2)``

    alpha, beta : float, optional
        Quasiperiodic boundary phases associated with the position and momentum
        representations, respectively (``0 ≤ alpha, beta < 1``). For 2D systems,
        pass a length-2 sequence or a scalar (which broadcasts to both axes).

    optr : bool, optional
        If True, interpret ``x`` as an operator and transform both
        its row and column indices.

    pre, post : ndarray, optional
        Precomputed phase factors applied before and after the
        Fourier transformation, respectively. Use ``q2p_phase()`` to compute it.

    n_sys : int, optional
        Number of subsytems. That is n_sys should 2 for bi-partite systems,
        n for n-partite systems.

    Returns
    -------
    ndarray
        Transformed state or operator.

        Supported state shapes:
        - ``(N,)`` for a single state.
        - ``(N1, N2)`` for a bi-partite state.

        Supported operator shapes:
        - ``(N, N)`` for a single-system operator.
        - ``(N1, N2, N1, N2)`` for a bi-partite operator.

    Notes
    -----
    For a state, the transformation implements the discrete
    Fourier transformation with quasiperiodic boundary phases.

    For an operator, the transformation is

        ``x_p = U x_q U†``

    where ``U`` is the position-to-momentum transformation matrix.

    Examples
    --------
    Basis transformation for 1D system state:

    >>> psi_p = q2p(psi_q, alpha=0.2, beta=0.1)

    Basis transformation for a bi-partite state:

    >>> psi_p = q2p(psi_q, alpha=[0.2,0.3], beta=[0.1,0.5], n_sys=2)

    Pre-compute phases and evolve psi0 (faster for algorithm which involves 
    multiple function calls):

    >>> pre, post = q2p_phase(N=100, alpha=0.3, beta=0.1)
    >>> psi_p = q2p(psi_q, pre=pre, post=post)
    """

    x = np.asarray(x)
    N = _dims(x, optr, "q2p", n_sys)
    if pre is None or post is None:
        pre0, post0 = q2p_phase(N, alpha, beta, optr)
        pre = pre0 if pre is None else pre
        post = post0 if post is None else post

    if not optr:
        if n_sys == 1:
            if x.ndim == 2:
                pre = pre[:,None] if np.ndim(pre) == 1 else pre
                post = post[:,None] if np.ndim(post) == 1 else post
            return np.fft.fft(x * pre, norm="ortho", axis=0) * post
        return np.fft.fft2(x * pre, norm="ortho") * post

    if n_sys == 1:
        y = np.fft.fft(x * pre, norm="ortho", axis=0)        # FFT on each column
        return np.fft.ifft(y, norm="ortho", axis=1) * post   # inverse FFT on each row
    y = np.fft.fft2(x * pre, axes=(0, 1), norm="ortho")
    return np.fft.ifft2(y, axes=(2, 3), norm="ortho") * post



def p2q(x, alpha=0, beta=0, optr=False, pre=None, post=None, n_sys=1):
    """
    Transform a quantum state or operator from momentum to position representation.

    Parameters
    ----------
    x : ndarray
        Input state or operator in a single or multi-partite system.
        ``n_sys=1, optr=False``: state of shape ``(N,)`` or ``(N,M)``
        ``n_sys=1, optr=True`` : operator of shape ``(N,N)``
        ``n_sys=2, optr=False``: state of shape ``(N1,N2)``
        ``n_sys=2, optr=True`` : operator of shape ``(N1,N2,N1,N2)``

    alpha, beta : float, optional
        Quasiperiodic boundary phases associated with the position and momentum
        representations, respectively (``0 ≤ alpha, beta < 1``). For 2D systems,
        pass a length-2 sequence or a scalar (which broadcasts to both axes).

    optr : bool, optional
        If True, interpret x as an operator and transform both
        its row and column indices.

    pre, post : ndarray, optional
        Precomputed phase factors applied before and after the
        inverse Fourier transformation, respectively. Use ``p2q_phase()`` to compute it.

    n_sys : int, optional
        Number of subsytems. That is n_sys should 2 for bi-partite systems,
        3 for tripartite systems and so on

    Returns
    -------
    ndarray
        Transformed state or operator.

        Supported state shapes:
        - ``(N,)`` for a single state.
        - ``(N1, N2)`` for a bi-partite state.

        Supported operator shapes:
        - ``(N, N)`` for a single-system operator.
        - ``(N1, N2, N1, N2)`` for a bi-partite operator.

    Notes
    -----
    For an operator, the transformation is

        ``x_q = U† x_p U``

    where ``U`` is the position-to-momentum transformation matrix.

    This function implements the inverse of ``q2p``

    Examples
    --------
    Basis transformation for 1D system state:

    >>> psi_q = p2q(psi_p, alpha=0.2, beta=0.1)

    Basis transformation for a bi-partite state:

    >>> psi_q = p2q(psi_p, alpha=[0.2,0.3], beta=[0.1,0.5], n_sys=2)

    Pre-compute phases and evolve psi0 (faster for algorithm which involves 
    multiple function calls):
    
    >>> pre, post = p2q_phase(N=100, alpha=0.3, beta=0.1)
    >>> psi_q = p2q(psi_p, pre=pre, post=post)
    """

    x = np.asarray(x)
    N = _dims(x, optr, "p2q", n_sys)
    if pre is None or post is None:
        pre0, post0 = p2q_phase(N, alpha, beta, optr)
        pre = pre0 if pre is None else pre
        post = post0 if post is None else post

    if not optr:
        if n_sys == 1:
            if x.ndim == 2:
                pre = pre[:,None] if np.ndim(pre) == 1 else pre
                post = post[:,None] if np.ndim(post) == 1 else post
            return np.fft.ifft(x * pre, norm="ortho", axis=0) * post
        return np.fft.ifft2(x * pre, norm="ortho") * post

    if x.ndim == 2:
        y = np.fft.ifft(x * pre, norm="ortho", axis=0)
        return np.fft.fft(y, norm="ortho", axis=1) * post
    y = np.fft.ifft2(x * pre, axes=(0, 1), norm="ortho")
    return np.fft.fft2(y, axes=(2, 3), norm="ortho") * post