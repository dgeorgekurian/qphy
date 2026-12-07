"""
Translate quantum states and operators in finite-dimensional phase space.

Provides position translations and momentum translations, including
the quasiperiodic boundary phases associated with toral phase space.
"""

import numpy as np

__all__ = ["tq_matrix", "tp_matrix", "qtranslate", "ptranslate"]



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
    """Construct phase factors for an integer shift of a discrete index grid

    exp(sign*2j*pi*(theta_shift/N + n) * r) with n = m/N, m = 0..N-1."""
    n = np.linspace(0, 1, N, endpoint=False)
    return np.exp(sign * 2j * np.pi * (theta_shift / N + n) * r).astype(dtype, copy=False)



def tq_matrix(N, beta=0, r=1, qBasis=True, dtype=np.complex128):
    """
    Construct the position-translation operator.

    Parameters
    ----------
    N : int
        Hilbert-space dimension.

    beta : float, optional
        Quasiperiodic boundary phase associated with momentum.

    r : int, optional
        Integer translation in position.

    qBasis : bool, optional
        If True, construct the operator in the position basis.
        Otherwise, construct it in the momentum basis.

    dtype : data-type, optional
        Data type of the returned matrix.

    Returns
    -------
    ndarray of shape ``(N, N)``
        Position-translation operator ``Tq``

    Notes
    -----
    - The operator translates position indices by ``r``, including the appropriate boundary phase when the translated index wraps around the finite grid.
    - Negative values of ``r`` correspond to translations in the opposite direction.

    Examples
    --------
    >>> Tq = tq_matrix(N, beta=0.2, r=1)
    """

    if qBasis:
        phase = _wrap_phase(N, r, -2 * np.pi * beta, dtype, target=False)
        return np.roll(np.diag(phase), r, axis=0)
    return np.diag(_index_phase(N, beta, -1, r, dtype))



def tp_matrix(N, alpha=0, r=1, qBasis=True, dtype=np.complex128):
    """
    Construct the momentum-translation operator.

    Parameters
    ----------
    N : int
        Hilbert-space dimension.

    alpha : float, optional
        Quasiperiodic boundary phase associated with position.

    r : int, optional
        Integer translation in momentum.

    qBasis : bool, optional
        If True, construct the operator in the position basis.
        Otherwise, construct it in the momentum basis.

    dtype : data-type, optional
        Data type of the returned matrix.

    Returns
    -------
    ndarray of shape ``(N, N)``
        Momentum-translation operator ``Tp``

    Notes
    -----
    - The operator translates momentum indices by ``r``, including the appropriate boundary phase when the translated index wraps around the finite grid.
    - Negative values of ``r`` correspond to translations in the opposite direction.

    Examples
    --------
    >>> Tp = tp_matrix(N, alpha=0.2, r=1)
    """

    if qBasis:
        return np.diag(_index_phase(N, alpha, +1, r, dtype))
    phase = _wrap_phase(N, r, 2 * np.pi * alpha, dtype, target=False)
    return np.roll(np.diag(phase), r, axis=0)



def qtranslate(x, beta=0, r=1, qBasis=True, dtype=np.complex128):
    """
    Translate a quantum state or operator in position.

    Parameters
    ----------
    x : ndarray
        Input state or operator.

    beta : float, optional
        Quasiperiodic boundary phase associated with momentum.

    r : int, optional
        Integer translation in position.

    qBasis : bool, optional
        If True, interpret ``x`` in the position basis.
        Otherwise, interpret ``x`` in the momentum basis.

    dtype : data-type, optional
        Data type used for the translation operation.

    Returns
    -------
    ndarray
        Translated state or operator, with the same shape as ``x``

    Notes
    -----
    - This function applies the position-translation operator ``Tq`` directly to the input array.
    - Negative values of ``r`` correspond to translations in the opposite direction.

    Examples
    --------
    >>> psi_translated = qtranslate(psi, beta=0.2, r=1)
    """

    x = np.asarray(x)
    N = len(x)
    if x.ndim not in (1, 2):
        raise ValueError("Argument x in qtranslate should either be of shape (N,) or (N,N)")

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



def ptranslate(x, alpha=0, r=1, qBasis=True, dtype=np.complex128):
    """
    Translate a quantum state or operator in momentum.

    Parameters
    ----------
    x : ndarray
        Input state or operator.

    alpha : float, optional
        Quasiperiodic boundary phase associated with position.

    r : int, optional
        Integer translation in momentum.

    qBasis : bool, optional
        If True, interpret ``x`` in the position basis.
        Otherwise, interpret it in the momentum basis.

    dtype : data-type, optional
        Data type used for the translation operation.

    Returns
    -------
    ndarray
        Translated state or operator, with the same shape as ``x``

    Notes
    -----
    - This function applies the momentum-translation operator ``Tp`` directly to the input array.
    - Negative values of ``r`` correspond to translations in the opposite direction.

    Examples
    --------
    >>> psi_translated = ptranslate(psi, alpha=0.2, r=1)
    """
    
    x = np.asarray(x)
    N = len(x)
    if x.ndim not in (1, 2):
        raise ValueError("Argument x in ptranslate should either be of shape (N,) or (N,N)")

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
