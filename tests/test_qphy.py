import numpy as np
import pytest
import qphy

rng = np.random.default_rng(0)
cplx = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)


@pytest.mark.parametrize("optr,shape", [(False, (7,)), (False, (3, 4)), (True, (6, 6)), (True, (2, 3, 2, 3))])
def test_q2p_p2q_roundtrip(optr, shape):
    x = cplx(*shape)
    two_d = len(shape) in (3, 4) or (not optr and len(shape) == 2)
    a, b = ((0.13, 0.2), (0.31, 0.4)) if two_d else (0.13, 0.31)
    y =qphy.p2qTransform(qphy.q2pTransform(x, a, b, optr), a, b, optr)
    assert np.allclose(x, y)


def test_2d_defaults_and_bad_shape():
    assert qphy.q2pTransform(np.ones((3, 4))).shape == (3, 4)   # alpha=beta=0 default works in 2D
    with pytest.raises(ValueError):
       qphy.q2pTransform(np.ones((3, 4)), optr=True)


def test_translation_functions_match_matrices():
    N, a, b = 8, 0.2, 0.35
    x = cplx(N); rho = np.outer(x, x.conj())
    for r in (-3, 0, 3, 11):
        assert np.allclose(qphy.qTranslate(x, b, r),qphy.TqMatrix(N, b, r) @ x)
        assert np.allclose(qphy.pTranslate(x, a, r),qphy.TpMatrix(N, a, r) @ x)
        Tq =qphy.TqMatrix(N, b, r)
        assert np.allclose(qphy.qTranslate(rho, b, r), Tq @ rho @ Tq.conj().T)
        Tp =qphy.TpMatrix(N, a, r, qBasis=False)
        assert np.allclose(qphy.pTranslate(rho, a, r, qBasis=False), Tp @ rho @ Tp.conj().T)


@pytest.mark.parametrize("qBasis", [True, False])
def test_husimi_sparse_dense_state_density(qBasis):
    N, a, b = 10, 0.2, 0.3
    psi =qphy.state.haar(N, seed=1)
    kw = dict(alpha=a, beta=b, qBasis=qBasis)
    Hs, _ =qphy.husimi.husimi(psi, useSparse=True, sparseThreshold=0, **kw)
    Hd, _ =qphy.husimi.husimi(psi, useSparse=False, **kw)
    Hr, _ =qphy.husimi.husimi(np.outer(psi, psi.conj()), useSparse=False, **kw)
    assert np.allclose(Hs, Hd, atol=1e-5) and np.allclose(Hd, Hr, atol=1e-5)


def test_floquet_unitary_and_evolution():
    N, a, b = 12, 0.1, 0.2
    V = lambda q, K: -K * np.cos(2 * np.pi * q) / (4 * np.pi ** 2)
    f = lambda p: p ** 2 / 2
    for kaf in (True, False):
        Uq_m =qphy.floquet.KickedMapOptr(N, V, f, K=2, alpha=a, beta=b, kickAfterFree=kaf)
        Up_m =qphy.floquet.KickedMapOptr(N, V, f, K=2, alpha=a, beta=b, kickAfterFree=kaf, qBasis=False)
        assert np.allclose(Uq_m @ Uq_m.conj().T, np.eye(N))
        assert np.allclose(Up_m @ Up_m.conj().T, np.eye(N))
        # p-basis matrix == F U_q F^dagger
        assert np.allclose(Up_m,qphy.q2pTransform(Uq_m, a, b, optr=True))
        n = np.linspace(0, 1, N, endpoint=False)
        Uq = np.exp(-2j * np.pi * N * V((a / N + n) % 1, 2))
        Up = np.exp(-2j * np.pi * N * f((b / N + n) % 1))
        psi =qphy.state.haar(N, seed=3)
        out =qphy.floquet.evolveKickedMap(psi, Uq, Up, dt=3, alpha=a, beta=b, kickAfterFree=kaf)
        assert np.allclose(out, np.linalg.matrix_power(Uq_m, 3) @ psi)
        back =qphy.floquet.evolveKickedMap(out, Uq, Up, dt=-3, alpha=a, beta=b, kickAfterFree=kaf)
        assert np.allclose(back, psi)


def test_entropies_and_states():
    N = 6
    assert np.isclose(qphy.entropy.neumann(np.eye(N) / N), np.log(N))
    assert np.isclose(qphy.entropy.shannon(np.full(N, 1 / N)), np.log(N))
    psi =qphy.state.coherent(N, 0.1, 0.2)
    assert np.isclose(np.linalg.norm(psi), 1)
    assert np.isclose(np.linalg.norm(qphy.state.haar(N, rng=rng)), 1)
    with pytest.raises(ValueError):
       qphy.state.coherent(2)
