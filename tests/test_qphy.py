import numpy as np
import pytest
import qphy
import scipy

rng = np.random.default_rng(0)
cplx = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)


# ==============================================================================
# 1. TRANSFORM MODULE (q2p, p2q, q2p_phase, p2q_phase)
# ==============================================================================

@pytest.mark.parametrize(
    "optr, n_sys, shape",
    [
        (False, 1, (7,)),           # 1D single state
        (False, 1, (7, 4)),        # 1D batch of column states (rectangular)
        (False, 1, (7, 7)),        # 1D batch of column states (square N == M edge case)
        (False, 2, (3, 4)),        # 2D bipartite state
        (True,  1, (6, 6)),        # 1D operator
        (True,  2, (2, 3, 2, 3)),  # 2D bipartite operator
    ],
)
def test_q2p_p2q_roundtrip(optr, n_sys, shape):
    x = cplx(*shape)
    a, b = ((0.13, 0.2), (0.31, 0.4)) if n_sys == 2 else (0.13, 0.31)
    y = qphy.p2q(qphy.q2p(x, a, b, optr=optr, n_sys=n_sys), a, b, optr=optr, n_sys=n_sys)
    assert y.shape == shape
    assert np.allclose(x, y)


def test_q2p_batch_matches_single_column_loop():
    N, M = 10, 6
    a, b = 0.23, 0.41
    batch_q = cplx(N, M)

    batch_p = qphy.q2p(batch_q, alpha=a, beta=b, n_sys=1)
    expected_p = np.column_stack([qphy.q2p(batch_q[:, j], alpha=a, beta=b, n_sys=1) for j in range(M)])
    assert np.allclose(batch_p, expected_p)

    batch_q_back = qphy.p2q(batch_p, alpha=a, beta=b, n_sys=1)
    expected_q = np.column_stack([qphy.p2q(batch_p[:, j], alpha=a, beta=b, n_sys=1) for j in range(M)])
    assert np.allclose(batch_q_back, expected_q)


def test_precomputed_phases_and_identity_shortcuts():
    # Zero phases should return scalar 1
    pre0, post0 = qphy.q2p_phase(8, alpha=0, beta=0)
    assert pre0 == 1 and post0 == 1

    # Non-zero phases precomputed vs inline (1D batch & 2D bipartite)
    psi_1d = cplx(8, 3)
    pre1, post1 = qphy.q2p_phase(8, alpha=0.2, beta=0.35)
    assert np.allclose(
        qphy.q2p(psi_1d, pre=pre1, post=post1, n_sys=1),
        qphy.q2p(psi_1d, alpha=0.2, beta=0.35, n_sys=1),
    )

    psi_2d = cplx(4, 5)
    pre2, post2 = qphy.p2q_phase((4, 5), alpha=[0.1, 0.2], beta=[0.3, 0.4])
    assert np.allclose(
        qphy.p2q(psi_2d, pre=pre2, post=post2, n_sys=2),
        qphy.p2q(psi_2d, alpha=[0.1, 0.2], beta=[0.3, 0.4], n_sys=2),
    )


def test_transform_shape_validation():
    # Default n_sys=1 treats (3, 4) as 3D-length column batch of 4 states
    assert qphy.q2p(np.ones((3, 4))).shape == (3, 4)

    with pytest.raises(ValueError):
        qphy.q2p(np.ones((3, 4, 5)), n_sys=1, optr=False)
    with pytest.raises(ValueError):
        qphy.q2p(np.ones((3, 4, 5)), n_sys=2, optr=False)
    with pytest.raises(ValueError):
        qphy.q2p(np.ones((3, 4)), n_sys=1, optr=True)
    with pytest.raises(ValueError):
        qphy.q2p(np.ones((2, 3, 2, 4)), n_sys=2, optr=True)
    with pytest.raises(ValueError):
        qphy.q2p_phase((3, 4, 5))


# ==============================================================================
# 2. TRANSLATE MODULE (tq_matrix, tp_matrix, qtranslate, ptranslate)
# ==============================================================================

def test_translation_functions_match_matrices():
    N, a, b = 8, 0.2, 0.35
    x = cplx(N)
    rho = np.outer(x, x.conj())

    for r in (-11, -3, 0, 3, 11):
        # Position translations in qBasis and pBasis
        Tq_q = qphy.translate.tq_matrix(N, b, r, qBasis=True)
        Tq_p = qphy.translate.tq_matrix(N, b, r, qBasis=False)
        assert np.allclose(qphy.qtranslate(x, b, r, qBasis=True), Tq_q @ x)
        assert np.allclose(qphy.qtranslate(x, b, r, qBasis=False), Tq_p @ x)
        assert np.allclose(qphy.qtranslate(rho, b, r, qBasis=True), Tq_q @ rho @ Tq_q.conj().T)
        assert np.allclose(qphy.qtranslate(rho, b, r, qBasis=False), Tq_p @ rho @ Tq_p.conj().T)

        # Momentum translations in qBasis and pBasis
        Tp_q = qphy.translate.tp_matrix(N, a, r, qBasis=True)
        Tp_p = qphy.translate.tp_matrix(N, a, r, qBasis=False)
        assert np.allclose(qphy.ptranslate(x, a, r, qBasis=True), Tp_q @ x)
        assert np.allclose(qphy.ptranslate(x, a, r, qBasis=False), Tp_p @ x)
        assert np.allclose(qphy.ptranslate(rho, a, r, qBasis=True), Tp_q @ rho @ Tp_q.conj().T)
        assert np.allclose(qphy.ptranslate(rho, a, r, qBasis=False), Tp_p @ rho @ Tp_p.conj().T)

    with pytest.raises(ValueError):
        qphy.qtranslate(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError):
        qphy.ptranslate(np.zeros((2, 2, 2)))


# ==============================================================================
# 3. HUSIMI MODULE (kernel, husimi)
# ==============================================================================

@pytest.mark.parametrize("qBasis", [True, False])
def test_husimi_sparse_state_density_and_sampling(qBasis):
    N, a, b = 12, 0.2, 0.3
    psi = qphy.state.haar(N, seed=1)
    rho = np.outer(psi, psi.conj())
    kw = dict(alpha=a, beta=b, qBasis=qBasis)

    # Full grid: pure state vs density matrix
    Hs = qphy.husimi.husimi(psi, **kw)
    Hr = qphy.husimi.husimi(rho, **kw)
    assert Hs.shape == (N, N)
    assert np.allclose(Hs, Hr, atol=1e-5)

    # Precomputed sparse kernel & strided list sampling [sample_q, sample_p]
    ker_grid = qphy.husimi.kernel(N, sample=[2, 3], **kw)
    H_sampled = qphy.husimi.husimi(psi, ker=ker_grid, sample=[2, 3], **kw)
    assert H_sampled.shape == (N // 3, N // 2)
    assert np.allclose(H_sampled, Hs[::3, ::2], atol=1e-5)

    # Explicit q_idx / p_idx grid
    q_idx, p_idx = np.array([0, 4, 8]), np.array([1, 7])
    H_idx = qphy.husimi.husimi(rho, q_idx=q_idx, p_idx=p_idx, **kw)
    assert H_idx.shape == (2, 3)
    assert np.allclose(H_idx, Hs[np.ix_(p_idx, q_idx)], atol=1e-5)


# ==============================================================================
# 4. FLOQUET MODULE (kickedmap_optr, kickedmap_evolve)
# ==============================================================================

def test_floquet_unitary_and_1d_evolution():
    N, a, b = 12, 0.1, 0.2
    V = lambda q, K: -K * np.cos(2 * np.pi * q) / (4 * np.pi ** 2)
    f = lambda p: p ** 2 / 2

    for kaf in (True, False):
        Uq_m = qphy.floquet.kickedmap_optr(N, V, f, K=2, alpha=a, beta=b, kickAfterFree=kaf)
        Up_m = qphy.floquet.kickedmap_optr(N, V, f, K=2, alpha=a, beta=b, kickAfterFree=kaf, qBasis=False)
        assert np.allclose(Uq_m @ Uq_m.conj().T, np.eye(N))
        assert np.allclose(Up_m @ Up_m.conj().T, np.eye(N))
        assert np.allclose(Up_m, qphy.q2p(Uq_m, a, b, optr=True, n_sys=1))

        n = np.linspace(0, 1, N, endpoint=False)
        Uq = np.exp(-2j * np.pi * N * V((a / N + n) % 1, 2))
        Up = np.exp(-2j * np.pi * N * f((b / N + n) % 1))
        psi = qphy.state.haar(N, seed=3)

        out = qphy.floquet.kickedmap_evolve(psi, Uq, Up, dt=3, alpha=a, beta=b, kickAfterFree=kaf)
        assert np.allclose(out, np.linalg.matrix_power(Uq_m, 3) @ psi)

        back = qphy.floquet.kickedmap_evolve(out, Uq, Up, dt=-3, alpha=a, beta=b, kickAfterFree=kaf)
        assert np.allclose(back, psi)


def test_floquet_2d_bipartite_evolution():
    N = 6
    a, b = [0.1, 0.25], [0.3, 0.15]
    n = np.linspace(0, 1, N, endpoint=False)
    Q2, Q1 = np.meshgrid((a[1] / N + n) % 1, (a[0] / N + n) % 1)
    P2, P1 = np.meshgrid((b[1] / N + n) % 1, (b[0] / N + n) % 1)

    Uq = np.exp(-2j * np.pi * N * (-0.5 * np.cos(2 * np.pi * (Q1 + Q2)) / (4 * np.pi ** 2)))
    Up = np.exp(-2j * np.pi * N * (P1 ** 2 + P2 ** 2) / 2)
    phase = [*qphy.q2p_phase((N, N), a, b), *qphy.p2q_phase((N, N), a, b)]

    psi0 = qphy.state.haar(N * N, seed=7).reshape(N, N)
    psi_t = qphy.floquet.kickedmap_evolve(psi0, Uq, Up, dt=4, phase=phase)
    psi_back = qphy.floquet.kickedmap_evolve(psi_t, Uq, Up, dt=-4, phase=phase)

    assert psi_t.shape == (N, N)
    assert np.isclose(np.linalg.norm(psi_t), 1.0)
    assert np.allclose(psi_back, psi0)


# ==============================================================================
# 5. ENTROPY & STATE MODULES (neumann, shannon, renyi, linear, coherent, haar)
# ==============================================================================

def test_entropies_and_states():
    N = 8
    p_unif = np.full(N, 1 / N)
    rho_unif = np.eye(N) / N

    # Base e and base 2 entropies (neumann, shannon)
    assert np.isclose(qphy.entropy.neumann(rho_unif), np.log(N))
    assert np.isclose(qphy.entropy.neumann(rho_unif, base=2), np.log2(N))
    assert np.isclose(qphy.entropy.shannon(p_unif), np.log(N))
    assert np.isclose(qphy.entropy.shannon(p_unif, base=2), np.log2(N))

    # Pure state has zero entropy across all measures
    psi_haar = qphy.state.haar(N, rng=rng)
    rho_pure = np.outer(psi_haar, psi_haar.conj())
    assert np.isclose(np.linalg.norm(psi_haar), 1.0)
    assert np.isclose(qphy.entropy.neumann(rho_pure), 0.0)
    assert np.isclose(qphy.entropy.renyi(rho_pure), 0.0)
    assert np.isclose(qphy.entropy.linear(rho_pure), 0.0)

    # Renyi entropy: maximally mixed state equals log(N) for all orders & bases
    for order in (0, 0.5, 1.0, 2, 3.5):
        assert np.isclose(qphy.entropy.renyi(p_unif, order=order), np.log(N))
        assert np.isclose(qphy.entropy.renyi(p_unif, order=order, base=2), np.log2(N))
        assert np.isclose(qphy.entropy.renyi(rho_unif, order=order), np.log(N))
        assert np.isclose(qphy.entropy.renyi(rho_unif, order=order, base=2), np.log2(N))

    # Renyi entropy: non-uniform distribution, rank deficiency (order=0), and order=1 limit
    p_nonunif = np.array([0.5, 0.25, 0.25, 0.0])
    U = scipy.linalg.qr(cplx(4, 4))[0]
    rho_nonunif = U @ np.diag(p_nonunif) @ U.conj().T

    assert np.isclose(qphy.entropy.renyi(p_nonunif, order=0, base=2), np.log2(3))
    assert np.isclose(qphy.entropy.renyi(rho_nonunif, order=0, base=2), np.log2(3))
    assert np.isclose(qphy.entropy.renyi(p_nonunif, order=1, base=2), 1.5)
    assert np.isclose(qphy.entropy.renyi(rho_nonunif, order=1, base=2), 1.5)
    assert np.isclose(qphy.entropy.renyi(p_nonunif, order=2, base=2), -np.log2(0.375))
    assert np.isclose(qphy.entropy.renyi(rho_nonunif, order=2, base=2), -np.log2(0.375))
    assert np.isclose(qphy.entropy.renyi(p_nonunif, order=3), qphy.entropy.renyi(rho_nonunif, order=3))

    # Linear entropy: maximally mixed (1 - 1/N) and non-uniform states
    assert np.isclose(qphy.entropy.linear(p_unif), 1.0 - 1.0 / N)
    assert np.isclose(qphy.entropy.linear(rho_unif), 1.0 - 1.0 / N)
    assert np.isclose(qphy.entropy.linear(p_nonunif), 0.625)
    assert np.isclose(qphy.entropy.linear(rho_nonunif), 0.625)

    # Shape & parameter validation for renyi and linear
    with pytest.raises(ValueError):
        qphy.entropy.renyi(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        qphy.entropy.renyi(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError):
        qphy.entropy.linear(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        qphy.entropy.linear(np.zeros((2, 2, 2)))

    # Coherent states (torus & cylinder)
    psi_torus = qphy.state.coherent(N, alpha=0.1, beta=0.2, dn=2, dm=3, geo=0)
    assert psi_torus.shape == (N,) and np.isclose(np.linalg.norm(psi_torus), 1.0)

    with pytest.warns(UserWarning):
        psi_cyl = qphy.state.coherent(N, alpha=0.1, beta=0.2, qBasis=True, geo=1)
    assert psi_cyl.shape == (N,) and np.isclose(np.linalg.norm(psi_cyl), 1.0)

    with pytest.raises(ValueError):
        qphy.state.coherent(2)
    with pytest.raises(ValueError):
        qphy.state.coherent(N, geo=2)