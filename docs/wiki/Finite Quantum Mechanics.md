# Finite Quantum Mechanics

This page describes the finite-dimensional phase-space conventions used by `qphy`. The default setting is a quantum system on a two-dimensional torus, with finite position and momentum bases.

## 1. Phase-space domain and units

Let the classical phase space have periods

$
0 \leq q < Q,\qquad 0 \leq p < P.
$

Points differing by one period are identified:

$
(q,p)\sim(q+Q,p)\sim(q,p+P).
$

In the normalized convention $Q=P=1$, both coordinates are dimensionless and lie in $[0,1)$.

## 2. Effective Planck constant
The finite quantum model has an $N$-dimensional Hilbert space. Its position and momentum bases each contain $N$ states
A torus of area $QP$ containing $N$ quantum states has one quantum state per phase-space cell of area $(h_{\mathrm{eff}})$. Therefore,

$
QP = Nh_{\mathrm{eff}},
\qquad
\boxed{h_{\mathrm{eff}}=\frac{QP}{N}}.
$

At fixed $Q$ and $P$, increasing $N$ decreases the effective Planck constant. The limit $N\to\infty$ is the semiclassical limit.

## 3. Position and momentum grids

The basis labels are integers, $n=0,1,\ldots,N-1$

With the boundary-phase convention used by `qphy`, the grid points are

$
\boxed{
q_n = Q\left(\frac{n+\alpha}{N}\right)\pmod Q,
\qquad
p_n = P\left(\frac{n+\beta}{N}\right)\pmod P.
}
$

The $\alpha$, $\beta$ offsets shift the grids by fractions of one grid spacing (i.e $Q/N$, $P/N$); they do not change the number of basis states. In ``qphy`` convention $\alpha,\beta\in[0,1)$ and,

- $2\pi\alpha$ is the phase acquired by a state on a full momentum translation around the toral phase space
- $-2\pi\beta$ is the phase acquired by a state on a full position translation around the toral phase space


## 4. Torus and cylinder conventions

The torus model identifies both coordinates periodically. Both $q$ and $p$ are finite periodic coordinates, and both quasi-periodicity parameters can be used.

A cylinder model is different: one coordinate is periodic while the other is unbounded. In the coherent-state convention used by `qphy`, `geo=0` selects torus geometry and `geo=1` selects cylinder geometry. The cylinder branch uses the momentum representation and fixes `alpha=0`. Do not interpret the cylinder option as merely a torus calculation with a different plotting range; its representation and boundary assumptions differ.
