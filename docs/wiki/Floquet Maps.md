# Floquet Maps

This page establishes the time-ordering and sign conventions used for kicked classical maps and their finite-dimensional quantum Floquet operators in `qphy`.

## 1. Kicked Hamiltonian

Consider a one-dimensional canonical phase space with coordinate $q$, conjugate momentum $p$, and a Hamiltonian consisting of a free part and periodic kicks:

$
H(q,p,t)=f(p)+T V(q)\sum_{n\in\mathbb Z}\delta(t/T-n)
$

Here $T$ is the time between kicks. The free Hamiltonian $f(p)$ generates motion in $q$, while the impulsive potential $V(q)$ changes $p$ at each kick.

Between kicks, $p$ is constant and $q$ drifts. At a kick, $q$ is unchanged while $p$ receives an instantaneous impulse.

Define the two elementary maps:

**Free evolution** for a time $T$:

$
D:\quad(q,p)\mapsto(q+T f'(p),p)
$

**Kick:**

$
K:\quad(q,p)\mapsto(q,p-T V'(q))
$

Coordinates may subsequently be reduced modulo their phase-space periods when working on a torus.

Starting at $t=nT^+$, the system first undergoes free evolution and then receives the next kick:

$
(q_n,p_n)
\xrightarrow{D}
(q_{n+1/2},p_n)
\xrightarrow{K}
(q_{n+1},p_{n+1})
$


$
\boxed{
q_{n+1}=q_n+T f'(p_n),
\qquad
p_{n+1}=p_n-T V'(q_{n+1})
}
$


Starting at $t=nT^-$, the system receives the kick at the beginning of the interval and then undergoes free evolution:

$
(q_n,p_n)
\xrightarrow{K}
(q_n,p_{n+1/2})
\xrightarrow{D}
(q_{n+1},p_{n+1})
$


$
\boxed{
p_{n+1}=p_n-T V'(q_n),
\qquad
q_{n+1}=q_n+T f'(p_{n+1})
}
$


## 3. Quantum Floquet operators

Let $\hat q$ and $\hat p$ be the finite-dimensional position and momentum operators

Time evolution operator for one instance of free and kick are

$
U_{\mathrm{free}}
=\exp\left(-\frac{iT}{\hbar}f(\hat p)\right),
\qquad
U_{\mathrm{kick}}
=\exp\left(-\frac{iT}{\hbar}V(\hat q)\right).
$

For $Q=P=1$, using $\hbar=h/2\pi=1/2\pi N$,

$
U_{\mathrm{free}}=\exp\left(-2\pi iNT f(\hat p)\right),
\qquad
U_{\mathrm{kick}}=\exp\left(-2\pi iNT V(\hat q)\right)
$

The evolution from $t=nT^+$ to $t=(n+1)T^+$ is free evolution followed by the next kick.

$
\boxed{U_+=U_{\mathrm{kick}}U_{\mathrm{free}}}.
$

The evolution from $t=nT^-$ to $t=(n+1)T^-$ is a kick followed by free evolution:

$
\boxed{U_-=U_{\mathrm{free}}U_{\mathrm{kick}}}.
$
