## Examples

```python
import numpy as np
import qphy

N = 64
psi = qphy.state.haar(N, seed=1)
Hpq = qphy.husimi.husimi(psi, alpha=0.1, beta=0.2)     # rows = p, columns = q

V = lambda q, K: -K * np.cos(2*np.pi*q) / (4*np.pi**2)
f = lambda p: p**2 / 2
U = qphy.floquet.kickedmap_optr(N, V, f, K=2.0, alpha=0.1, beta=0.2)   # (N, N) unitary