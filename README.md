# qphy

Numerical tools for simulating **quantum dynamics** on a finite dynamical **toral phase space**. At the moment, this package is mainly used to study quantum chaos, particularly in kicked maps. So, currently available functions will be focused around the same.

## Features
- transformation between position (q) & momentum (p) bases
- position and momentum translations
- Husimi function for state vectors & operators
- coherent state / haar random state computation
- multiple entropy computation
- kicked map evolution

## Install

```bash
pip install .            # from this folder
pip install -e ".[test]" # editable + pytest, for development
```

## Quick Start

```python
import numpy as np
import qphy

N = 64
psi = qphy.state.haar(N, seed=1)
Hpq, psiH = qphy.husimi.husimi(psi, alpha=0.1, beta=0.2)     # rows = p, columns = q
Hpq2, _ = qphy.husimi.husimi(psi, psiH=psiH, alpha=0.1, beta=0.2)  # reuse fiducial states

V = lambda q, K: -K * np.cos(2*np.pi*q) / (4*np.pi**2)
f = lambda p: p**2 / 2
U = qphy.floquet.KickedMapOptr(N, V, f, K=2.0, alpha=0.1, beta=0.2)   # (N, N) unitary
```

See the docstring of each function (`help(qphy.husimi.husimi)`) for arguments and conventions.

## Run the tests

```bash
pip install pytest && pytest
```


## Requirements

- Python >= 3.10
- NumPy
- SciPy

## License

MIT
