# qphy

Numerical tools for simulating **quantum dynamics** on a finite dimensional **toral phase space**. At the moment, this package is mainly used to study **quantum chaos**, so currently available functions will be focused around the same.

## Features
- transformation between position (q) & momentum (p) bases
- position and momentum translations
- Husimi function for state vectors & operators
- coherent state / haar random state computation
- multiple entropy computation
- kicked map evolution

## Install

```bash
pip install qphy
```

## Documentation

- github wiki page : [qphy wiki](https://github.com/dgeorgekurian/qphy/wiki)
- docstring of each function (eg: ```help(qphy.husimi.husimi)```)

## Quick Start

```python
import numpy as np
import qphy

N = 64
psi = qphy.state.haar(N, seed=1)
Hpq = qphy.husimi.husimi(psi, alpha=0.1, beta=0.2)     # rows = p, columns = q

V = lambda q, K: -K * np.cos(2*np.pi*q) / (4*np.pi**2)
f = lambda p: p**2 / 2
U = qphy.floquet.kickedmap_optr(N, V, f, K=2.0, alpha=0.1, beta=0.2)   # (N, N) unitary
```

## Run tests

```bash
git clone https://github.com/dgeorgekurian/qphy
cd qphy
pip install ".[test]"
pytest
```


## Requirements

- Python >= 3.10
- NumPy
- SciPy

## License

MIT