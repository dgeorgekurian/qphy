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
U = qphy.floquet.kickedmap_optr(N, V, f, K=2.0, alpha=0.1, beta=0.2)   # (N, N) unitary
```

See the docstring of each function (eg: `help(qphy.husimi.husimi)`) for arguments and conventions.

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

## Planned Updates
- [ ] Add input data-type, shape and value validity checks in each function
- [ ] Generalize functions to consider q, p in arbitrary domain. Currently both are expected to be in [0, 1)
- [ ] Add more entropy functions
- [ ] Support for n-partite systems
- [ ] Support for variable length parameters in the functions f, V used in floquet module
- [ ] Add options to coherent() to use harper ground state (current) or gaussian approximation (could be faster)
- [ ] Add support for cylindrical phase space wherever possible
- [ ] Plotting functionality? (would require matplotlib as optional library)
- [ ] Replace boolean parameter "qBasis" with enumerated parameter "basis" to determine basis (q or p)
- [ ] Time evolution of kicked maps from midway between kicks. Or more generically from an arbitrary time in between kicks.
- [ ] Separate out coherent state preparation from husimi() and keep husimi() output clean with Hpq
- [ ] Standardize arbitrary global phase in coherent() output so that different function calls give same result
- [ ] Add functions to generate q, p eigenstates
- [ ] Add sparse matrix options in tq_matrix(), tp_matrix()
- [ ] Add cylindrical phase space option in tq_matrix(), tp_matrix(), then use it within coherent()