# Planned Changes
## New Features
- [ ] Add more entropy functions eg: Renyi-2, Linear entropy
- [ ] Support for n-partite systems
- [ ] Add functions to generate q, p eigenstates
- [ ] Plotting functionality? (would require matplotlib as optional library)
- [ ] Time evolution of kicked maps from midway between kicks. Or more generically from an arbitrary time in between kicks
- [ ] Support for cylindrical phase space (wherever possible)
- [ ] Approx floquet dynamics by taking T~0 in kicked maps ??

## Code Improvements
- [ ] Add input data-type, shape and value validity checks in each function
- [ ] Generalize functions to consider q, p in arbitrary domain. Currently both are expected to be in [0, 1)
- [ ] Support for variable length parameters in the functions f, V used in floquet module
- [ ] Add options to coherent() to use harper ground state (current) or gaussian approximation (could be faster)
- [ ] Replace boolean parameter "qBasis" with enumerated parameter "basis" to determine basis (q or p)
- [x] Separate out coherent state preparation from husimi() and keep husimi() output clean with Hpq
- [ ] Standardize arbitrary global phase in coherent() output so that different function calls give same result
- [ ] Add sparse matrix options in tq_matrix(), tp_matrix()
- [ ] Add cylindrical phase space option in tq_matrix(), tp_matrix(), then use it within coherent()

## Idenitifed Issues
- [] -