# ––––– Rela²x –––––
# *A*nalytic and *A*utomatic NMR (relaxation) theory

[![DOI](https://zenodo.org/badge/799492066.svg)](https://doi.org/10.5281/zenodo.21934667)

## Description

Rela²x is a Python package for **analytic** and **automatic** (hence the *a* squared) liquid-state NMR theory. It builds the Liouville-space matrix representations of the superoperators that govern the dynamics of a spin system symbolically, and returns them as *SymPy* expressions that you can read, manipulate, approximate and publish.

Its original and distinctive contribution is symbolic Redfield relaxation theory derived automatically for small spin systems with any spin quantum numbers and any relaxation mechanisms, including every cross-correlated term between the interactions that drive relaxation. This incoherent part of the dynamics, the relaxation superoperator ***R***, is what the accompanying publication describes.

Rela²x also builds the coherent part, the Hamiltonian superoperator ***H***, and combines the two into the Liouvillian ***L*** = −i[*H*, ·] − *R*:

| | superoperator | describes | entry point |
| --- | --- | --- | --- |
| ***H*** | Hamiltonian | the coherent dynamics | `hamiltonian_superoperator` |
| ***R*** | relaxation | the incoherent dynamics | `relaxation_superoperator` |
| ***L*** | Liouvillian, *L* = −i[*H*, ·] − *R* | the full dynamics | `liouvillian_superoperator` |

Around these come product operator bases with sorting and filtering, state and operator bases of the total angular momentum, approximations, matrix-element lookup, visualisation, equations of motion with LaTeX export, and analytic solutions for small systems.

By default Rela²x works in the high-field limit. With `field='zulf'` every term is kept, for zero to ultralow field, where relaxation is supported in the fast-motion limit.

## Documentation

The documentation, with the usage, the theory behind each approximation, the example notebooks and the API reference, is at

**https://hillaper.github.io/Rela2x/**

It is built from `docs/` (see `docs/source/installation.md`). Before using Rela²x, read the publication https://doi.org/10.1016/j.jmr.2024.107828 and the notes and errata on it in the documentation.

## Installation

```bash
pip install rela2x
```

The PyPI release may lag behind the repository. For the current code, install from a clone with `pip install .` (or `pip install -e .` for an editable install). The dependencies are NumPy, Matplotlib and SymPy, and a Jupyter installation is strongly recommended.

## Quick start

```python
from rela2x import *

spin_system = ['1H', '13C']
coherent_interactions = {'Z': [1, 1], 'J': [[0, 1], [0, 0]]}
incoherent_interactions = {'DD': ('2', [[0, 1], [0, 0]], [2])}

L = liouvillian_superoperator(spin_system, coherent_interactions, incoherent_interactions)
L.to_isotropic_rotational_diffusion()
L.visualize(basis_symbols=L.basis_symbols)
equations_of_motion(L, included_operators=[1, 2])
```

## Examples

The notebooks in `examples/` are grouped by topic (`relaxation`, `coherent_dynamics`, `equations_of_motion`, `zero_field`). Each shows one thing, and `examples/README.md` gives the reading order.

## Releases

See the [release notes](https://hillaper.github.io/Rela2x/releases.html) in the documentation and the GitHub releases.

## Citations

If you use Rela²x in your work, please cite:

P. Hilla, J. Vaara, Rela²x: Analytic and automatic NMR relaxation theory, *J. Magn. Reson.*, 2025; https://doi.org/10.1016/j.jmr.2024.107828

P. Hilla, J. Eronen, Rela²x [software], Zenodo, 2026; https://doi.org/10.5281/zenodo.21934667

## License

Rela²x is licensed under the MIT License. See the LICENSE file in the repository.

## Contact

Questions, comments and suggestions are welcome at perttu.hilla@oulu.fi.
