# Rela²x

*A*nalytic and *A*utomatic NMR (relaxation) theory.

Rela²x is a Python package for **analytic** and **automatic** (hence the *a* squared) liquid-state NMR theory. It builds the Liouville-space matrix representations of the superoperators that govern the dynamics of a spin system symbolically, and returns them as *SymPy* expressions that you can read, manipulate, approximate and publish.

Its original and distinctive contribution is symbolic Redfield relaxation theory derived automatically for small spin systems with any spin quantum numbers and any relaxation mechanisms, including every cross-correlated term between the interactions that drive relaxation. This incoherent part of the dynamics, the relaxation superoperator ***R***, is what the accompanying publication describes.

Rela²x also builds the coherent part, the Hamiltonian superoperator ***H*** (Zeeman interaction with the chemical shift, J-coupling, residual dipolar and quadrupolar couplings), and combines the two into the Liouvillian ***L*** = −i[*H*, ·] − *R*:

| | superoperator | describes | entry point |
| --- | --- | --- | --- |
| ***H*** | Hamiltonian | the coherent dynamics | `hamiltonian_superoperator` |
| ***R*** | relaxation | the incoherent dynamics | `relaxation_superoperator` |
| ***L*** | Liouvillian, *L* = −i[*H*, ·] − *R* | the full dynamics | `liouvillian_superoperator` |

Around these come product operator bases with sorting and filtering, state and operator bases of the total angular momentum, approximations, matrix-element lookup, visualisation, equations of motion with LaTeX export, and analytic solutions for small systems.

**Field regimes.** By default Rela²x works in the high-field limit and applies it consistently to the coherent and incoherent parts (see [The high-field approximation](high_field_approximation.md)). With `field='zulf'` every term is kept, for zero to ultralow field. Relaxation there is supported in the fast-motion limit only, which the field does not imply (see [Relaxation at zero to ultralow field](zero_to_ultralow_field.md)).

## Notes

Before using Rela²x, read the publication https://doi.org/10.1016/j.jmr.2024.107828. It writes the relaxation superoperator as $\Gamma$, and Rela²x writes it as *R*.

**Important:** this documentation describes the code as it is now, which differs in many respects from the publication. The relaxation theory is the same.

**Erratum:** the irreducible spherical tensor components printed at the end of the publication have errors. The implementation in Rela²x is and has always been correct.

Eq. (70) of the publication, for the amplitude $G(0)$ of an interaction pair, is not generally valid. It takes each coupling tensor in its own principal axis system and multiplies their contraction by $P_2(\cos\theta)$. The correct expression contracts both tensors in a common molecular frame, $G(0) = (\mathbf{A}_1 : \mathbf{A}_2)/(2l+1)$. The two agree for auto-correlations and for cross-correlations of two axially symmetric rank-2 interactions, but not for cross-correlations in which either rank-2 tensor is non-axial, or for rank-1 cross-correlations, whose angular factor is $\cos\theta$. Code up to version 0.0.4 is not affected, because it leaves $G(0)$ abstract.

The sign of the thermal correction factor of the quantum mechanical (Lindbladian) theory differs from the publication. Eqs. (64) and (67) give $\exp(-\hbar\omega/2kT)$, with which the dissipator relaxes the spin system to the inverted Boltzmann distribution. Rela²x uses $\exp(+\hbar\omega/2kT)$ from version 0.0.6, for which the stationary state is the Boltzmann state. Versions up to 0.0.5 had the sign of the publication in the `'qm'` option. The semiclassical theory is not affected.

## Citing Rela²x

If you use Rela²x in your work, please cite:

- P. Hilla, J. Vaara, Rela²x: Analytic and automatic NMR relaxation theory, *J. Magn. Reson.*, 2025, https://doi.org/10.1016/j.jmr.2024.107828
- P. Hilla, J. Eronen, Rela²x [software], Zenodo, 2026, https://doi.org/10.5281/zenodo.21934667

## License and contact

Rela²x is licensed under the MIT License. Questions, comments and suggestions are welcome at perttu.hilla@oulu.fi.

```{toctree}
:hidden:
:maxdepth: 1
:caption: Getting started

installation
usage
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Topics

bases
time_evolution
amplitudes
high_field_approximation
zero_to_ultralow_field
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Examples: relaxation

examples/relaxation/single_spin_csa
examples/relaxation/dipolar_pair
examples/relaxation/cross_correlation_and_filtering
examples/relaxation/three_spin_system
examples/relaxation/rates_from_interaction_parameters
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Examples: coherent dynamics

examples/coherent_dynamics/hamiltonian
examples/coherent_dynamics/liouvillian
examples/coherent_dynamics/residual_couplings
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Examples: equations of motion

examples/equations_of_motion/expectation_values
examples/equations_of_motion/analytic_solution
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Examples: zero field

examples/zero_field/zeeman_and_coupled_states
examples/zero_field/eigenstates_of_a_coupled_pair
examples/zero_field/operator_bases
examples/zero_field/time_evolution_in_hilbert_space
examples/zero_field/relaxation_at_zero_field
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Reference

api
releases
```
