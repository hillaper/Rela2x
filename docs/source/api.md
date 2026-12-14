# API reference

For reference: the Usage walkthrough above tells the whole story of building *H*, *R* and *L*, and covers the handful of names needed for ordinary work. Everything below is the rest of the public namespace — building blocks Rela²x uses internally and exposes because they are useful on their own. `from rela2x import *` brings 94 names into your namespace in total; only names related to spin physics or to the package's main functionality are exposed this way. The internal plumbing behind them (string/index parsing, basis-sorting machinery, the individual relaxation/Hamiltonian term-builders, and similar helpers) remains fully usable, just not part of the flat namespace — reach it via its submodule under `rela2x._core` if you need it. Grouped below by layer, roughly from the top down; full documentation for every one of them lives in the docstrings, under `src/rela2x/_core/`.

The [API reference](#api-reference) lists the whole public namespace, including the lower-level building blocks that the Usage walkthrough does not touch. The code is well-documented, and advanced Python/SymPy users should find the source modules under `src/rela2x/_core/` relatively straightforward to navigate.

## Entry points

| | |
| --- | --- |
| `hamiltonian_superoperator(spin_system, coherent_interactions, basis='T', sorting='v1', keep_non_secular=False, field='high')` | Compute *H* in a product operator basis |
| `relaxation_superoperator(spin_system, incoherent_interactions, basis='T', sorting='v1', keep_non_secular=False, field='high', fast_motion_limit=False)` | Compute *R* in a product operator basis |
| `liouvillian_superoperator(spin_system, coherent_interactions, incoherent_interactions, basis='T', sorting='v1', keep_non_secular=False, field='high', fast_motion_limit=False)` | Compute both and combine them into *L* |
| `set_relaxation_theory(theory)` | Select `'sc'` (semiclassical) or `'qm'` (Lindbladian) |
| `set_verbose(verbose)` | Toggle the progress output of the entry points |

```{eval-rst}
.. autofunction:: rela2x.hamiltonian_superoperator
```

```{eval-rst}
.. autofunction:: rela2x.relaxation_superoperator
```

```{eval-rst}
.. autofunction:: rela2x.liouvillian_superoperator
```

```{eval-rst}
.. autofunction:: rela2x.set_relaxation_theory
```

```{eval-rst}
.. autofunction:: rela2x.set_verbose
```

## Superoperator classes

| | |
| --- | --- |
| `Operator` | Base class: a matrix representation plus its symbols and functions |
| `Superoperator` | Adds the basis attributes, `to_observables`, `to_operator_basis`, `element`, `filter`, `generator` and `expectation_value_generator` |
| `HamiltonianSuperoperator` | *H*: adds `frequency` |
| `RelaxationSuperoperator` | *R*: adds `rate`, the relaxation counterpart of `frequency`, and the relaxation approximations |
| `LiouvillianSuperoperator` | *L*: holds `H` and `R`, and keeps `op` in step with them |

```{eval-rst}
.. autoclass:: rela2x.Operator
   :members:
```

```{eval-rst}
.. autoclass:: rela2x.Superoperator
   :members:
```

```{eval-rst}
.. autoclass:: rela2x.HamiltonianSuperoperator
   :members:
```

```{eval-rst}
.. autoclass:: rela2x.RelaxationSuperoperator
   :members:
```

```{eval-rst}
.. autoclass:: rela2x.LiouvillianSuperoperator
   :members:
```

## Spin systems and isotopes

| | |
| --- | --- |
| `ISOTOPES` | Isotope table, mapping a label to `[spin quantum number, gyromagnetic ratio in MHz/T]` |
| `spin_quantum_numbers(isotopes)` | Look up the spin quantum numbers of a list of isotopes |
| `SpinOperators(spin_system)` | The spin operators of a spin system; the object every builder below takes |

`SpinOperators` exposes `spin_system`, `S`, `N_spins`, `N_states`, the many-spin Cartesian operators `E`, `Sx`, `Sy`, `Sz`, `Sp`, `Sm`, the spherical tensor operators `T` (a `{(l, q): matrix}` dict per spin), and a `*_symbol` counterpart for each.

```{eval-rst}
.. autofunction:: rela2x.spin_quantum_numbers
```

```{eval-rst}
.. autoclass:: rela2x.SpinOperators
   :members:
```

## Hilbert-space operators

| | |
| --- | --- |
| `op_Sx(S)`, `op_Sy(S)`, `op_Sz(S)`, `op_Sp(S)`, `op_Sm(S)` | Single-spin angular momentum operators |
| `op_Svec(S)` | The Cartesian vector operator, as a list |
| `op_T(S, l, q)` | Single-spin spherical tensor operator |

```{eval-rst}
.. autofunction:: rela2x.op_Sx
```

```{eval-rst}
.. autofunction:: rela2x.op_Sy
```

```{eval-rst}
.. autofunction:: rela2x.op_Sz
```

```{eval-rst}
.. autofunction:: rela2x.op_Sp
```

```{eval-rst}
.. autofunction:: rela2x.op_Sm
```

```{eval-rst}
.. autofunction:: rela2x.op_Svec
```

```{eval-rst}
.. autofunction:: rela2x.op_T
```

## Liouville space

| | |
| --- | --- |
| `vectorize(op)`, `vectorize_all(ops)` | Vectorize operators into Liouville-space supervectors |
| `sop_left_mul(op)`, `sop_right_mul(op)` | Left- and right-multiplication superoperators |
| `sop_commutator(op)` | The commutation superoperator [op, ·] |
| `sop_double_commutator(op1, op2)` | The double-commutation superoperator |
| `sop_D(op1, op2)` | The Lindbladian dissipation superoperator |

```{eval-rst}
.. autofunction:: rela2x.vectorize
```

```{eval-rst}
.. autofunction:: rela2x.vectorize_all
```

```{eval-rst}
.. autofunction:: rela2x.sop_left_mul
```

```{eval-rst}
.. autofunction:: rela2x.sop_right_mul
```

```{eval-rst}
.. autofunction:: rela2x.sop_commutator
```

```{eval-rst}
.. autofunction:: rela2x.sop_double_commutator
```

```{eval-rst}
.. autofunction:: rela2x.sop_D
```

## Product operator bases

| | |
| --- | --- |
| `T_product_basis_and_symbols(spin_operators, sorting='v1')` | Spherical tensor basis, symbols, norms and indices — sorted |
| `Cartesian_product_basis_and_symbols(spin_operators)` | The same for the Cartesian basis |

```{eval-rst}
.. autofunction:: rela2x.T_product_basis_and_symbols
```

```{eval-rst}
.. autofunction:: rela2x.Cartesian_product_basis_and_symbols
```

## State and operator bases

| | |
| --- | --- |
| `zeeman_states(spin_operators, spin_half_symbols=False)` | Zeeman states, their labels and quantum numbers |
| `coupled_states(spin_operators, coupling=None, sorting='F', spin_half_symbols=False)` | States $\|F, m_F\rangle$, their labels and quantum numbers |
| `mixing_angle(spin_operators)` | Mixing angle of a scalar-coupled pair of spins-1/2 in a field |
| `pair_eigenstates(spin_operators, theta=None)` | Eigenstates of the pair, their labels and energies |
| `mixing_angle_symbol()` | The symbol $\theta$ of the mixing angle |
| `ket_bra_basis_and_symbols(states, labels)` | The operators $\|a\rangle\langle b\|$ of the states and their symbols |
| `zero_quantum_operators_and_symbols(spin_operators)` | The zero-quantum operators of a pair of spins-1/2 |
| `multiplet_tensor_operators_and_symbols(spin_operators, coupling=None, spin_half_symbols=False)` | Spherical tensor operators between the multiplets, their symbols and quantum numbers |

Basis operator indices, the tuples returned above and described under [Usage](usage.md), can be read (spin order, coherence order, ...), converted from strings such as `'110'` or `'1z*2z'`, and filtered — see `Superoperator.filter` and `.element` for the user-facing versions of this machinery.

```{eval-rst}
.. autofunction:: rela2x.zeeman_states
```

```{eval-rst}
.. autofunction:: rela2x.coupled_states
```

```{eval-rst}
.. autofunction:: rela2x.mixing_angle
```

```{eval-rst}
.. autofunction:: rela2x.pair_eigenstates
```

```{eval-rst}
.. autofunction:: rela2x.mixing_angle_symbol
```

```{eval-rst}
.. autofunction:: rela2x.ket_bra_basis_and_symbols
```

```{eval-rst}
.. autofunction:: rela2x.zero_quantum_operators_and_symbols
```

```{eval-rst}
.. autofunction:: rela2x.multiplet_tensor_operators_and_symbols
```

## Time evolution

| | |
| --- | --- |
| `eigenvalues_and_projectors(H)` | Distinct eigenvalues of a Hamiltonian and the projectors onto their eigenspaces |
| `op_propagator(H, time=t)` | The propagator $e^{-iHt}$ |
| `op_time_evolution(H, rho, time=t)` | The density operator at time $t$ |
| `compute_expectation_values(operators, rho, time=t, symbols=None)` | $\mathrm{Tr}(Q\rho)$ for every operator $Q$ |
| `solve_equations_of_motion(superoperator, initial_values=None, included_operators=None, time=t, deviations=True)` | Analytic solution of the equations of motion |

```{eval-rst}
.. autofunction:: rela2x.eigenvalues_and_projectors
```

```{eval-rst}
.. autofunction:: rela2x.op_propagator
```

```{eval-rst}
.. autofunction:: rela2x.op_time_evolution
```

```{eval-rst}
.. autofunction:: rela2x.compute_expectation_values
```

```{eval-rst}
.. autofunction:: rela2x.solve_equations_of_motion
```

## Symbols

| | |
| --- | --- |
| `w_symbol(spin_name)` | Larmor frequency $\omega$ of a spin — shared by *H* and *R* |
| `J_coupling_symbol(spin_index_1, spin_index_2)` | J-coupling constant, in Hz |
| `D_coupling_symbol(spin_index_1, spin_index_2)` | Residual dipolar coupling constant, in Hz |
| `w_Q_symbol(spin_index)` | Residual quadrupolar coupling constant $\omega_Q$, as an angular frequency |
| `Delta_sigma_symbol(spin_index)`, `sigma_a_symbol(spin_index)` | Shielding anisotropy and antisymmetric shielding |
| `b_coupling_symbol(spin_index_1, spin_index_2)` | Dipolar coupling constant, as an angular frequency |
| `C_Q_symbol(spin_index)` | Quadrupolar coupling constant, in Hz |
| `Delta_J_symbol(spin_index_1, spin_index_2)`, `J_a_symbol(spin_index_1, spin_index_2)` | J-coupling anisotropy and antisymmetric J-coupling, in Hz |
| `amplitude_symbol(label, l=2)` | Generic amplitude of an unrecognised mechanism |
| `theta_symbol(label_1, label_2, l=2)` | Angle between the axes of two interactions |
| `op_S_symbol(direction, index)`, `op_T_symbol(l, q, index)` | Printed operator symbols |
| `product_op_S_symbol(...)`, `product_op_T_symbol(...)` | Products thereof |
| `expectation_value(op_symbol)`, `f_expectation_value_t(op_symbol)` | Symbols of the expectation value $\langle B\rangle = \mathrm{Tr}(B\rho)$ and its time-dependent form |

```{eval-rst}
.. autofunction:: rela2x.w_symbol
```

```{eval-rst}
.. autofunction:: rela2x.J_coupling_symbol
```

```{eval-rst}
.. autofunction:: rela2x.D_coupling_symbol
```

```{eval-rst}
.. autofunction:: rela2x.w_Q_symbol
```

```{eval-rst}
.. autofunction:: rela2x.Delta_sigma_symbol
```

```{eval-rst}
.. autofunction:: rela2x.sigma_a_symbol
```

```{eval-rst}
.. autofunction:: rela2x.b_coupling_symbol
```

```{eval-rst}
.. autofunction:: rela2x.C_Q_symbol
```

```{eval-rst}
.. autofunction:: rela2x.Delta_J_symbol
```

```{eval-rst}
.. autofunction:: rela2x.J_a_symbol
```

```{eval-rst}
.. autofunction:: rela2x.amplitude_symbol
```

```{eval-rst}
.. autofunction:: rela2x.theta_symbol
```

```{eval-rst}
.. autofunction:: rela2x.op_S_symbol
```

```{eval-rst}
.. autofunction:: rela2x.op_T_symbol
```

```{eval-rst}
.. autofunction:: rela2x.product_op_S_symbol
```

```{eval-rst}
.. autofunction:: rela2x.product_op_T_symbol
```

```{eval-rst}
.. autofunction:: rela2x.expectation_value
```

```{eval-rst}
.. autofunction:: rela2x.f_expectation_value_t
```

## Spectral densities

| | |
| --- | --- |
| `J_w(intr1, intr2, l, argument)` | The abstract spectral density function *J*(ω) of an interaction pair |
| `J_w_isotropic_rotational_diffusion(...)` | Its isotropic rotational diffusion form |
| `G0_from_tensors(A_1, A_2, l=2)` | The amplitude $G(0)$ from two coupling tensors |
| `G0_from_amplitudes(amplitude_1, amplitude_2, theta=0, l=2)` | The same for axially symmetric interactions |
| `axial_tensor(delta, axis)` | An axially symmetric rank-2 coupling tensor |
| `Lorentzian(w, tau_c, ...)` | A Lorentzian, with optional motional limits |
| `Schofield_theta(w)` | Thermal correction factor of the quantum mechanical theory |

```{eval-rst}
.. autofunction:: rela2x.J_w
```

```{eval-rst}
.. autofunction:: rela2x.J_w_isotropic_rotational_diffusion
```

```{eval-rst}
.. autofunction:: rela2x.G0_from_tensors
```

```{eval-rst}
.. autofunction:: rela2x.G0_from_amplitudes
```

```{eval-rst}
.. autofunction:: rela2x.axial_tensor
```

```{eval-rst}
.. autofunction:: rela2x.Lorentzian
```

```{eval-rst}
.. autofunction:: rela2x.Schofield_theta
```

## Superoperator construction

The engines behind the entry points, for when you want the raw matrix rather than the object.

| | |
| --- | --- |
| `op_H_Z(spin_operators, coupling_strengths)` | The Zeeman Hamiltonian, including the chemical shift |
| `op_H_J(spin_operators, coupling_strengths_matrix, keep_non_secular=False)` | The J-coupling Hamiltonian |
| `op_H_RDC(spin_operators, coupling_strengths_matrix, keep_non_secular=False)` | The residual dipolar coupling Hamiltonian |
| `op_H_RQC(spin_operators, coupling_strengths)` | The residual quadrupolar coupling Hamiltonian |
| `op_H(spin_operators, coherent_interactions, keep_non_secular=False)` | The total coherent Hamiltonian |
| `sop_H(spin_operators, coherent_interactions, keep_non_secular=False)` | Its commutation superoperator |
| `sop_R(spin_operators, incoherent_interactions, keep_non_secular=False)` | The relaxation superoperator matrix |

```{eval-rst}
.. autofunction:: rela2x.op_H_Z
```

```{eval-rst}
.. autofunction:: rela2x.op_H_J
```

```{eval-rst}
.. autofunction:: rela2x.op_H_RDC
```

```{eval-rst}
.. autofunction:: rela2x.op_H_RQC
```

```{eval-rst}
.. autofunction:: rela2x.op_H
```

```{eval-rst}
.. autofunction:: rela2x.sop_H
```

```{eval-rst}
.. autofunction:: rela2x.sop_R
```

## Equations of motion

| | |
| --- | --- |
| `equations_of_motion(superoperator, expectation_values=True, included_operators=None, deviations=True)` | Build the differential equations for the expectation values, or for their deviations from equilibrium |
| `equations_of_motion_to_latex(eqs, savename)` | Write them to a LaTeX file |

```{eval-rst}
.. autofunction:: rela2x.equations_of_motion
```

```{eval-rst}
.. autofunction:: rela2x.equations_of_motion_to_latex
```

## Linear algebra

| | |
| --- | --- |
| `Kronecker_product(*m)` | Symbolic Kronecker product |
| `commutator(op1, op2)` | Symbolic commutator |
| `Liouville_bracket(op1, op2)`, `Liouville_norm(op)`, `Liouville_amplitude(op1, op2)` | Hilbert–Schmidt inner product $\mathrm{Tr}(\mathrm{op1}^\dagger\,\mathrm{op2})$, norm and amplitude |
| `op_change_of_basis(op, basis)` | Change of basis |
| `op_decomposition(op, basis, basis_symbols)` | Decompose an operator in a basis set |

```{eval-rst}
.. autofunction:: rela2x.Kronecker_product
```

```{eval-rst}
.. autofunction:: rela2x.commutator
```

```{eval-rst}
.. autofunction:: rela2x.Liouville_bracket
```

```{eval-rst}
.. autofunction:: rela2x.Liouville_norm
```

```{eval-rst}
.. autofunction:: rela2x.Liouville_amplitude
```

```{eval-rst}
.. autofunction:: rela2x.op_change_of_basis
```

```{eval-rst}
.. autofunction:: rela2x.op_decomposition
```

## Visualization

| | |
| --- | --- |
| `visualize_operator(op, ..., parts=None)` | Nonzero-pattern plot of one matrix, optionally with its elements and coloured by its parts |
| `visualize_many_operators(ops, ...)` | The combined pattern of several, for comparison |
| `matrix_nonzeros(matrix)` | The underlying 0/1 mask |

```{eval-rst}
.. autofunction:: rela2x.visualize_operator
```

```{eval-rst}
.. autofunction:: rela2x.visualize_many_operators
```

```{eval-rst}
.. autofunction:: rela2x.matrix_nonzeros
```

## Symbolic constants

`hbar`, `k_B`, `mu_0`, `y_0` (an arbitrary $\gamma$), `w_0` (an arbitrary $\omega$), `B` (magnetic field), `temperature`, `beta` ($\hbar/k_\mathrm{B}T$), `t` (time), `tau`, `tau_c` (correlation time). All are *SymPy* symbols, ready to substitute into expressions.
