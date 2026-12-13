# Rela²x examples

Each notebook shows one thing, in small steps. Within a folder they are listed in reading order. The same notebooks are part of the documentation.

## relaxation

1. `single_spin_csa`: the smallest complete example, $R$ of one ¹³C spin and its equations of motion, in the semiclassical and the quantum mechanical theory.
2. `dipolar_pair`: rates, the isotropic rotational diffusion model and the Solomon equations of two ¹H spins, also in the Cartesian basis.
3. `cross_correlation_and_filtering`: cross-correlations of DD, CSA and quadrupolar relaxation in ¹H–¹⁴N, and filtering by coherence order.
4. `three_spin_system`: ¹H–¹³C–¹⁴N, and the equations of motion of the populations.
5. `rates_from_interaction_parameters`: rates in terms of the coupling constants with `substitute_G0`, also for an asymmetric shielding tensor.

## coherent_dynamics

1. `hamiltonian`: the Hamiltonian superoperator of a ¹H–¹³C pair and the high-field secular approximation of the J-coupling.
2. `liouvillian`: the Liouvillian $L = -i[H, \cdot\,] - R$ and its parts.
3. `residual_couplings`: residual dipolar and quadrupolar couplings in a partially aligned sample.

## equations_of_motion

1. `expectation_values`: the equations of motion are for the expectation values, the complex conjugates of what the superoperators act on.
2. `analytic_solution`: the Solomon equations solved with `solve_equations_of_motion`, the transient nuclear Overhauser effect.

## zero_field

1. `zeeman_and_coupled_states`: Zeeman states, triplet and singlet states, and the change of basis between them.
2. `eigenstates_of_a_coupled_pair`: the eigenstates and energies of a pair at any field, with the mixing angle.
3. `operator_bases`: the Hamiltonian superoperator at zero field in the ket-bra and zero-quantum operators.
4. `time_evolution_in_hilbert_space`: the exchange of polarisation after a sudden drop to zero field.
5. `relaxation_at_zero_field`: relaxation modes, rates and singlet order of [¹³C]formic acid in the fast-motion limit.
