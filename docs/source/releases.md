# Releases

**Rela²x 0.0.1:**  
Initial release of the Rela2x program described in:

P. Hilla, J. Vaara, Rela²x: Analytic and automatic NMR relaxation theory, *J. Magn. Reson.*, 2025; [https://doi.org/10.1016/j.jmr.2024.107828](https://doi.org/10.1016/j.jmr.2024.107828)

**Rela²x 0.0.2:**  
New features, bug fixes, type hints, naming consistency, documentation, cosmetic improvements, and Cartesian product operator basis support.

The most significant fixes concern the sorting of the product operator basis. The order in which the basis operators appear therefore differs from version 0.0.1, and from the figures in the publication; the matrix elements themselves are unaffected.

**Rela²x 0.0.3:**  
Coherent interactions. The Zeeman interaction (including the chemical shift) and the J-coupling interaction can now be computed as the Hamiltonian superoperator *H* (`hamiltonian_superoperator`), and combined with the relaxation superoperator into the Liouvillian *L* = −i[*H*, ·] − *R* (`liouvillian_superoperator`). The package was also reorganised from the single `rela2x.py` file into logical modules under `src/rela2x/_core/`. Several minor updates were also added along the way.

The high-field secular approximation is now applied to the coherent interactions as well as to *R*, and against the same Larmor frequency symbols, so the two parts of the Liouvillian rest on the same assumption. In practice this means a J-coupling is treated as weak between spins with different isotope labels and strong between spins sharing one. `keep_non_secular` switches the approximation off in both parts at once. See [The high-field approximation](high_field_approximation.md).

**Rela²x 0.0.4:**  
Residual dipolar and quadrupolar couplings, added as the coherent mechanisms `'RDC'` and `'RQC'`. These are the parts of the dipole-dipole and quadrupolar interactions that survive incomplete motional averaging, and they are the coherent counterparts of the `'DD'` and `'Q'` relaxation mechanisms: the average of an anisotropic interaction belongs in *H*, the fluctuation about it in *R*. 

The residual dipolar coupling shares the secular treatment of the J-coupling, on the same Larmor frequency symbols, and its constants $D_{ij}$ are defined as the splittings they produce for a heteronuclear pair — so such a pair carrying both couplings splits by $J_{ij} + D_{ij}$. The residual quadrupolar coupling constants $\omega_Q^{(i)}$ are angular frequencies, defined as the spacing between adjacent single-quantum transitions of the spin.

See [The high-field approximation](high_field_approximation.md) for the assumption these rest on: **the secular approximation is still made against the Zeeman Hamiltonian alone**, so the residual couplings are assumed small compared with the Larmor frequency differences it tests.

**Rela²x 0.0.5:**  
Explicit expressions for the amplitudes $G(0)$ of the isotropic rotational diffusion model, substituted with `substitute_G0`, so that relaxation rates are obtained directly in terms of shielding anisotropies, dipolar and quadrupolar coupling constants and the angles between the interaction axes. See [The amplitudes G(0)](amplitudes.md). The mechanism names of the incoherent interactions are no longer only cosmetic, because `substitute_G0` reads from them what each interaction is.

*R* and *H* are now built directly in the product operator basis from single-spin matrix elements, which is much faster, for *R* of three spins by well over an order of magnitude. The results are unchanged, except that in the quantum mechanical theory some matrix elements are written in a different but equal form (for example with `sinh` instead of a pair of exponentials). `sop_R`, `sop_H`, `to_basis` and `to_observables` are unchanged and available as before.

Also much faster are the spin operators, the quantum mechanical theory, and the steps `to_isotropic_rotational_diffusion`, `substitute_G0` and `neglect_cross_correlated_terms`, without any change of the results.

Fixed: with `keep_non_secular=True`, the non-secular terms of a pair of two-spin interactions took the frequency of the spectral density from the first interaction instead of the second, as in Eq. (60) of the publication. This affected cross-correlations between different two-spin interactions, and also a single two-spin interaction involving a spin larger than 1/2 (also in version 0.0.4). Secular results were not affected.

**Rela²x 0.0.6 (in development):**  
State and operator bases (Zeeman and coupled states, ket-bra, zero-quantum and multiplet tensor operators, `to_operator_basis`), symbolic time evolution of small systems and analytic solutions of the equations of motion, and relaxation at zero to ultralow field in the fast-motion limit (`field='zulf'`, `fast_motion_limit=True`). The equations of motion are written for the expectation values $\langle B\rangle$. In 0.0.5 the printed equations of the spherical tensor operators with $q \neq 0$ had the sign of every imaginary term reversed (the matrices were correct). Clear errors where the code used to fail obscurely or silently: the unit operator of the quantum mechanical theory in `solve_equations_of_motion`, the quantum mechanical theory with non-secular terms, matrix-element lookup and filtering after `to_operator_basis`, and an unknown filter criterion. `neglect_cross_correlated_terms` tells apart mechanism names that contain one another. The example notebooks are grouped by topic, and this documentation site replaces the long README. Fixed: the thermal correction factor of the quantum mechanical theory (`set_relaxation_theory('qm')`) had the sign of Eqs. (64) and (67) of the publication, $\exp(-\hbar\omega/2kT)$, with which the Lindbladian relaxes to the inverted Boltzmann distribution. It is now $\exp(+\hbar\omega/2kT)$, the stationary state is the Boltzmann state, and the $\sinh$ terms of the results, which couple to the unit operator, have the opposite sign. The $\cosh$ terms and the semiclassical theory are unchanged.
