# State and operator bases

The product operator bases suit high field. When the couplings between the spins are as large as, or larger than, the Zeeman interactions, states and operators of the total angular momentum are more natural. The superoperators are then built with `field='zulf'`, and the Hamiltonian matrix of `op_H` with `keep_non_secular=True`, which keep every term.

**Zeeman states** $|m_1, \dots, m_N\rangle$, in the order of the matrices, with the first spin running slowest:

   ```python
   spins = SpinOperators(['1H', '13C'])
   states_Z, labels_Z, quantum_numbers_Z = zeeman_states(spins)
   ```

   The states are labelled by their signed projection quantum numbers, for example $|{+\tfrac12}, {-\tfrac12}\rangle$ for a pair of spins-1/2, with fractions written as proper fractions. With `spin_half_symbols=True` the states of a spin-1/2 are labelled $\alpha$ and $\beta$ instead, those of other spins still by $m$.

**Coupled states** $|F, m_F\rangle$, with the Condon–Shortley phases:

   ```python
   import sympy as smp

   spins = SpinOperators(['13C', '1H', '1H'])
   states, labels, quantum_numbers = coupled_states(spins, coupling=((1, 2), 0))
   V = smp.Matrix.hstack(*states)
   ```

   `coupling` gives the order of the coupling as nested pairs of spin indices, starting from zero. Above, the two protons are coupled first and the result with carbon. By default the spins are coupled one after another. The states are ordered by descending $F$, then descending $m_F$, or with `sorting='m_F'` by descending $m_F$, then descending $F$. The labels read $F, m_F$. The angular momenta of the coupled parts precede them, separated by a semicolon, only for values of $F$ that occur more than once, as for three spins-1/2, where they tell the two $F = \tfrac12$ multiplets apart. With `spin_half_symbols=True` a single spin-1/2 is labelled $\alpha$ and $\beta$ and a pair of spins-1/2 as the triplet states $T_{+1}$, $T_0$, $T_{-1}$ and the singlet $S_0$. `V` is a *SymPy* matrix, and an operator `A` in the new basis is `V.H*A*V`.

**Eigenstates of a pair at any field.** For two spins-1/2, $I$ the first one, with $H = \omega_I I_z + \omega_S S_z + 2\pi J\,\mathbf I\cdot\mathbf S$, the states between the Zeeman and the zero-field limits are described by a mixing angle $\theta$:

$$
\psi_1 = |\alpha\alpha\rangle, \quad
\psi_2 = -\sin\theta\,|\alpha\beta\rangle + \cos\theta\,|\beta\alpha\rangle, \quad
\psi_3 = \cos\theta\,|\alpha\beta\rangle + \sin\theta\,|\beta\alpha\rangle, \quad
\psi_4 = |\beta\beta\rangle, \qquad
\tan 2\theta = \frac{2\pi J}{\omega_I - \omega_S}.
$$

   ```python
   spins = SpinOperators(['13C', '1H'])
   states, labels, energies = pair_eigenstates(spins)
   theta = mixing_angle_symbol()
   angle = mixing_angle(spins)
   operators, symbols = ket_bra_basis_and_symbols(states, labels)
   ```

   `states` holds $\theta$ as a symbol, and substituting `angle` for it gives numbers. `energies` are the eigenvalues of $H$ as angular frequencies. *R* in the fast-motion limit does not depend on the field itself, so that written in these operators it depends on the field through $\theta$ alone.

   - The angle is $\theta = \tfrac12\,\mathrm{atan2}(2\pi J, \omega_I - \omega_S)$, in $(-\pi/2, \pi/2]$, with the sign of $J$. The states then diagonalise $H$ for either sign of $J$ and of $\omega_I - \omega_S$, and $\psi_2$ is below $\psi_3$.
   - For weak coupling, $\theta \to 0$ if $\omega_I > \omega_S$ and $\theta \to \pm\pi/2$ if $\omega_I < \omega_S$. In the second case $\psi_2 \to \mp|\alpha\beta\rangle$ and $\psi_3 \to \pm|\beta\alpha\rangle$: the labels follow the order of the energies, not the product states.
   - Since $\omega = -\gamma B_0$, $\omega_I - \omega_S > 0$ for $I = {}^{13}\mathrm C$ and $S = {}^{1}\mathrm H$, and negative for the reverse order.
   - At zero field $\theta = \pm\pi/4$. For $J > 0$, $\psi_1$, $\psi_3$ and $\psi_4$ are $T_{+1}$, $T_0$ and $T_{-1}$ of `coupled_states`, and $\psi_2 = -S_0$. For $J < 0$, $\psi_2 = T_0$ and $\psi_3 = S_0$.
   - Spins with the same isotope label share one Larmor frequency, so that $\theta = \pm\pi/4$ at every field. For a homonuclear pair with a chemical shift difference, give the second spin its own label, for example `ISOTOPES['1H_B'] = ISOTOPES['1H']`.

   The example [Eigenstates of a coupled pair](examples/zero_field/eigenstates_of_a_coupled_pair.ipynb) follows a $^{1}$H–$^{13}$C pair from zero field to 30 μT.

**Figures of matrices between states** label the rows as bras and the columns as kets, so that each element reads $\langle a|M|b\rangle$. The two sets of states may differ, as for the change of basis `V`:

   ```python
   import sympy as smp

   spins = SpinOperators(['1H', '13C'])
   _, labels_Z, _ = zeeman_states(spins)
   states, labels, _ = coupled_states(spins)
   V = smp.Matrix.hstack(*states)
   H = op_H(spins, {'J': [[0, 1], [0, 0]]}, keep_non_secular=True)

   visualize_operator(V, bra_labels=labels_Z, ket_labels=labels, show_elements=True)
   visualize_operator((V.H*H*V).expand(), bra_labels=labels, ket_labels=labels, show_elements=True)
   ```

**Superoperators in the ket-bra basis** $|a\rangle\langle b|$ of the states:

   ```python
   spins = SpinOperators(['13C', '1H', '1H'])
   states, labels, _ = coupled_states(spins, coupling=((1, 2), 0))
   H = hamiltonian_superoperator(['13C', '1H', '1H'], {'J': [[0, 1, 1], [0, 0, 1], [0, 0, 0]]}, keep_non_secular=True)
   operators, symbols = ket_bra_basis_and_symbols(states, labels)
   H.to_operator_basis(spins, operators, symbols)
   ```

   The expectation value of $|a\rangle\langle b|$ is the density matrix element $\rho_{ba} = \langle b|\rho|a\rangle$, and the inner product $\mathrm{Tr}\big((|a\rangle\langle b|)^\dagger\rho\big)$ that the `generator` acts on is $\rho_{ab}$. `to_operator_basis` applies to *H*, *R* and *L* as returned by the entry points, and `equations_of_motion` then gives the equations of the new operators. It works in place, and `filter`, `element`, `rate` and `frequency` are not available afterwards. The cost grows quickly with the size of the system (about 15 s for the Hamiltonian of four spins-1/2).

**The zero-quantum operators of a pair of spins-1/2,** $A_1 = I_xS_x + I_yS_y$, $A_2 = (I_z - S_z)/2$ and $A_3 = I_xS_y - I_yS_x$, where $I$ is the first spin:

   ```python
   spins = SpinOperators(['1H', '13C'])
   H = hamiltonian_superoperator(['1H', '13C'], {'Z': [1, 1], 'J': [[0, 1], [0, 0]]}, keep_non_secular=True)
   H.to_operator_basis(spins, *zero_quantum_operators_and_symbols(spins))
   H.visualize(basis_symbols=H.basis_symbols, show_elements=True)
   equations_of_motion(H)
   ```

   The equations are those of a vector $\mathbf r = (\langle A_1\rangle, \langle A_2\rangle, \langle A_3\rangle)$ precessing as $\dot{\mathbf r} = \boldsymbol\omega \times \mathbf r$ with $\boldsymbol\omega = (2\pi J, \omega_I - \omega_S, 0)$. The three operators are closed under these coherent interactions, but not under dipolar relaxation, so *R* and *L* need a larger set, such as the complete ket-bra basis.

**Spherical tensor operators between the multiplets** of the total angular momentum,
$\hat T_{K,Q}(a, b) = \sum (-1)^{F_b - m_b} \langle F_a m_a, F_b\, {-m_b} | K Q\rangle\, |a\, m_a\rangle\langle b\, m_b|$:

   ```python
   spins = SpinOperators(['1H', '13C'])
   R = relaxation_superoperator(['1H', '13C'], {'DD': ('2', [[0, 1], [0, 0]], [2])},
                                field='zulf', fast_motion_limit=True)
   operators, symbols, quantum_numbers = multiplet_tensor_operators_and_symbols(spins, spin_half_symbols=True)
   R.to_operator_basis(spins, operators, symbols)
   R.visualize(basis_symbols=R.basis_symbols)
   ```

   Here $a$ and $b$ are multiplets of `coupled_states`, with the same `coupling` argument, and each entry of `quantum_numbers` holds $K$, $Q$, $a$ and $b$. The operators are a complete orthonormal basis. In an isotropic liquid at zero field, *R* couples only operators with equal $K$ and $Q$. The operators are eigenoperators of the J-coupling Hamiltonian only if the coupled states are its eigenstates, which holds for a pair, and for an XA$_n$ system when the equivalent A spins are coupled first.

A set of operators that is not complete has to be closed under the dynamics, and the operators have to be mutually orthogonal. Otherwise `to_operator_basis` raises an error. Any other such set can be given in the same way. Symbols of your own in the operators, such as a mixing angle, have to be declared real, `smp.Symbol('theta', real=True)`, because *SymPy* otherwise treats them as complex and may not recognise the operators as orthogonal.

**Larger systems: one block at a time.** The change to the complete set grows steeply with the number of spins, from a second for $\text{XA}_2$ (64 operators) to about four minutes for $\text{XA}_3$ (256 operators). The operators with the same $K$ and $Q$ form a closed set, so a block can be transformed on its own. For $\text{XA}_3$ the blocks with $Q = K$ take between 1 and 34 s each. In an isotropic liquid at zero field the blocks of the same $K$ with other $Q$ are identical, which was checked for $\text{XA}_2$ and $\text{XA}_3$:

   ```python
   block = [i for i, (K, Q, a, b) in enumerate(quantum_numbers) if K == 1 and Q == 1]
   R.to_operator_basis(spins, [operators[i] for i in block], [symbols[i] for i in block])
   ```

The analytic solution `solve_equations_of_motion` is limited by mathematics as well as time. Closed-form eigenvalues exist only up to four operators in general, so larger blocks need a numerical solution.

**Note:** the semiclassical equations of motion are written for deviations from thermal equilibrium, which is exact only in the high-field limit. Set `set_relaxation_theory('qm')` to write the coherent equations for the expectation values themselves.
