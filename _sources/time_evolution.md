# Symbolic time evolution

For a small spin system and a time-independent Hamiltonian, the evolution of the density operator, $\hat\rho(t) = \hat U(t)\hat\rho(0)\hat U^\dagger(t)$ with $\hat U(t) = e^{-i\hat Ht}$, can be written out symbolically. For two spins-1/2 with a J-coupling at zero field:

   ```python
   import sympy as smp

   spins = SpinOperators(['1H', '13C'])
   I_z, S_z = spins.Sz
   H = op_H(spins, {'J': [[0, 1], [0, 0]]}, keep_non_secular=True)
   r = smp.Symbol('r', positive=True)

   eigenvalues, projectors = eigenvalues_and_projectors(H)
   U = op_propagator(H)
   rho_t = op_time_evolution(H, I_z + r*S_z)
   compute_expectation_values([I_z, S_z], rho_t)
   ```

   The result is $\langle I_z\rangle(t) = \tfrac12\left[1 + r + (1 - r)\cos 2\pi Jt\right]$.

`eigenvalues_and_projectors` gives the distinct eigenvalues $\varepsilon_a$ of $\hat H$ and the projectors $\hat P_a$ onto their eigenspaces. No eigenvectors are needed, because $\hat P_a = \prod_{b\neq a}(\hat H - \varepsilon_b)/(\varepsilon_a - \varepsilon_b)$ within each block of $\hat H$. `op_propagator` is the sum $\sum_a e^{-i\varepsilon_a t}\hat P_a$. `op_time_evolution` writes $\hat\rho(t)$ with cosines and sines of the transition frequencies $\varepsilon_a - \varepsilon_b$, and `compute_expectation_values` gives $\mathrm{Tr}(\hat Q\hat\rho)$ for a list of operators, with one coefficient for every time dependence. The time is the symbol `t` of Rela²x unless another is given with `time=`.

The functions have the following limits:

- The Hamiltonian is a Hermitian, time-independent matrix in Hilbert space, in angular frequency units as returned by `op_H`. Relaxation enters only through the equations of motion below, and the functions are not an integrator for general time evolution generators.
- *SymPy* has to find the eigenvalues, so the systems have to be small. A pair of spins-1/2 takes about a second at most, and four spins-1/2 with the symmetry of XA$_3$ at zero field take about 10 s per call.
- The eigenvalues are assumed distinct whenever their expressions differ. If special values of the symbols make two of them coincide, such as equal Larmor frequencies, substitute these values into `H` before calling the functions.
- `smp.simplify` may rewrite a sum of cosines into powers of sines for larger systems, which `compute_expectation_values` avoids.

**Equations or bare values.** `compute_expectation_values` returns a list of values. With one name per operator in `symbols`, it returns them as equations in the notation of the equations of motion, and the values are the right-hand side `rhs`:

   ```python
   names = [op_S_symbol('z', 1), op_S_symbol('z', 2), smp.Function('M_z')]
   equations = compute_expectation_values([I_z, S_z, I_z + r*S_z], rho_t, symbols=names)
   equations
   ```

   An operator symbol is shown as $\langle\hat B\rangle(t)$ and a *SymPy* function, such as `M_z`, as $M_z(t)$. For the values at a fixed time give it as `time`, for example `time=0` with the initial state.

**Solving the equations of motion.** `solve_equations_of_motion` is the counterpart of `equations_of_motion` for $H$, $R$ and $L$, also after `to_operator_basis`:

   ```python
   set_relaxation_theory('qm')
   H = hamiltonian_superoperator(['1H', '13C'], {'J': [[0, 1], [0, 0]]}, basis='C', keep_non_secular=True)
   symbols = H.basis_symbols
   solve_equations_of_motion(H, {symbols[12]: 1, symbols[3]: r}, included_operators=[12, 3])
   ```

   Here the operators 12 and 3 are $I_z$ and $S_z$. The solution is $e^{\mathbf Gt}$ applied to the initial expectation values, where $\mathbf G$ is the `expectation_value_generator`. The result is one equation of column vectors, and the bare values are its right-hand side `rhs`.

- **Included operators.** Every operator that the included ones couple to enters the problem automatically, so the result is exact.
- **Initial values** are given for the basis operator symbols, and the operators that are not listed start from zero. Without initial values the solution is written in terms of $\langle\hat B\rangle(0)$. The values of a state `rho` are `compute_expectation_values(operators, rho)` for the operators of the basis.
- **Relaxation theory.** In the semiclassical theory the variables are deviations from equilibrium. In the quantum mechanical theory the value of the unit operator has to be given when relaxation couples to it.
- **Limits.** The eigenvalues of $\mathbf G$ have to be simple, so choose a basis that keeps the coupled sets small. In a field, the spherical tensor basis and the zero-quantum operators work, but the transverse Cartesian operators of a coupled pair do not finish. The frequencies of $H$ are written with cosines and sines. With relaxation, an eigenvalue that is complex for some values of the symbols stays in an exponential.
