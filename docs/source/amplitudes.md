# The amplitudes G(0)

The isotropic rotational diffusion model writes each spectral density as $J(\omega) = 2G(0)\,\tau_l/(1+\omega^2\tau_l^2)$ and leaves the amplitude $G(0)$ of the interaction pair as an abstract function. `substitute_G0` replaces it with an expression in terms of the interaction parameters:

   ```python
   spin_system = ['1H', '13C']
   incoherent_interactions = {'DD': ('2', [[0, 1], [0, 0]], [2]), 'CSA': ('1L', [0, 1], [2])}

   R = relaxation_superoperator(spin_system, incoherent_interactions)
   R.to_isotropic_rotational_diffusion()
   R.substitute_G0()
   display(R.rate('210'))
   ```

For a rigid molecule in an isotropic liquid the amplitude of two interactions with Cartesian coupling tensors $\mathbf{A}_1$ and $\mathbf{A}_2$ is

$$G(0) = \frac{\mathbf{A}_1 : \mathbf{A}_2}{2l+1},$$

where $:$ sums the products of the corresponding elements of the rank-$l$ parts of the tensors, both written in the same molecular frame. The tensors are in angular frequency units and enter the Hamiltonian as $\mathbf{I}\cdot\mathbf{A}\cdot\mathbf{S}$ (two spins), $\mathbf{I}\cdot\mathbf{A}\cdot\mathbf{n}$ (spin and magnetic field, $\mathbf{n}$ the unit vector along the field) or $\mathbf{S}\cdot\mathbf{A}\cdot\mathbf{S}$ (quadrupolar).

**By default every interaction is axially symmetric.** Then $G(0) = \frac{2}{15}\Delta_1\Delta_2 P_2(\cos\theta)$ for rank 2, with $\Delta = A_\parallel - A_\perp$ and $\theta$ the angle between the symmetry axes, and $G(0) = \frac{2}{3}a_1 a_2\cos\theta$ for rank 1, with $a$ the length of the axial vector of the antisymmetric part and $\theta$ the angle between the axial vectors. What $\Delta$ and $a$ are follows from the mechanism name:

| mechanism name | type | $\Delta$ (rank 2) | $a$ (rank 1) | parameters |
| --- | --- | --- | --- | --- |
| `'CSA'` or `'SH'` | `'1L'` | $-\omega\,\Delta\sigma$ | $-\omega\,\sigma_a$ | $\Delta\sigma = \sigma_\parallel - \sigma_\perp$, $\omega$ the Larmor frequency |
| `'DD'` | `'2'` | $-3b$ | 0 | $b = \mu_0\hbar\gamma_1\gamma_2/(4\pi r^3)$ |
| `'Q'` | `'1Q'` | $3\pi C_Q/(2S(2S-1))$ | 0 | $C_Q = e^2qQ/h$ in Hz, $S$ the spin quantum number |
| `'J'` | `'2'` | $2\pi\,\Delta J$ | $2\pi J_a$ | $\Delta J = J_\parallel - J_\perp$ and $J_a$ in Hz |

A mechanism with any other name, or with a name that does not match its type, gets a generic amplitude $\Delta$ or $a$. The method prints what each interaction was taken to be (unless `set_verbose(False)`). The symbols are built by `Delta_sigma_symbol`, `b_coupling_symbol`, `theta_symbol` and their relatives, which are also what you pass to `substitute` to insert numbers. The angles of different interaction pairs are independent symbols, although the geometry of a molecule links them.

**Asymmetric tensors.** Give the full coupling tensor of an interaction to override the default, using its label (mechanism name followed by the spin indices):

   ```python
   import sympy as smp

   eta = smp.Symbol('eta', real=True)
   sigma = smp.Rational(2, 3)*Delta_sigma_symbol(2)*smp.diag(-(1 + eta)/2, -(1 - eta)/2, 1)
   A_CSA = -w_symbol('13C')*sigma
   A_DD = axial_tensor(-3*b_coupling_symbol(1, 2), [0, 0, 1])

   R = relaxation_superoperator(spin_system, incoherent_interactions)
   R.to_isotropic_rotational_diffusion()
   R.substitute_G0({'CSA2': A_CSA, 'DD12': A_DD})
   ```

Here the ¹³C shielding tensor has the asymmetry $\eta$ and the C–H bond lies along its unique axis $z$. Both interactions of a cross-correlation have to be given, in the same frame. `axial_tensor(delta, axis)` builds the tensor of an axially symmetric one. The example [rates_from_interaction_parameters](examples/relaxation/rates_from_interaction_parameters.ipynb) goes through both cases.

Spectral densities of rank 0 are not rotationally modulated and are left as they are, and spin-rotation relaxation is not covered.
