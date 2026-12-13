# Relaxation at zero to ultralow field

At zero to ultralow field (ZULF) no coherent interaction is large enough to justify the high-field secular approximation. **The field alone does not decide the form of the spectral densities**, so two separate choices are made:

   ```python
   spins = ['1H', '13C']
   coh_intrs = {'J': [[0, 1], [0, 0]]}
   incoh_intrs = {'DD': ('2', [[0, 1], [0, 0]], [2])}

   L = liouvillian_superoperator(spins, coh_intrs, incoh_intrs, field='zulf', fast_motion_limit=True)
   ```

- `field='zulf'` keeps every term of *H* and *R* (semiclassical theory only).
- `fast_motion_limit=True` takes every spectral density at zero frequency, $J(\omega) \to J(0)$. This is a statement about the molecular motion. Without it, relaxation with `field='zulf'` raises an error, because $J(\omega)$ would be needed at the transition frequencies of the static Hamiltonian $\hat H_0$, which Rela²x does not compute.

The result is

$$
\hat R = \frac12 \sum J(0)\, [\hat T^\dagger, [\hat T, \cdot\,]],
$$

where the sum runs over the spherical tensor operators $\hat T$ of the interactions, with $J(0)$ the spectral density of each pair of them. It does not depend on $\hat H_0$. It rests on the following assumptions, each of which has to hold for your own system:

- **Redfield theory.** The fluctuating interactions $\hat V$ are weak and decorrelate quickly, $\|\hat V\|\tau_\mathrm{c} \ll 1$.
- **Isotropic liquid** with stationary motion.
- **Fast motion**, $|\omega|\tau_\mathrm{c} \ll 1$ for every transition frequency $\omega$ of $\hat H_0$, so that $J(\omega) = J(0)$ up to terms of order $(\omega\tau_\mathrm{c})^2$. At zero field this is usually safe for reorientation in a liquid. It can fail for slow processes such as chemical exchange, translational diffusion or surface dynamics.
- **High temperature**, as in any semiclassical treatment. Dynamic frequency shifts are not included.

No secular approximation is made. The one against $\hat H_0$ is a separate approximation that Rela²x does not offer yet, and it fails when transition frequencies of $\hat H_0$ differ by amounts comparable with the relaxation rates.

At a nonzero ultralow field, give the Zeeman interaction in `coh_intrs`. *R* is unchanged as long as the fast-motion condition holds. The equations of motion of the semiclassical theory are for deviations from thermal equilibrium, which is negligible at these fields compared with a prepolarised or hyperpolarised state. For a pair of spins-1/2, `pair_eigenstates` gives the eigenstates of $\hat H_0$ at any field (see [State and operator bases](bases.md)).

The example [Relaxation at zero field](examples/zero_field/relaxation_at_zero_field.ipynb) works through a $^1$H–$^{13}$C pair. For more than a few spins, `to_operator_basis` is slow (several minutes for four spins-1/2).
