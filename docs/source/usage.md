# Usage

The usage of Rela²x is summarised below, step by step. The example notebooks (in the side bar and in the `examples` folder of the repository) show the same steps for many spin systems.

**Import Rela²x:**

   ```python
   from rela2x import *
   ```
   
   Although wildcard imports (`*`) are generally not recommended, Rela²x is a relatively small library, so this is not an issue. It is quite convenient to have all the functions in Jupyter Notebook's memory space for automatic recommendations and, for example, function docstrings while coding.
   
**Define the spin system:**

   Spin systems are defined via a list of isotope names. For instance:
   
   ```python
   spin_system = ['14N', '1H', '1H']
   ```
   
   A collection of NMR isotopes and their spin quantum numbers is held in the `ISOTOPES` dictionary, which is brought into your namespace by the import above. Each entry maps an isotope label to a `[spin quantum number, gyromagnetic ratio in MHz/T]` pair. If your preferred nucleus is not listed, feel free to add it. 
   
   Adding a suffixed copy of an existing isotope is also how chemically inequivalent nuclei of the same isotope are given distinct Zeeman frequencies (i.e., chemical shifts).

   ```python
   ISOTOPES['1H_X'] = ISOTOPES['1H']
   ```

   The distinct label is what produces a distinct Zeeman frequency symbol $\omega_{\mathrm{1H}}$, and that symbol is shared by *H* and *R* alike (see `w_symbol`). This is how the chemical shift enters: there is no separate shielding or chemical-shift symbol.
   
**Choose general settings (optional):**

   Rela²x currently supports two general settings, held in `_core/_settings.py`.
   
   - `RELAXATION_THEORY` handles the level of theory used: semiclassical `'sc'`, or quantum mechanical (Lindbladian) `'qm'`.
   - `VERBOSE` controls whether the entry points print their progress (section headers, timing, and per-mechanism messages) while building *R*, *H* or *L*.
   
   The default values are `'sc'` and `True`. Note that neither `RELAXATION_THEORY` nor `VERBOSE` is brought into your namespace by `from rela2x import *`, so assigning to a bare name in your own script has no effect. Set them through `set_relaxation_theory` and `set_verbose` instead. For instance:
   
   ```python
   set_relaxation_theory('qm')
   set_verbose(False)
   ```
   
   selects the Lindbladian description of *R* and silences the progress output. The stationary state of the Lindbladian is the Boltzmann state of the Zeeman Hamiltonian.
   
**Define the coherent interactions:**

   Coherent interactions are defined via a Python dictionary, in a 0/1-flag style. For the example ¹⁴N–¹H–¹H spin system, we could have

   ```python
   coh_intrs = {
       'Z':   [1, 1, 1],
       'J':   [[0, 1, 1],
               [0, 0, 1],
               [0, 0, 0]],
       'RDC': [[0, 1, 1],
               [0, 0, 1],
               [0, 0, 0]],
       'RQC': [1, 0, 0]
   }
   ```

   - `'Z'` is the Zeeman interaction, including the chemical shift. Its value is a list of `1`s and `0`s defining which spins carry the interaction. The Hamiltonian is $\hat H_Z = \sum_i \omega_i \hat S_z^{(i)}$, in the laboratory frame and in angular frequency units.

   - `'J'` is the J-coupling interaction. Its value is a coupling matrix whose `1`s define which spins are coupled; **only the upper triangle is read.** The coupling constants $J_{ij}$ are ordinary frequencies (in Hz), converted internally by the factor of $2\pi$.

     The high-field secular approximation is applied here (see [The high-field approximation](high_field_approximation.md) for the same treatment applied to *R*, below). The longitudinal term $\hat S_z^{(i)}\hat S_z^{(j)}$ commutes with the Zeeman Hamiltonian and is always retained, whereas the flip-flop term $\hat S_x^{(i)}\hat S_x^{(j)} + \hat S_y^{(i)}\hat S_y^{(j)}$ oscillates at the difference of the two Larmor frequencies and is retained only when that difference (approximately) vanishes. So

     $$\hat H_J = \sum_{i<j} 2\pi J_{ij}\, \hat S_z^{(i)}\hat S_z^{(j)} \quad\text{(heteronuclear, weak coupling)},$$
     $$\hat H_J = \sum_{i<j} 2\pi J_{ij}\, \hat{\mathbf S}^{(i)} \cdot \hat{\mathbf S}^{(j)} \quad\text{(homonuclear, strong coupling)}.$$

     The test is made on the same Larmor frequency symbols that the secular approximation of *R* uses below, so spins sharing an isotope label are degenerate and spins carrying distinct labels are not. `keep_non_secular=True` restores the full dot product for every pair.

   - `'RDC'` is the residual dipolar coupling — the part of the dipole-dipole interaction that survives incomplete motional averaging, as in partially oriented or otherwise anisotropic environments. Its value is a coupling matrix, exactly as for `'J'`, and its constants $D_{ij}$ are likewise ordinary frequencies (in Hz).

     The interaction is the rank-2, projection-0 spherical tensor of the two spin vectors, $\hat T_{20} \propto 3\hat S_z^{(i)}\hat S_z^{(j)} - \hat{\mathbf S}^{(i)} \cdot \hat{\mathbf S}^{(j)}$, so its secular approximation works exactly as the J-coupling one does, on the same Larmor frequency symbols:

     $$\hat H_{\mathrm{RDC}} = \sum_{i<j} 2\pi D_{ij}\, \hat S_z^{(i)}\hat S_z^{(j)} \quad\text{(heteronuclear)},$$
     $$\hat H_{\mathrm{RDC}} = \sum_{i<j} \pi D_{ij} \left( 3\hat S_z^{(i)}\hat S_z^{(j)} - \hat{\mathbf S}^{(i)} \cdot \hat{\mathbf S}^{(j)} \right) \quad\text{(homonuclear)}.$$

     Written this way, the residual dipolar coupling is the J-coupling with the weight of the flip-flop term changed from $1$ to $-1/2$, and $D_{ij}$ is by construction the splitting it produces in the spectrum of a heteronuclear pair. A heteronuclear pair carrying both couplings therefore splits by $J_{ij} + D_{ij}$, the familiar result, whereas a homonuclear pair keeps the two distinct.

     Explicitly, $D_{ij}$ is the ensemble-averaged dipolar coupling

     $$D_{ij} = -\frac{\mu_0 \gamma_i \gamma_j \hbar}{4\pi^2 r_{ij}^3} \left\langle \frac{3\cos^2\theta_{ij} - 1}{2} \right\rangle = -\frac{\mu_0 \gamma_i \gamma_j h}{8\pi^3 r_{ij}^3} \left\langle \frac{3\cos^2\theta_{ij} - 1}{2} \right\rangle,$$

     where $r_{ij}$ is the internuclear distance, $\theta_{ij}$ the angle between the internuclear vector and the magnetic field, and $\langle\cdot\rangle$ the ensemble average. This is the standard convention of the residual dipolar coupling: $D_{ij}$ is exactly the quantity obtained by subtracting the isotropic splitting $J_{ij}$ from the splitting measured in an aligned sample. It vanishes under isotropic motion, which is why the dipole-dipole interaction contributes only to *R* in ordinary liquid-state NMR.

   - `'RQC'` is the residual quadrupolar coupling, the single-spin counterpart of the above for spin $I>1/2$ nuclei. Its value is a list of `1`s and `0`s, exactly as for `'Z'`. The interaction is the rank-2, projection-0 spherical tensor of a single spin, $\hat T_{20} \propto 3(\hat S_z)^2 - S(S+1)$:

     $$\hat H_{\mathrm{RQC}} = \sum_i \frac{\omega_Q^{(i)}}{6} \left( 3\left(\hat S_z^{(i)}\right)^2 - S_i(S_i+1) \right).$$

     Only the projection-0 component survives the secular approximation, so this Hamiltonian is secular as it stands and `keep_non_secular` does not affect it. Unlike $J_{ij}$ and $D_{ij}$, the constants $\omega_Q^{(i)}$ are **angular** frequencies, following the usual convention in which the constant is the spacing it produces between adjacent single-quantum transitions of the spin; the central transition of a half-integer spin is left unshifted, as it must be to first order. A spin-1/2 nucleus carries no quadrupole moment, so including one raises a `ValueError` rather than contributing nothing.

     Explicitly, $\omega_Q^{(i)}$ is the motionally averaged quadrupolar coupling

     $$\omega_Q^{(i)} = \frac{3\, e^2 q_i Q_i}{2 S_i (2 S_i - 1)\, \hbar} \left\langle \frac{3\cos^2\theta_i - 1}{2} + \frac{\eta_i}{2}\sin^2\theta_i \cos 2\phi_i \right\rangle,$$

     where $C_Q^{(i)} = e^2 q_i Q_i / h$ is the quadrupolar coupling constant, $\eta_i$ the asymmetry of the electric field gradient tensor, and $\theta_i$, $\phi_i$ the polar angles of the magnetic field in the principal axis frame of that tensor. For an axially symmetric electric field gradient on a spin-1 nucleus this reduces to the familiar deuterium result, a splitting of $\tfrac{3}{2} C_Q \langle P_2(\cos\theta) \rangle$. Like the residual dipolar coupling, it vanishes under isotropic motion.

     Note that the residual quadrupolar coupling constants are keyed by the spin *index* rather than by the isotope label, unlike the Larmor frequencies, because they are properties of the local environment of an individual nucleus.

   The two definitions above are given so that it is unambiguous what number to substitute for each symbol; Rela²x itself never evaluates them, and treats $D_{ij}$ and $\omega_Q^{(i)}$ as the free symbolic parameters you manipulate, exactly as it does $J_{ij}$.
   
   A missing key means the mechanism is absent, so `{}` gives a vanishing Hamiltonian and `{'J': ...}` alone gives J-coupling without Zeeman terms.

**Compute the matrix representation of *H*, convert it to the product operator basis, and create a `HamiltonianSuperoperator` object:**

   ```python
   H = hamiltonian_superoperator(spin_system, coh_intrs, basis='T', sorting='v1', keep_non_secular=False)
   ```

   The `hamiltonian_superoperator` function takes as input the `spin_system` and `coh_intrs` variables as defined above, information about which product operator basis to use, and optionally about how to sort the basis via `sorting`. It is useful to represent *H* in a basis where it achieves a block-diagonal form. A good basis for this purpose is the direct product basis of spherical tensor operators, provided via `basis='T'`. For a system of spin-1/2 nuclei, the Cartesian product operator basis can also be used by choosing `basis='C'`.

   Three options are available for `sorting` (currently only supported for the spherical tensor basis): `'v1'`, `'v2'`, or `None` (for details, see the documentation in `_core/_basis.py`). `keep_non_secular` allows keeping non-secular terms, exactly as above. `field='zulf'` keeps them too (see [Relaxation at zero to ultralow field](zero_to_ultralow_field.md)), and the default is `field='high'`.

   The function returns a `HamiltonianSuperoperator` object.

   *Attributes.* These come from the shared `Superoperator` base class, so they are present on *R* and *L* in exactly the same way:

   - `op` — the matrix representation of *H*.
   - `symbols_in` — all symbols appearing in *H*.
   - `functions_in` — all functions appearing in *H*.
   - `basis_symbols` — the basis operator symbols of the chosen product operator basis.
   - `basis_norms` — the Liouville norms of the (unnormalized) basis operators.
   - `basis_indices` — the basis operator indices. Each entry is a tuple describing one basis operator, holding one item per spin that carries something other than the identity operator. For the spherical tensor basis the items are `(spin index, l, q)` triples, and for the Cartesian basis they are `(spin index, direction)` pairs. Spin indices start from 1, matching the operator symbols. The identity operator of the whole system is the empty tuple. For instance, in a two-spin system, $\hat T_{10}^{(1)} \hat T_{1-1}^{(2)}$ has the index `((1, 1, 0), (2, 1, -1))`.
   - `generator` — the matrix that actually drives the equations of motion. Each superoperator carries its own sign convention here: for *H* it is $-i[\hat H, \cdot]$, for *R* it is $-R$, and for *L* it is *L* itself. This is what `equations_of_motion` reads.

   *Shared methods.* Also provided by `Superoperator`, and likewise available on *R* and *L*:

   - `to_basis(basis)` performs a change of basis using a list of basis operators `basis`.

   - `to_operator_basis(spin_operators, operators, symbols)` expresses the superoperator in a chosen set of operators (see [State and operator bases](bases.md)).

   - `to_observables()` fixes the basis operator normalization, so that the matrix elements correspond to observables. The entry points call this for you.

   - `substitute(substitutions_dict)` substitutes symbols and functions with given numerical values. This allows easy conversion to NumPy arrays for numerical use.

   - `visualize(rows_start=0, rows_end=None, basis_symbols=None, fontsize=8, show_elements=False)` visualizes the matrix as a nonzero-pattern plot. If desired, only certain sections can be visualized via `rows_start` and `rows_end`. A legend with the basis operator symbols will be drawn if `basis_symbols` is provided. Font size can be adjusted for large matrices. With `show_elements=True` the nonzero elements of `op` are written into the figure, which shows the basis and the matrix in one plot. This suits small matrices or sections with short expressions, because the figure grows with both. `visualize_operator` takes the same arguments for any *SymPy* matrix, and in addition `bra_labels` and `ket_labels` for matrices between states (see [State and operator bases](bases.md)). With `parts`, a dictionary of the matrices whose sum is the operator, such as `{'coherent': H.op, 'relaxation': -R.op}`, every element is coloured by the part that is nonzero there, in the default colours of matplotlib in order, and elements that are nonzero in more than one part get a further colour, labelled `overlap`. A legend names the colours, and the elements written by `show_elements` are those of the operator. A `LiouvillianSuperoperator` takes `show_parts=True` and colours its coherent part $-\mathrm{i}[\hat H, \cdot\,]$ and its relaxation part $-\hat R$ without further arguments.

   - `element(spin_index_op_index_1, spin_index_op_index_2=None)` returns the matrix element between two basis operators. For the spherical tensor basis, the `spin_index_op_index_X` arguments must be strings of the form `'110'`, where the first number refers to the index of the spin, the second number refers to the rank *l*, and the remaining characters refer to the component *q* of that operator. Negative projections are written with the minus sign, so *q* = -1 of rank *l* = 1 on spin 1 is `'11-1'`. Product operators are simply of the form `'110*210'`, or `'110*21-1'`. Providing `spin_index_op_index_1` only returns the diagonal element of that operator. For the Cartesian basis, `spin_index_op_index_X` are of the form `'1x'`, `'1z*2z'`, etc.

   - (Only available for the spherical tensor basis): `filter(filter_name, filter_value)` filters out potentially uninteresting regions based on given criteria. `filter_name` must be one of the following: 'c' for coherence order, 's' for spin order, or 't' for type. This determines the criteria for filtration. `filter_value` is an integer or a list of integers depending on the filtration type (see the documentation in `_core/_basis.py`) and determines which values are kept (not filtered out). For instance, calling `H.filter('c', [0])` would filter out those sections that correspond to basis operators with coherence order other than 0.

   *Coherent-specific methods.* These belong to `HamiltonianSuperoperator`, and on a Liouvillian they are reached through `L.H`:

   - `frequency(spin_index_op_index_1, spin_index_op_index_2=None)` returns the coherent frequency between two basis operators — the coherent counterpart of `rate` below, taking exactly the same arguments.

   The best way to get acquainted is to try these functions yourself!

**Define the incoherent interactions that drive relaxation:**

   Incoherent interactions are defined via a Python dictionary with key-value pairs of the following type:
   
   `'mechanism_name': ('type', intr_array, rank_list)`
   
   - `mechanism_name` appears in the spectral-density function symbols and does not affect the calculation of *R*. It is used when cross-correlated couplings are neglected, and by `substitute_G0`, which reads from it what the interaction is (see [The amplitudes G(0)](amplitudes.md)).
   
   - For single-spin linear or single-spin quadratic interactions, `type` is either `'1L'` or `'1Q'`, respectively. For two-spin bilinear interactions, `type` is always `'2'`. Bilinearity of two-spin interactions does not need to be specified.
   
   - The `intr_array` for single-spin mechanisms is a Python list of values `1` or `0`, defining which spins in `spin_system` are included in that interaction. For two-spin mechanisms, a coupling matrix (list of lists) is provided where the `1`s define which spins are coupled. Only the upper triangle needs to be provided.
   
   - `rank_list` is a list of ranks *l* of the given mechanism.
   
   For instance, for our example `spin_system = ['14N', '1H', '1H']` with chemical-shift anisotropy (including all ranks) and quadrupolar interactions on ¹⁴N, and dipole-dipole couplings between all of the spins, we would have:
   
   ```python
   incoh_intrs = {
       'CSA': ('1L', [1, 0, 0], [0, 1, 2]),
       'Q':   ('1Q', [1, 0, 0], [2]),
       'DD':  ('2', [[0, 1, 1],
                     [0, 0, 1], 
                     [0, 0, 0]], 
                     [2])
   }
   ```

   Note the difference from `coh_intrs` above: there, the key *is* the mechanism, and only `'Z'` and `'J'` are accepted; here, the key is a free label and the type lives in the value.

**Compute the matrix representation of *R*, convert it to the product operator basis, and create a `RelaxationSuperoperator` object:**

   ```python
   R = relaxation_superoperator(spin_system, incoh_intrs, basis='T', sorting='v1', keep_non_secular=False,
                                field='high', fast_motion_limit=False)
   ```

   Takes the same `basis`, `sorting`, `keep_non_secular` and `field` arguments as `hamiltonian_superoperator` above, with the same meaning. `fast_motion_limit=True` takes every spectral density at zero frequency, and `field='zulf'` requires it.

   Note that the non-unit norms of observables are taken into account in the relaxation rates, i.e., the matrix elements. The rates directly correspond to observables.

   The function returns a `RelaxationSuperoperator` object. It shares the attributes and shared methods described for *H* above (`op`, `symbols_in`, `functions_in`, `basis_symbols`, `basis_norms`, `basis_indices`, `generator`, `to_basis`, `to_observables`, `substitute`, `visualize`, `element`, `filter`), plus its own:

   *Relaxation-specific methods.* These belong to `RelaxationSuperoperator`, and on a Liouvillian they are reached either directly (see below) or through `L.R`:

   - `rate(spin_index_op_index_1, spin_index_op_index_2=None)` returns the relaxation rate between two observables — the relaxation-flavoured name for `element`, taking exactly the same arguments. Providing one operator returns its auto-relaxation rate; providing two returns the cross-relaxation rate between them (see the examples provided in the repository).

   - `to_isotropic_rotational_diffusion(fast_motion_limit=False, slow_motion_limit=False)` applies the isotropic rotational diffusion model with the fast-motion or slow-motion limit approximation if desired.

   - `to_fast_motion_limit()` replaces every $J(\omega)$ by $J(0)$ without choosing a motional model. It is an assumption about the molecular motion (see [Relaxation at zero to ultralow field](zero_to_ultralow_field.md)).

   - `substitute_G0(tensors=None)` substitutes the amplitudes $G(0)$ that the model above introduces with their expressions in terms of the interaction parameters (see [The amplitudes G(0)](amplitudes.md)).

   - `neglect_cross_correlated_terms(mechanism1=None, mechanism2=None)` neglects cross-correlated contributions in *R* between two mechanisms. The arguments `mechanism1` and `mechanism2` must correspond to the names chosen for `mechanism_name`s in `incoh_intrs`. If `mechanism2` is not provided, `mechanism1` is used, and if neither is provided, all cross-correlated contributions are neglected. Apply it before `substitute_G0`.

   - `neglect_cross_relaxation()` neglects all cross-relaxation in *R*, setting every off-diagonal element to zero and leaving only the auto-relaxation rates on the diagonal. Note the distinction from the previous method: cross-*correlation* is between two interaction mechanisms, whereas cross-*relaxation* is between two basis operators.

**Combine *H* and *R* into the Liouvillian *L*, the generator of the full equation of motion** (note that *H* and *R* need not be computed first; `liouvillian_superoperator` can build both parts from the dictionaries directly):

   ```python
   L = liouvillian_superoperator(spin_system, coh_intrs, incoh_intrs, basis='T', sorting='v1', keep_non_secular=False,
                                 field='high', fast_motion_limit=False)
   ```

   `liouvillian_superoperator` takes the coherent dictionary first, then the incoherent one, builds both parts against a **single shared basis**, and returns a `LiouvillianSuperoperator` object with

   - `op` returning the combination $L = -i[\hat H, \cdot] - R$,
   - `H` and `R` returning the two parts, which remain fully usable — `L.H.frequency(...)`, `L.R.rate(...)`, and `L.element(...)` for the combined matrix element, which carries both a coherent frequency and a relaxation rate. Shown below in turn; use `display` rather than `print`, so that the *SymPy* expressions are typeset rather than stringified:

   ```python
   display(L.H.frequency('110'))
   display(L.R.rate('110'))
   display(L.element('110'))
   ```

   The relaxation-only operations (`to_fast_motion_limit`, `to_isotropic_rotational_diffusion`, `substitute_G0`, `neglect_cross_correlated_terms`, `neglect_cross_relaxation`) are available directly on the `LiouvillianSuperoperator` and act on its relaxation part, leaving the coherent terms untouched; `to_basis`, `to_observables`, `substitute` and `filter` act on both parts. In every case the combination is rebuilt from the parts, so `L.op` and `L.H`/`L.R` can never disagree.

   Combining the parts after the normalization to observables is exact, because that rescaling is a diagonal similarity transform and therefore distributes over the sum.

   Passing an empty `incoh_intrs` gives a purely coherent, undamped Liouvillian, and passing an empty `coh_intrs` recovers the relaxation-only dynamics — so *H* and *R* alone are really just the two limits of *L*.

**After *R*, *H* or *L* is computed, construct the resulting equations of motion for the observables:**

   ```python
   eoms = equations_of_motion(L, expectation_values=True, included_operators=None)
   ```

   Here the superoperator object itself is passed, not its matrix representation — this works identically for *R*, *H* or *L*, since each object supplies its own sign convention through its `generator` property, so nothing else has to change. The remaining arguments are for cosmetic purposes (try it yourself). The returned `eoms` is a *SymPy* equation object. The outcome depends on `RELAXATION_THEORY`, because the semiclassical and Lindbladian master equations are different. In the semiclassical theory the right-hand side holds the deviations $\langle\Delta B\rangle$ from thermal equilibrium. With `deviations=False` it holds the expectation values $\langle B\rangle$ instead, which is justified when the thermal polarisation is negligible, as at zero to ultralow field (for protons at 1 μT and 298 K, $\hbar\gamma B/2k_\mathrm{B}T \approx 3\times10^{-12}$, see [Relaxation at zero to ultralow field](zero_to_ultralow_field.md)). The option has no effect in the quantum mechanical theory, and `solve_equations_of_motion` takes it as well.

   **What the variables are.** The equations are for the expectation values $\langle B\rangle = \mathrm{Tr}(B\rho)$ of the basis operators $B$. The superoperators themselves act on the Liouville-space inner products $\mathrm{Tr}(B^\dagger\rho)$ of the basis operators with the density operator, the coordinates of $\rho$ along the basis. Because $\rho$ is Hermitian, these are the complex conjugates of the expectation values. They are equal for a Hermitian $B$, as for the Cartesian operators and the spherical tensor operators with $q = 0$, and differ otherwise. `equations_of_motion` therefore uses `expectation_value_generator`, the complex conjugate of the `generator` (the imaginary unit replaced by its negative, which assumes that all symbols and functions are real), and writes $\langle B\rangle$ for every row. For example, with $H = \omega I_z$ the expectation value $\langle T_{1,1}\rangle \propto \langle I_+\rangle$ rotates as $e^{+i\omega t}$ and $\langle T_{1,-1}\rangle$ as $e^{-i\omega t}$. For the two operators of a ket-bra pair, $\langle\,|a\rangle\langle b|\,\rangle = \rho_{ba}$, with $\rho_{ab} = \langle a|\rho|b\rangle$ the density matrix element.

   **Changed in 0.0.6:** in 0.0.5 the equations of the spherical tensor operators with $q \neq 0$ were written for $\langle T_{lq}\rangle$ but were those of the inner products $\mathrm{Tr}(T_{lq}^\dagger\rho) = \langle T_{lq}\rangle^*$, so that the sign of every imaginary term was reversed. The `generator`, and so `op`, did not change, and the equations of the Cartesian operators are the same as before.

**Save the equations of motion in LaTeX format to the current working directory as a .txt file for further use in, for example, publications:**

   ```python
   equations_of_motion_to_latex(eoms, savename)
   ```

   `savename` is an arbitrary string.

## Warnings

Rela²x is not designed for spin systems where the dimension of the superoperators exceeds ~150, and should be used with caution in such cases. Specifically, displaying an entire matrix such as `H.op`, `R.op` or `L.op` may cause Jupyter Notebook to crash. Large systems can nevertheless be computed, and the `element` method (`frequency` for *H*, `rate` for *R*) can be useful in these scenarios.
