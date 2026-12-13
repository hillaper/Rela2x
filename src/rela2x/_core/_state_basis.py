"""
Bases of coupled angular momentum states and the operator bases built from them.

The module builds the Zeeman states of a spin system and couples its
spins into states of the total angular momentum, and provides the ket-bra
operators and the spherical tensor operators of such states together with the
zero-quantum operators of a spin-1/2 pair. For a pair it also builds the
eigenstates of a scalar-coupled pair in a field, with their mixing angle. Superoperators and equations of
motion are expressed in these operators with `Superoperator.to_operator_basis`.
"""

# NOTE: Postponed evaluation of annotations, so that the modern union syntax can be
# used in type hints while the package keeps supporting the Python versions declared
# in pyproject.toml.
from __future__ import annotations

import itertools

from sympy.physics.quantum.cg import CG
import sympy as smp
import sympy.physics.quantum as smpq

from rela2x._core._operators import SpinOperators
from rela2x._core._symbols import J_coupling_symbol, mixing_angle_symbol, w_symbol


def _spins_in_coupling(coupling: int | tuple) -> list[int]:
    """
    Collect the spin indices appearing in a coupling scheme.

    Parameters
    ----------
    coupling : int or tuple
        Spin index, or a pair of coupling schemes.

    Returns
    -------
    list of int
        Spin indices in the order they appear.
    """
    if isinstance(coupling, int):
        return [coupling]

    return [spin for part in coupling for spin in _spins_in_coupling(part)]


def _quantum_number_label(value: smp.Rational, signed: bool=False) -> str:
    """
    Write a quantum number as a LaTeX label, with fractions as proper fractions.

    Parameters
    ----------
    value : sympy.Rational
        Quantum number, e.g. 1/2.
    signed : bool, optional
        Whether positive values are written with a plus sign. Default is False.

    Returns
    -------
    str
        The quantum number, e.g. ``'{+}\\frac{1}{2}'``, ``'{-}1'`` or ``'0'``.
    """
    # The braces make the sign unary, so that no space is inserted after a bracket or a comma.
    sign = '{-}' if value < 0 else '{+}' if signed and value > 0 else ''

    return sign + smp.latex(abs(value))


def _couple_multiplets(
    coupling: int | tuple,
    spins: list[smp.Rational],
) -> list[tuple]:
    """
    Build the angular momentum multiplets of a coupling scheme.

    NOTE: Each state is stored sparsely as ``{assignment: coefficient}``, where
    an assignment is a tuple of (spin index, m) pairs sorted by the spin index,
    so that the order of the coupling is independent of the order of the spins
    in the system.

    Parameters
    ----------
    coupling : int or tuple
        Spin index, or a pair of coupling schemes.
    spins : list of sympy.Rational
        Spin quantum numbers of the system.

    Returns
    -------
    list of tuple
        One entry ``(F, intermediates, states)`` per multiplet, where
        `intermediates` holds the total angular momenta of the coupled parts
        and `states` is ``{m_F: state}``.
    """
    # A single spin forms one multiplet of its own Zeeman states.
    if isinstance(coupling, int):
        S = spins[coupling]
        states = {S - k: {((coupling, S - k),): smp.S.One} for k in range(int(2*S) + 1)}
        return [(S, (), states)]

    multiplets = []
    first, second = coupling

    # Couple every multiplet of the first part with every multiplet of the second part.
    for j1, intermediates_1, states_1 in _couple_multiplets(first, spins):
        for j2, intermediates_2, states_2 in _couple_multiplets(second, spins):

            # Record the angular momenta of those parts that are themselves coupled.
            intermediates = intermediates_1 + (() if isinstance(first, int) else (j1,))\
                            + intermediates_2 + (() if isinstance(second, int) else (j2,))

            # Build every total angular momentum allowed by the triangle condition.
            for k in range(int(j1 + j2 - abs(j1 - j2)) + 1):
                F = j1 + j2 - k
                states = {}

                # Combine the states of the two parts with the Clebsch-Gordan coefficients.
                for m_index in range(int(2*F) + 1):
                    m = F - m_index
                    state = {}
                    for m1, state_1 in states_1.items():
                        m2 = m - m1
                        if m2 not in states_2:
                            continue
                        coefficient = CG(j1, m1, j2, m2, F, m).doit()
                        if coefficient == 0:
                            continue
                        for assignment_1, value_1 in state_1.items():
                            for assignment_2, value_2 in states_2[m2].items():
                                assignment = tuple(sorted(assignment_1 + assignment_2))
                                state[assignment] = state.get(assignment, 0) + coefficient*value_1*value_2
                    states[m] = state

                multiplets.append((F, intermediates, states))

    return multiplets


def zeeman_states(
    spin_operators: SpinOperators,
    spin_half_symbols: bool=False,
) -> tuple[list[smp.Matrix], list[str], list[tuple]]:
    """
    Build the Zeeman states, ``|m_1, ..., m_N>``, of a spin system.

    The states are in the order of the matrix representations, with the first
    spin running slowest and m descending. By default they are labelled by the
    signed projection quantum numbers, e.g. ``+1/2, -1/2``.

    Parameters
    ----------
    spin_operators : SpinOperators
        Spin system for which to build the states.
    spin_half_symbols : bool, optional
        Whether to label the states of a spin-1/2 with m = +1/2 and m = -1/2 as
        alpha and beta, which is the usual notation for spins-1/2 only. The
        states of other spins are still labelled by m. Default is False.

    Returns
    -------
    states : list of sympy.Matrix
        Column vectors of the states.
    labels : list of str
        LaTeX labels of the states, for use inside a ket.
    quantum_numbers : list of tuple
        One tuple ``(m_1, ..., m_N)`` per state.
    """
    spins = [smp.Rational(int(2*S), 2) for S in spin_operators.S]

    # List the combinations of the projections, with the last spin running fastest.
    quantum_numbers = list(itertools.product(*[[S - k for k in range(int(2*S) + 1)] for S in spins]))
    states = [smp.eye(spin_operators.N_states).col(position) for position in range(spin_operators.N_states)]

    # The symbols alpha and beta are written without separators for a system of spins-1/2 only.
    half = smp.Rational(1, 2)
    symbols = {half: r'\alpha', -half: r'\beta'}
    separator = '' if spin_half_symbols and all(S == half for S in spins) else ', '
    labels = [separator.join(symbols[m] if spin_half_symbols and S == half else _quantum_number_label(m, signed=True)
                             for S, m in zip(spins, projections))
              for projections in quantum_numbers]

    return states, labels, quantum_numbers


def coupled_states(
    spin_operators: SpinOperators,
    coupling: int | tuple | None=None,
    sorting: str='F',
    spin_half_symbols: bool=False,
) -> tuple[list[smp.Matrix], list[str], list[tuple]]:
    """
    Build the states of the total angular momentum, ``|F, m_F>``, of a spin system.

    The states follow the Condon-Shortley phase convention. For a pair of
    spins-1/2 they are the triplet and singlet states, with
    ``S_0 = (|ab> - |ba>)/sqrt(2)``, where a and b are the states with
    m = +1/2 and m = -1/2 and the first position refers to the first spin.

    Parameters
    ----------
    spin_operators : SpinOperators
        Spin system for which to build the states.
    coupling : int or tuple, optional
        Order of the coupling as nested pairs of spin indices, starting from
        zero. For example, ``((1, 2), 0)`` couples spins 1 and 2 first and the
        result with spin 0. Default is None, which couples the spins one after
        another in the order of the system.
    sorting : str, optional
        Order of the states, ``'F'`` or ``'m_F'``. With ``'F'`` they are ordered
        by descending F, then descending m_F, so that a pair of spins-1/2 gives
        T_{+1}, T_0, T_{-1}, S_0. With ``'m_F'`` they are ordered by descending
        m_F, then descending F, which gives T_{+1}, T_0, S_0, T_{-1}. In both,
        remaining ties are ordered by descending intermediate angular momenta.
        Default is ``'F'``.
    spin_half_symbols : bool, optional
        Whether to use the symbols of spins-1/2, which is the usual notation for
        these only: alpha and beta for a single spin-1/2, and T_{+1}, T_0, T_{-1}
        and S_0 for a pair of spins-1/2. Other systems are not affected.
        Default is False.

    Returns
    -------
    states : list of sympy.Matrix
        Column vectors of the states in the Zeeman product basis.
    labels : list of str
        LaTeX labels of the states, for use inside a ket. By default they read
        ``F, m_F``. The intermediate angular momenta of the coupled parts precede
        a semicolon, but only for the values of F that occur in more than one
        multiplet, where they are needed to tell the states apart.
    quantum_numbers : list of tuple
        One entry ``(F, m_F, intermediates)`` per state.

    Raises
    ------
    ValueError
        If `coupling` does not contain every spin of the system exactly once, or
        if `sorting` is not a recognised scheme.
    """
    if sorting not in ('F', 'm_F'):
        raise ValueError("Invalid sorting scheme. Choose 'F' or 'm_F'.")

    N_spins = spin_operators.N_spins
    spins = [smp.Rational(int(2*S), 2) for S in spin_operators.S]

    # Couple the spins one after another unless a scheme is given.
    if coupling is None:
        coupling = 0
        for spin in range(1, N_spins):
            coupling = (coupling, spin)

    # A missing or repeated spin would give wrong states without any other error.
    if sorted(_spins_in_coupling(coupling)) != list(range(N_spins)):
        raise ValueError("The coupling scheme has to contain every spin index exactly once.")

    # List the states of all multiplets with their quantum numbers.
    entries = [((F, m, intermediates), state)
               for F, intermediates, states in _couple_multiplets(coupling, spins)
               for m, state in states.items()]

    # Order the states by F and m_F in the chosen order, then by the intermediate angular momenta.
    if sorting == 'F':
        entries.sort(key=lambda entry: (entry[0][0], entry[0][1], entry[0][2]), reverse=True)
    else:
        entries.sort(key=lambda entry: (entry[0][1], entry[0][0], entry[0][2]), reverse=True)

    # Symbols for the spins-1/2 are optional, because the general case is not restricted to them.
    half = smp.Rational(1, 2)
    pair_symbols = {(1, 1): 'T_{+1}', (1, 0): 'T_{0}', (0, 0): 'S_{0}', (1, -1): 'T_{-1}'}
    single_symbols = {(half, half): r'\alpha', (half, -half): r'\beta'}
    is_pair = spins == [half, half]
    is_single = spins == [half]

    # The intermediate angular momenta are needed only where several multiplets share F.
    multiplets_per_F = {}
    for (F, m, intermediates), _ in entries:
        multiplets_per_F.setdefault(F, set()).add(intermediates)

    states = []
    labels = []
    quantum_numbers = []
    for (F, m, intermediates), assignments in entries:

        # Place the coefficients at the positions of the Zeeman product states.
        state = smp.zeros(spin_operators.N_states, 1)
        for assignment, value in assignments.items():
            position = 0
            for spin, m_spin in assignment:
                position = position*int(2*spins[spin] + 1) + int(spins[spin] - m_spin)
            state[position] = value
        states.append(state)

        # Write the label of the state.
        if spin_half_symbols and is_pair:
            label = pair_symbols[(F, m)]
        elif spin_half_symbols and is_single:
            label = single_symbols[(F, m)]
        else:
            label = f'{_quantum_number_label(F)}, {_quantum_number_label(m, signed=True)}'
            if len(multiplets_per_F[F]) > 1:
                label = ', '.join(_quantum_number_label(value) for value in intermediates) + '; ' + label
        labels.append(label)
        quantum_numbers.append((F, m, intermediates))

    return states, labels, quantum_numbers


def mixing_angle(spin_operators: SpinOperators) -> smp.Expr:
    """
    Build the mixing angle of the eigenstates of a pair of spins-1/2, I and S, in terms of their couplings.

    The angle belongs to the Hamiltonian ``w_I Iz + w_S Sz + 2 pi J I.S``, where I is the first spin of the system,
    with ``tan(2 theta) = 2 pi J / (w_I - w_S)``. It is taken as ``atan2(2 pi J, w_I - w_S)/2``, so that
    ``-pi/2 < theta <= pi/2`` and the sign of theta is that of J. Theta tends to zero or to +-pi/2 for weak coupling
    with ``w_I > w_S`` or ``w_I < w_S``, respectively, and equals +-pi/4 for ``w_I = w_S``, e.g. at zero field.

    NOTE: The Larmor frequency symbols are keyed by the isotope label (see `w_symbol`), so that spins with the same
    label give theta = +-pi/4 at every field. A pair with a chemical shift difference therefore needs two labels.

    Parameters
    ----------
    spin_operators : SpinOperators
        Spin system of two spins-1/2.

    Returns
    -------
    sympy.Expr
        Mixing angle in terms of the symbols of J (in Hz) and of the Larmor frequencies (angular).

    Raises
    ------
    ValueError
        If the spin system is not a pair of spins-1/2.
    """
    if list(spin_operators.S) != [1/2, 1/2]:
        raise ValueError("The mixing angle is defined for a pair of spins-1/2 only.")

    w_I, w_S = (w_symbol(spin_name) for spin_name in spin_operators.spin_system)

    return smp.atan2(2*smp.pi*J_coupling_symbol(1, 2), w_I - w_S)/2


def pair_eigenstates(
    spin_operators: SpinOperators,
    theta: smp.Expr | None=None,
) -> tuple[list[smp.Matrix], list[str], list[smp.Expr]]:
    """
    Build the eigenstates and energies of a pair of spins-1/2, I and S, with a scalar coupling in a magnetic field.

    The states diagonalise ``H = w_I Iz + w_S Sz + 2 pi J I.S``, where I is the first spin of the system. With a and b
    denoting m = +1/2 and m = -1/2, and the first position referring to I, they are::

        psi_1 = |aa>
        psi_2 = -sin(theta) |ab> + cos(theta) |ba>
        psi_3 =  cos(theta) |ab> + sin(theta) |ba>
        psi_4 = |bb>

    The states are eigenstates of H when theta is the angle of `mixing_angle`. Then psi_2 is lower in energy than psi_3
    for either sign of J and of w_I - w_S. At theta = pi/4 (zero field, J > 0), psi_1, psi_3 and psi_4 are the triplet
    states T_{+1}, T_0 and T_{-1} of `coupled_states`, and psi_2 is minus its singlet S_0. At theta = -pi/4 (zero
    field, J < 0), psi_2 is T_0 and psi_3 is S_0.

    Parameters
    ----------
    spin_operators : SpinOperators
        Spin system of two spins-1/2.
    theta : sympy.Expr, optional
        Mixing angle in radians. It can be a number, such as ``sympy.pi/4``, or an expression, such as the one of
        `mixing_angle`. Default is None, which uses the symbol of `mixing_angle_symbol`.

    Returns
    -------
    states : list of sympy.Matrix
        Column vectors of psi_1 to psi_4 in the Zeeman product basis.
    labels : list of str
        LaTeX labels of the states, for use inside a ket.
    energies : list of sympy.Expr
        Eigenvalues of H for psi_1 to psi_4 as angular frequencies, in terms of the symbols of J (in Hz) and of the
        Larmor frequencies (angular). They do not depend on `theta`.

    Raises
    ------
    ValueError
        If the spin system is not a pair of spins-1/2.
    """
    if list(spin_operators.S) != [1/2, 1/2]:
        raise ValueError("The eigenstates are built for a pair of spins-1/2 only.")

    if theta is None:
        theta = mixing_angle_symbol()

    # Rotate the two product states with m_F = 0 by the mixing angle.
    alpha_alpha, alpha_beta, beta_alpha, beta_beta = zeeman_states(spin_operators)[0]
    states = [
        alpha_alpha,
        -smp.sin(theta)*alpha_beta + smp.cos(theta)*beta_alpha,
        smp.cos(theta)*alpha_beta + smp.sin(theta)*beta_alpha,
        beta_beta,
    ]
    labels = [rf'\psi_{{{k}}}' for k in range(1, 5)]

    # The splitting of the states with m_F = 0 is positive for either sign of the couplings.
    w_I, w_S = (w_symbol(spin_name) for spin_name in spin_operators.spin_system)
    J = J_coupling_symbol(1, 2)
    splitting = smp.sqrt((w_I - w_S)**2 + (2*smp.pi*J)**2)
    energies = [
        (w_I + w_S)/2 + smp.pi*J/2,
        -smp.pi*J/2 - splitting/2,
        -smp.pi*J/2 + splitting/2,
        -(w_I + w_S)/2 + smp.pi*J/2,
    ]

    return states, labels, energies


def ket_bra_basis_and_symbols(
    states: list[smp.Matrix],
    labels: list[str],
) -> tuple[list[smp.Matrix], list[smp.Expr]]:
    """
    Build the ket-bra operators ``|a><b|`` of a set of states together with their symbols.

    NOTE: The Liouville-space inner product of ``|a><b|`` with the density
    operator, ``Tr((|a><b|)^dagger rho)``, is the density matrix element
    ``<a|rho|b>``, which the superoperators evolve. The expectation value of
    ``|a><b|``, ``Tr(|a><b| rho)``, is the element ``<b|rho|a>`` instead.

    Parameters
    ----------
    states : list of sympy.Matrix
        Column vectors of orthonormal states, e.g. from `coupled_states`.
    labels : list of str
        LaTeX labels of the states.

    Returns
    -------
    operators : list of sympy.Matrix
        Ket-bra operators, with the bra index running fastest.
    symbols : list of sympy.Expr
        Operator symbols.
    """
    operators = [ket*bra.H for ket in states for bra in states]
    symbols = [smpq.Operator(f'|{ket}\\rangle\\langle {bra}|') for ket in labels for bra in labels]

    return operators, symbols


def zero_quantum_operators_and_symbols(spin_operators: SpinOperators) -> tuple[list[smp.Matrix], list[smp.Expr]]:
    """
    Build the zero-quantum operators of a pair of spins-1/2, I and S, together
    with their symbols.

    The operators are ``A_1 = Ix Sx + Iy Sy``, ``A_2 = (Iz - Sz)/2`` and
    ``A_3 = Ix Sy - Iy Sx``, where I is the first spin of the system. They act
    only on the states ``T_0`` and ``S_0``, where ``(A_2, A_3, A_1)`` equal one
    half of the Pauli matrices, so that ``(A_1, A_2, A_3)`` obey the commutation
    rules of the angular momentum components x, y and z.

    Parameters
    ----------
    spin_operators : SpinOperators
        Spin system of two spins-1/2.

    Returns
    -------
    operators : list of sympy.Matrix
        The operators A_1, A_2 and A_3.
    symbols : list of sympy.Expr
        Operator symbols.

    Raises
    ------
    ValueError
        If the spin system is not a pair of spins-1/2.
    """
    if list(spin_operators.S) != [1/2, 1/2]:
        raise ValueError("The A operators are defined for a pair of spins-1/2 only.")

    I_x, S_x = spin_operators.Sx
    I_y, S_y = spin_operators.Sy
    I_z, S_z = spin_operators.Sz

    operators = [I_x*S_x + I_y*S_y,
                 (I_z - S_z)/2,
                 I_x*S_y - I_y*S_x]
    symbols = [smpq.Operator(f'\\hat{{A}}_{{{k}}}') for k in range(1, 4)]

    return operators, symbols


def multiplet_tensor_operators_and_symbols(
    spin_operators: SpinOperators,
    coupling: int | tuple | None=None,
    spin_half_symbols: bool=False,
) -> tuple[list[smp.Matrix], list[smp.Expr], list[tuple]]:
    """
    Build the spherical tensor operators between the multiplets of the total
    angular momentum together with their symbols.

    For the multiplets a and b of `coupled_states` the operators are
    ``T_{K,Q}(a, b) = sum (-1)^(F_b - m_b) <F_a m_a, F_b -m_b | K Q> |a m_a><b m_b|``,
    with ``|F_a - F_b| <= K <= F_a + F_b``. They form an orthonormal basis of
    Liouville space, and each is a rank-K, projection-Q spherical tensor under
    rotations of all spins together. In an isotropic liquid the relaxation
    superoperator at zero field therefore couples only operators with equal K
    and Q.

    NOTE: The operators are eigenoperators of the J-coupling Hamiltonian only if
    the coupled states are its eigenstates, which depends on the couplings and
    on the order of the coupling. For a pair it always holds. For an X A_n
    system, couple the equivalent A spins first.

    Parameters
    ----------
    spin_operators : SpinOperators
        Spin system for which to build the operators.
    coupling : int or tuple, optional
        Order of the coupling, see `coupled_states`. Default is None.
    spin_half_symbols : bool, optional
        Whether to label the multiplets of a pair of spins-1/2 by T and S
        instead of F. Default is False.

    Returns
    -------
    operators : list of sympy.Matrix
        The operators in the Zeeman product basis, ordered by the multiplets a
        and b, then by ascending K and descending Q.
    symbols : list of sympy.Expr
        Operator symbols. A multiplet is labelled by F, with the intermediate
        angular momenta as a subscript where several multiplets share F.
    quantum_numbers : list of tuple
        One entry ``(K, Q, (F_a, intermediates_a), (F_b, intermediates_b))`` per operator.
    """
    states, _, state_quantum_numbers = coupled_states(spin_operators, coupling)

    # Group the states into multiplets, in the order of the states.
    multiplets = {}
    for state, (F, m, intermediates) in zip(states, state_quantum_numbers):
        multiplets.setdefault((F, intermediates), {})[m] = state

    # Label every multiplet.
    is_pair = list(spin_operators.S) == [1/2, 1/2]
    shared = [F for F, _ in multiplets]
    labels = {}
    for F, intermediates in multiplets:
        if spin_half_symbols and is_pair:
            labels[F, intermediates] = 'T' if F == 1 else 'S'
        elif shared.count(F) > 1:
            subscript = ', '.join(_quantum_number_label(value) for value in intermediates)
            labels[F, intermediates] = f'{_quantum_number_label(F)}_{{{subscript}}}'
        else:
            labels[F, intermediates] = _quantum_number_label(F)

    operators = []
    symbols = []
    quantum_numbers = []
    for (a, states_a), (b, states_b) in itertools.product(multiplets.items(), repeat=2):
        F_a, F_b = a[0], b[0]

        # Couple the kets of a with the bras of b to every rank allowed by the triangle condition.
        for K in range(int(abs(F_a - F_b)), int(F_a + F_b) + 1):
            for Q in range(K, -K - 1, -1):
                operator = smp.zeros(spin_operators.N_states)
                for m_b, state_b in states_b.items():
                    m_a = m_b + Q
                    if m_a in states_a:
                        coefficient = (-1)**int(F_b - m_b)*CG(F_a, m_a, F_b, -m_b, K, Q).doit()
                        operator += coefficient*states_a[m_a]*state_b.H

                operators.append(operator)
                projection = _quantum_number_label(smp.Integer(Q), signed=True)
                symbols.append(smpq.Operator(f'\\hat{{T}}_{{{K}, {projection}}}({labels[a]}, {labels[b]})'))
                quantum_numbers.append((K, Q, a, b))

    return operators, symbols, quantum_numbers
