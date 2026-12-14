"""
Master equations of motion.

The equations of motion for the expectation values of the basis operators are
assembled here, in the form dictated by the relaxation theory in use and by the
sign convention of the superoperator generating the motion, and solved
analytically for small sets of operators.
"""

# NOTE: Postponed evaluation of annotations, so that the modern union syntax can be
# used in type hints while the package keeps supporting the Python versions declared
# in pyproject.toml.
from __future__ import annotations

import sympy as smp

from rela2x._core import _settings
from rela2x._core._constants import t
from rela2x._core._hamiltonian import HamiltonianSuperoperator
from rela2x._core._superoperators import Superoperator
from rela2x._core._symbols import expectation_value, f_expectation_value_t
from rela2x._core._time_evolution import _collect_time_dependence, eigenvalues_and_projectors
from rela2x._core._utils import pick_from_list, pick_from_matrix


def equations_of_motion(
    superoperator: Superoperator,
    expectation_values: bool=True,
    included_operators: list[int] | None=None,
    deviations: bool=True,
) -> smp.Eq:
    """
    Build the system of differential equations resulting from the master
    equation of the relaxation theory set in `_settings.RELAXATION_THEORY`.

    NOTE: The superoperator object is taken as such, rather than its matrix
    representation, because the sign convention of the equations of motion
    differs between the superoperators: the relaxation superoperator is
    positive-definite and enters with a minus sign, whereas the Liouvillian is
    already the generator of the motion. Each object reports its own convention
    through its `generator` property, so that relaxation superoperators,
    Hamiltonian superoperators and Liouvillians are all handled here without
    further branching.

    NOTE: For the semiclassical relaxation theory the equations are written for
    the deviations from thermal equilibrium. Under the high-field secular
    approximation the coherent part commutes with the equilibrium state, so
    that separation is exact. It holds only approximately if the non-secular
    terms are retained, as at zero to ultralow field (see `LiouvillianSuperoperator`).
    There the thermal polarisation is negligible, and ``deviations=False`` writes
    the equations for the expectation values themselves.

    NOTE: The variables are the expectation values ``<B> = Tr(B rho)`` of the
    basis operators B. The superoperators act on the inner products
    ``Tr(B^dagger rho)``, which are the complex conjugates of these, so the
    equations are built from `Superoperator.expectation_value_generator`.
    For a Hermitian B the two coincide. For the spherical tensor operators with
    a nonzero projection q they do not, so that for ``H = w Iz`` the equation of
    ``<T_{1,1}>`` has ``+i w`` and that of ``<T_{1,-1}>`` has ``-i w``.

    Parameters
    ----------
    superoperator : Superoperator
        Superoperator generating the motion, e.g. a `RelaxationSuperoperator`
        or a `LiouvillianSuperoperator`.
    expectation_values : bool, optional
        Whether to display the equations in terms of expectation values. If
        False, the variables are the operator symbols themselves and the
        generator of the inner products is used as it is. Default is True.
    included_operators : list of int, optional
        Indices selecting a subset of basis operators to include. If None,
        all basis operators are included. Default is None.
    deviations : bool, optional
        Whether the right-hand side of the semiclassical theory holds the deviations from thermal equilibrium,
        ``<Delta B>``. If False, it holds the expectation values ``<B>``, which is justified when the thermal
        polarisation is negligible, as at zero to ultralow field. It has no effect on the quantum mechanical
        theory. Default is True.

    Returns
    -------
    sympy.Eq
        System of differential equations for the observables.
    """
    # Take the generator and the basis operator symbols from the superoperator.
    # NOTE: The expectation values follow the generator of Tr(B rho), the inner products those of Tr(B^dagger rho).
    if expectation_values:
        generator = superoperator.expectation_value_generator
    else:
        generator = superoperator.generator
    basis_symbols = superoperator.basis_symbols

    # Include only a subset of operators if desired.
    if included_operators is not None:
        generator = pick_from_matrix(generator, included_operators)
        basis_symbols = pick_from_list(basis_symbols, included_operators)

    # Compute the left-hand side of the differential equations, optionally as expectation values.
    if expectation_values:
        lhs = smp.Matrix(basis_symbols).applyfunc(lambda x: smp.Derivative(f_expectation_value_t(x), t))
    else:
        lhs = smp.Matrix(basis_symbols).applyfunc(lambda x: smp.Derivative(x, t))

    # Build the right-hand side according to the relaxation theory: deviations
    # from thermal equilibrium for the semiclassical theory, unless they are
    # switched off, or the operators themselves for the quantum mechanical (Lindbladian) theory.
    if _settings.RELAXATION_THEORY == 'sc' and deviations:
        rhs = smp.Matrix([smp.Symbol(f'\\Delta {symbol}'.replace('*', '')) for symbol in basis_symbols])
    else:
        rhs = smp.Matrix([symbol for symbol in basis_symbols])

    # Compute the right-hand side of the differential equations.
    if expectation_values:
        rhs = rhs.applyfunc(lambda x: f_expectation_value_t(x))

    rhs = generator * rhs
    return smp.Eq(lhs, rhs, evaluate=False)


def solve_equations_of_motion(
    superoperator: Superoperator,
    initial_values: dict | None=None,
    included_operators: list[int] | None=None,
    time: smp.Expr=t,
    deviations: bool=True,
) -> smp.Eq:
    """
    Solve the equations of motion of the expectation values analytically.

    The solution of the equations of `equations_of_motion` is
    ``<B>(t) = exp(G t) <B>(0)``, where G is the
    `expectation_value_generator` of the superoperator. The exponential is built
    from the eigenvalues and projectors of `eigenvalues_and_projectors`. Only the
    operators that the included ones couple to, directly or indirectly, enter
    the problem, so the result is exact also for a subset of operators.

    NOTE: For the semiclassical relaxation theory the variables and the initial
    values are deviations from thermal equilibrium, as in `equations_of_motion`,
    unless `deviations` is False.

    NOTE: Meant for small sets of operators with simple eigenvalues. The
    frequencies of a Hamiltonian superoperator are written with cosines and
    sines. Otherwise only the explicitly imaginary parts of the eigenvalues are,
    and an eigenvalue that is complex for some values of the symbols stays in an
    exponential.

    Parameters
    ----------
    superoperator : Superoperator
        Superoperator generating the motion, e.g. a `HamiltonianSuperoperator`
        or a `LiouvillianSuperoperator`.
    initial_values : dict, optional
        Initial expectation values, with the basis operator symbols of the
        superoperator as keys. Operators that are not listed start from zero.
        If None, the initial values stay symbolic. Default is None.
    included_operators : list of int, optional
        Indices of the basis operators whose solutions are returned. If None,
        all are returned. Default is None.
    time : sympy.Expr, optional
        Time, as a symbol or an expression. Default is the symbol `t` of Rela2x.
    deviations : bool, optional
        Whether the variables of the semiclassical theory are the deviations from thermal equilibrium, as in
        `equations_of_motion`. Default is True.

    Returns
    -------
    sympy.Eq
        Expectation values as functions of time, as one equation of column
        vectors. The bare values are its right-hand side `rhs`.

    Raises
    ------
    ValueError
        If a key of `initial_values` is not a basis operator symbol, if the
        value of the unit operator is needed but not given, or if the generator
        is not diagonalisable.
    """
    generator = superoperator.expectation_value_generator
    basis_symbols = superoperator.basis_symbols
    if included_operators is None:
        included_operators = list(range(len(basis_symbols)))

    # Add the operators that the included ones couple to, until the set is closed.
    operators = list(included_operators)
    for i in operators:
        operators.extend(j for j in range(generator.cols) if generator[i, j] != 0 and j not in operators)

    # Name the variables according to the relaxation theory, as in the equations of motion.
    names = [basis_symbols[i] for i in operators]
    if _settings.RELAXATION_THEORY == 'sc' and deviations:
        names = [smp.Symbol(f'\\Delta {symbol}'.replace('*', '')) for symbol in names]
    functions = [smp.Function(expectation_value(name)) for name in names]

    # Set the initial values.
    if initial_values is None:
        start = smp.Matrix([function(0) for function in functions])
    else:
        if not set(initial_values) <= set(basis_symbols):
            raise ValueError("The keys of the initial values have to be basis operator symbols.")

        # A missing unit operator that drives other operators, as in the approach to equilibrium of the
        # quantum mechanical theory, would silently remove that drive.
        for i in operators:
            is_unit = superoperator.basis_indices is not None and superoperator.basis_indices[i] == ()
            drives = any(generator[j, i] != 0 for j in operators if j != i)
            if is_unit and drives and basis_symbols[i] not in initial_values:
                raise ValueError(f"Give the initial value of the unit operator {basis_symbols[i]}.")

        start = smp.Matrix([initial_values.get(basis_symbols[i], 0) for i in operators])

    # A coherent generator has imaginary eigenvalues, found most simply as i times real ones.
    block = generator.extract(operators, operators)
    if isinstance(superoperator, HamiltonianSuperoperator):
        eigenvalues, projectors = eigenvalues_and_projectors(smp.I*block)
        exponents = [-smp.I*eigenvalue for eigenvalue in eigenvalues]
    else:
        exponents, projectors = eigenvalues_and_projectors(block)

    solution = smp.zeros(len(operators), 1)
    for exponent, projector in zip(exponents, projectors):

        # Split the exponent into its real and explicitly imaginary terms.
        decay = 0
        frequency = 0
        for term in smp.Add.make_args(smp.expand_mul(exponent)):
            coefficient = term.as_coefficient(smp.I)
            if coefficient is None:
                decay += term
            else:
                frequency += coefficient

        # Write the oscillation with Euler's formula.
        factor = smp.exp(decay*time)*(smp.cos(frequency*time) + smp.I*smp.sin(frequency*time))
        solution += factor*(projector*start)

    # Return the included operators only, which are the first ones of the closed set.
    N = len(included_operators)
    lhs = smp.Matrix([function(time) for function in functions[:N]])
    rhs = smp.Matrix([_collect_time_dependence(value, time) for value in solution[:N]])

    return smp.Eq(lhs, rhs, evaluate=False)


def equations_of_motion_to_latex(
    eqs: smp.Eq,
    savename: str,
) -> None:
    """
    Convert a system of equations of motion to LaTeX and save it to file.

    NOTE: Saves the LaTeX source to a file in the current working directory.

    Parameters
    ----------
    eqs : sympy.Eq
        System of differential equations, as returned by `equations_of_motion`.
    savename : str
        Name used to construct the saved file name, ``EOMs_{savename}.txt``.
    """
    diff_eqs = ''
    diff_eqs += '\\begin{cases}\n'

    for lhs_i, rhs_i in zip(eqs.lhs, eqs.rhs):
        eq_latex = smp.latex(lhs_i) + '=' + smp.latex(rhs_i)
        eq_latex = eq_latex.replace('\\partial', 'd').replace('\\left|', '')\
                  .replace('\\right|', '').replace('*', '')
        diff_eqs += eq_latex + '\\\\\n'

    diff_eqs += '\\end{cases}'

    with open(f'EOMs_{savename}.txt', 'w') as file:
        file.write(diff_eqs)
