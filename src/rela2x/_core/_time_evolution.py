"""
Symbolic time evolution under time-independent generators.

The module splits a matrix into its distinct eigenvalues and the projectors onto
their eigenspaces, and builds the propagator, the evolved density operator and
expectation values in Hilbert space from them. No eigenvectors are needed. The
approach is meant for small systems whose eigenvalues *SymPy* can find in a
simple form. It is not an integrator for general time evolution generators. The
solution of the equations of motion in Liouville space, built on the same
decomposition, is `solve_equations_of_motion`.
"""

# NOTE: Postponed evaluation of annotations, so that the modern union syntax can be
# used in type hints while the package keeps supporting the Python versions declared
# in pyproject.toml.
from __future__ import annotations

import itertools

from sympy.core.function import UndefinedFunction
import sympy as smp

from rela2x._core._constants import t
from rela2x._core._symbols import expectation_value


def _find_value(
    value: smp.Expr,
    values: list[smp.Expr],
) -> int | None:
    """
    Find an expression in a list by mathematical rather than structural equality.

    Parameters
    ----------
    value : sympy.Expr
        Expression to look for.
    values : list of sympy.Expr
        Expressions to search.

    Returns
    -------
    int or None
        Position of the first equal expression, or None if there is none.
    """
    for position, other in enumerate(values):
        if smp.simplify(value - other) == 0:
            return position

    return None


def _collect_time_dependence(
    expression: smp.Expr,
    time: smp.Expr,
) -> smp.Expr:
    """
    Write an expression as a sum with one factorised coefficient for every time dependence.

    NOTE: Unlike `smp.simplify`, this never trades the frequencies for powers of
    trigonometric functions.

    Parameters
    ----------
    expression : sympy.Expr
        Expression to rewrite.
    time : sympy.Expr
        Time variable. For a fixed time, such as zero, the expression is only factorised.

    Returns
    -------
    sympy.Expr
        The rewritten expression.
    """
    if not isinstance(time, smp.Symbol):
        return smp.factor(expression)

    # Add up the coefficients of the terms that depend on the time in the same way.
    coefficients = {}
    for term in smp.Add.make_args(smp.expand(expression)):
        coefficient, dependence = term.as_independent(time, as_Add=False)
        coefficients[dependence] = coefficients.get(dependence, 0) + coefficient

    return smp.Add(*[smp.factor(coefficient)*smp.powsimp(dependence)
                     for dependence, coefficient in coefficients.items()])


def eigenvalues_and_projectors(H: smp.MatrixBase) -> tuple[list[smp.Expr], list[smp.Matrix]]:
    """
    Find the distinct eigenvalues of a matrix, such as a Hamiltonian, and the projectors onto their eigenspaces.

    The matrix is split into the blocks that it does not connect. Within a
    block with the distinct eigenvalues ``e_b``, the projector of the eigenvalue
    ``e_a`` is the Lagrange polynomial
    ``P_a = prod_{b != a} (H - e_b) / (e_a - e_b)``.

    NOTE: The matrix has to be diagonalisable, as every Hermitian matrix is. The
    eigenvalues are taken to be distinct whenever their expressions differ, so
    the result holds for generic values of the symbols. Where special values
    make two eigenvalues coincide (e.g. equal Larmor frequencies), substitute
    them into the matrix before calling the function.

    Parameters
    ----------
    H : sympy.Matrix
        Time-independent matrix, e.g. a Hamiltonian in Hilbert space.

    Returns
    -------
    eigenvalues : list of sympy.Expr
        Distinct eigenvalues, in the canonical order of *SymPy*.
    projectors : list of sympy.Matrix
        Projectors onto the corresponding eigenspaces.

    Raises
    ------
    ValueError
        If the matrix is not diagonalisable.
    """
    eigenvalues = []
    projectors = []

    # Treat every block on its own, which keeps the polynomials and the radicals small.
    for indices in H.connected_components():
        block = H.extract(indices, indices)

        # List the distinct eigenvalues of the block.
        values = []
        for value in block.eigenvals():
            value = smp.factor_terms(smp.simplify(value))
            if _find_value(value, values) is None:
                values.append(value)

        # The polynomials are projectors only if the matrix is diagonalisable, which a Hermitian one always is.
        if block.is_hermitian is not True:
            product = smp.eye(len(indices))
            for value in values:
                product = product*(block - value*smp.eye(len(indices)))
            if not product.applyfunc(smp.simplify).is_zero_matrix:
                raise ValueError("The matrix is not diagonalisable.")

        for value in values:

            # Evaluate the Lagrange polynomial of the eigenvalue in the block.
            block_projector = smp.eye(len(indices))
            for other in values:
                if other != value:
                    block_projector = block_projector*(block - other*smp.eye(len(indices)))/(value - other)
            block_projector = block_projector.applyfunc(smp.simplify)

            # Open a new eigenspace unless another block already has this eigenvalue.
            position = _find_value(value, eigenvalues)
            if position is None:
                position = len(eigenvalues)
                eigenvalues.append(value)
                projectors.append(smp.zeros(H.rows, H.cols))

            # Place the block projector into the full space.
            for i, row in enumerate(indices):
                for j, column in enumerate(indices):
                    projectors[position][row, column] += block_projector[i, j]

    # Order the eigenvalues reproducibly.
    order = sorted(range(len(eigenvalues)), key=lambda k: smp.default_sort_key(eigenvalues[k]))

    return [eigenvalues[k] for k in order], [projectors[k] for k in order]


def op_propagator(
    H: smp.MatrixBase,
    time: smp.Expr=t,
) -> smp.Matrix:
    """
    Build the propagator ``U(t) = exp(-i H t)`` of a time-independent Hamiltonian.

    The propagator is the spectral sum ``sum_a exp(-i e_a t) P_a`` over the
    eigenvalues and projectors of `eigenvalues_and_projectors`, where the
    conditions of use are stated.

    Parameters
    ----------
    H : sympy.Matrix
        Time-independent Hamiltonian in Hilbert space, in angular frequency units.
    time : sympy.Expr, optional
        Time, as a symbol or an expression. Default is the symbol `t` of Rela2x.

    Returns
    -------
    sympy.Matrix
        Propagator at the given time.
    """
    U = smp.zeros(H.rows, H.cols)

    # Every eigenspace only acquires a phase.
    for eigenvalue, projector in zip(*eigenvalues_and_projectors(H)):
        U += smp.exp(-smp.I*eigenvalue*time)*projector

    return U


def op_time_evolution(
    H: smp.MatrixBase,
    rho: smp.MatrixBase,
    time: smp.Expr=t,
) -> smp.Matrix:
    """
    Evolve a density operator, ``rho(t) = U(t) rho U(t)^dagger``, under a time-independent Hamiltonian.

    The result is written with cosines and sines of the transition frequencies
    ``w_ab = e_a - e_b``,

    ``rho(t) = sum_a X_aa + sum_{a<b} [(X_ab + X_ba) cos(w_ab t) + i (X_ba - X_ab) sin(w_ab t)]``,

    where ``X_ab = P_a rho P_b``. The expectation value of an operator ``Q`` is
    then ``(Q*rho_t).trace()``. The conditions of use are stated in
    `eigenvalues_and_projectors`.

    NOTE: This is the evolution of a state. An operator in the Heisenberg
    picture evolves in the opposite direction, which is obtained with `-time`.

    Parameters
    ----------
    H : sympy.Matrix
        Time-independent Hamiltonian in Hilbert space, in angular frequency units.
    rho : sympy.Matrix
        Density operator at time zero.
    time : sympy.Expr, optional
        Time, as a symbol or an expression. Default is the symbol `t` of Rela2x.

    Returns
    -------
    sympy.Matrix
        Density operator at the given time.
    """
    eigenvalues, projectors = eigenvalues_and_projectors(H)

    # The parts of the state within an eigenspace are stationary.
    rho_t = smp.zeros(H.rows, H.cols)
    for projector in projectors:
        rho_t += (projector*rho*projector).applyfunc(smp.simplify)

    # The parts connecting two eigenspaces oscillate at the difference of their eigenvalues.
    for a, b in itertools.combinations(range(len(eigenvalues)), 2):
        frequency = smp.factor_terms(smp.simplify(eigenvalues[a] - eigenvalues[b]))
        X_ab = projectors[a]*rho*projectors[b]
        X_ba = projectors[b]*rho*projectors[a]
        rho_t += (X_ab + X_ba).applyfunc(smp.simplify)*smp.cos(frequency*time)
        rho_t += (smp.I*(X_ba - X_ab)).applyfunc(smp.simplify)*smp.sin(frequency*time)

    return rho_t


def compute_expectation_values(
    operators: list[smp.MatrixBase],
    rho: smp.MatrixBase,
    time: smp.Expr=t,
    symbols: list | None=None,
) -> list[smp.Expr] | smp.Eq:
    """
    Compute the expectation values ``Tr(Q rho)`` of operators in a state.

    The results are written as a sum with one coefficient for every time
    dependence, which suits the state returned by `op_time_evolution`.

    NOTE: Not to be confused with `expectation_value`, which only builds the
    symbol ``<Q>``.

    Parameters
    ----------
    operators : list of sympy.Matrix
        Operators Q in Hilbert space.
    rho : sympy.Matrix
        Density operator.
    time : sympy.Expr, optional
        Time variable of `rho`, or the fixed time it refers to, such as zero.
        Default is the symbol `t` of Rela2x.
    symbols : list, optional
        One name per operator, which gives the results as equations. An operator
        symbol, e.g. from `op_S_symbol`, is shown as ``<B>(t)``, and a *SymPy*
        function, e.g. ``smp.Function('M_z')``, as ``M_z(t)``. If None, the bare
        values are returned. Default is None.

    Returns
    -------
    list of sympy.Expr or sympy.Eq
        Expectation value of every operator. With `symbols`, one equation of
        column vectors, as from `solve_equations_of_motion`, whose right-hand
        side `rhs` holds the values.
    """
    values = [_collect_time_dependence((operator*rho).trace(), time) for operator in operators]
    if symbols is None:
        return values

    # Name the left-hand sides in the notation of the equations of motion.
    functions = [symbol if isinstance(symbol, UndefinedFunction) else smp.Function(expectation_value(symbol))
                 for symbol in symbols]
    lhs = smp.Matrix([function(time) for function in functions])

    return smp.Eq(lhs, smp.Matrix(values), evaluate=False)
