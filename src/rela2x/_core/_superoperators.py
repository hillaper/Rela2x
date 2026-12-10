"""
Superoperators for Liouville space.

The module contains the vectorization of Hilbert-space operators together with
the left- and right-multiplication, commutation, and
double-commutation superoperators built from them, and the `Operator` and
`Superoperator` classes that wrap a matrix representation of either into a
physics object with its own symbols, functions and basis machinery.
"""

# NOTE: Postponed evaluation of annotations, so that the modern union syntax can be
# used in type hints while the package keeps supporting the Python versions declared
# in pyproject.toml.
from __future__ import annotations

from collections import defaultdict
import numpy as np
import sympy as smp
import time

from rela2x._core._basis import (
    S_index_from_string,
    T_index_from_string,
    basis_index_position,
    basis_operators_from_indices,
    coherence_order_filter,
    spin_order_filter,
    type_filter,
)
from rela2x._core._la import Kronecker_product, op_change_of_basis
from rela2x._core._operators import SpinOperators
from rela2x._core._product_basis import _nonzero_elements, sparse_add, sparse_matmul
from rela2x._core._status import status
from rela2x._core._visualization import visualize_operator


# Vectorizations:
def vectorize(op: smp.MatrixBase) -> smp.Matrix:
    """
    Vectorize a matrix into a Liouville-space (super)vector.

    NOTE: Uses the row-wise vectorization convention, consistent with the
    rest of the superoperator definitions in this module.

    Parameters
    ----------
    op : sympy.Matrix
        Matrix (Hilbert-space operator) to be vectorized.

    Returns
    -------
    sympy.Matrix
        Column vector containing the row-flattened elements of `op`.
    """
    return smp.Matrix(np.array(op).flatten())


def vectorize_all(ops: list[smp.MatrixBase]) -> list[smp.Matrix]:
    """
    Vectorize a list of matrices into Liouville-space (super)vectors.

    Parameters
    ----------
    ops : list of sympy.Matrix
        Matrices (Hilbert-space operators) to be vectorized.

    Returns
    -------
    list of sympy.Matrix
        Vectorized form of each operator in `ops`.
    """
    return [vectorize(op) for op in ops]


# Liouville-space matrix representations:
def sop_right_mul(op: smp.MatrixBase) -> smp.MatrixBase:
    """
    Build the right-multiplication superoperator of a Hilbert-space operator.

    Parameters
    ----------
    op : sympy.Matrix
        Hilbert-space operator.

    Returns
    -------
    sympy.Matrix
        Right-multiplication superoperator corresponding to `op`.
    """
    return Kronecker_product(smp.eye(op.shape[0]), op.T)


def sop_left_mul(op: smp.MatrixBase) -> smp.MatrixBase:
    """
    Build the left-multiplication superoperator of a Hilbert-space operator.

    Parameters
    ----------
    op : sympy.Matrix
        Hilbert-space operator.

    Returns
    -------
    sympy.Matrix
        Left-multiplication superoperator corresponding to `op`.
    """
    return Kronecker_product(op, smp.eye(op.shape[0]))


def sop_commutator(op: smp.MatrixBase) -> smp.MatrixBase:
    """
    Build the commutation superoperator of a Hilbert-space operator.

    Parameters
    ----------
    op : sympy.Matrix
        Hilbert-space operator.

    Returns
    -------
    sympy.Matrix
        Commutation superoperator corresponding to `op`.
    """
    return sop_left_mul(op) - sop_right_mul(op)


def sop_double_commutator(
    op1: smp.MatrixBase,
    op2: smp.MatrixBase,
) -> smp.MatrixBase:
    """
    Build the double-commutation superoperator of two Hilbert-space operators.

    Parameters
    ----------
    op1 : sympy.Matrix
        First Hilbert-space operator.
    op2 : sympy.Matrix
        Second Hilbert-space operator.

    Returns
    -------
    sympy.Matrix
        Double-commutation superoperator, i.e. the product of the
        commutation superoperators of `op1` and `op2`.
    """
    return sop_commutator(op1) @ sop_commutator(op2)


def sop_D(
    op1: smp.MatrixBase,
    op2: smp.MatrixBase,
) -> smp.MatrixBase:
    """
    Build the Lindbladian dissipation superoperator of two Hilbert-space operators.

    Parameters
    ----------
    op1 : sympy.Matrix
        First Hilbert-space operator.
    op2 : sympy.Matrix
        Second Hilbert-space operator.

    Returns
    -------
    sympy.Matrix
        Lindbladian dissipation superoperator corresponding to `op1` and `op2`.
    """
    return sop_left_mul(op1) @ sop_right_mul(op2)\
           - smp.Rational(1, 2) * (sop_left_mul(op2 @ op1) + sop_right_mul(op2 @ op1))


class Operator:
    """
    General class for operators.

    Parameters
    ----------
    op : sympy.Matrix
        Matrix representation of the operator.

    Attributes
    ----------
    op : sympy.Matrix
        Matrix representation of the operator.
    symbols_in : list of sympy.Symbol
        Symbols appearing in the matrix representation of the operator.
    functions_in : list of sympy.Function
        Functions appearing in the matrix representation of the operator.

    Raises
    ------
    ValueError
        If `op` is not a SymPy matrix.
    """

    def __init__(
        self,
        op: smp.MatrixBase,
    ) -> None:
        """
        Initialise the operator and extract its symbols and functions.

        Parameters
        ----------
        op : sympy.Matrix
            Matrix representation of the operator.
        """

        # Check that the input is a SymPy matrix.
        # NOTE: MatrixBase covers both the mutable and the immutable dense matrix types.
        # SymPy operations such as simplify() return immutable matrices, so both occur in practice.
        if not isinstance(op, smp.MatrixBase):
            raise ValueError("The operator input for the Operator class has to be a SymPy matrix.")
        self.op = op
        self.symbols_in = self.get_symbols()
        self.functions_in = self.get_functions()

    # Matrix algebra
    def to_basis(
        self,
        basis: list[smp.MatrixBase],
    ) -> None:
        """
        Convert `self.op` to a different basis.

        Parameters
        ----------
        basis : list of sympy.Matrix
            New basis operators.
        """
        self.op = op_change_of_basis(self.op, basis)

    # Symbols, functions and substitutions
    def get_symbols(self) -> list[smp.Symbol]:
        """
        Get the symbols appearing in `self.op`.

        Returns
        -------
        list of sympy.Symbol
            Symbols appearing in the operator, sorted alphabetically.
        """
        return sorted(list(self.op.free_symbols), key=lambda x: str(x))

    def get_functions(self) -> list[smp.Function]:
        """
        Get the functions appearing in `self.op`.

        Returns
        -------
        list of sympy.Function
            Functions appearing in the operator, sorted alphabetically.
        """
        return sorted(list(self.op.atoms(smp.Function)), key=lambda x: str(x))

    def substitute(
        self,
        substitutions_dict: dict,
    ) -> None:
        """
        Substitute symbols and functions in `self.op` with numerical values.

        NOTE: Useful for converting a symbolic SymPy expression to a
        numerical NumPy array.

        Parameters
        ----------
        substitutions_dict : dict
            Substitutions of the form ``{symbol: value}``.
        """
        self.op = self.op.subs(substitutions_dict)

        # Update symbols_in and functions_in to reflect the substitution.
        self.symbols_in = self.get_symbols()
        self.functions_in = self.get_functions()

    def _replace(
        self,
        replacements: dict,
    ) -> None:
        """
        Replace symbols and functions in `self.op` by other expressions.

        NOTE: Exact replacement of whole subexpressions, much faster than the
        algebraic matching of `substitute`. All replacements are made at once.

        Parameters
        ----------
        replacements : dict
            Replacements of the form ``{symbol or function: SymPy expression}``.
        """
        self.op = self.op.xreplace(replacements)

        # Update symbols_in and functions_in to reflect the replacement.
        self.symbols_in = self.get_symbols()
        self.functions_in = self.get_functions()

    # Visualization
    def visualize(
        self,
        rows_start: int=0,
        rows_end: int | None=None,
        basis_symbols: list[smp.Expr] | None=None,
        fontsize: int=8,
        show_elements: bool=False,
    ) -> None:
        """
        Visualize `self.op`. See `visualize_operator` for more information.

        Parameters
        ----------
        rows_start : int, optional
            Starting row/column index for the visualization. Default is 0.
        rows_end : int, optional
            Ending row/column index for the visualization. Default is None (last index).
        basis_symbols : list of sympy.Symbol, optional
            Basis operator symbols, drawn as a legend for the basis states. Default is None.
        fontsize : int, optional
            Font size for the basis symbol labels and the matrix elements. Default is 8.
        show_elements : bool, optional
            Whether to write the nonzero matrix elements into the figure. Default is False.
        """
        visualize_operator(self.op, rows_start=rows_start, rows_end=rows_end,
                           basis_symbols=basis_symbols, fontsize=fontsize, show_elements=show_elements)


class Superoperator(Operator):
    """
    General class for superoperators. Inherits from `Operator`.

    See `Operator` for more information.

    NOTE: The basis the superoperator is expressed in is carried alongside its
    matrix representation, so that matrix elements can be looked up and
    filtered by the operators they connect.

    Parameters
    ----------
    sop : sympy.Matrix
        Matrix representation of the superoperator.
    basis_symbols : list of sympy.Symbol, optional
        Basis operator symbols. Default is None.
    basis_norms : list of sympy.Expr, optional
        Liouville norms of the (unnormalized) basis operators. Default is None.
    basis_indices : list of tuple, optional
        Basis operator indices, used for matrix element lookups and filtering. Default is None.

    Attributes
    ----------
    basis_symbols : list of sympy.Symbol
        Basis operator symbols.
    basis_norms : list of sympy.Expr
        Liouville norms of the (unnormalized) basis operators.
    basis_indices : list of tuple
        Basis operator indices, used for matrix element lookups and filtering.
    """
    def __init__(
        self,
        sop: smp.MatrixBase,
        basis_symbols: list[smp.Expr] | None=None,
        basis_norms: list[smp.Expr] | None=None,
        basis_indices: list[tuple] | None=None,
    ) -> None:
        """
        Initialise the superoperator and extract its symbols and functions.

        Parameters
        ----------
        sop : sympy.Matrix
            Matrix representation of the superoperator.
        basis_symbols : list of sympy.Symbol, optional
            Basis operator symbols. Default is None.
        basis_norms : list of sympy.Expr, optional
            Liouville norms of the (unnormalized) basis operators. Default is None.
        basis_indices : list of tuple, optional
            Basis operator indices, used for matrix element lookups and filtering. Default is None.
        """
        super().__init__(sop)
        self.basis_symbols = basis_symbols
        self.basis_norms = basis_norms
        self.basis_indices = basis_indices

    @property
    def generator(self) -> smp.MatrixBase:
        """
        Generator of the equation of motion, defined by ``d/dt v = generator @ v``.

        NOTE: The vector v holds the Liouville-space inner products
        ``v_k = Tr(B_k^dagger rho)`` of the basis operators B_k with the density
        operator, the coordinates of rho along the basis. For a Hermitian B_k
        this is the expectation value ``<B_k> = Tr(B_k rho)``, and in general
        its complex conjugate, see `expectation_value_generator`.

        NOTE: Subclasses whose sign convention differs from that of the
        generator override this property, so that every superoperator carries
        its own convention and the equations of motion can be assembled from
        any of them without further branching.

        Returns
        -------
        sympy.Matrix
            Matrix representation of the generator.
        """
        return self.op

    @property
    def expectation_value_generator(self) -> smp.MatrixBase:
        """
        Generator of the equation of motion of the expectation values,
        ``d/dt <B> = expectation_value_generator @ <B>``, with ``<B_k> = Tr(B_k rho)``.

        NOTE: Since rho is Hermitian, ``<B_k> = Tr(B_k rho)`` is the complex
        conjugate of the inner product ``Tr(B_k^dagger rho)`` that `generator`
        acts on, and it follows the complex conjugate of `generator`. The
        conjugation is made by replacing the imaginary unit with its negative,
        which assumes that all symbols and functions of the superoperator
        (frequencies, couplings, spectral densities) are real. The two
        generators are equal for a basis of Hermitian operators, such as the
        Cartesian one, and differ for the others, for example the
        spherical tensor operators with a nonzero projection q.

        Returns
        -------
        sympy.Matrix
            Matrix representation of the generator of the expectation values.
        """
        return self.generator.xreplace({smp.I: -smp.I})

    # Change of basis for superoperators
    def to_basis(
        self,
        basis: list[smp.MatrixBase],
    ) -> None:
        """
        Convert `self.op` to a different basis.

        Parameters
        ----------
        basis : list of sympy.Matrix
            New basis operators (in Hilbert space; vectorized internally
            before the Liouville-space change of basis).
        """
        basis_vectorized = vectorize_all(basis)

        # Record the start time for status reporting.
        time_start = time.time()
        status('Changing basis...')

        self.op = op_change_of_basis(self.op, basis_vectorized)

        status(f'Basis changed in {time.time() - time_start:.2f} seconds.\n')

    def to_observables(self) -> None:
        """
        Fix the basis operator normalization in `self.op`, in order to obtain
        matrix elements and equations of motion that correspond to observables.

        NOTE: The rescaling is the diagonal similarity transform
        ``diag(basis_norms) @ self.op @ diag(basis_norms)^-1``, and is
        therefore linear in `self.op`. Applying it separately to the coherent
        and incoherent parts of a Liouvillian and combining them afterwards is
        thus equivalent to applying it to their combination.

        NOTE: Not idempotent. Calling this method twice on the same object
        rescales `self.op` a second time, silently producing incorrect
        matrix elements and equations of motion.
        """
        op = self.op
        norms = self.basis_norms

        # Rescale every matrix element by the norms of its row and column basis operators.
        # NOTE: A new matrix is constructed, so that the method also accepts an immutable
        # self.op, as returned by, e.g., simplify().
        rescaled = smp.Matrix(op.shape[0], op.shape[1],
                              lambda i, j: op[i, j] * (norms[i] / norms[j]))

        # Simplify the superoperator.
        self.op = smp.simplify(rescaled)

    def to_operator_basis(
        self,
        spin_operators: SpinOperators,
        operators: list[smp.MatrixBase],
        symbols: list[smp.Expr],
    ) -> None:
        """
        Express the superoperator, and thereby its equations of motion, in a
        given set of operators.

        The Liouville-space inner products of the new operators with the density
        operator, ``Tr(O^dagger rho)``, are linear combinations of those of the
        current product basis, and the superoperator is transformed accordingly.
        The expectation values ``Tr(O rho)`` are their complex conjugates, see
        `expectation_value_generator`. The operators may be a
        complete basis, e.g. from `ket_bra_basis_and_symbols`, or a subset that
        is closed under the dynamics, e.g. from `zero_quantum_operators_and_symbols`.

        NOTE: Applies to a superoperator in a product operator basis that is
        normalised to observables, as returned by the entry points such as
        `hamiltonian_superoperator`. This differs from `to_basis`, which starts
        from the Zeeman-basis representation.

        NOTE: The cost grows steeply with the number of operators, from a second
        for 64 to about four minutes for 256. A set that is closed under the
        dynamics, e.g. the operators of one rank K and projection Q of
        `multiplet_tensor_operators_and_symbols`, can be transformed on its own.

        NOTE: Symbols of the user in the operators, such as a mixing angle, have
        to be declared real, ``smp.Symbol('theta', real=True)``. SymPy treats an
        undeclared symbol as complex, so that the orthogonality of the operators
        may not be recognised, and `expectation_value_generator` assumes real
        symbols. All symbols of Rela2x are real.

        NOTE: In-place and irreversible. The new operators have no basis
        operator indices, so that `filter`, `element`, `rate` and `frequency`
        are not available afterwards, and `to_observables` must not be called
        on the result, because the matrix is already in the normalisation of the new operators.

        Parameters
        ----------
        spin_operators : SpinOperators
            Spin system of the superoperator.
        operators : list of sympy.Matrix
            Mutually orthogonal operators in the Zeeman product basis.
        symbols : list of sympy.Expr
            Symbols of the operators.

        Raises
        ------
        ValueError
            If the superoperator is no longer in a product operator basis, if
            the operators are not mutually orthogonal or not contained in the
            basis, or if the set is not closed under the dynamics.
        """
        if self.basis_indices is None:
            raise ValueError("The superoperator has to be in a product operator basis.")

        # Record the start time for status reporting.
        time_start = time.time()
        status('Changing to the operator basis...')

        new = [_nonzero_elements(op) for op in operators]
        old = [_nonzero_elements(op) for op in basis_operators_from_indices(spin_operators, self.basis_indices)]

        # Collect the product basis operators that are nonzero at each matrix position.
        old_at_position = {}
        for i, elements in enumerate(old):
            for position, value in elements.items():
                old_at_position.setdefault(position, []).append((i, value))

        # Check the orthogonality of the new operators and collect their squared norms.
        norms_squared = []
        for k, elements_k in enumerate(new):
            for l, elements_l in enumerate(new[:k+1]):
                bracket = sum((smp.conjugate(value)*elements_l[position]
                               for position, value in elements_k.items() if position in elements_l), smp.S.Zero)
                bracket = smp.expand(bracket)
                if l == k:
                    norms_squared.append(bracket)
                elif smp.simplify(bracket) != 0:
                    raise ValueError(f"The operators {l} and {k} are not orthogonal.")

        # Build the maps between the two sets of expectation values, stored as columns.
        to_new = {}
        from_new = {}
        for k, elements in enumerate(new):
            overlaps = {}
            for position, value in elements.items():
                for i, value_old in old_at_position.get(position, []):
                    overlaps[i] = overlaps.get(i, 0) + smp.conjugate(value_old)*value
            overlaps = {i: smp.expand(overlap) for i, overlap in overlaps.items()}

            # A filtered basis may not contain every operator needed.
            inside = sum((smp.conjugate(overlap)*overlap / self.basis_norms[i]**2
                          for i, overlap in overlaps.items()), smp.S.Zero)
            if smp.simplify(inside - norms_squared[k]) != 0:
                raise ValueError(f"The operator {k} is not contained in the basis of the superoperator.")

            for i, overlap in overlaps.items():
                if overlap != 0:
                    to_new.setdefault(i, {})[k] = smp.conjugate(overlap) / self.basis_norms[i]**2
                    from_new.setdefault(k, {})[i] = overlap / norms_squared[k]

        # Split the superoperator into numerical matrices, one for every symbolic factor.
        # NOTE: This keeps the arithmetic of the transformation numerical, which is much faster.
        parts = {}
        for (i, j), value in _nonzero_elements(self.op).items():
            for term in smp.Add.make_args(smp.expand(value)):
                dependencies = term.free_symbols | term.atoms(smp.Function)
                if dependencies:
                    number, factor = term.as_independent(*dependencies, as_Add=False)
                else:
                    number, factor = term, smp.S.One
                column = parts.setdefault(factor, {}).setdefault(j, {})
                column[i] = column.get(i, 0) + number

        # Transform every part and test whether the new expectation values evolve among themselves.
        # NOTE: A complete set is always closed.
        incomplete = len(operators) < len(self.basis_indices)
        elements = defaultdict(list)
        leftovers = defaultdict(list)
        for factor, part in parts.items():
            rows = sparse_matmul(to_new, part)
            transformed = sparse_matmul(rows, from_new)
            collected = [(elements, transformed)]
            if incomplete:
                collected.append((leftovers, sparse_add(rows, sparse_matmul(transformed, to_new), -1)))
            for target, matrix in collected:
                for column, values in matrix.items():
                    for row, value in values.items():
                        target[row, column].extend(factor*term
                                                   for term in smp.Add.make_args(smp.expand_mul(value)))

        # A nonzero residual means that further operators take part in the dynamics.
        residual = (smp.Add(*terms) for terms in leftovers.values())
        if any(value != 0 and smp.simplify(value) != 0 for value in residual):
            raise ValueError("The set of operators is not closed under the dynamics. "
                             "Add the missing operators or use a complete basis.")

        # Assemble the matrix.
        self.op = smp.zeros(len(operators), len(operators))
        for (row, column), terms in elements.items():
            self.op[row, column] = smp.Add(*terms)

        self.basis_symbols = list(symbols)
        self.basis_norms = [smp.sqrt(norm_squared) for norm_squared in norms_squared]
        self.basis_indices = None

        # Update symbols_in and functions_in to reflect the change of basis.
        self.symbols_in = self.get_symbols()
        self.functions_in = self.get_functions()

        status(f'Operator basis changed in {time.time() - time_start:.2f} seconds.\n')

    def _require_product_basis(
        self,
        method_name: str,
    ) -> None:
        """
        Check that the superoperator is still in a product operator basis.

        Parameters
        ----------
        method_name : str
            Name of the method that needs the basis operator indices.

        Raises
        ------
        ValueError
            If the basis operator indices are gone, as after `to_operator_basis`.
        """
        if self.basis_indices is None:
            raise ValueError(f"{method_name} needs a product operator basis, which to_operator_basis replaces. "
                             "Use the matrix op directly.")

    def element(
        self,
        spin_index_op_index_1: str,
        spin_index_op_index_2: str | None=None,
    ) -> smp.Expr | None:
        """
        Get the matrix element of the superoperator between two basis operators.

        NOTE: `RelaxationSuperoperator.rate` and `HamiltonianSuperoperator.frequency`
        are the physics-specific names for this same lookup, on *R* and *H*
        respectively; both delegate to this method and to its argument format.

        Parameters
        ----------
        spin_index_op_index_1 : str
            Spin index and operator index of the first basis operator. For
            spherical tensor operators: the spin index, then the spherical
            tensor rank, then the projection, as in ``'110'``. A negative
            projection carries its minus sign, as in ``'11-1'``. For
            Cartesian operators: a string of 2 characters, the first being
            the spin index and the second being the Cartesian direction
            (x, y or z). Product operators are separated by ``'*'``.
        spin_index_op_index_2 : str, optional
            Spin index and operator index of the second basis operator, in
            the same format as `spin_index_op_index_1`. If None, the diagonal
            element of `spin_index_op_index_1` is returned. Default is None.

        Returns
        -------
        sympy.Expr or None
            Matrix element between the two operators, or None if either
            operator is not found in the basis.

        Raises
        ------
        ValueError
            If the superoperator is no longer in a product operator basis.
        """
        self._require_product_basis('element')

        # Interpret the specifications as Cartesian or as spherical tensor operators.
        if spin_index_op_index_1[-1] in 'xyz':
            to_index = S_index_from_string
        else:
            to_index = T_index_from_string

        # Locate the requested operators in the basis.
        index_1 = basis_index_position(self.basis_indices, to_index(spin_index_op_index_1))
        if spin_index_op_index_2 is None:
            index_2 = index_1
        else:
            index_2 = basis_index_position(self.basis_indices,
                                             to_index(spin_index_op_index_2))

        # Return nothing if either operator was not found in the basis.
        # NOTE: The lookup function above reports the failure and returns None.
        if index_1 is None or index_2 is None:
            return None

        return self.op[index_1, index_2]

    def filter(
        self,
        filter_name: str,
        filter_value: int | list[int],
    ) -> None:
        """
        Filter the superoperator and its basis down to a physically relevant subspace.

        NOTE: Works only for the irreducible spherical tensor basis, since spin
        order, coherence order and type are properties of the (spin index, l, q)
        triples making up that basis, with no counterpart in the Cartesian basis.

        NOTE: In-place and irreversible. The rows/columns of `self.op` whose
        basis operator index fails the criterion are discarded, together with
        the corresponding entries of `self.basis_symbols`, `self.basis_norms`
        and `self.basis_indices`, so the four stay in step. There is no way to
        recover the discarded rows/columns afterwards; recompute the
        superoperator if a different filter is needed.

        Three criteria are available, each read directly off a basis operator's
        ``(spin index, l, q)`` index (see `T_index_spin_order`,
        `T_index_coherence_order` and `T_index_type`):

        - ``'c'``, coherence order: the sum of the projections q of the basis
          operator's single-spin factors, ``p = sum_i q_i``. The standard NMR
          quantum number: p = 0 for the longitudinal/zero-quantum subspace,
          p = +-1 for the observable single-quantum coherences, p = +-2 for
          double-quantum coherences, and so on.
        - ``'s'``, spin order: the number of spins carrying a non-identity
          operator in the product, i.e. how many-body the term is (1 for a
          single-spin operator, 2 for a bilinear one, etc.).
        - ``'t'``, type: population (0) if every single-spin factor carries
          q = 0, coherence (1) otherwise. NOTE: This is not the same split as
          coherence order 0 vs. non-zero. A zero-quantum coherence such as
          ``T_{1,1}^(1) T_{1,-1}^(2)`` has coherence order 0 but is a
          coherence (type 1), because its individual spins carry non-zero
          projections that happen to cancel in the sum.

        Parameters
        ----------
        filter_name : {'c', 's', 't'}
            Filter criterion: ``'c'`` for coherence order, ``'s'`` for spin
            order, ``'t'`` for type.
        filter_value : int or list of int
            Values of the criterion to retain. ``'c'`` and ``'s'`` take a
            list of integers, so several orders can be kept at once (e.g.
            ``R.filter('c', [0])`` keeps only the p = 0 subspace). ``'t'``
            takes a single integer, 0 or 1, not a list.

        Raises
        ------
        ValueError
            If `filter_name` is not recognised, or if the superoperator is no
            longer in a product operator basis.
        """
        if filter_name not in ('c', 's', 't'):
            raise ValueError("Invalid filter criterion. Choose 'c', 's' or 't'.")
        self._require_product_basis('filter')

        if filter_name == 'c':
            self.op, self.basis_symbols, self.basis_norms, self.basis_indices = coherence_order_filter(
                self.op, self.basis_symbols, self.basis_norms, self.basis_indices, filter_value)
        elif filter_name == 's':
            self.op, self.basis_symbols, self.basis_norms, self.basis_indices = spin_order_filter(
                self.op, self.basis_symbols, self.basis_norms, self.basis_indices, filter_value)
        elif filter_name == 't':
            self.op, self.basis_symbols, self.basis_norms, self.basis_indices = type_filter(
                self.op, self.basis_symbols, self.basis_norms, self.basis_indices, filter_value)

        # Update symbols_in and functions_in to reflect the filtering.
        self.symbols_in = self.get_symbols()
        self.functions_in = self.get_functions()
