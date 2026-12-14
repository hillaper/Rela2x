"""
Visualization of operators and superoperators.

The routines here render the non-zero pattern of a matrix representation,
optionally annotating the rows and columns with their basis operator symbols or
states and the cells with the matrix elements.
"""

# NOTE: Postponed evaluation of annotations, so that the modern union syntax can be
# used in type hints while the package keeps supporting the Python versions declared
# in pyproject.toml.
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
import sympy as smp


def matrix_nonzeros(matrix: smp.MatrixBase) -> smp.MatrixBase:
    """
    Build a binary mask of the nonzero elements of a matrix.

    Parameters
    ----------
    matrix : sympy.Matrix
        Matrix to inspect.

    Returns
    -------
    sympy.Matrix
        Matrix of the same shape as `matrix`, with 1 at nonzero elements and 0 elsewhere.
    """
    return matrix.applyfunc(lambda x: 1 if x != 0 else 0)


def _write_elements(
    ax: plt.Axes,
    elements: smp.MatrixBase,
    fontsize: int,
) -> None:
    """
    Write the nonzero matrix elements into the cells of a matrix plot and resize
    the figure so that they fit.

    NOTE: The cells are rectangular, as wide and as tall as the widest and the
    tallest element require, so that long expressions do not enlarge the figure
    in both directions.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes of the matrix plot, with the tick labels already set.
    elements : sympy.Matrix
        Section of the matrix that is drawn.
    fontsize : int
        Font size of the elements.
    """
    fig = ax.figure
    rows, columns = elements.shape

    # Write every nonzero element at the centre of its cell.
    texts = [ax.text(column, row, f'${smp.latex(elements[row, column])}$', ha='center', va='center',
                     fontsize=fontsize)
             for row in range(rows) for column in range(columns) if elements[row, column] != 0]

    # Measure the elements and the tick labels in inches.
    renderer = fig.canvas.get_renderer()
    extents = [text.get_window_extent(renderer) for text in texts]
    row_extents = [label.get_window_extent(renderer) for label in ax.get_yticklabels()]
    column_extents = [label.get_window_extent(renderer) for label in ax.get_xticklabels()]
    text_width = max((extent.width for extent in extents), default=0) / fig.dpi
    text_height = max((extent.height for extent in extents), default=0) / fig.dpi
    row_label_width = max(extent.width for extent in row_extents) / fig.dpi
    column_label_width = max((extent.width for extent in column_extents), default=0) / fig.dpi
    column_label_height = max((extent.height for extent in column_extents), default=0) / fig.dpi

    # Size the cells by the elements and the column labels, with a minimum for short ones.
    cell_height = max(text_height + 0.15, 0.4)
    cell_width = max(text_width + 0.15, column_label_width + 0.1, cell_height)

    # Size the figure by the cells, leaving room for the tick labels.
    fig.set_size_inches(columns*cell_width + row_label_width + 0.4, rows*cell_height + column_label_height + 0.4)
    ax.set_aspect(cell_height / cell_width)


def _colour_parts(
    parts: dict[str, np.ndarray],
    alpha: float,
) -> tuple[np.ndarray, list[Patch]]:
    """
    Colour the cells of a matrix plot by the part of the operator that is nonzero there.

    NOTE: The parts get the default colours of matplotlib in order, and the cells that are
    nonzero in more than one part get the next colour, labelled ``'overlap'``.

    Parameters
    ----------
    parts : dict of str to numpy.ndarray
        Labels and masks of the nonzero elements of the parts, already restricted to the section that is drawn.
    alpha : float
        Opacity of the colours on the white background.

    Returns
    -------
    image : numpy.ndarray
        Colours of the cells, shape (rows, columns, 3).
    handles : list of matplotlib.patches.Patch
        Legend entries of the parts, and of the overlap if it occurs.
    """
    labels = list(parts)
    colours = [np.array(to_rgb(f'C{k}'))*alpha + (1 - alpha) for k in range(len(labels) + 1)]

    # Count the parts that are nonzero in every cell, and take the colour of the one part or of the overlap.
    count = sum(np.asarray(mask) != 0 for mask in parts.values())
    which = np.where(count > 1, len(labels), np.argmax([np.asarray(mask) != 0 for mask in parts.values()], axis=0))
    image = np.ones(count.shape + (3,))
    for k in range(len(labels) + 1):
        image[(count > 0) & (which == k)] = colours[k]

    # List the legend entries of the parts, and of the overlap if it occurs.
    handles = [Patch(facecolor=colours[k], edgecolor='gray', label=label) for k, label in enumerate(labels)]
    if np.any(count > 1):
        handles.append(Patch(facecolor=colours[-1], edgecolor='gray', label='overlap'))

    return image, handles


def _plot_nonzero_pattern(
    operator_nonzeros: np.ndarray,
    rows_start: int=0,
    rows_end: int | None=None,
    basis_symbols: list[smp.Expr] | None=None,
    fontsize: int=8,
    elements: smp.MatrixBase | None=None,
    bra_labels: list[str] | None=None,
    ket_labels: list[str] | None=None,
    parts: dict[str, np.ndarray] | None=None,
) -> None:
    """
    Draw the nonzero-element pattern of an operator as a matrix plot.

    NOTE: Internal helper shared by `visualize_operator` and `visualize_many_operators`,
    which differ only in how the array of nonzero counts is assembled.

    Parameters
    ----------
    operator_nonzeros : numpy.ndarray
        Array of nonzero counts, already restricted to the rows and columns to be drawn.
    rows_start : int, optional
        Starting row/column index of the visualized section, used to align `basis_symbols`
        with the drawn rows. Default is 0.
    rows_end : int, optional
        Ending row/column index of the visualized section. Default is None (last index).
    basis_symbols : list of sympy.Symbol, optional
        Basis operator symbols, drawn as a legend for the basis states. Default is None.
    fontsize : int, optional
        Font size for the basis symbol labels. Default is 8.
    elements : sympy.Matrix, optional
        Section of the matrix whose elements are written into the cells. Default is None.
    bra_labels : list of str, optional
        State labels of the rows, drawn as bras. Default is None.
    ket_labels : list of str, optional
        State labels of the columns, drawn as kets. Default is None.
    parts : dict of str to numpy.ndarray, optional
        Labels and masks of the nonzero elements of the parts of the operator, drawn in different colours with a
        legend in place of the single colour. Default is None.
    """

    # Increase font size for small matrices
    if operator_nonzeros.shape[0] < 16:
        fontsize += 2

    # Create the plot with a suitable size
    if operator_nonzeros.shape[0] <= 16:
        _, ax = plt.subplots(figsize=(4, 4), dpi=150)
    else:
        _, ax = plt.subplots(figsize=(6, 6), dpi=150)

    # Plot the nonzeros, faintly if elements are written on top of them, in one colour or by part
    alpha = 0.9 if elements is None else 0.25
    if parts is None:
        norm = plt.Normalize(0, np.amax(operator_nonzeros))
        ax.imshow(operator_nonzeros, cmap=plt.cm.Blues, alpha=alpha, norm=norm)
    else:
        image, handles = _colour_parts(parts, alpha)
        ax.imshow(image)

    # Shift the grid
    ax.set_xticks(np.arange(-.5, operator_nonzeros.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-.5, operator_nonzeros.shape[0], 1), minor=True)
    if operator_nonzeros.shape[0] <= 64:
        ax.grid(which='minor', color='gray', linestyle='-', linewidth=1)
    elif operator_nonzeros.shape[0] <= 128:
        ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5)
    else:
        ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.2)

    # Move x-axis ticks to the top
    ax.xaxis.tick_top()

    # Add tick labels if basis symbols are not given
    if basis_symbols is None:
        # Set major ticks to start from 1
        # Include only every second or fourth tick if the matrix is large
        if operator_nonzeros.shape[0] <= 16:
            ax.set_xticks(np.arange(0, operator_nonzeros.shape[1], 1))
            ax.set_yticks(np.arange(0, operator_nonzeros.shape[0], 1))
            ax.set_xticklabels(np.arange(1, operator_nonzeros.shape[1] + 1))
            ax.set_yticklabels(np.arange(1, operator_nonzeros.shape[0] + 1))
        elif operator_nonzeros.shape[0] <= 64:
            ax.set_xticks(np.arange(0, operator_nonzeros.shape[1], 2))
            ax.set_yticks(np.arange(0, operator_nonzeros.shape[0], 2))
            ax.set_xticklabels(np.arange(1, operator_nonzeros.shape[1] + 1, 2))
            ax.set_yticklabels(np.arange(1, operator_nonzeros.shape[0] + 1, 2))
        else:
            ax.set_yticks(np.arange(0, operator_nonzeros.shape[0], 4))
            ax.set_xticklabels([])
            ax.set_yticklabels(np.arange(1, operator_nonzeros.shape[0] + 1, 4))

        # Apply font size to ticks
        if operator_nonzeros.shape[0] <= 16:
            ax.tick_params(axis='both', which='major', labelsize=fontsize)
        elif operator_nonzeros.shape[0] <= 64:
            ax.tick_params(axis='both', which='major', labelsize=fontsize + 1)
        else:
            ax.tick_params(axis='both', which='major', labelsize=fontsize - 1)

    # Add basis symbols next to y tick labels if given
    elif basis_symbols is not None:
        basis_symbols = basis_symbols[rows_start:rows_end]

        # Check that the symbols describe the section being drawn.
        if len(basis_symbols) != operator_nonzeros.shape[0]:
            raise ValueError(f"Got {len(basis_symbols)} basis symbols for a section with "
                             f"{operator_nonzeros.shape[0]} rows. The basis symbols must "
                             f"correspond to the operator being visualized.")

        # Spaces are kept, because they end LaTeX commands such as the one before a state label.
        basis_symbols = [f'${symbol}$'.replace('*', '') for symbol in basis_symbols]
        basis_symbols = [f'{label}{" " * (5 - len(str(i + 1)))}{i + 1}' for i, label in enumerate(basis_symbols)]

        ax.set_xticks(np.arange(0, operator_nonzeros.shape[1], 1))
        ax.set_yticks(np.arange(0, operator_nonzeros.shape[0], 1))
        ax.set_xticklabels(np.arange(1, operator_nonzeros.shape[1] + 1))
        ax.set_yticklabels(basis_symbols)

        # Apply font size to ticks
        if operator_nonzeros.shape[0] <= 16:
            ax.tick_params(axis='both', which='major', labelsize=fontsize)
        else:
            ax.tick_params(axis='both', which='major', labelsize=fontsize - 1)

    # Label the rows by bras if their states are given
    if bra_labels is not None:
        ax.set_yticks(np.arange(0, operator_nonzeros.shape[0], 1))
        ax.set_yticklabels([f'$\\langle {label}|$' for label in bra_labels[rows_start:rows_end]], fontsize=fontsize)

    # Label the columns by kets if their states are given
    if ket_labels is not None:
        ax.set_xticks(np.arange(0, operator_nonzeros.shape[1], 1))
        ax.set_xticklabels([f'$|{label}\\rangle$' for label in ket_labels[rows_start:rows_end]], fontsize=fontsize)

    # Write the matrix elements into the cells if requested
    if elements is not None:
        _write_elements(ax, elements, fontsize)

    # Name the colours of the parts below the matrix, in a row
    if parts is not None:
        ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.01), ncol=len(handles),
                  frameon=False, fontsize=fontsize)
        ax.figure.set_figheight(ax.figure.get_figheight() + 0.35)

    plt.tight_layout()

    # Lay the figure out again after the resizing for the elements, with the final sizes of the tick labels
    if elements is not None:
        ax.figure.canvas.draw()
        plt.tight_layout()

    # Shrink the row labels that are taller than a row, as the height of math text depends on the matplotlib version
    if basis_symbols is not None or bra_labels is not None:
        ax.figure.canvas.draw()
        row_height = abs(ax.transData.transform((0, 1))[1] - ax.transData.transform((0, 0))[1])
        tallest = max(label.get_window_extent().height for label in ax.get_yticklabels())
        if tallest > 0.95*row_height:
            for label in ax.get_yticklabels():
                label.set_fontsize(label.get_fontsize()*0.95*row_height/tallest)
            plt.tight_layout()

    # Turn the kets upright if neighbouring ones overlap
    if ket_labels is not None:
        ax.figure.canvas.draw()
        extents = [label.get_window_extent() for label in ax.get_xticklabels()]
        if any(first.x1 > second.x0 for first, second in zip(extents, extents[1:])):
            ax.tick_params(axis='x', labelrotation=90)

            # Shrink the kets that are still wider than a cell, as with fractions
            ax.figure.canvas.draw()
            cell_width = abs(ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0])
            widest = max(label.get_window_extent().width for label in ax.get_xticklabels())
            if widest > 0.95*cell_width:
                for label in ax.get_xticklabels():
                    label.set_fontsize(label.get_fontsize()*0.95*cell_width/widest)

            # Make the figure taller by the upright labels, so that they are not cut off
            ax.figure.canvas.draw()
            label_height = max(label.get_window_extent().height for label in ax.get_xticklabels()) / ax.figure.dpi
            ax.figure.set_figheight(ax.figure.get_figheight() + label_height)
            plt.tight_layout()

    plt.show()


def visualize_operator(
    op: smp.MatrixBase,
    rows_start: int=0,
    rows_end: int | None=None,
    basis_symbols: list[smp.Expr] | None=None,
    fontsize: int=8,
    show_elements: bool=False,
    bra_labels: list[str] | None=None,
    ket_labels: list[str] | None=None,
    parts: dict[str, smp.MatrixBase] | None=None,
) -> None:
    """
    Visualize a given operator (its matrix representation) as a nonzero-element plot.

    NOTE: Apart from basic plotting, this is mostly intended for pretty
    visualization purposes. The plot is shown automatically.

    Parameters
    ----------
    op : sympy.Matrix
        Operator to be visualized.
    rows_start : int, optional
        Starting row/column index for the visualization. Default is 0.
    rows_end : int, optional
        Ending row/column index for the visualization. Default is None (last index).
    basis_symbols : list of sympy.Symbol, optional
        Basis operator symbols, drawn as a legend for the basis states. Default is None.
    fontsize : int, optional
        Font size for the basis symbol labels and the matrix elements. Default is 8.
    show_elements : bool, optional
        Whether to write the nonzero matrix elements into the figure. This suits
        small matrices with short expressions, and the figure grows with both.
        Default is False.
    bra_labels : list of str, optional
        Labels of the states of the rows, e.g. from `zeeman_states` or
        `coupled_states`, drawn as bras in place of the row labels above.
        Default is None.
    ket_labels : list of str, optional
        Labels of the states of the columns, drawn as kets in place of the column
        numbers. With both, an element reads <bra|op|ket>. They may differ from
        `bra_labels`, as for a change of basis. Default is None.
    parts : dict of str to sympy.Matrix, optional
        Labels and matrices of the parts of the operator, whose sum is `op`, e.g.
        ``{'coherent': H, 'relaxation': -R}``. Each element is coloured by the part
        that is nonzero there, or by a further colour if several are, and a legend
        names the colours. The elements written by `show_elements` are those of `op`.
        Default is None, which draws the nonzero elements of `op` in one colour.
    """

    # Restrict the operator to the section to be drawn and mark its nonzero elements.
    op = op[rows_start:rows_end, rows_start:rows_end]
    operator_nonzeros = np.array(matrix_nonzeros(op), dtype=np.float32)

    # Mark the nonzero elements of every part in the same section.
    if parts is not None:
        parts = {label: np.array(matrix_nonzeros(part[rows_start:rows_end, rows_start:rows_end]), dtype=np.float32)
                 for label, part in parts.items()}

    _plot_nonzero_pattern(operator_nonzeros, rows_start=rows_start, rows_end=rows_end,
                          basis_symbols=basis_symbols, fontsize=fontsize,
                          elements=op if show_elements else None, bra_labels=bra_labels, ket_labels=ket_labels,
                          parts=parts)


def visualize_many_operators(
    ops: list[smp.MatrixBase],
    rows_start: int=0,
    rows_end: int | None=None,
    basis_symbols: list[smp.Expr] | None=None,
    fontsize: int=8,
) -> None:
    """
    Visualize the combined nonzero-element pattern of a list of operators
    (their matrix representations).

    NOTE: Useful for, e.g., visualizing differences between several relaxation
    superoperators. Apart from basic plotting, this is mostly intended for
    pretty visualization purposes. The plot is shown automatically.

    Parameters
    ----------
    ops : list of sympy.Matrix
        Operators to be visualized.
    rows_start : int, optional
        Starting row/column index for the visualization. Default is 0.
    rows_end : int, optional
        Ending row/column index for the visualization. Default is None (last index).
    basis_symbols : list of sympy.Symbol, optional
        Basis operator symbols, drawn as a legend for the basis states. Default is None.
    fontsize : int, optional
        Font size for the basis symbol labels. Default is 8.
    """

    # Restrict each operator to the section to be drawn and sum their nonzero patterns.
    ops = [op[rows_start:rows_end, rows_start:rows_end] for op in ops]
    operators_nonzeros = [np.array(matrix_nonzeros(op), dtype=np.float32)
                          for op in ops]
    operator_nonzeros = np.sum(operators_nonzeros, axis=0)

    _plot_nonzero_pattern(operator_nonzeros, rows_start=rows_start, rows_end=rows_end,
                          basis_symbols=basis_symbols, fontsize=fontsize)
