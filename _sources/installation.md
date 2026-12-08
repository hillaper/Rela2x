# Installation

## From PyPI

The latest release:

```bash
pip install rela2x
```

The PyPI release may lag behind the repository.

## From source

The current state of the code, from a clone of the repository:

```bash
git clone https://github.com/hillaper/Rela2x.git
cd Rela2x
pip install .
```

Use `pip install -e .` instead for an editable install, which follows changes to the source without reinstalling.

## Dependencies

NumPy, Matplotlib and SymPy, listed in `pyproject.toml` and installed with the package. Rela²x is meant for interactive work, so a Jupyter installation is strongly recommended.

## Building this documentation

From the repository root:

```bash
pip install sphinx sphinx_book_theme myst-nb
make -C docs html
```

The pages are written to `docs/build/html`. The example notebooks are shown with their saved outputs.
