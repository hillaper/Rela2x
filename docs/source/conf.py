# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# Add the package source directory to the Python path.
import os
import shutil
import sys
import tomllib

sys.path.insert(0, os.path.abspath('../../src'))

# -- Project information -----------------------------------------------------

project = 'Rela²x'
copyright = '2026, Perttu Hilla, Joni Eronen'
author = 'Perttu Hilla, Joni Eronen'

# Read the release version from pyproject.toml.
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
with open(os.path.join(root_dir, 'pyproject.toml'), 'rb') as toml_file:
    release = str(tomllib.load(toml_file)['project']['version'])

# Copy the example notebooks into the source tree, so that they are rendered as pages.
# NOTE: The notebooks are shown with their saved outputs and are not executed during the build.
examples_source = os.path.join(root_dir, 'examples')
examples_target = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'examples')
shutil.copytree(examples_source, examples_target, dirs_exist_ok=True,
                ignore=shutil.ignore_patterns('*.md', '.ipynb_checkpoints'))

# -- General configuration ---------------------------------------------------

extensions = [
    'myst_nb',
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.mathjax',
    'sphinx.ext.githubpages',
]
myst_enable_extensions = ['dollarmath', 'amsmath']
nb_execution_mode = 'off'
exclude_patterns = ['examples/**/.ipynb_checkpoints']
add_module_names = False
autodoc_member_order = 'bysource'
napoleon_numpy_docstring = True

# -- Options for HTML output -------------------------------------------------

html_theme = 'sphinx_book_theme'
html_title = f'Rela²x {release}'
html_theme_options = {
    'repository_url': 'https://github.com/hillaper/Rela2x',
    'use_repository_button': True,
}
html_static_path = ['_static']
