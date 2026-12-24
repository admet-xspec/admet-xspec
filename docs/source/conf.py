# Configuration file for the Sphinx documentation builder.

import shutil
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Make `admet_xspec` and `mini_xspec` importable for autodoc. mini-xspec is a separate,
# loosely pinned package living in a subdirectory; it is documented here rather than
# separately, so its source directory goes on the path too.
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "mini-xspec"))

# -- Project information

project = 'ADMET-XSpec'
copyright = '2026, Rybka, Masztalerz'
author = 'H. Rybka & K. Masztalerz'

release = '1.0.0'
version = '1.0'

# -- General configuration

extensions = [
    'sphinx.ext.duration',
    'sphinx.ext.autodoc',
    'sphinx.ext.intersphinx',
    'sphinx.ext.napoleon',
]

intersphinx_mapping = {
    'python': ('https://docs.python.org/3/', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'pandas': ('https://pandas.pydata.org/docs/', None),
    'sklearn': ('https://scikit-learn.org/stable/', None),
    'scipy': ('https://docs.scipy.org/doc/scipy/', None),
    'optuna': ('https://optuna.readthedocs.io/en/stable/', None),
}
intersphinx_disabled_domains = ['std']

# -- Cross-reference checking
#
# Every `:class:`/`:doc:`/`:ref:` in these pages must resolve, so that a renamed page or
# a moved class breaks the build instead of silently rendering as plain text. Read the
# Docs builds with `fail_on_warning: true`, so this is enforced on every commit.
nitpicky = True

# Targets that cannot resolve and should not: third-party types that autodoc writes out
# by their private, canonical module path (`pandas.core.frame.DataFrame`, which the
# pandas inventory lists as `pandas.DataFrame`), types from mocked packages, and the
# private base classes autodoc names in `Bases:` lines.
nitpick_ignore_regex = [
    (r'py:.*', r'pandas\.core\..*'),
    (r'py:.*', r'sklearn\..*'),
    (r'py:.*', r'optuna\..*'),
    (r'py:.*', r'rdkit\..*'),
    (r'py:.*', r'lightgbm\..*'),
    (r'py:.*', r'xgboost\..*'),
    (r'py:.*', r'filelock\..*'),
    (r'py:.*', r'.*\._[A-Za-z].*'),   # private classes, e.g. _ScikitRegressorBase
]

# Bare names in annotations, which autodoc cannot qualify.
nitpick_ignore = [
    ('py:class', 'Path'),
    ('py:class', 'CleanFn'),
    ('py:class', 'IO'),
    ('py:class', 'ArrayLike'),
    ('py:class', 'np.ndarray'),
    ('py:class', 'npt.NDArray'),
]

# `TanimotoKnnDomain` is defined by both packages documented here, so a bare mention of
# it in an annotation is genuinely ambiguous and cannot be resolved from the docs side.
# This suppresses only the python domain's ambiguity warnings; unresolved references
# still fail the build under `nitpicky`.
suppress_warnings = ['ref.python']

# -- Autodoc

# Heavy dependencies are mocked so the docs build without them. `gin` stays real
# (`@gin.configurable` must return the decorated class), and so do numpy, pandas
# and rdkit, whose types appear in `X | None` annotations evaluated at import.
#
# scikit-learn stays real as well: `data/featurizer.py` hands `StandardScaler` to
# `gin.external_configurable()`, which wraps it with `functools.wraps`. From Python
# 3.12 on, that copies `__type_params__` and rejects the mock's stand-in with
# `TypeError: __type_params__ must be set to a tuple`, failing every module import.
# Mocking shadows installed modules, so scikit-learn's own dependencies (scipy,
# joblib, threadpoolctl) have to stay real too, or importing it would break.
autodoc_mock_imports = [
    'filelock',
    'lightgbm',
    'optuna',
    'toml',
    'tqdm',
    'xgboost',
]
autodoc_default_options = {
    'members': True,
    'show-inheritance': True,
}
autodoc_member_order = 'bysource'
autodoc_typehints = 'description'

# -- Options for HTML output

html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
html_title = f'{project} {release}'

# The project logo lives with the rest of the repository's images; copy it in rather
# than keeping a second copy under version control.
_logo_source = _REPO_ROOT / 'imgs' / 'logo_white_bg.png'
if _logo_source.is_file():
    _static_dir = Path(__file__).parent / '_static'
    _static_dir.mkdir(exist_ok=True)
    shutil.copyfile(_logo_source, _static_dir / _logo_source.name)
    html_logo = f'_static/{_logo_source.name}'
