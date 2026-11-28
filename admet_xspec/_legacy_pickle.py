"""Load pickles written when this package was importable as `src`.

Models trained before the rename embed module paths such as
`src.predictor.scikit_predictors`, because pickle stores a class by
`<module>.<qualname>`. Registering the old paths as aliases of the current
modules lets those files unpickle unchanged, so no cached model has to be
retrained or rewritten.

New pickles are always written under the `admet_xspec` paths; this module only
affects reading.
"""

import importlib
import sys

# Every module an old pickle can name. A pickle only references the modules that
# define the classes it stores, but aliasing the whole package is cheaper than
# tracking which.
_ALIASED_MODULES = (
    "",
    ".utils",
    ".data",
    ".data.applicability_domain",
    ".data.data_interface",
    ".data.featurizer",
    ".data.fs_utils",
    ".data.sim_filter",
    ".data.split",
    ".data.utils",
    ".inference_pipeline",
    ".predictor",
    ".predictor.predictor_base",
    ".predictor.scikit_base",
    ".predictor.scikit_predictors",
    ".processing_pipeline",
)

_installed = False


def install_legacy_module_aliases() -> None:
    """Make `src.*` resolve to `admet_xspec.*` for the rest of the process.

    Idempotent, and never overwrites a real `src` module the host project may
    have imported itself: only names absent from `sys.modules` are registered.
    """
    global _installed
    if _installed:
        return
    for suffix in _ALIASED_MODULES:
        legacy_name = "src" + suffix
        if legacy_name in sys.modules:
            continue
        try:
            sys.modules[legacy_name] = importlib.import_module("admet_xspec" + suffix)
        except ImportError:
            # An optional module (e.g. one whose dependencies are absent) is not
            # needed to unpickle anything that does not reference it.
            continue
    _installed = True
