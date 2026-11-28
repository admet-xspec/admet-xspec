"""Load pickles written when this package was importable as `src`.

Models trained before the rename embed module paths such as
`src.predictor.scikit_predictors`, because pickle stores a class by
`<module>.<qualname>`. Rewriting that prefix while unpickling lets those files
load unchanged, so no cached model has to be retrained or rewritten.

The rewrite happens per class reference, as pickle resolves it, rather than by
registering `src.*` aliases in `sys.modules` up front. Registering them meant
importing every module of the package, including ones the pickle does not name;
each import registers that module's `@gin.configurable` objects, which raises
once gin has locked its config -- as it has by the time a script that reads a
config then loads a model gets here. Only the modules a pickle actually names
are imported now, and a `src` package of the host project's own is untouched.

New pickles are always written under the `admet_xspec` paths; this module only
affects reading.
"""

import pickle
from typing import IO, Any

_LEGACY_ROOT = "src"
_CURRENT_ROOT = "admet_xspec"


class LegacyUnpickler(pickle.Unpickler):
    """Unpickler that resolves the package's pre-rename module paths."""

    def find_class(self, module: str, name: str) -> Any:
        if module == _LEGACY_ROOT or module.startswith(_LEGACY_ROOT + "."):
            module = _CURRENT_ROOT + module[len(_LEGACY_ROOT) :]
        return super().find_class(module, name)


def load_legacy_pickle(file: IO[bytes]) -> Any:
    """Unpickle `file`, accepting both current and pre-rename module paths."""
    return LegacyUnpickler(file).load()
