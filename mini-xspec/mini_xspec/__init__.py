"""mini-xspec: run ADMET-XSpec models without ADMET-XSpec.

    from mini_xspec import Predictor

    predictor = Predictor.from_bundle("bundles/logd_lightgbm_maplight", verify=True)
    predictor.predict(["CCO", "c1ccccc1O"])

A bundle is a directory exported from the training repository. It carries the
fitted estimator, a declarative description of the feature pipeline, the
applicability domain and a set of reference predictions. Loading one needs only
this package, so the training repository's pinned dependency set never reaches
the project doing inference.
"""

from .bundle import BundleManifest, read_manifest
from .domain import TanimotoKnnDomain
from .environment import compare_versions, installed_versions
from .featurizers import Featurizer, featurizer_from_spec
from .predictor import Predictor, PredictorSet, VerificationError
from .scaling import Scaler
from .standardize import standardize_many, standardize_smiles

__version__ = "0.1.0"

__all__ = [
    "BundleManifest",
    "Featurizer",
    "Predictor",
    "PredictorSet",
    "Scaler",
    "TanimotoKnnDomain",
    "compare_versions",
    "installed_versions",
    "VerificationError",
    "featurizer_from_spec",
    "read_manifest",
    "standardize_many",
    "standardize_smiles",
]
