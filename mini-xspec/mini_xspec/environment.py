"""Compare the environment a bundle was exported in with the one running it.

Library versions change predictions, sometimes substantially and without any
error. RDKit 2025.03, for example, re-ordered the columns of the ErG
fingerprint, so a MapLight model built on it reads permuted features under an
older RDKit and quietly returns different numbers.

Nothing here decides whether a bundle is usable: only re-predicting its
reference molecules can do that. These helpers exist to turn "the numbers do
not match" into "your RDKit is three releases behind the one this was built
with".
"""

from __future__ import annotations

import importlib.metadata
import platform
from typing import Dict, List, Optional, Tuple

# The libraries whose version can change a prediction.
RELEVANT_PACKAGES = ("numpy", "scipy", "scikit-learn", "lightgbm", "xgboost", "joblib")


def _package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def installed_versions() -> Dict[str, str]:
    """Return the versions of the libraries that affect predictions."""
    versions = {"python": platform.python_version()}
    try:
        from rdkit import rdBase

        versions["rdkit"] = rdBase.rdkitVersion
    except ImportError:  # pragma: no cover - rdkit is a hard dependency
        pass
    for package in RELEVANT_PACKAGES:
        version = _package_version(package)
        if version is not None:
            versions[package] = version
    return versions


def compare_versions(exported: Dict[str, str]) -> List[Tuple[str, str, str]]:
    """Return `(package, exported_version, installed_version)` for each difference.

    Packages the bundle recorded but that are not installed here appear with
    `"missing"`; packages it did not record are ignored.
    """
    installed = installed_versions()
    differences = []
    for package, exported_version in sorted(exported.items()):
        if package == "admet_xspec":
            # Not installed on this side by design.
            continue
        current = installed.get(package, "missing")
        if current != exported_version:
            differences.append((package, exported_version, current))
    return differences


def format_version_differences(exported: Dict[str, str]) -> str:
    """Render the version differences as a short table, or say there are none."""
    differences = compare_versions(exported)
    if not differences:
        return "Library versions match the ones the bundle was exported with."
    width = max(len(package) for package, _, _ in differences)
    lines = [f"{'package'.ljust(width)}  exported with  ->  installed here"]
    lines += [
        f"{package.ljust(width)}  {was:13}  ->  {now}"
        for package, was, now in differences
    ]
    return "\n".join(lines)
