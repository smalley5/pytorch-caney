"""Compatibility import for the relocated legacy EarthCARE evaluation script."""

import importlib.util
import sys
from pathlib import Path


_IS_MAIN = __name__ == "__main__"
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_PATH = (
    _REPO_ROOT
    / "3d_cloud_experiments"
    / "cloud_mask_prediction"
    / "earthcare_3dclouds_evaluation_satvision_toa_goes_vis.py"
)
if str(_PATH.parent) not in sys.path:
    sys.path.insert(0, str(_PATH.parent))
_SPEC = importlib.util.spec_from_file_location("_legacy_earthcare_evaluation", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
sys.modules[__name__] = _MODULE
if _IS_MAIN:
    _MODULE.main()
