"""Every module of the vendored tracking code imports (the folder is complete). CPU only, no models loaded."""
import importlib
import sys
from pathlib import Path

import pytest

MODULES = ["prompt_geometry", "motion", "tool_tip", "temporal_tissue_tracking", "auto_tissue_segmentation",
           "tissue_regions", "multi_tissue_footprint", "01_tool_mask", "04_footprint", "04_footprint_cotracker",
           "clips_b_v2_4"]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    for dep in ("cv2", "scipy", "skimage"):
        pytest.importorskip(dep)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import _project  # noqa: F401
    importlib.import_module(name)
