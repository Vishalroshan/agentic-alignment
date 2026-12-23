"""Project root, and the code folders put on sys.path.

Modules keep flat names (`import prompt_geometry`,
`importlib.import_module("01_tool_mask")`) wherever they live, so a script in
one folder imports a module in another unchanged. Every script starts with:

    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from _project import ROOT

ROOT is the data folder (media/ and results/): $ANCHOR_TRACKING_ROOT, default this folder. Keep data out of
the repository by pointing ANCHOR_TRACKING_ROOT elsewhere.
"""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("ANCHOR_TRACKING_ROOT", CODE)
CODE_DIRS = ("pipeline", "core", "surgeries")

for _d in reversed(CODE_DIRS):
    _p = os.path.join(CODE, _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)
