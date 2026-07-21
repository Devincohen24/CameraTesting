import os
import sys

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_TESTS_DIR)

# Make both the project root (chord_table.py, hand_geometry.py, ...) and this
# tests/ directory (helpers.py) importable regardless of where pytest is
# invoked from, without needing package (__init__.py) machinery.
for _p in (_ROOT_DIR, _TESTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
