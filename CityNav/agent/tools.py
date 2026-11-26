"""Compatibility import; implementation lives in navcore/grounding.py."""
import sys
from importlib import import_module
sys.modules[__name__] = import_module(".tools.sam3", "CityNav")
