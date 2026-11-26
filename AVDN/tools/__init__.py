"""Dataset-local views and backward-compatible names for shared grounders."""
import sys
from navcore import grounding

# Old import paths remain available to archived callers and model adapters.
dino = sam3 = locate_anything = grounding
for name in ("grounding", "dino", "sam3", "locate_anything"):
    sys.modules[f"{__name__}.{name}"] = grounding
