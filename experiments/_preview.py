"""Optional helper: when STEFAN_PREVIEW_DIR is set, every figure saved as PDF is also written there as a PNG.

Import this module before saving figures; it does nothing when the environment variable is unset.
"""
import os

from matplotlib.figure import Figure

_orig = Figure.savefig


def _savefig(self, fname, *args, **kwargs):
    out = _orig(self, fname, *args, **kwargs)
    d = os.environ.get("STEFAN_PREVIEW_DIR")
    if d and str(fname).lower().endswith(".pdf"):
        os.makedirs(d, exist_ok=True)
        kw = dict(kwargs, dpi=130)
        _orig(self, os.path.join(d, os.path.splitext(os.path.basename(str(fname)))[0] + ".png"), *args, **kw)
    return out


Figure.savefig = _savefig
