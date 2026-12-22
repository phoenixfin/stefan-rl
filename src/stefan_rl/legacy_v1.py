"""Loads the *submitted* single-file implementation (stefan_rl_complete.py) unchanged, as `legacy`.

The audit experiments import the original environment, controllers and agents through this shim so
that every statement about the submitted version is tested against the submitted code itself.
Nothing in stefan_rl_complete.py is modified.
"""
import importlib.util
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PATH = os.path.join(_ROOT, "stefan_rl_complete.py")


def load():
    if "stefan_rl_complete_legacy" in sys.modules:
        return sys.modules["stefan_rl_complete_legacy"]
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("stefan_rl_complete_legacy", _PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["stefan_rl_complete_legacy"] = mod
    spec.loader.exec_module(mod)
    return mod
