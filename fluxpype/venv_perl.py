"""The `perl` that install.sh links next to the virtual environment's Python (a wrapper that has FLUX on its path)."""

import sys
from pathlib import Path


def default_perl() -> str:
    """That Perl when this interpreter runs in a virtual environment that has one, else plain `perl` (first on PATH).

    Matters when the environment is used without activating it, e.g. `.venv/bin/flux-config-run` or a Plumber
    started at login.
    """
    if sys.prefix != sys.base_prefix:
        perl = Path(sys.prefix) / "bin" / "perl"
        if perl.is_file():
            return str(perl)
    return "perl"
