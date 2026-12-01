"""Output root for caches (render cache).  Env ARISE_OUTPUT_ROOT, else ~/.cache/arise_gs."""
import os
from pathlib import Path


def output_root() -> Path:
    return Path(os.path.expanduser(os.environ.get("ARISE_OUTPUT_ROOT", "~/.cache/arise_gs")))
