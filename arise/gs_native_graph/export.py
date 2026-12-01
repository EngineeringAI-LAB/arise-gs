"""Label colouring used by the part-label renders."""
from __future__ import annotations

import numpy as np


def label_colors(labels: np.ndarray, seed: int = 0) -> np.ndarray:
    """Deterministic distinct-ish uint8 colours per label; label -1 is black."""
    rng = np.random.default_rng(seed)
    n = int(labels.max()) + 1 if len(labels) else 0
    pal = (rng.uniform(0.15, 1.0, (max(n, 1), 3)) * 255).astype(np.uint8)
    col = np.zeros((len(labels), 3), np.uint8)
    ok = labels >= 0
    col[ok] = pal[labels[ok]]
    return col
