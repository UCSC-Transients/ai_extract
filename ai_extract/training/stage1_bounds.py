"""Stage 1 spatial windows (chip label range vs classical search band)."""
from __future__ import annotations

# Full spatial axis of generated chips (ny=160)
CHIP_NY = 160
CHIP_Y_FULL_LO = 0
CHIP_Y_FULL_HI = CHIP_NY - 1

# Label / training window (SpectrumExtractionViT y_min/y_max)
CHIP_Y_MIN = 60.0
CHIP_Y_MAX = 100.0

# Classical peak search (argmax, find_peaks prominence window)
SEARCH_Y_LO = 65.0
SEARCH_Y_HI = 95.0

# Synthetic SN: keep full PSF wings inside chip window (not search band edge)
SN_EDGE_MARGIN_PX = 8.0

# Reject peaks / argmax at search-band top/bottom (host ramp artifacts)
SEARCH_EDGE_GUARD_PX = 3.0


def sn_pos_sample_bounds() -> tuple[float, float]:
    """Inclusive bounds for generator sn_pos so profile fits in [CHIP_Y_MIN, CHIP_Y_MAX]."""
    return CHIP_Y_MIN + SN_EDGE_MARGIN_PX, CHIP_Y_MAX - SN_EDGE_MARGIN_PX


def search_band_interior_bounds(
    guard: float = SEARCH_EDGE_GUARD_PX,
) -> tuple[float, float]:
    """Interior of classical search band (exclude edge guard)."""
    return SEARCH_Y_LO + guard, SEARCH_Y_HI - guard


def is_search_band_edge(y: float, guard: float = SEARCH_EDGE_GUARD_PX) -> bool:
    return y <= SEARCH_Y_LO + guard or y >= SEARCH_Y_HI - guard
