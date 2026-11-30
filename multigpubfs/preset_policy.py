"""Shared slowdown policy for exact BFS presets."""

DEFAULT_MAXMEMORY_SLOWDOWN = 4.0
HALF_PEAK_MAXMEMORY_SLOWDOWN = 10.0


def maxmemory_slowdown_limit(balanced_peak_vram_bytes=None, maxmemory_peak_vram_bytes=None):
    """Use the 10× tier only for comparable, observed device-wide peak VRAM.

    Callers must supply peaks for the same scope of work, hardware, and pressure.
    Allocation estimates and peaks from unmatched runs are treated as unavailable.
    """
    peaks = (balanced_peak_vram_bytes, maxmemory_peak_vram_bytes)
    if (all(type(peak) is int and peak > 0 for peak in peaks)
            and maxmemory_peak_vram_bytes * 2 <= balanced_peak_vram_bytes):
        return HALF_PEAK_MAXMEMORY_SLOWDOWN
    return DEFAULT_MAXMEMORY_SLOWDOWN
