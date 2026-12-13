"""Vegetation indices computed per valid pixel, with explicit flags instead of clipping."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Reflectance is stored in steps of 0.0001; below 0.001 (10 steps) the ratio is noise.
DEFAULT_MIN_DENOMINATOR = 1e-3


@dataclass(frozen=True)
class NDVIResult:
    ndvi: np.ndarray                 # float32, NaN wherever NDVI is not defined
    masked: np.ndarray               # excluded by the caller's valid mask
    nonfinite_input: np.ndarray      # red or NIR NaN/inf on an otherwise valid pixel
    small_denominator: np.ndarray    # |NIR + red| below the minimum
    out_of_range: np.ndarray         # |NDVI| > 1 (only possible with negative inputs)

    @property
    def undefined(self) -> np.ndarray:
        """Pixels the caller marked valid where NDVI still could not be computed."""
        return self.nonfinite_input | self.small_denominator | self.out_of_range

    def counts(self) -> dict[str, int]:
        return {
            "computed": int(np.isfinite(self.ndvi).sum()),
            "masked": int(self.masked.sum()),
            "nonfinite_input": int(self.nonfinite_input.sum()),
            "small_denominator": int(self.small_denominator.sum()),
            "out_of_range": int(self.out_of_range.sum()),
        }


def compute_ndvi(red, nir, valid=None, min_denominator: float = DEFAULT_MIN_DENOMINATOR):
    """NDVI = (NIR - red) / (NIR + red) in float64, returned as float32 with NaN as nodata.

    Pixels are left undefined (NaN) and flagged when they are masked, when either input is
    not finite, when |NIR + red| < ``min_denominator``, or when the result falls outside
    [-1, 1]. Results are never clipped.
    """
    red = np.asarray(red, dtype=np.float64)
    nir = np.asarray(nir, dtype=np.float64)
    if red.shape != nir.shape:
        raise ValueError(f"Red {red.shape} and NIR {nir.shape} shapes differ.")
    if valid is None:
        valid = np.ones(red.shape, dtype=bool)
    valid = np.asarray(valid, dtype=bool)
    if valid.shape != red.shape:
        raise ValueError(f"Valid mask {valid.shape} does not match bands {red.shape}.")
    if min_denominator <= 0:
        raise ValueError("min_denominator must be positive.")

    finite = np.isfinite(red) & np.isfinite(nir)
    denominator = nir + red
    with np.errstate(invalid="ignore", divide="ignore"):
        small = finite & (np.abs(denominator) < min_denominator)
        usable = valid & finite & ~small
        ndvi = np.full(red.shape, np.nan)
        ndvi[usable] = (nir[usable] - red[usable]) / denominator[usable]
    out_of_range = usable & (np.abs(ndvi) > 1)
    ndvi[out_of_range] = np.nan

    return NDVIResult(
        ndvi=ndvi.astype(np.float32),
        masked=~valid,
        nonfinite_input=valid & ~finite,
        small_denominator=valid & small,
        out_of_range=out_of_range,
    )


def ndvi(red, nir, valid=None, min_denominator: float = DEFAULT_MIN_DENOMINATOR) -> np.ndarray:
    """Convenience wrapper returning only the float32 NDVI array."""
    return compute_ndvi(red, nir, valid, min_denominator).ndvi
