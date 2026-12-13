"""Valid-pixel masks for Sentinel-2 L2A from dataMask, finite reflectance and SCL.

Every pixel gets exactly one reason code, so the final mask, the undilated cloud/shadow mask
and the buffer added by dilation can all be recovered for QA from a single raster.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ESA Sentinel-2 L2A scene classification.
SCL_NO_DATA, SCL_SATURATED, SCL_DARK, SCL_CLOUD_SHADOW = 0, 1, 2, 3
SCL_VEGETATION, SCL_NOT_VEGETATED, SCL_WATER, SCL_UNCLASSIFIED = 4, 5, 6, 7
SCL_CLOUD_MEDIUM, SCL_CLOUD_HIGH, SCL_CIRRUS, SCL_SNOW = 8, 9, 10, 11

# Defaults; config/project.yaml (masking) overrides them.
DEFAULT_VALID_SCL = (SCL_VEGETATION, SCL_NOT_VEGETATED)
DEFAULT_OBSTRUCTION_SCL = (SCL_CLOUD_SHADOW, SCL_CLOUD_MEDIUM, SCL_CLOUD_HIGH, SCL_CIRRUS)
DEFAULT_REFLECTANCE_RANGE = (0.0, 1.2)

# Reason codes, in order of precedence: a pixel takes the first that applies.
# NEAR_CLOUD comes last, so its count is exactly the valid pixels the buffer removes.
VALID = 0
NO_DATA = 1             # dataMask == 0
NONFINITE = 2           # red or NIR is NaN/inf where dataMask says data exists
CLOUD_OR_SHADOW = 3     # SCL in the obstruction classes (before dilation)
EXCLUDED_CLASS = 4      # any other SCL class outside the allowlist (dark, water, snow, ...)
OUT_OF_RANGE = 5        # red or NIR reflectance outside the plausible range: flagged, not clipped
NEAR_CLOUD = 6          # otherwise valid, but inside the dilation buffer around CLOUD_OR_SHADOW
NDVI_UNDEFINED = 7      # set later when NDVI cannot be computed (near-zero denominator)

REASONS = {
    VALID: "valid",
    NO_DATA: "no_data",
    NONFINITE: "nonfinite_reflectance",
    CLOUD_OR_SHADOW: "cloud_or_shadow",
    EXCLUDED_CLASS: "excluded_scl_class",
    OUT_OF_RANGE: "reflectance_out_of_range",
    NEAR_CLOUD: "near_cloud_buffer",
    NDVI_UNDEFINED: "ndvi_undefined",
}


def dilate(mask: np.ndarray, pixels: int) -> np.ndarray:
    """Binary dilation with a (2 * pixels + 1) square, i.e. 8-connected, structuring element.

    A square element is separable, so this dilates rows then columns with a running OR.
    """
    mask = np.asarray(mask, dtype=bool)
    if pixels < 0:
        raise ValueError("Dilation must be zero or more pixels.")
    if pixels == 0 or not mask.any():
        return mask.copy()
    out = mask
    for axis in (0, 1):
        padded = np.pad(out, [(pixels, pixels) if a == axis else (0, 0) for a in (0, 1)])
        window = np.zeros_like(out)
        length = out.shape[axis]
        for offset in range(2 * pixels + 1):
            window |= np.take(padded, range(offset, offset + length), axis=axis)
        out = window
    return out


@dataclass(frozen=True)
class MaskResult:
    reason: np.ndarray            # uint8 reason code per pixel
    obstruction: np.ndarray       # undilated cloud/shadow mask
    obstruction_dilated: np.ndarray

    @property
    def valid(self) -> np.ndarray:
        return self.reason == VALID

    def counts(self, where: np.ndarray | None = None) -> dict[str, int]:
        codes = self.reason if where is None else self.reason[where]
        values, counts = np.unique(codes, return_counts=True)
        found = dict(zip(values.tolist(), counts.tolist()))
        return {name: int(found.get(code, 0)) for code, name in REASONS.items()}


def build_mask(
    scl: np.ndarray,
    data_mask: np.ndarray,
    red: np.ndarray,
    nir: np.ndarray,
    *,
    valid_scl=DEFAULT_VALID_SCL,
    obstruction_scl=DEFAULT_OBSTRUCTION_SCL,
    buffer_pixels: int = 0,
    reflectance_range=DEFAULT_REFLECTANCE_RANGE,
) -> MaskResult:
    """Assign one reason code per pixel; ``reason == VALID`` is the usable-pixel mask.

    Only the cloud/shadow (obstruction) mask is dilated. The dilated area removes valid pixels
    near clouds but never turns an excluded pixel into a valid one.
    """
    arrays = [np.asarray(a) for a in (scl, data_mask, red, nir)]
    if len({a.shape for a in arrays}) != 1:
        raise ValueError(f"Input shapes differ: {[a.shape for a in arrays]}")
    scl, data_mask, red, nir = arrays
    if set(valid_scl) & set(obstruction_scl):
        raise ValueError("A class cannot be both valid and an obstruction.")

    has_data = data_mask == 1
    obstruction = has_data & np.isin(scl, obstruction_scl)
    obstruction_dilated = dilate(obstruction, buffer_pixels)
    finite = np.isfinite(red) & np.isfinite(nir)
    low, high = reflectance_range
    with np.errstate(invalid="ignore"):
        in_range = (red >= low) & (red <= high) & (nir >= low) & (nir <= high)

    # np.select takes the first matching condition, which encodes the precedence above.
    reason = np.select(
        [~has_data, ~finite, obstruction, ~np.isin(scl, valid_scl), ~in_range,
         obstruction_dilated],
        [NO_DATA, NONFINITE, CLOUD_OR_SHADOW, EXCLUDED_CLASS, OUT_OF_RANGE, NEAR_CLOUD],
        default=VALID,
    ).astype(np.uint8)
    return MaskResult(reason, obstruction, obstruction_dilated)
