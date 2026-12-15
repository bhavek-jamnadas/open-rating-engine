"""Helpers for distilling an individual optimum into an explainable structure.

Design: ``docs/design/distilled_rating_factor_pragmatic.md``.

An individual optimisation picks one multiplier per row. A *distilled* structure
(rating tables, a GLM, a GAM) is fitted to those multipliers and deployed instead.
These helpers are the parts every such structure shares, whatever fits it:

- :func:`distillation_targets` turns the individual result into a fitting target
  and weights, dropping rows that have no preference.
- :func:`evaluate_overlay` scores any per-row overlay against the precomputed
  ``(N, K)`` grid, exactly as :class:`PriceOptimizerRatingFactor` scores its tables.
- :func:`calibrate_overlay_level` finds the scalar that makes an overlay hit a
  target constraint.

All three read the same arrays that ``simulate_adjustment_grid`` produces and the
optimizers consume, so nothing is re-scored through the pipeline.
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .rating_factor_price_optimizer import _fast_linear_interpolator

__all__ = [
    "distillation_targets",
    "evaluate_overlay",
    "calibrate_overlay_level",
]

_RESERVED_SUMMARY_COLS = (
    "target_constraint", "constraint", "objective", "price_multiplier", "share_outside_grid",
)


def _coerce_1d(arr, name):
    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array.")
    return arr


def _coerce_2d(arr, name):
    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array.")
    return arr


def _grid(adjustment_factors, n_cols, name):
    af = _coerce_1d(adjustment_factors, "adjustment_factors")
    if np.any(af <= 0):
        raise ValueError("adjustment_factors must all be positive.")
    if np.any(np.diff(af) < 0):
        raise ValueError("adjustment_factors must be sorted in increasing order.")
    if af.shape[0] != n_cols:
        raise ValueError(
            f"{name} has {n_cols} columns but adjustment_factors has length {af.shape[0]}."
        )
    return af


def _row_vector(arr, n_rows, name, default=None):
    if arr is None:
        return np.ones(n_rows) if default is None else default
    arr = _coerce_1d(arr, name)
    if arr.shape[0] != n_rows:
        raise ValueError(f"{name} length ({arr.shape[0]}) must match number of rows ({n_rows}).")
    return arr


def _flat_rows(objective_array, flat_tol=1e-12):
    """Rows whose objective is the same at every grid point, relative to the row's
    own magnitude. Such rows have no preferred multiplier: ``argmax`` would hand them
    the lowest grid point, so they must not inform a fit."""
    obj = _coerce_2d(objective_array, "objective_array")
    scale = np.max(np.abs(obj), axis=1)
    return np.ptp(obj, axis=1) <= flat_tol * np.where(scale > 0, scale, 1.0)


def distillation_targets(
    adjustment_factors,
    objective_array,
    optimal_multipliers,
    sample_weights=None,
    weights=None,
    flat_tol=1e-12,
):
    """The fitting target and weights for distilling an individual optimum.

    Parameters
    ----------
    adjustment_factors : array (K,)
        The grid the individual optimizer chose from.
    objective_array : array (N, K)
        The objective the individual optimizer maximised; used only to find flat rows.
    optimal_multipliers : array (N,)
        ``PriceOptimizerIndividual.optimize(...)["optimal_multipliers"]``.
    sample_weights : array (N,), optional
        Row weights of the optimisation (default: ones).
    weights : array (N,), optional
        Fitting weight per row, for example expected premium. Defaults to
        ``sample_weights``.
    flat_tol : float
        A row is flat when its objective range is at most ``flat_tol`` times its
        largest absolute objective value.

    Returns
    -------
    pd.DataFrame
        One row per grid row: ``multiplier``, ``log_multiplier``, ``weight`` (zero
        for flat rows), ``is_flat`` and ``at_grid_edge`` (the optimum is the lowest
        or highest grid point).
    """
    obj = _coerce_2d(objective_array, "objective_array")
    n_rows, n_cols = obj.shape
    af = _grid(adjustment_factors, n_cols, "objective_array")
    mult = _row_vector(optimal_multipliers, n_rows, "optimal_multipliers")
    if np.any(mult <= 0):
        raise ValueError("optimal_multipliers must all be positive.")
    sw = _row_vector(sample_weights, n_rows, "sample_weights")
    w = _row_vector(weights, n_rows, "weights", default=sw)
    if np.any(w < 0):
        raise ValueError("weights must be non-negative.")

    is_flat = _flat_rows(obj, flat_tol)
    at_edge = np.isclose(mult, af[0]) | np.isclose(mult, af[-1])
    return pd.DataFrame({
        "multiplier": mult,
        "log_multiplier": np.log(mult),
        "weight": np.where(is_flat, 0.0, w),
        "is_flat": is_flat,
        "at_grid_edge": at_edge & ~is_flat,
    })


def _interp(af, array_2d, multipliers):
    grid = np.broadcast_to(af, array_2d.shape)
    return _fast_linear_interpolator(grid, array_2d, multipliers)


def evaluate_overlay(
    adjustment_factors,
    objective_array,
    constraint_array,
    multipliers,
    sample_weights=None,
    reporting_arrays=None,
    target_constraint=None,
):
    """Score a per-row overlay against the precomputed grid.

    Each row's objective, constraint and reporting values are linearly interpolated
    at its multiplier, then sample-weight averaged. This is the same evaluation
    :class:`PriceOptimizerRatingFactor` applies to its effective multipliers, so an
    overlay from any source (rating tables, a GLM, a GAM) is comparable with an
    optimizer result on the same grid.

    Beyond the grid ends the response is held at the end value. ``share_outside_grid``
    reports the sample-weighted share of rows where that happened; when it is
    material, widen the grid or cap the overlay before trusting the figures.

    Returns
    -------
    pd.DataFrame
        One row: ``target_constraint`` (NaN when not given), ``constraint``,
        ``objective``, ``price_multiplier``, one column per reporting array, and
        ``share_outside_grid``.
    """
    obj = _coerce_2d(objective_array, "objective_array")
    con = _coerce_2d(constraint_array, "constraint_array")
    if con.shape != obj.shape:
        raise ValueError("constraint_array must have the same shape as objective_array.")
    n_rows, n_cols = obj.shape
    af = _grid(adjustment_factors, n_cols, "objective_array")
    mult = _row_vector(multipliers, n_rows, "multipliers")
    sw = _row_vector(sample_weights, n_rows, "sample_weights")

    reporting = {}
    for key, arr in (reporting_arrays or {}).items():
        if key in _RESERVED_SUMMARY_COLS:
            raise ValueError(f"reporting_arrays key '{key}' collides with reserved summary column.")
        arr = _coerce_2d(arr, f"reporting_arrays['{key}']")
        if arr.shape != obj.shape:
            raise ValueError(
                f"reporting_arrays['{key}'] shape {arr.shape} must match objective_array shape {obj.shape}."
            )
        reporting[key] = np.average(_interp(af, arr, mult), weights=sw)

    outside = (mult < af[0] * (1 - 1e-12)) | (mult > af[-1] * (1 + 1e-12))
    return pd.DataFrame({
        "target_constraint": [np.nan if target_constraint is None else float(target_constraint)],
        "constraint": [np.average(_interp(af, con, mult), weights=sw)],
        "objective": [np.average(_interp(af, obj, mult), weights=sw)],
        "price_multiplier": [np.average(mult, weights=sw)],
        **{key: [value] for key, value in reporting.items()},
        "share_outside_grid": [np.average(outside, weights=sw)],
    })


def calibrate_overlay_level(
    adjustment_factors,
    constraint_array,
    multipliers,
    target_constraint,
    sample_weights=None,
    xtol=1e-12,
):
    """The scalar ``s`` for which ``multipliers * s`` hits ``target_constraint``.

    The search covers every ``s`` that moves the overlay anywhere on the grid: from
    every row at or below the lowest grid point to every row at or above the
    highest. For a model on a log link, add ``log(s)`` to its intercept.

    Raises
    ------
    ValueError
        If the target is outside the constraint range the grid can reach.
    """
    con = _coerce_2d(constraint_array, "constraint_array")
    n_rows, n_cols = con.shape
    af = _grid(adjustment_factors, n_cols, "constraint_array")
    mult = _row_vector(multipliers, n_rows, "multipliers")
    if np.any(mult <= 0):
        raise ValueError("multipliers must all be positive.")
    sw = _row_vector(sample_weights, n_rows, "sample_weights")
    if not isinstance(target_constraint, (int, float)) or isinstance(target_constraint, bool):
        raise TypeError("target_constraint must be a numeric value.")

    def gap(log_s):
        return np.average(_interp(af, con, mult * np.exp(log_s)), weights=sw) - target_constraint

    lo = np.log(af[0] / mult.max())
    hi = np.log(af[-1] / mult.min())
    g_lo, g_hi = gap(lo), gap(hi)
    if g_lo == 0:
        return float(np.exp(lo))
    if g_hi == 0:
        return float(np.exp(hi))
    if np.sign(g_lo) == np.sign(g_hi):
        reach = sorted((g_lo + target_constraint, g_hi + target_constraint))
        raise ValueError(
            f"target_constraint {target_constraint} is outside the range this overlay "
            f"can reach on the grid: [{reach[0]:.6g}, {reach[1]:.6g}]."
        )
    return float(np.exp(brentq(gap, lo, hi, xtol=xtol)))
