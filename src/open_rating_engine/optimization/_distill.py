"""``method="distill"`` for :class:`PriceOptimizerRatingFactor` (design:
``docs/design/distilled_rating_factor_pragmatic.md``, route A).

1. Run :class:`PriceOptimizerIndividual` on the same grid and target.
2. Fit the free rating tables to the individual multipliers: weighted least squares
   on the log multiplier, one coefficient per table row, solved by backfitting.
3. Rescale the free tables by one scalar so the book hits the target constraint.
4. Optionally polish with SLSQP from that point.

Loaded only when ``method="distill"`` runs, so the optimizer module never imports it
at load time (``distillation`` imports from the optimizer module).
"""

import numpy as np
from scipy.optimize import OptimizeResult, brentq, minimize

from .distillation import distillation_targets
from .individual_price_optimizer import PriceOptimizerIndividual

_DEFAULTS = {
    "weights": None,
    "fixed_factors": (),
    "polish": False,
    "polish_options": None,
    "individual_options": None,
    "max_iter": 1000,
    "tol": 1e-10,
    "flat_tol": 1e-12,
}


def _settings(opt, options):
    options = dict(options or {})
    unknown = set(options) - set(_DEFAULTS)
    if unknown:
        raise ValueError(
            f"Unknown optimizer_options for method='distill': {sorted(unknown)}. "
            f"Allowed: {sorted(_DEFAULTS)}."
        )
    s = {**_DEFAULTS, **options}

    fixed = s["fixed_factors"]
    if isinstance(fixed, str):
        fixed = (fixed,)
    fixed = tuple(fixed)
    unknown = set(fixed) - set(opt.input.factor_names)
    if unknown:
        raise ValueError(
            f"fixed_factors {sorted(unknown)} are not rating factors {list(opt.input.factor_names)}."
        )
    if set(fixed) == set(opt.input.factor_names):
        raise ValueError("fixed_factors holds every rating factor; there is nothing to fit.")
    s["fixed_factors"] = fixed

    for key in ("max_iter",):
        if not isinstance(s[key], int) or isinstance(s[key], bool) or s[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    for key in ("tol", "flat_tol"):
        if not isinstance(s[key], (int, float)) or isinstance(s[key], bool) or s[key] < 0:
            raise ValueError(f"{key} must be a non-negative number.")
    for key in ("individual_options", "polish_options"):
        if s[key] is not None and not isinstance(s[key], dict):
            raise TypeError(f"{key} must be None or a dict.")
    s["polish"] = bool(s["polish"])
    return s


def _param_slices(opt):
    for factor in opt.input.factor_names:
        start = opt.input.param_offsets[factor]
        yield factor, slice(start, start + len(opt.input.category_orders[factor]))


def _backfit(opt, log_target, weights, free, beta, log_lo, log_hi, max_iter, tol):
    """Block coordinate descent on ``sum w (log_target - log eff)^2``.

    Each free table's update is closed-form and separable by category (the weighted
    mean of what the other tables leave unexplained), and clipping it to the box is
    exact, so every sweep lowers the loss. Fixed tables and default rows enter as an
    offset. Returns ``(beta, sweeps, converged)``; ``beta`` is modified in place.
    """
    inp = opt.input
    slices = dict(_param_slices(opt))
    offset = np.zeros(log_target.shape[0])
    contrib, matched, safe_idx = {}, {}, {}
    for factor in inp.factor_names:
        idx = inp.row_category_indices[factor]
        sl = slices[factor]
        if factor in free:
            m = idx >= 0
            matched[factor] = m
            safe_idx[factor] = np.where(m, idx, 0)
            if not m.all():
                offset += np.where(m, 0.0, np.log(inp.default_contrib[factor]))
            contrib[factor] = np.where(m, beta[sl][safe_idx[factor]], 0.0)
        else:
            offset += np.log(opt._factor_contribution(factor, np.exp(beta[sl])))

    total = offset + sum(contrib.values())
    for sweep in range(1, max_iter + 1):
        change = 0.0
        for factor in free:
            sl = slices[factor]
            m = matched[factor]
            n_cats = sl.stop - sl.start
            partial = total - contrib[factor]
            resid = log_target - partial
            cats = inp.row_category_indices[factor][m]
            num = np.bincount(cats, (weights * resid)[m], minlength=n_cats)
            den = np.bincount(cats, weights[m], minlength=n_cats)
            old = beta[sl].copy()
            new = np.where(den > 0, num / np.where(den > 0, den, 1.0), old)
            new = np.clip(new, log_lo[sl], log_hi[sl])
            change = max(change, float(np.max(np.abs(new - old))))
            beta[sl] = new
            contrib[factor] = np.where(m, new[safe_idx[factor]], 0.0)
            total = partial + contrib[factor]
        if change < tol:
            return beta, sweep, True
    return beta, max_iter, False


def _weighted_loss(opt, x, log_target, weights):
    resid = log_target - np.log(opt._effective_multiplier(x))
    return float(np.sum(weights * resid ** 2))


def _spread_level(opt, beta, free, weights, log_lo, log_hi):
    """Move the overall level so each free table carries an equal share.

    The tables have no intercept, so a constant can sit in any of them; where the
    fit happened to put it is arbitrary and can push one table into its bounds.
    Returns the re-spread ``beta`` (caller keeps it only if the loss does not rise:
    rows on a table default do not receive that table's share, so a re-spread is
    not always free).
    """
    out = beta.copy()
    slices = dict(_param_slices(opt))
    means = {}
    for factor in free:
        idx = opt.input.row_category_indices[factor]
        m = (idx >= 0) & (weights > 0)
        means[factor] = (
            float(np.average(beta[slices[factor]][idx[m]], weights=weights[m])) if m.any() else 0.0
        )
    share = sum(means.values()) / len(free)
    for factor in free:
        sl = slices[factor]
        out[sl] = np.clip(beta[sl] - means[factor] + share, log_lo[sl], log_hi[sl])
    return out


def _calibrate_level(opt, x, free_mask, lo, hi, target):
    """Scale every free value by ``s ** (1 / n_free_tables)``, clipped to its bounds,
    with ``s`` chosen so the book hits ``target``. Returns
    ``(x, s, success, message)``; an unreachable target returns the nearer end."""
    n_free = len({f for f, sl in _param_slices(opt) if free_mask[sl].all()})
    xf, lof, hif = x[free_mask], lo[free_mask], hi[free_mask]

    def at(log_s):
        out = x.copy()
        out[free_mask] = np.clip(xf * np.exp(log_s / n_free), lof, hif)
        return out

    def gap(log_s):
        return opt._constraint_value(at(log_s)) - target

    lo_s = n_free * np.log(np.min(lof / xf))
    hi_s = n_free * np.log(np.max(hif / xf))
    g_lo, g_hi = gap(lo_s), gap(hi_s)
    if g_lo == 0 or g_hi == 0:
        log_s = lo_s if g_lo == 0 else hi_s
        return at(log_s), float(np.exp(log_s)), True, "Level calibrated to the target constraint."
    if np.sign(g_lo) == np.sign(g_hi):
        log_s = lo_s if abs(g_lo) <= abs(g_hi) else hi_s
        reach = sorted((g_lo + target, g_hi + target))
        message = (
            f"target_constraint {target} is outside the range the distilled tables can "
            f"reach within bounds: [{reach[0]:.6g}, {reach[1]:.6g}]; returned the nearer end."
        )
        return at(log_s), float(np.exp(log_s)), False, message
    log_s = brentq(gap, lo_s, hi_s, xtol=1e-12)
    return at(log_s), float(np.exp(log_s)), True, "Level calibrated to the target constraint."


def _average_objective(opt, x):
    eff = opt._effective_multiplier(x)
    return float(np.average(
        opt._interp_at_eff(opt.input.objective_array, eff), weights=opt.input.sample_weights
    ))


def run_distill(opt, target_constraint, flat_bounds, options):
    """Return ``(result, diagnostics)`` for ``PriceOptimizerRatingFactor.optimize``.

    ``result`` is a ``scipy.optimize.OptimizeResult`` (SLSQP's own when polishing),
    so the caller's output and summary code is shared with the scipy methods.
    """
    s = _settings(opt, options)
    inp = opt.input
    lo = np.array([b[0] for b in flat_bounds], dtype=float)
    hi = np.array([b[1] for b in flat_bounds], dtype=float)
    if np.any(lo <= 0) or np.any(hi < lo):
        raise ValueError("method='distill' needs bounds with 0 < lo <= hi for every factor.")

    free = tuple(f for f in inp.factor_names if f not in s["fixed_factors"])
    free_mask = np.zeros(inp.param_total, dtype=bool)
    for factor, sl in _param_slices(opt):
        if factor in free:
            free_mask[sl] = True
    if np.any(inp.initial_flat <= 0):
        raise ValueError("method='distill' needs every initial multiplier to be positive.")

    # 1. Individual optimum on the same grid and target.
    individual = PriceOptimizerIndividual(
        adjustment_factors=inp.adjustment_factors,
        objective_array=inp.objective_array,
        constraint_array=inp.constraint_array,
        sample_weights=inp.sample_weights,
    )
    try:
        ind = individual.optimize(target_constraint, save_to_log=False, **(s["individual_options"] or {}))
    except ValueError as exc:
        raise ValueError(
            f"method='distill': the individual optimisation could not reach target "
            f"{target_constraint} ({exc}) On a coarse grid the reachable constraint moves in "
            f"steps; loosen it with optimizer_options={{'individual_options': {{'tol': ...}}}} "
            f"(level calibration still hits the target exactly) or widen 'lagrangian_lambda'."
        ) from exc
    targets = distillation_targets(
        inp.adjustment_factors, inp.objective_array, ind["optimal_multipliers"],
        sample_weights=inp.sample_weights, weights=s["weights"], flat_tol=s["flat_tol"],
    )
    log_target = targets["log_multiplier"].to_numpy()
    weights = targets["weight"].to_numpy()
    if not np.any(weights > 0):
        raise ValueError(
            "No row has a preferred multiplier (every row is flat or has zero weight); "
            "there is nothing to distil."
        )

    # 2. Fit the free tables on the log scale; fixed tables stay bit-identical.
    log_lo, log_hi = np.log(lo), np.log(hi)
    beta = np.log(inp.initial_flat)
    beta[free_mask] = np.clip(beta[free_mask], log_lo[free_mask], log_hi[free_mask])
    beta, sweeps, converged = _backfit(
        opt, log_target, weights, free, beta, log_lo, log_hi, s["max_iter"], s["tol"],
    )

    def to_x(b):
        x = inp.initial_flat.copy()
        x[free_mask] = np.exp(b[free_mask])
        return x

    x_fit = to_x(beta)
    loss = _weighted_loss(opt, x_fit, log_target, weights)
    spread = to_x(_spread_level(opt, beta, free, weights, log_lo, log_hi))
    if _weighted_loss(opt, spread, log_target, weights) <= loss + 1e-12 * max(1.0, loss):
        x_fit = spread
        loss = _weighted_loss(opt, x_fit, log_target, weights)
    mean_t = np.average(log_target, weights=weights)
    total_ss = float(np.sum(weights * (log_target - mean_t) ** 2))
    fit_r2 = 1.0 - loss / total_ss if total_ss > 0 else np.nan

    # 3. One scalar so the book hits the target constraint.
    x_cal, level, cal_ok, cal_message = _calibrate_level(
        opt, x_fit, free_mask, lo, hi, float(target_constraint),
    )
    messages = [cal_message]
    if not converged:
        messages.append(f"The table fit stopped after max_iter={s['max_iter']} sweeps before reaching tol.")

    # 4. Optional SLSQP polish from the distilled point; fixed tables stay fixed.
    if s["polish"]:
        polish_bounds = [
            (float(v), float(v)) if not free_mask[i] else flat_bounds[i]
            for i, v in enumerate(inp.initial_flat)
        ]
        result = minimize(
            opt._objective_fn,
            x0=x_cal,
            method="SLSQP",
            bounds=polish_bounds,
            constraints=[{"type": "eq", "fun": lambda x: opt._constraint_value(x) - target_constraint}],
            options=s["polish_options"] or {},
        )
        result.x[~free_mask] = inp.initial_flat[~free_mask]
    else:
        result = OptimizeResult(
            x=x_cal,
            fun=float(opt._objective_fn(x_cal)),
            success=bool(cal_ok and converged),
            status=0 if (cal_ok and converged) else 1,
            message=" ".join(messages),
            nit=sweeps,
        )

    sw = inp.sample_weights
    current_objective = _average_objective(opt, inp.initial_flat)
    individual_objective = float(ind["summary"]["objective"].iloc[0])
    final_objective = _average_objective(opt, result.x)
    uplift = individual_objective - current_objective
    diagnostics = {
        "individual_summary": ind["summary"],
        "targets": targets,
        "current_objective": current_objective,
        "current_constraint": float(opt._constraint_value(inp.initial_flat)),
        "individual_objective": individual_objective,
        "individual_constraint": float(ind["summary"]["constraint"].iloc[0]),
        "distilled_objective": _average_objective(opt, x_cal),
        "distilled_constraint": float(opt._constraint_value(x_cal)),
        "distilled_multipliers": opt._unflatten(x_cal),
        "final_objective": final_objective,
        "capture": (final_objective - current_objective) / uplift if uplift != 0 else np.nan,
        "fit_r2": fit_r2,
        "fit_iterations": sweeps,
        "fit_converged": converged,
        "level_factor": level,
        "calibration_success": cal_ok,
        "calibration_message": cal_message,
        "polished": s["polish"],
        "fixed_factors": s["fixed_factors"],
        "share_flat": float(np.average(targets["is_flat"], weights=sw)),
        "share_at_grid_edge": float(np.average(targets["at_grid_edge"], weights=sw)),
    }
    return result, diagnostics
