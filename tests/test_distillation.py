"""Tests for distillation: ``method="distill"`` on ``PriceOptimizerRatingFactor`` and
the public helpers in ``open_rating_engine.optimization.distillation``.

Design: ``docs/design/distilled_rating_factor_pragmatic.md``. All offline: the grids
are built by hand so the individual optimum is known exactly. Each row's objective
peaks at a chosen grid multiplier, and the target constraint is the one those
multipliers produce, so the inner individual optimisation lands on them at λ = 0.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")  # the optimizer JIT-compiles its interpolator

from open_rating_engine import RatingTablesLayer
from open_rating_engine.optimization.distillation import (
    calibrate_overlay_level,
    distillation_targets,
    evaluate_overlay,
)
from open_rating_engine.optimization.rating_factor_price_optimizer import (
    PriceOptimizerRatingFactor,
)

GRID = np.round(np.arange(0.80, 1.3001, 0.01), 2)
TRUE_AGE = {"a": 0.90, "b": 1.00, "c": 1.10}
TRUE_TEN = {"x": 1.00, "y": 1.10}


def _book(n=600, seed=0, flat_rows=0, default_rows=0):
    """Two factors (age a/b/c x tenure x/y). Rows' best multiplier is the product of
    ``TRUE_AGE`` and ``TRUE_TEN``. ``flat_rows`` extra rows (age 'a') have an objective
    and a conversion that do not depend on price. ``default_rows`` extra rows carry an
    age category 'z' that is not in the table (default 1.0)."""
    rng = np.random.default_rng(seed)
    age = rng.choice(list(TRUE_AGE), n).astype(object)
    ten = rng.choice(list(TRUE_TEN), n).astype(object)
    best = np.array([TRUE_AGE[a] * TRUE_TEN[t] for a, t in zip(age, ten)])
    slope = rng.uniform(3, 8, n)

    obj = -100.0 * (np.log(GRID)[None, :] - np.log(best)[:, None]) ** 2
    con = 1.0 / (1.0 + np.exp(slope[:, None] * (GRID[None, :] - 1.0)))

    if default_rows:
        d_ten = rng.choice(list(TRUE_TEN), default_rows).astype(object)
        d_best = np.array([TRUE_TEN[t] for t in d_ten])
        d_slope = rng.uniform(3, 8, default_rows)
        age = np.concatenate([age, np.full(default_rows, "z", dtype=object)])
        ten = np.concatenate([ten, d_ten])
        best = np.concatenate([best, d_best])
        obj = np.vstack([obj, -100.0 * (np.log(GRID)[None, :] - np.log(d_best)[:, None]) ** 2])
        con = np.vstack([con, 1.0 / (1.0 + np.exp(d_slope[:, None] * (GRID[None, :] - 1.0)))])

    if flat_rows:
        age = np.concatenate([age, np.full(flat_rows, "a", dtype=object)])
        ten = np.concatenate([ten, np.full(flat_rows, "x", dtype=object)])
        obj = np.vstack([obj, np.full((flat_rows, GRID.size), 5.0)])
        con = np.vstack([con, np.full((flat_rows, GRID.size), 0.5)])

    kwargs = dict(
        adjustment_factors=GRID,
        objective_array=obj,
        constraint_array=con,
        rating_factors={"age": age, "ten": ten},
        initial_multipliers={"age": {k: 1.0 for k in TRUE_AGE}, "ten": {k: 1.0 for k in TRUE_TEN}},
    )
    if default_rows:
        kwargs["default_multipliers"] = {"age": 1.0}

    # The constraint at the rows' best multipliers (flat rows: any multiplier).
    n_best = best.shape[0]
    idx = np.searchsorted(GRID, np.round(best, 2))
    picked = np.concatenate([con[np.arange(n_best), idx], con[n_best:, 0]])
    return kwargs, float(picked.mean()), best


def _ratios(table):
    vals = np.array(list(table.values()))
    return vals / vals[0]


# --------------------------------------------------------------------------- #
# method="distill"
# --------------------------------------------------------------------------- #

def test_distill_recovers_known_relativities():
    kwargs, target, best = _book()
    opt = PriceOptimizerRatingFactor(**kwargs)
    res = opt.optimize(target, bounds=(0.8, 1.3), method="distill")

    eff = opt._effective_multiplier(res["result"].x)
    assert eff == pytest.approx(best, abs=1e-9)
    assert _ratios(res["optimal_multipliers"]["age"]) == pytest.approx(_ratios(TRUE_AGE))
    assert _ratios(res["optimal_multipliers"]["ten"]) == pytest.approx(_ratios(TRUE_TEN))
    d = opt.output.distill
    assert d["fit_converged"] and d["calibration_success"]
    assert d["fit_r2"] == pytest.approx(1.0)
    assert d["capture"] == pytest.approx(1.0)
    assert d["level_factor"] == pytest.approx(1.0)


def test_distill_level_is_spread_across_tables():
    kwargs, target, _ = _book()
    opt = PriceOptimizerRatingFactor(**kwargs)
    res = opt.optimize(target, bounds=(0.8, 1.3), method="distill")
    w = opt.output.distill["targets"]["weight"].to_numpy()
    means = []
    for factor in ("age", "ten"):
        idx = opt.input.row_category_indices[factor]
        logs = np.log(np.array(list(res["optimal_multipliers"][factor].values())))
        means.append(np.average(logs[idx], weights=w))
    assert means[0] == pytest.approx(means[1], abs=1e-9)


def test_flat_rows_get_zero_weight_and_do_not_move_relativities():
    kwargs, target, _ = _book(flat_rows=300)
    opt = PriceOptimizerRatingFactor(**kwargs)
    res = opt.optimize(target, bounds=(0.8, 1.3), method="distill")

    targets = opt.output.distill["targets"]
    assert targets["is_flat"].sum() == 300
    assert (targets.loc[targets["is_flat"], "weight"] == 0).all()
    assert opt.output.distill["share_flat"] == pytest.approx(300 / 900)
    # Unfiltered, 300 'a' rows pinned at the grid floor (0.80) would drag 'a' down.
    assert _ratios(res["optimal_multipliers"]["age"]) == pytest.approx(_ratios(TRUE_AGE))


def test_default_rows_inform_other_tables_only():
    kwargs, target, best = _book(default_rows=200)
    opt = PriceOptimizerRatingFactor(**kwargs)
    res = opt.optimize(target, bounds=(0.8, 1.3), method="distill")

    assert set(res["optimal_multipliers"]["age"]) == set(TRUE_AGE)  # no 'z' parameter
    eff = opt._effective_multiplier(res["result"].x)
    assert eff == pytest.approx(best, abs=1e-9)


def test_fixed_factors_are_bit_identical():
    kwargs, target, _ = _book()
    kwargs["initial_multipliers"]["ten"] = {"x": 1.0, "y": 1.0734}
    opt = PriceOptimizerRatingFactor(**kwargs)
    res = opt.optimize(
        target, bounds=(0.8, 1.3), method="distill",
        optimizer_options={"fixed_factors": ("ten",)},
    )
    assert res["optimal_multipliers"]["ten"] == {"x": 1.0, "y": 1.0734}
    assert opt.output.distill["fixed_factors"] == ("ten",)


def test_fixed_factors_stay_fixed_through_polish():
    kwargs, target, _ = _book()
    kwargs["initial_multipliers"]["ten"] = {"x": 1.0, "y": 1.0734}
    opt = PriceOptimizerRatingFactor(**kwargs)
    res = opt.optimize(
        target, bounds=(0.8, 1.3), method="distill",
        optimizer_options={"fixed_factors": ["ten"], "polish": True},
    )
    assert res["optimal_multipliers"]["ten"] == {"x": 1.0, "y": 1.0734}
    assert opt.output.distill["polished"] is True


def test_bounds_hold_after_calibration():
    kwargs, target, _ = _book()
    opt = PriceOptimizerRatingFactor(**kwargs)
    res = opt.optimize(target, bounds={"age": (0.95, 1.05), "ten": (0.97, 1.03)}, method="distill")
    for factor, (lo, hi) in {"age": (0.95, 1.05), "ten": (0.97, 1.03)}.items():
        vals = np.array(list(res["optimal_multipliers"][factor].values()))
        assert np.all(vals >= lo - 1e-12) and np.all(vals <= hi + 1e-12)


def test_calibration_hits_the_target():
    kwargs, target, _ = _book()
    opt = PriceOptimizerRatingFactor(**kwargs)
    # Age 'a' wants 0.90 but is clipped at 0.95, so the fitted tables price above
    # the individual optimum and level calibration has to pull them down.
    res = opt.optimize(target, bounds=(0.95, 1.3), method="distill")
    assert opt.output.distill["level_factor"] < 1.0
    assert opt.output.distill["distilled_constraint"] == pytest.approx(target, abs=1e-9)
    assert res["summary"]["result_success"].iloc[0]
    assert res["summary"]["constraint_gap"].iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_unreachable_target_returns_nearest_end_without_raising():
    kwargs, target, _ = _book()
    opt = PriceOptimizerRatingFactor(**kwargs)
    # Reachable for the individual optimizer (grid 0.8-1.3) but not for tables in 0.99-1.01.
    with pytest.warns(UserWarning, match="outside the range"):
        res = opt.optimize(target - 0.1, bounds=(0.99, 1.01), method="distill",
                           optimizer_options={"individual_options": {"tol": 5e-3}})
    summary = res["summary"].iloc[0]
    assert not summary["result_success"]
    assert summary["constraint_gap"] != pytest.approx(0.0, abs=1e-6)
    assert not opt.output.distill["calibration_success"]


def test_output_matches_slsqp_shape():
    kwargs, target, _ = _book()
    opt = PriceOptimizerRatingFactor(**kwargs)
    slsqp = opt.optimize(target, bounds=(0.8, 1.3), method="SLSQP", save_to_log=False)
    distill = opt.optimize(target, bounds=(0.8, 1.3), method="distill", save_to_log=False)

    assert set(distill) == set(slsqp)
    assert list(distill["summary"].columns) == list(slsqp["summary"].columns)
    assert list(distill["output_dataframe"].columns) == list(slsqp["output_dataframe"].columns)
    assert distill["summary"]["method"].iloc[0] == "distill"
    assert not hasattr(opt.output, "distill")  # save_to_log=False stores nothing


def test_efficient_frontier_with_distill():
    kwargs, target, _ = _book(n=3000)
    opt = PriceOptimizerRatingFactor(**kwargs)
    frontier = opt.calculate_efficient_frontier(
        [target - 0.01, target, target + 0.01], bounds=(0.8, 1.3), method="distill",
        optimizer_options={"individual_options": {"tol": 2e-3}},
    )
    assert len(frontier) == 3
    assert (frontier["method"] == "distill").all()
    assert frontier["constraint"].to_numpy() == pytest.approx(frontier["target_constraint"].to_numpy(), abs=1e-9)


def test_unknown_option_and_bad_fixed_factor_raise():
    kwargs, target, _ = _book()
    opt = PriceOptimizerRatingFactor(**kwargs)
    with pytest.raises(ValueError, match="Unknown optimizer_options"):
        opt.optimize(target, method="distill", optimizer_options={"lambda": 1})
    with pytest.raises(ValueError, match="not rating factors"):
        opt.optimize(target, method="distill", optimizer_options={"fixed_factors": ("nope",)})
    with pytest.raises(ValueError, match="nothing to fit"):
        opt.optimize(target, method="distill", optimizer_options={"fixed_factors": ("age", "ten")})


def test_individual_failure_message_points_at_individual_options():
    kwargs, target, _ = _book(n=30)
    opt = PriceOptimizerRatingFactor(**kwargs)
    with pytest.raises(ValueError, match="individual_options"):
        opt.optimize(target + 0.0123, method="distill",
                     optimizer_options={"individual_options": {"tol": 1e-9, "max_iter": 5}})


# --------------------------------------------------------------------------- #
# Deployment round trip
# --------------------------------------------------------------------------- #

class _StubPipeline:
    def __init__(self, layer):
        self.layers = {layer.name: layer}


def test_distill_to_layer_round_trip():
    kwargs, target, _ = _book()
    layer = RatingTablesLayer(
        name="risk.demand_multiplier",
        target_table="risk",
        output_column="demand_multiplier",
        rating_tables={
            "age": pd.DataFrame({"age": pd.Series(list(TRUE_AGE), dtype=object), "value": 1.0}),
            "ten": pd.DataFrame({"ten": pd.Series(list(TRUE_TEN), dtype=object), "value": 1.0}),
        },
        default_values={"age": 1.0, "ten": 1.0},
    )
    scored = {"risk": pd.DataFrame({
        "age": kwargs["rating_factors"]["age"], "ten": kwargs["rating_factors"]["ten"],
    })}
    opt = PriceOptimizerRatingFactor.from_pipeline(
        pipeline=_StubPipeline(layer),
        layer_name="risk.demand_multiplier",
        scored_data=scored,
        adjustment_factors=kwargs["adjustment_factors"],
        objective_array=kwargs["objective_array"],
        constraint_array=kwargs["constraint_array"],
    )
    res = opt.optimize(target, bounds=(0.8, 1.3), method="distill")
    tables = opt.to_layer().rating_tables
    for factor in ("age", "ten"):
        deployed = dict(zip(tables[factor][factor], tables[factor]["value"]))
        assert deployed == pytest.approx(res["optimal_multipliers"][factor])


# --------------------------------------------------------------------------- #
# x0 on the scipy methods
# --------------------------------------------------------------------------- #

def test_x0_none_matches_explicit_initial_point():
    kwargs, target, _ = _book(n=200)
    opt = PriceOptimizerRatingFactor(**kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        default = opt.optimize(target, bounds=(0.8, 1.3), method="SLSQP", save_to_log=False)
        explicit = opt.optimize(target, bounds=(0.8, 1.3), method="SLSQP", save_to_log=False,
                                x0=opt.input.initial_flat.copy())
    assert np.array_equal(default["result"].x, explicit["result"].x)


def test_x0_validation():
    kwargs, target, _ = _book(n=50)
    opt = PriceOptimizerRatingFactor(**kwargs)
    with pytest.raises(ValueError, match="length 5"):
        opt.optimize(target, x0=np.ones(3))
    with pytest.raises(ValueError, match="not used by method='distill'"):
        opt.optimize(target, method="distill", x0=np.ones(5))


# --------------------------------------------------------------------------- #
# Public helpers
# --------------------------------------------------------------------------- #

def test_distillation_targets_flags_flat_and_edge_rows():
    af = np.array([0.9, 1.0, 1.1])
    obj = np.array([[1.0, 2.0, 1.5], [3.0, 3.0, 3.0], [1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    t = distillation_targets(af, obj, [1.0, 0.9, 1.1, 0.9], weights=[2.0, 1.0, 1.0, 1.0])
    assert t["is_flat"].tolist() == [False, True, False, True]
    assert t["weight"].tolist() == [2.0, 0.0, 1.0, 0.0]
    assert t["at_grid_edge"].tolist() == [False, False, True, False]
    assert t["log_multiplier"].to_numpy() == pytest.approx(np.log([1.0, 0.9, 1.1, 0.9]))


def test_evaluate_overlay_reproduces_the_optimizer():
    kwargs, target, _ = _book(n=300)
    opt = PriceOptimizerRatingFactor(**kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = opt.optimize(target, bounds=(0.8, 1.3), method="SLSQP", save_to_log=False)
    eff = res["output_dataframe"]["effective_multiplier"].to_numpy()
    summary = evaluate_overlay(GRID, kwargs["objective_array"], kwargs["constraint_array"], eff,
                               target_constraint=target)
    assert summary["objective"].iloc[0] == res["summary"]["objective"].iloc[0]
    assert summary["constraint"].iloc[0] == res["summary"]["constraint"].iloc[0]
    assert summary["target_constraint"].iloc[0] == target
    assert summary["share_outside_grid"].iloc[0] == 0.0


def test_evaluate_overlay_reports_rows_outside_the_grid():
    af = np.array([0.9, 1.0, 1.1])
    obj = np.ones((4, 3))
    con = np.ones((4, 3))
    summary = evaluate_overlay(af, obj, con, [0.85, 1.0, 1.05, 1.2], sample_weights=[1, 1, 1, 2],
                               reporting_arrays={"gwp": obj * 2})
    assert summary["share_outside_grid"].iloc[0] == pytest.approx(3 / 5)
    assert summary["gwp"].iloc[0] == pytest.approx(2.0)
    assert np.isnan(summary["target_constraint"].iloc[0])


def test_calibrate_overlay_level_hits_target_and_rejects_unreachable():
    kwargs, target, best = _book(n=400)
    con = kwargs["constraint_array"]
    s = calibrate_overlay_level(GRID, con, best * 1.05, target)
    assert s == pytest.approx(1 / 1.05, rel=1e-6)
    hit = evaluate_overlay(GRID, kwargs["objective_array"], con, best * 1.05 * s)
    assert hit["constraint"].iloc[0] == pytest.approx(target, abs=1e-9)
    with pytest.raises(ValueError, match="outside the range"):
        calibrate_overlay_level(GRID, con, best, 0.999)
