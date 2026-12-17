"""``simulate_horizon``: the optimizers' forward loop with no overlay and no solve.

The keystone is equivalence: at today's overlay it reproduces the multi-period
rating-factor optimizer's do-nothing ``baseline()`` exactly, in every book layout the
optimizers take, because both run the one loop (``_forward_periods``).
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")

from open_rating_engine.optimization import horizon_summary, simulate_horizon
from open_rating_engine.optimization.multi_period_rating_factor_price_optimizer import (
    PriceOptimizerRatingFactorMultiPeriod,
)

sys.path.insert(0, os.path.dirname(__file__))
from test_multi_period_forward_sim import (  # noqa: E402
    _ALL_BANDS,
    _MP_COLS,
    _build_pipeline,
    _collision_pipeline,
    _src,
)

_AGE_AND_PREMIUM = {
    "risk.driver_youngest_age": _src("risk", "driver_youngest_age", "df['driver_youngest_age'] + 1"),
    "risk.previous_gwp": _src("risk", "previous_gwp", "df['gwp']"),
}


def _risk(ages, premiums, costs, previous):
    return {"risk": pd.DataFrame({
        "driver_youngest_age": ages, "base_premium": premiums,
        "technical_cost": costs, "previous_gwp": previous,
    })}


def _books():
    nb = _risk([24, 30], [450.0, 480.0], [280.0, 290.0], [440.0, 470.0])
    rn = _risk([34, 44, 58], [520.0, 600.0, 640.0], [310.0, 330.0, 360.0], [500.0, 580.0, 700.0])
    return nb, rn


def _case(name):
    """``(pipeline, kwargs)`` for one book layout; kwargs are shared by both entry points."""
    nb, rn = _books()
    common = dict(n_periods=4, aging_rules_rn=_AGE_AND_PREMIUM)
    if name == "both":
        return _build_pipeline(_ALL_BANDS, derive_bands=True), dict(data_nb=nb, data_rn=rn, **common)
    if name == "renewals_only":
        return _build_pipeline(_ALL_BANDS, derive_bands=True), dict(data_nb=None, data_rn=rn, **common)
    if name == "new_business_only":
        return _build_pipeline(_ALL_BANDS, derive_bands=True), dict(data_nb=nb, data_rn=None, **common)
    if name == "going_concern":
        return _build_pipeline(_ALL_BANDS, derive_bands=True), dict(
            data_nb=nb, data_rn=rn, new_business_mode="going_concern", nb_growth_rate=0.1, **common
        )
    if name == "going_concern_rekeyed":
        nb = {
            "policy": pd.DataFrame({"policy_number": ["P1"], "transaction_type": pd.Series(["NB"], dtype=object)}),
            "risk": pd.DataFrame({
                "policy_number": ["P1"], "driver_youngest_age": [25],
                "base_premium": [500.0], "technical_cost": [300.0], "previous_gwp": [490.0],
            }),
        }
        rn = {
            "policy": pd.DataFrame({"policy_number": ["Q1", "Q2"], "transaction_type": pd.Series(["RN", "RN"], dtype=object)}),
            "risk": pd.DataFrame({
                "policy_number": ["Q1", "Q2"], "driver_youngest_age": [40, 50],
                "base_premium": [550.0, 620.0], "technical_cost": [320.0, 350.0], "previous_gwp": [530.0, 600.0],
            }),
        }
        return _collision_pipeline(), dict(
            data_nb=nb, data_rn=rn, n_periods=3, new_business_mode="going_concern",
            aging_rules_rn={
                **_AGE_AND_PREMIUM,
                "policy.transaction_type": _src("policy", "transaction_type", "'RN'"),
            },
            id_columns={"policy_number": [("policy", "policy_number"), ("risk", "policy_number")]},
        )
    raise AssertionError(name)


def _optimizer(pipe, kw, discount_rate=0.0):
    scored = lambda book: None if book is None else pipe.predict(book)  # noqa: E731
    return PriceOptimizerRatingFactorMultiPeriod.from_pipeline(
        pipeline=pipe, layer_name="demand_multiplier",
        scored_data_nb=scored(kw["data_nb"]), scored_data_rn=scored(kw["data_rn"]),
        discount_rate=discount_rate, **kw, **_MP_COLS,
    )


def _simulate(pipe, kw, **extra):
    return simulate_horizon(
        pipe, target_table="risk",
        sample_weight_col="sample_weights", conversion_col="conversion_rate", **kw, **extra,
    )


def _stacked(years, table="risk"):
    return pd.concat([y[table] for y in years], ignore_index=True)


_LAYOUTS = ["both", "renewals_only", "new_business_only", "going_concern", "going_concern_rekeyed"]


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_matches_the_optimizers_do_nothing_baseline(layout):
    pipe, kw = _case(layout)
    base = _optimizer(pipe, kw).baseline()["output_dataframe"]
    sim = _stacked(_simulate(pipe, kw))

    shared = [c for c in base.columns if c != "expected_npv"]
    assert set(shared) <= set(sim.columns)
    pd.testing.assert_frame_equal(sim[shared], base[shared], check_dtype=False)


def test_does_not_change_the_pipeline():
    pipe, kw = _case("both")
    before = pipe.predict(kw["data_rn"])["risk"]
    _simulate(pipe, kw)
    pd.testing.assert_frame_equal(pipe.predict(kw["data_rn"])["risk"], before)


def test_keeps_every_table_and_labels_the_birth_book():
    pipe, kw = _case("going_concern_rekeyed")
    years = _simulate(pipe, kw)
    assert len(years) == 3
    for t, year in enumerate(years):
        assert {"policy", "risk", "policy_agg_tt"} <= set(year)
        assert all((df["__period"] == t).all() for df in year.values())
        # An aggregate output is not an input table, so it has no rows to label.
        assert "__book" not in year["policy_agg_tt"].columns

    # Year 3 of going concern: this year's intake, last year's intake (now renewing), the
    # first year's intake, then the two policies that were in force to begin with.
    last = years[2]
    assert list(last["risk"]["__book"]) == ["nb", "nb", "nb", "rn", "rn"]
    assert list(last["risk"]["__cohort"]) == ["nb", "rn", "rn", "rn", "rn"]
    assert list(last["policy"]["__book"]) == ["nb", "nb", "nb", "rn", "rn"]


def test_keep_tables_always_keeps_the_target():
    pipe, kw = _case("going_concern_rekeyed")
    years = _simulate(pipe, kw, keep_tables=["policy"])
    assert all(set(y) == {"policy", "risk"} for y in years)


def test_survival_is_the_product_of_earlier_conversions():
    pipe, kw = _case("both")
    years = _simulate(pipe, kw)
    assert (years[0]["risk"]["__survival"] == 1.0).all()
    expected = np.ones(len(years[0]["risk"]))
    for t in range(1, len(years)):
        expected = expected * years[t - 1]["risk"]["conversion_rate"].to_numpy()
        np.testing.assert_allclose(years[t]["risk"]["__survival"].to_numpy(), expected)
        assert (years[t]["risk"]["__policy_id"].to_numpy() == years[0]["risk"]["__policy_id"].to_numpy()).all()


def test_survival_starts_at_one_for_each_intake_and_ignores_growth():
    pipe, kw = _case("going_concern")
    years = _simulate(pipe, kw)
    for year in years:
        risk = year["risk"]
        fresh = risk["__cohort"] == "nb"
        assert (risk.loc[fresh, "__survival"] == 1.0).all()
        assert (risk.loc[~fresh, "__survival"].between(0.0, 1.0)).all()
    # Growth scales the intake's weight, not its survival.
    assert years[2]["risk"].loc[years[2]["risk"]["__cohort"] == "nb", "sample_weights"].iloc[0] == pytest.approx(1.1 ** 2)


@pytest.mark.parametrize("layout", ["both", "going_concern"])
def test_summary_matches_the_optimizers_per_period_summary(layout):
    pipe, kw = _case(layout)
    opt = _optimizer(pipe, kw, discount_rate=0.07)
    base = opt.baseline()["per_period_summary"]
    ours = horizon_summary(
        _stacked(_simulate(pipe, kw)), sample_weight_col="sample_weights",
        conversion_col="conversion_rate", profit_col="expected_profit",
        discount_rate=0.07, timing_offset=0.5,
    )
    pd.testing.assert_frame_equal(ours, base[list(ours.columns)], rtol=1e-12)


def test_summary_without_profit_has_no_npv():
    pipe, kw = _case("both")
    out = horizon_summary(_stacked(_simulate(pipe, kw)))
    assert "npv" not in out.columns
    assert list(out["period"]) == [0, 1, 2, 3]


def test_refuses_an_unknown_target_table():
    pipe, kw = _case("both")
    with pytest.raises(ValueError, match="target_table 'policy'"):
        simulate_horizon(pipe, target_table="policy", **kw)


def test_refuses_a_book_without_the_conversion_column():
    pipe, kw = _case("both")
    with pytest.raises(ValueError, match="no column 'take_up'"):
        _simulate_kw = dict(kw)
        simulate_horizon(pipe, target_table="risk", conversion_col="take_up", **_simulate_kw)
