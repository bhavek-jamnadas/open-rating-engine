"""Simulate a book over several years at the prices a pipeline charges today.

:func:`simulate_horizon` runs the multi-period optimizers' own forward loop
(:class:`._horizon_engine._MultiPeriodHorizonEngine`) with no overlay and no solve: the
same two-basket ageing, the same feedback rules (``previous_gwp ← gwp`` carries the
premium charged last year), the same survivorship (a carried row's weight is last
year's weight × conversion), the same going-concern intake, growth and id re-keying. So
its years are, by construction, the optimizers' do-nothing baseline.

Unlike the optimizers it keeps every scored table of every year, not the target table
only, and it labels where each row came from:

- every table: ``__period`` (0 = the first year scored);
- the target table: ``__cohort`` (``"nb"`` in the year a policy is written, ``"rn"``
  after), ``__policy_id`` (stable from birth), ``__book`` (the basket it was born in,
  which never changes) and ``__survival`` (its weight over its weight at birth: the share
  still in force);
- every other table: ``__book``, where ``predict`` kept the table's rows one-to-one with
  its input (an aggregate table has no such rows, so it has no label).

The book is scored as it is given in the first year. A caller that wants a book of last
year's policies priced as this year's renewals ages it once itself first.
"""
import numpy as np

from ._horizon_engine import (
    _BOOK_COL,
    _COHORT_COL,
    _MultiPeriodHorizonEngine,
    _PERIOD_COL,
    _POLICY_ID_COL,
    _SURVIVAL_COL,
    horizon_summary,
)

__all__ = ["simulate_horizon", "horizon_summary"]


class _HorizonSimulation(_MultiPeriodHorizonEngine):
    """The engine with a pipeline and a target table, and no decision space."""

    def __init__(self, pipeline, target_table, **kwargs):
        super().__init__(**kwargs)
        if target_table not in self.input.data_nb and target_table not in self.input.data_rn:
            raise ValueError(
                f"target_table {target_table!r} is not a table of the books "
                f"{sorted({*self.input.data_nb, *self.input.data_rn})}."
            )
        self.pipeline = pipeline
        self._layer_meta = {"target_table": target_table}


def simulate_horizon(
    pipeline,
    *,
    data_nb,
    data_rn,
    n_periods,
    aging_rules_rn,
    target_table,
    aging_rules_nb=None,
    new_business_mode="runoff",
    nb_growth_rate=0.0,
    sample_weight_col="sample_weights",
    conversion_col="conversion_rate",
    id_columns=None,
    keep_tables=None,
):
    """Score ``n_periods`` years of the book; return one ``{table: DataFrame}`` per year.

    The arguments mean what they mean to the multi-period optimizers' ``from_pipeline``:
    ``data_nb`` / ``data_rn`` are the unscored books (either may be ``None`` in runoff),
    ``aging_rules_*`` SourceColumn-style layer configs, ``target_table`` the table whose
    rows are policies, carrying ``conversion_col`` (after scoring) and
    ``sample_weight_col`` (1.0 where absent). ``pipeline`` is used as it is and not
    changed; its context must already be loaded.

    ``keep_tables`` limits the tables returned (the target table is always kept).
    """
    sim = _HorizonSimulation(
        pipeline,
        target_table,
        data_nb=data_nb,
        data_rn=data_rn,
        n_periods=n_periods,
        aging_rules_rn=aging_rules_rn,
        aging_rules_nb=aging_rules_nb,
        new_business_mode=new_business_mode,
        nb_growth_rate=nb_growth_rate,
        sample_weight_col=sample_weight_col,
        conversion_col=conversion_col,
        id_columns=id_columns,
    )
    keep = None if keep_tables is None else {*keep_tables, target_table}
    labels = sim._book_labels()
    birth_weight = np.empty(0, dtype=float)

    years = []
    for t, scored in sim._forward_periods(pipeline):
        if target_table not in scored or conversion_col not in scored[target_table].columns:
            raise ValueError(
                f"The scored book has no column {conversion_col!r} on table {target_table!r}, "
                "which the simulation needs to carry each policy into the next year."
            )
        year = {}
        for table, df in scored.items():
            if keep is not None and table not in keep:
                continue
            out = df.copy()  # the loop reads `scored` again for the next year
            out[_PERIOD_COL] = t
            book = labels[t].get(table)
            if book is not None and len(book) == len(out):
                out[_BOOK_COL] = book
            year[table] = out

        target = year[target_table]
        ids = target[_POLICY_ID_COL].to_numpy(dtype=np.int64)
        weight = target[sample_weight_col].to_numpy(dtype=float)
        newborn = (
            np.ones(len(target), dtype=bool) if t == 0
            else (target[_COHORT_COL] == "nb").to_numpy()
        )
        if len(ids) and ids.max() >= len(birth_weight):
            birth_weight = np.concatenate(
                [birth_weight, np.full(ids.max() + 1 - len(birth_weight), np.nan)]
            )
        birth_weight[ids[newborn]] = weight[newborn]
        born = birth_weight[ids]
        survival = np.divide(weight, born, out=np.full(len(weight), np.nan), where=born > 0)
        survival[newborn] = 1.0
        target[_SURVIVAL_COL] = survival
        years.append(year)
    return years
