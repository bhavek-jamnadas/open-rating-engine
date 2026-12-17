# open-rating-engine

An insurance/banking rating engine for Python. You describe a pricing algorithm as a set of
typed layers; the engine builds a dependency graph (DAG) from them and scores policies through
it. It also ships price optimisers that run on top of a pipeline.

A pipeline is an MLflow `PythonModel`, so you log, version, load and serve it with standard
MLflow tooling.

## Install

```bash
pip install open-rating-engine          # core: pipeline, layers, optimisers
pip install "open-rating-engine[all]"   # plus every optional extra
```

| Extra | Adds | Needed for |
|---|---|---|
| `h2o` | `h2o`, `jpype1` | `H2OScoringParameter` (H2O MOJO scoring) |
| `onnx` | `onnxruntime` | `OnnxScoring` |
| `viz` | `plotly`, `networkx` | `PyfuncPricingPipeline.plot_dag()` |
| `notebook` | `ipywidgets` | optimiser progress bars in Jupyter |

Optional dependencies are imported lazily, so `import open_rating_engine` works on a core-only
install.

## Imports

The headline names (the pipeline, every layer class, the layer exceptions and `apply_aging`) are
available from the top-level package. Everything else lives in its subpackage:

```python
from open_rating_engine import PyfuncPricingPipeline, RatingTablesLayer, apply_aging
from open_rating_engine.optimization import PriceOptimizerRatingFactor
from open_rating_engine.rating_engine.binning import thermometer_column_names
```

Package `__init__` modules load their names on first use, so `import open_rating_engine` is
near-instant. You pay for mlflow only when you touch the pipeline or a layer. Each module's
`__all__` defines its public API.

## Rating engine

`PyfuncPricingPipeline` (`open_rating_engine.rating_engine.pricing_pipeline`):

- `add_parameter()` / `remove_parameter()` register and remove layers.
- Layers are topologically sorted, and cycles are reported. Independent column calculations run
  in parallel waves. Structural layers (joins, drops, renames, aggregations) run in sequence so
  that tables stay consistent.
- `predict(context, model_input)` is the MLflow-compatible scoring entry point.
- `load_context(context)` expects every artifact in `context.artifacts` to be a local file
  path. The engine fetches nothing remote, so download artifacts from blob storage or a model
  registry before building the context.
- `profile_predict()` returns how long each layer took. `plot_dag()` draws the graph.

Pipeline state is a dict of named DataFrames. Each layer declares what it reads (`depends_on`)
and what it writes, and the pipeline builds the DAG from those declarations.

Layer types (`open_rating_engine.rating_engine.pricing_layers`), all extending `BasePricingLayer`:

| Layer | Purpose |
|---|---|
| `SourceColumn` | Declares an input column supplied in the scoring payload |
| `ColumnCalculation` | Computes a new column from an expression string (restricted builtins) or a callable |
| `TableTransform` | Creates or replaces a table with a callable |
| `TableAggregation` | Group-by with named aggregations, e.g. `{"total": ("cost", "sum")}` |
| `TableJoin` | Merges two tables; the key names can differ on each side |
| `RenameColumns` / `DropColumns` | Column-level changes |
| `TableDrop` | Removes an intermediate table from the pipeline state |
| `RatingTablesLayer` | Looks up rating factors from several tables and multiplies them together |
| `GlmScoring` | Scores a GLM or other additive model in closed form, with no JVM |
| `H2OScoringParameter` | Scores an H2O MOJO model (regression / binomial / multinomial) |
| `OnnxScoring` | Scores an ONNX model, optionally from formula columns (`derived`) computed from the raw data |
| `CustomLayer` | Runs any callable that doesn't fit a typed layer |

`open_rating_engine.rating_engine.binning` holds the thermometer (cumulative) encoding. Training
and scoring both use it, so they produce identical columns.

## Price optimisation

`open_rating_engine.optimization`:

| Optimiser | Decision |
|---|---|
| `PriceOptimizerIndividual` | A multiplier for each policy, for a single period |
| `PriceOptimizerRatingFactor` | A multiplier for each rating-factor level, for a single period |
| `PriceOptimizerIndividualMultiPeriod` | A lifetime multiplier for each policy, chosen against multi-period NPV |
| `PriceOptimizerRatingFactorMultiPeriod` | A rating-factor overlay, chosen by forward-simulating the horizon |

Helpers: `simulate_adjustment_grid`, `make_demand_emulation`, `make_log_multiplier_penalty` and
`make_log_multiplier_regularizer`.

`PriceOptimizerRatingFactor.optimize(method="distill")` gets rating factors from the individual
optimum: it runs `PriceOptimizerIndividual` on the same grid and target, fits the rating tables
to the per-policy multipliers on the log scale, and rescales them to hit the target. Pass
`optimizer_options={"polish": True}` to finish with SLSQP from that point. The deployed factors
are still derived from the demand model. The design is in
[docs/design/distilled_rating_factor_pragmatic.md](docs/design/distilled_rating_factor_pragmatic.md).

Distillation helpers, for fitting any structure (rating tables, a GLM, a GAM) to an individual
optimum: `distillation_targets` (fitting target and weights, with flat rows dropped),
`evaluate_overlay` (score any per-policy overlay against the grid) and `calibrate_overlay_level`
(the scalar that makes an overlay hit a target).

Multi-period optimisers age the book each period with
`open_rating_engine.data_processing.data_aging.apply_aging`. To optimise a new-business batch on
its own, pass `data_rn=None` and `scored_data_rn=None`: the batch runs off over the horizon, aged
with `aging_rules_rn`. To optimise a renewal book on its own, pass `data_nb=None` and
`scored_data_nb=None` instead: every policy is a renewal from the first period, so an ENBP ceiling
covers that period too. Either is runoff only.

`simulate_horizon` runs the same forward simulation with no overlay and no solve: the book over
`n_periods` years at the prices the pipeline charges today. It takes the multi-period
optimisers' book, ageing and new-business arguments plus a `target_table`, and returns one
`{table: DataFrame}` per year with every scored table kept. On the target table each row carries
`__period`, `__cohort` (`nb` in the year a policy is written, `rn` after), `__policy_id`,
`__book` (the book it started in) and `__survival` (the share of its starting weight still in
force). At today's overlay its years equal the optimisers' do-nothing `baseline()`, because both
run one loop. `horizon_summary` reduces the stacked target tables to conversion, volume, book
make-up and, given a profit column, discounted NPV per year.

## Development

```bash
pip install -e ".[all,test]"
pytest
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
