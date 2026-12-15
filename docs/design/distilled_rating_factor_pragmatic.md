# Distilled rating structures: a practical build

This is the build plan for getting distillation into production. [distilled_rating_factor_optimizer.md](distilled_rating_factor_optimizer.md) is the background research. Where the two differ, this document wins. It deliberately leaves out the research document's new methods (curvature weights, Newton refinement, censored targets, GBM discovery). See [What is left out](#what-is-left-out-and-when-to-revisit).

## The process in one paragraph

Run the existing individual optimizer on the same adjustment grid and target constraint. This gives each row its best multiplier. Fit an explainable structure to those multipliers. Then rescale its overall level so the portfolio hits the target constraint, score it against the same grid to compare it with today's methods, and deploy it.

There are two routes, and they share the first and last steps:

- **Route A: rating tables.** The structure is the existing demand layer's rating tables, with one relativity per table row. It is built in open-rating-engine as `method="distill"` on `PriceOptimizerRatingFactor` and deployed through `to_layer`, exactly like today's rating-factor optimizer.
- **Route B: a GLM or GAM.** The structure is a model on the approved rating variables, including numeric ones (binned, raw or spline). It is built in asterisk-core by sending the individual run's multipliers to the existing modelling module, fitting there, and importing the approved model as an `OnnxScoring` layer.

Route A comes first. It is small, it needs no new infrastructure, and its benchmark shows how much of the individual uplift a fitted structure keeps. Route B adds flexibility (numeric variables, new bands, smooth curves) but almost no new fitting or scoring code, because asterisk-core already fits, approves and deploys GLMs and GAMs.

## Shared helpers (open-rating-engine)

Both routes need the same two things from the individual run: a clean fitting target, and a way to score any candidate overlay against the grid. These become two small public functions in a new `optimization/distillation.py`. Route A calls them internally. Route B calls them from asterisk-core.

```python
targets = distillation_targets(
    adjustment_factors, objective_array, optimal_multipliers,
    sample_weights=None, weights=None,
)
# -> DataFrame, one row per grid row:
#    multiplier, log_multiplier, weight (0 for flat rows), is_flat, at_grid_edge

summary = evaluate_overlay(
    adjustment_factors, objective_array, constraint_array, multipliers,
    sample_weights=None, reporting_arrays=None, target_constraint=None,
)
# -> one-row DataFrame with the same columns as an optimizer summary
#    (constraint, objective, price_multiplier, reporting columns), plus the
#    share of rows outside the grid range

level = calibrate_overlay_level(
    adjustment_factors, constraint_array, multipliers, target_constraint,
    sample_weights=None,
)
# -> scalar s such that multipliers * s hits target_constraint
```

**Why `evaluate_overlay` is the key piece.** The grid already holds every row's profit and conversion at every multiplier. So any per-row overlay can be scored by interpolating the grid, whether it comes from rating tables, a GLM, a GAM or anything else, without rerunning the pipeline. It uses the same `_fast_linear_interpolator` as `PriceOptimizerRatingFactor`, so its numbers match the rating-factor optimizer's exactly. That makes every route comparable on one scale, and it makes level calibration cheap: a one-dimensional root-find over a few dozen interpolations.

**Out-of-grid rows.** The interpolation holds the response flat beyond the grid ends. A table overlay is bounded, so this does not arise. A model overlay is not bounded, so `evaluate_overlay` reports the share of rows outside the grid. If that share is material, widen the grid or cap the overlay in the pipeline. Otherwise the reported profit is unreliable for those rows.

**Flat rows** (`is_flat`) are rows whose objective is identical at every grid point, for example renewals held in place by cap-and-collar rules. They have no preference, but `argmax` breaks the tie by picking the lowest grid point, which would give them a target at the grid floor. They get zero weight. Detection is `np.ptp(objective_array, axis=1) <= 1e-12 * scale`. In notebook 03, cap-and-collar rules hold 81.6% of the 0–5 tenure band flat across the whole grid, so this filter is a correctness requirement, not a refinement.

**Rows at a grid edge** (`at_grid_edge`) keep their target, but their share is reported. If it is large, widen the grid rather than adding special handling.

## Route A: rating tables in open-rating-engine

### Where it plugs in

Distillation becomes a new `method` on the existing `PriceOptimizerRatingFactor.optimize`:

```python
optimizer = PriceOptimizerRatingFactor.from_pipeline(
    pipeline=pricing_engine,
    layer_name=LAYER_NAME,                    # e.g. "risk.demand_multiplier"
    scored_data=baseline_output,
    adjustment_factors=factors,               # from simulate_adjustment_grid, as today
    objective_array=simulated["expected_profit"],
    constraint_array=simulated["conversion_rate"],
)

result = optimizer.optimize(
    target_constraint=float(current_conversion),
    bounds=(0.9, 1.1),
    method="distill",                         # new; "SLSQP" / "Nelder-Mead" unchanged
)

optimized_engine = deepcopy(pricing_engine)
optimized_engine.remove_parameter(LAYER_NAME)
optimized_engine.add_parameter(optimizer.to_layer())
```

A method flag rather than a new class means the following come for free:

- **The same inputs.** The grid from `simulate_adjustment_grid`, `from_pipeline`, bounds as a tuple or per-table dict, and `default_multipliers` all work unchanged.
- **The same output.** The method returns the same dict (`optimal_multipliers`, `output_dataframe`, `summary`, `result`) with the same summary columns, and `summary["method"] == "distill"`. Existing notebooks, reports and the asterisk-core optimizer runner keep working.
- **A like-for-like objective.** The reported objective and constraint come from the same `_objective_fn` and `_constraint_value` that SLSQP uses, so the comparison is fair by construction.
- **The frontier.** `calculate_efficient_frontier(..., method="distill")` works without changes.
- **Deployment.** `to_rating_tables` and `to_layer` produce an ordinary `RatingTablesLayer`. That layer is the model object: it is versioned with the pipeline and already exports to the Rust scorer.

The method's settings go in `optimizer_options`, which is already the per-method settings dict:

| Option | Default | Meaning |
|---|---|---|
| `weights` | `sample_weights` | Per-row fitting weight. Pass, for example, expected premium to make large policies count more. |
| `fixed_factors` | `()` | Tables held at their current values. They are still part of the price; they are just not refitted. Use this to keep tenure or renewal tables out of a demand-based overlay. |
| `polish` | `False` | Run the existing SLSQP starting from the distilled tables. Fixed tables stay fixed. |
| `polish_options` | `None` | `options` for that SLSQP run. |
| `individual_options` | `{}` | `tol`, `max_iter` and `lagrangian_lambda` for the inner `PriceOptimizerIndividual.optimize` call. On a coarse grid, loosen `tol`: level calibration hits the target exactly anyway. |
| `max_iter`, `tol` | `1000`, `1e-10` | Stopping rule for the fit. Highly correlated tables can need several hundred sweeps. |
| `flat_tol` | `1e-12` | A row is flat when its objective range is at most this times its largest absolute value. |

`x0` (a new optional argument on `optimize`) sets the starting point for the scipy methods and is refused for `"distill"`. The fit ignores `regularizer`; the reported objective and a polish run still include it.

### Step by step

#### A1. Individual optimum

Build a `PriceOptimizerIndividual` from the same `adjustment_factors`, `objective_array`, `constraint_array` and `sample_weights`, then call `optimize(target_constraint)`. It already returns `optimal_multipliers`, one per row, so it needs no changes. Pass the result through `distillation_targets` to get the target and weights.

Both optimizers read the same grid. The individual multiplier is therefore directly the effective multiplier the tables should reproduce for that row (`_effective_multiplier` is the product of the row's table values).

#### A2. Fit the tables to the multipliers

The tables multiply, so their logs add. The fit is weighted least squares of `log(individual multiplier)` with one categorical predictor per table: the same model as a Gaussian GLM with identity link on the log multiplier. It is solved by backfitting, which needs only numpy and handles bounds, defaults and fixed tables directly:

```text
target   t_i = log(m_i)
offset   o_i = sum of log(value) over fixed tables
             + log(default) for any free table where row i has no matching category
start    beta = log(current table values)

repeat until the largest change < tol (or max_iter):
    for each free table f:
        r_i = t_i - o_i - (sum of beta over the other free tables for row i)
        for each category c of f:
            beta[f, c] = weighted mean of r_i over rows in c       (weights w_i)
            beta[f, c] = clip(beta[f, c], log(lo_f), log(hi_f))
            (a category with zero total weight keeps its current value)
```

Each relativity is then the weighted average, on the log scale, of the individual multipliers of the policies in that category, after allowing for the other tables. Stakeholders can follow that sentence. A one-way table is exactly that average.

There is no intercept. Every table's categories cover the book, so a constant can move freely between tables. After the fit, split the overall level equally across the free tables. This stops one table drifting into its bounds while another sits low.

#### A3. Hit the constraint

The fitted tables will not land exactly on the target constraint, because the tariff cannot copy every individual move. Fix that with one scalar: multiply every free table by `s ** (1 / n_free_tables)`, clip to bounds, and root-find `s` with `scipy.optimize.brentq` on `_constraint_value(x) - target`. The bracket is the range of `s` that takes every free value from its lower to its upper bound. This is `calibrate_overlay_level` with per-table bounds applied, so it lives beside that helper.

If the target is outside that range, return the nearest end with `result.success = False` and a message. This matches what the method does today when SLSQP fails to converge: warn, and still return a result with `constraint_gap` filled in.

This keeps the fitted relativities and moves only the level. That is simple and predictable, but not optimal. The `polish` option exists for the cases where it matters.

#### A4. Polish (optional)

Call the existing SLSQP path with the distilled tables as the starting point. This needs one small change: an optional `x0=None` argument on `optimize`, defaulting to today's `self.input.initial_flat`. (The multi-period optimizer already takes `x0`.) A good starting point is the cheapest practical fix for SLSQP stopping short, and it uses no new optimisation code.

#### A5. Return and report

Build `scipy.optimize.OptimizeResult(x=..., success=..., message=..., nit=...)` so the rest of `optimize` (the output frame, summary, logging) runs unchanged. If polishing ran, return SLSQP's result. Store the extra diagnostics on `self.output.distill`:

| Diagnostic | Why it matters |
|---|---|
| Individual objective at the target | The ceiling no fitted structure can beat |
| Distilled objective at the target | What we deploy |
| Capture = (distilled − current) / (individual − current) | Share of the individual uplift the structure keeps. Meaningful when the target is the current constraint, the usual case. |
| Weighted R² of the log fit | How well the tables explain the individual moves |
| Share of flat rows (dropped) and rows at grid edges | Data-quality flags |
| Level factor `s` and the fit's iteration count | Audit trail |
| Per-row individual multipliers and fitting weights | Lets people check the fit by segment |

Route B reports the same diagnostics, computed with the shared helpers.

## Route B: a GLM or GAM fitted in asterisk-core

### When to use it

Use route B when the existing tables cannot express what the individual optimum is doing. Examples are a numeric variable that the tables band coarsely or not at all (driver age, vehicle value), or a shape that needs different band edges. Route A's benchmark answers whether that is worth it. If route A captures most of the individual uplift, route B adds complexity for little gain.

### What already exists

Route B needs almost no new fitting, scoring or deployment code:

| Need | Already in asterisk-core |
|---|---|
| Individual optimisation run, with a cached grid | `app/pricing/optimization/runner.py` runs `PriceOptimizerIndividual`. `grid_cache.py` caches the grid, and rating-factor and individual runs share it. |
| GLM/GAM fitting | `app/modelling/`: glum, with raw, log, factor, grouped-level, binned and spline terms; weights; offsets; pinned coefficients including the intercept; monotonicity; penalties; diagnostics; a draft-to-approved workflow; MLflow logging. |
| Scoring a fitted model on a dataset | `fitting.score_version_to_csv` |
| Deploying an approved model as a pricing layer | `pricing_layers/service.py` imports an approved GLM/GAM version as an `OnnxScoring` layer. The Rust scorer supports `OnnxScoring`. |

No new layer type is needed. open-rating-engine's `GlmScoring` already handles GLMs with numeric terms but has no spline term, while the `OnnxScoring` route already carries GAMs. Adding a third way to score a GLM would duplicate both.

### The flow

1. **Run the individual optimisation** at the target constraint. This is an existing asterisk-core run, with `decision_space="individual"`.
2. **Distil to a dataset.** This is a new action on a completed individual run. It calls `distillation_targets` and writes a versioned asterisk-core dataset containing:
   - the rating variables available on the overlay layer's target table;
   - `distill_multiplier` (the target);
   - `distill_weight` (zero for flat rows).
3. **Pre-fill a model config:**
   - **Family and link:** gamma family with a log link, target `distill_multiplier`, weight `distill_weight`. With a log link the coefficients are log relativities, and the model's output is the multiplier itself, so the layer needs no extra transform. Gamma deviance behaves like squared error on the log scale for multipliers near 1, which matches route A's fit. The link must be set explicitly to `log`, because gamma's default link in the config translator is `inverse`.
   - **Predictors:** the user picks them, restricted to the approved rating variables (see guardrails).
   - **Fixed parts:** factors that must not move (tenure, renewal status) go in as pinned coefficients at their current values. This is route B's equivalent of `fixed_factors`.
4. **Fit, review and approve** in the existing modelling screens. Nothing new is needed here.
5. **Calibrate and compare.** This is a new job:
   - Score the fitted version on the run's rows to get a per-row overlay.
   - Call `calibrate_overlay_level` on the run's cached grid to find `s`.
   - Call `evaluate_overlay` to report profit, conversion, capture and the out-of-grid share beside the individual run and any rating-factor run on the same book.
   - Write the calibrated level into the model by pinning the intercept at `fitted intercept + log(s)` in a new version and refitting the other terms. Then run the calibration again to confirm the constraint still holds (see open questions).
6. **Deploy.** Import the approved, calibrated version as an `OnnxScoring` layer that replaces the demand overlay layer, using the existing import path, and check the result with scenario analysis.

### Guardrails

The case that this is "not individual pricing" rests on keeping the model simple. The app should enforce limits, not just allow them:

- **Predictors** are limited to a configured list of approved rating variables. Policy identifiers and anything finer-grained than a rating variable are refused.
- **Numeric variables** enter as bins, or as splines with a minimum smoothing penalty, with monotonicity where the business expects it.
- **Interactions** are off by default.
- **Complexity:** each fit shows the number of effective parameters and the capture. A structure that captures nearly 100% of the individual uplift with many parameters is a warning sign, not a target.
- **Provenance:** the layer's description records that it is demand-derived, plus the source optimisation run, target constraint, calibration level and model version.

### Route B caveats

- **No re-optimising afterwards.** Once the overlay is an `OnnxScoring` layer, `PriceOptimizerRatingFactor.from_pipeline` cannot read it, because it only parses rating-table layers. A later change means a new individual run and a new distillation.
- **Unbounded output.** Unlike table values, model predictions have no bounds. Check the out-of-grid share from `evaluate_overlay`. If a hard cap is needed, add a capping step after the model layer in the pipeline.
- **Row alignment.** The grid is aligned to the scored book by position, and the grid cache enforces this with `runner.book_digest`. The calibrate-and-compare job must score the model on exactly that book.

## Proving it before we switch

Use notebook 02's origination book, grid and target, then repeat on notebook 03's renewal book, where flat rows matter. Compare at the same target constraint:

| Run | Purpose |
|---|---|
| Current tables | Baseline |
| `method="SLSQP"` and `method="Nelder-Mead"` | Today's methods |
| `method="distill"` | Route A, quick candidate |
| `method="distill"` with `polish=True` | Route A, best-of-both candidate |
| GLM/GAM on the same book (fitted offline with glum for the benchmark) | Route B, scored with `evaluate_overlay` |
| `PriceOptimizerIndividual` | Ceiling |

For each run, record:

- objective and constraint gap;
- runtime;
- profit and conversion after deploying and rescoring with `pipeline.predict`, which checks that the interpolated estimate matches the real pipeline;
- relativities side by side (for route B, the binned or spline shapes);
- the distribution of new over old premium by segment;
- the number of parameters (route B).

### First result: notebook 02's origination book (route A)

The setup:

- **Book:** 32,253 vehicles.
- **Structure:** the demand layer's two tables, age band × tenure band, with 9 values in all.
- **Grid:** 0.80–1.25 in steps of 0.005.
- **Bounds:** 0.9–1.1.
- **Target:** today's conversion of 34.976%.

Notebook 02 itself rounds its grid to two decimals, which leaves only 46 distinct points out of 91. The benchmark used the intended 0.005 steps.

| Run | Expected profit uplift per vehicle | Share of SLSQP's uplift | Time |
|---|---|---|---|
| SLSQP | +0.107 | 100% | 11.7 s |
| Nelder-Mead (penalty 1e5) | +0.456, but misses the target (34.836%) | not comparable | 10.6 s |
| distill, sample weights | +0.014 | 14% | 0.4 s |
| distill, weights = Lagrangian regret vs today's price | +0.071 | 66% | 0.4 s |
| distill, weights = curvature at the optimum | +0.020 | 19% | 0.4 s |
| distill, weights = expected profit | −0.530 | negative | 0.4 s |
| distill + polish (sample weights) | +0.104 | 97% | 23.5 s; SLSQP hit its 100-iteration cap |
| Individual (ceiling) | +9.224 | | 0.2 s |

Rescoring the deployed tables through the pipeline matched the estimates: distill 27.7066 against 27.7052 estimated, SLSQP 27.7978 against 27.7977.

**What it shows.**

- **The structure, not the fit, is the limit here.** Even SLSQP's tables capture about 1% of the individual uplift. The fit's weighted R² is 0.002, so almost all of the individual moves vary within cells. Averaged by cell, they are mostly noise.
- **Weighting matters a lot.** It moves capture from negative to 66% of SLSQP's. Lagrangian regret is the best tried: the profit a row gains, at the solved λ, from moving to its own optimum. It can be passed through the existing `weights` option.
- **Against the decision rule below:** route A does not reach 90% on this book with any weighting tried. Polishing reaches 97% of SLSQP's uplift but is slower than SLSQP alone.

Route A's case rests on books where the tables can express more of the individual optimum.

### Second result: notebook 03's renewal book (route A)

The setup:

- **Book:** 86,889 vehicles, the in-force book aged one year, priced from the tables notebook 02 saved.
- **Structure, grid and bounds:** as in the first result. Each grid factor is the full demand multiplier (both tables together).
- **Target:** today's conversion of 75.860%.
- **Flat rows:** 59.1% of vehicles have the same profit at every grid point (69.6% of the 0–5 tenure band). This is lower than notebook 03's held share because this grid is wider.

| Run | Expected profit uplift per vehicle | Share of SLSQP's uplift | Time |
|---|---|---|---|
| SLSQP | +0.837 | 100% | 54–75 s |
| SLSQP, best of 6 random starts | +0.871 | 104% | 29–63 s per start |
| Nelder-Mead (penalty 1e7) | +0.660 | 79% | 53 s |
| Nelder-Mead (penalty 1e5) | +1.967, but misses the target (75.63%) | not comparable | 44 s |
| distill, sample weights | +0.704 | 84% | 2 s |
| distill, weights = curvature at the optimum | +0.445 | 53% | 2 s |
| distill, weights = expected profit | +0.326 | 39% | 2 s |
| distill, weights = Lagrangian regret vs today's price | −0.387 | negative | 2 s |
| distill, sample weights, flat-row filter switched off | +0.165 | 20% | 2 s |
| distill + polish (sample weights) | +0.859 | 103% | 27–32 s |
| Individual (ceiling) | +10.345 | | 1 s |

With the tenure table held at today's values (`fixed_factors`), as the renewal-pricing rules below require:

| Run | Expected profit uplift per vehicle | Share of SLSQP's uplift | Time |
|---|---|---|---|
| SLSQP | +0.337 | 100% | 17 s |
| distill, sample weights | +0.209 | 62% | 2 s |
| distill + polish | +0.298 | 89% | 21 s |

Rescoring the deployed tables through the pipeline matched the estimates to within 0.002 per vehicle for every run checked. These were all runs that refit tenure.

**What it shows.**

- **The structure is still the limit.** The best tables found capture 8.4% of the individual uplift.
- **The flat-row filter is needed.** Without it, distill loses about three quarters of its uplift.
- **No weighting wins on both books.** Regret weights were the best on the origination book and lose money here. Sample weights, the default, are the best here.
- **Polish helps mainly by changing the starting point.** SLSQP from today's tables gave the lowest uplift of seven starts. Every random start did about as well as polish, or better.
- **The relativities are poorly determined.** SLSQP and distill + polish earn similar profit with a 0–5 tenure value of 0.90 and 1.03 respectively. Most of those premiums are held by the cap or floor, so the table value barely changes what customers pay. Do not read these relativities as demand effects.
- **Against the decision rule below:** route A alone misses 90%. With polish it beats SLSQP in less time when tenure is refitted, but not when tenure is held fixed.

### Third result: GLM and GAM on the renewal book (route B)

Same book, grid and target as the second result. The models were fitted offline with glum 3.4.1 (gamma, log link, flat rows at zero weight, sample weights), then calibrated and scored with the shared helpers.

- **Variables used:** driver age, tenure, occupation, usage, mileage, excess, vehicle value, vehicle age, make, fuel, claims count, hire-car cover and fleet size. No approved list exists yet, so this is an assumed one.
- **Left out:** gender, location and demographic fields, competitor premium and previous premium.
- **Tenure fixed** means today's tenure table stays in the price as an offset. This is the case that matters for renewals.

| Structure | Parameters | Uplift, tenure refitted | Capture | Uplift, tenure fixed | Capture |
|---|---|---|---|---|---|
| Today's 2 tables, distill | 9 | +0.704 | 6.8% | +0.209 | 2.0% |
| Today's 2 tables, SLSQP | 9 | +0.837 | 8.1% | +0.337 | 3.3% |
| **13 tables, distill** | 70 | +1.781 | 17.2% | +1.249 | 12.1% |
| GLM, numeric variables binned | 60 / 58 | +1.697 | 16.4% | +1.161 | 11.2% |
| GAM, splines | 86 / 75 | +1.707 | 16.5% | +1.271 | 12.3% |
| GAM with age × usage and tenure × usage | 111 | +1.729 | 16.7% | not run | |
| GAM, optimised directly on profit | 86 / 75 | +2.422 | 23.4% | +2.062 | 19.9% |

Uplift is expected profit per vehicle. Capture is the share of the individual uplift (+10.345). Where two parameter counts are shown, the second is with tenure fixed.

The 13-table row is `method="distill"` with one table per variable above, and the numeric variables other than age and tenure in 8 quantile bands. Those extra tables do not exist in the demand layer today.

**Checks.**

- A GLM on today's two tables gives +0.703, the same as distill.
- On held-out policies (five folds, split by policy) the fitted models lose less than 2% of their uplift, and the directly optimised GAMs lose 3–5%. The 13-table run was not scored held-out.
- Capping the fitted models to the two tables' reachable range (0.81–1.21) changes the uplift by less than 0.01.
- Rescoring through the pipeline gave +1.705 for the GAM, +1.269 with tenure fixed and +2.449 for the directly optimised GAM with tenure refitted. The 13-table run was not rescored.

**What it shows.**

- **More variables help; smooth curves do not.** Thirteen tables do as well as the GAM, so route A can reach the same result without any asterisk-core work.
- **A few variables carry most of it.** With tenure fixed, adding hire-car cover alone takes distill from +0.209 to +0.656. Adding occupation reaches +0.818, vehicle value +0.942, usage +1.021 and fuel +1.067.
- **The fit now matters too.** The GAM optimised directly on profit earns about 60% more than the fitted GAM with tenure fixed. With two tables there was little to gain from this.
- **Most of the individual uplift is not rating structure.** Diagnostic models that also see technical premium, and its position against the competitor premium and last year's premium, capture 68–72%. A GBM limited to the rating variables captures 21%. The gap is pricing on market position, which the guardrails exclude.
- **Against the decision rule below:** route B beats today's two tables by about 10 points of capture, but has no material advantage over route A on the same variables. That does not justify building it.

Still to run: polishing the 13-table structure, and the same comparison on the origination book.

**Proposed decision rule (for the owner to confirm).**

- If route A alone captures at least 90% of the uplift of the best existing method at matched constraint, it becomes the recommended quick option.
- If route A with polish matches or beats SLSQP in less time, it becomes the recommended default.
- Build route B in asterisk-core if the GLM/GAM captures materially more than route A with a structure the guardrails allow. "Materially" is the owner's call, for example 5 percentage points of capture.
- If neither route helps, keep today's methods. Revisit the items under [What is left out](#what-is-left-out-and-when-to-revisit) only if the gap is worth closing.

## Code changes when approved

### Phase 1: open-rating-engine

| File | Change |
|---|---|
| `optimization/distillation.py` | New public module: `distillation_targets`, `evaluate_overlay`, `calibrate_overlay_level`. numpy and scipy only. |
| `optimization/_distill.py` | New private module: the route A backfitting fit, level spread, bounded level calibration and polish. Imported only when `method="distill"` runs, to avoid a circular import with `distillation.py`. |
| `optimization/rating_factor_price_optimizer.py` | Add `"distill"` to `_SUPPORTED_METHODS` and a branch in `optimize`. Add optional `x0=None`. |
| `optimization/__init__.py`, `tests/test_public_api.py` | Export the three helpers. |
| `tests/test_distillation.py` | New tests (below) |
| `README.md` | Mention the new method and helpers |
| `.examples/02_optimization_rating_factor.ipynb` | Add the benchmark section |
| `pyproject.toml` | Minor version bump, so asterisk-core can pin it |

No changes to `PriceOptimizerIndividual`, `_RatingFactorDecisionSpace`, the pipeline layers or the Rust scorer. No new dependencies. Existing tests must pass unchanged: `x0=None` keeps today's behaviour, and nothing is added to `self.input`, whose attributes `tests/test_rating_factor_optimizer.py` pins.

**Tests** (small, deterministic and offline, using the existing fixture style):

1. **Recovery.** When each row's best grid point is exactly the product of known table values, distill returns those values.
2. **Flat rows** are flagged with zero weight and do not move any relativity.
3. **Defaults.** A row whose category is missing from a table does not change that table but still informs the others.
4. **Fixed factors** come back bit-identical to the input.
5. **Bounds** hold for every value, including after level calibration.
6. **Constraint.** Level calibration hits the target within tolerance. An unreachable target returns `success=False` with a message, without raising.
7. **Output shape.** The dict keys and summary columns match the SLSQP output. The `to_layer` round trip works with the stub pipeline. `calculate_efficient_frontier(method="distill")` runs.
8. **`x0=None`** gives the same SLSQP result as today.
9. **Helper parity.** `evaluate_overlay` on the effective multipliers of a rating-factor result reproduces that result's objective and constraint exactly.
10. **Out-of-grid share** is reported correctly for an overlay that extends past the grid ends.

### Phase 2: asterisk-core (only if the benchmark supports route B)

Indicative only. Confirm against asterisk-core's own design documents before building.

| Area | Change |
|---|---|
| `app/pricing/optimization/` | "Distil to dataset" action on a completed individual run: call `distillation_targets`, write a versioned dataset, link it to the run. |
| `app/modelling/` | Pre-filled model config from a distilled dataset (gamma, log link, target, weight, pinned fixed factors). Enforce the predictor list and the other guardrails for configs that come from a distillation. |
| New job | Calibrate and compare: score the version, call `calibrate_overlay_level` and `evaluate_overlay` on the cached grid, pin the intercept, store the comparison with the run. |
| `app/pricing/pricing_layers/` | Reuse the existing approved-model-to-`OnnxScoring` import. Add the provenance fields to the layer description. |
| Frontend | A "Distil to model" button on an individual run's results, and the comparison table on the run and model pages. |

## Before using it to set filed rates

The deployed structure is explainable, but it is still derived from the demand model, so the same rules apply as for today's rating-factor optimizer. Where regulators prohibit factors based on price optimisation, neither route gets around that. Under UK and Irish renewal-pricing rules, keep tenure and renewal effects out of the refit: `fixed_factors` in route A, pinned coefficients in route B. Describe the result as "demand-informed adjustments to existing rating factors", not as something other than price optimisation. Route B's extra flexibility makes the guardrails above more important, not less.

## Open questions

1. **Intercept calibration in route B.** Pinning the intercept and refitting lets the other terms shift slightly. This matters most with raw numeric terms that carry level, so calibration may need a second round. The alternative is to keep the fitted model unchanged and apply `s` as a separate constant step in the pipeline. That is exact, but it splits the overlay across two layers.
2. **Who owns the guardrail list.** Is the approved-predictor list configured per tenant, per algorithm, or per overlay layer?
3. **Decision-rule thresholds.** Confirm the 90% figure for route A and the margin that justifies route B.

## What is left out, and when to revisit

| Left out | Why | Revisit if |
|---|---|---|
| Curvature (Lagrangian) weights | New method; the flat-row filter covers the main failure it targets | Capture is poor on the renewal book even with the filter |
| Newton/IRLS refinement and nested λ search | New solver; `polish` reaches the same goal with existing SLSQP | Polish is too slow or fails to converge at production size |
| Censored (Tobit) targets at caps | New method; grid-edge share is reported instead | Many rows sit at a business cap and the grid cannot be widened |
| A new GLM/GAM layer type in open-rating-engine | `GlmScoring` and asterisk-core's `OnnxScoring` import already cover it | Never, unless the ONNX route proves unsuitable for production |
| A GLM/GAM fitter in open-rating-engine | asterisk-core's modelling module already does this, with approval and lineage | Never; open-rating-engine provides targets and scoring, not fitting |
| GBM as the deployed overlay | Its output is not a rating structure, so deploying it defeats the purpose | Use it offline only, to suggest variables or bands for route B |
| Returning λ from `PriceOptimizerIndividual` | Not needed by either route | Never, unless one of the rows above is built |
| Multi-period version | The multi-period optimizer already accepts `x0`, so distilled tables can warm-start it later | After the single-period version is in use |
