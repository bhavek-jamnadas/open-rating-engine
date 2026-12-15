# Distil individual optima into rating factors

## Executive summary

**The two-stage idea is not new, but no one has published a rigorous way to do the fitting step, and that step is where the contribution lies.** "Optimise each policy, then fit the rating structure to the optimised prices" was described by Towers Watson actuaries in 2013 as "reverse engineering a rating structure by modeling the optimized premiums" ([Guven & McPhail 2013](https://www.casact.org/pubs/forum/13spforum/Guven_McPhail.pdf)). A CAS journal later named it as one of four standard approaches ([Spedicato, Dutang & Petrini 2018](https://www.casact.org/sites/default/files/2021-07/Machine-Learning-Methods-Spedicato-Dutang-Petrini.pdf)). A peer-reviewed paper stated it as "Problem T1b", with a Lagrangian stage 1 ([Bai et al. 2018](https://arxiv.org/abs/1605.05814)). Each of these sources then left the fitting step undeveloped: no loss function, no weighting, no measure of the value lost. The closest ML paper calls "regress on the optimal prices" the **naive** approach and argues against it ([Biggs, Sun & Ettl 2021](https://arxiv.org/pdf/2007.01903)).

Five things appear to be new: weighting the fit by the curvature of each policy's Lagrangian; an IRLS/Newton refinement loop that turns the one-shot fit into an exact solver for the rating-factor optimum; a closed-form estimate of how much uplift the fit captures; treating capped optima as censored targets; and an open-source implementation with a published benchmark. The search found none of these anywhere. They are this report's own derivations and have not yet been checked numerically.

Two framing corrections matter for the build:

- **No rating-factor method can beat the true rating-factor optimum.** The gap between the individual optimum and that optimum is the structural price of the tariff. Distillation can close the gap between a *solver* and the restricted optimum, faster and more reliably than SLSQP. It cannot close the structural gap, except by adding factors to the tariff.
- **Distillation is not a regulatory safe harbour.** The deployed factors are still derived from the demand model. US "ban" states (California explicitly) reach rating *factors* based on price optimisation. UK and EU rules judge outcomes, whatever the mechanism.

In `open-rating-engine` the method fits naturally as a `PriceOptimizerRatingFactorDistilled` subclass. It would reuse the existing decision space, the interpolated scoring and `to_layer` deployment, and it needs only numpy/scipy for the GLM path.

| Question | Short answer |
|---|---|
| Does the idea exist? | Yes, as a concept since 2013 (CAS), named in *Variance* and *SAJ* (2018), and critiqued as "naive" in ML (ICML 2021). |
| Does a vendor sell it? | Not under that name. All major vendors sell "ratebook optimisation". Earnix's 2026 "Model to Rating Structure Distillation" distils ML *models*, not optimiser outputs. |
| Open source? | None found. `rate-optimiser` does direct factor optimisation with SLSQP. |
| What is new? | Curvature-weighted loss, Newton/IRLS convergence to the restricted optimum, a quantified capture metric, censored caps, decision-focused GBM-to-table, and a benchmark. |
| Regulatory effect | Improves explainability and filing. Does not remove the demand provenance. |
| Build cost | A new module plus two small additive changes. No new core dependencies for the GLM path. |

---

# Part A: Prior art and market assessment

## Three 2013–2018 sources already describe the method and then skip the hard part

The clearest earlier statement is Guven & McPhail's CAS E-Forum paper. It distinguishes structural optimisation ("optimizes prices at the rating structure level by determining optimal rating factors") from individual optimisation followed by reverse engineering. For the second route it says: "the firm can finally reverse engineer a rating structure by modeling the optimized premiums. In general, this just involves fitting the current rating structure onto the optimized premiums." It then adds: "Although there are a number of ways to complete the reverse engineering process, we have chosen to omit that discussion" ([Guven & McPhail 2013, pp. 24–27](https://www.casact.org/pubs/forum/13spforum/Guven_McPhail.pdf)). The paper names two costs: it "requires more time", and "**some of the benefit gained from the optimization routine is lost during the reverse engineering process** due to modeling limitations". The companion slides repeat "Some benefit lost during reverse engineering process" ([McPhail handout](https://casact.org/sites/default/files/document/handouts_Paper_1633_handout_760_0_-_McPhail.pdf)). The paper also anticipates the GBM angle: "other predictors may be used to account for gaps in the current rating structure."

Spedicato, Dutang & Petrini cite a 2013 CAS seminar by Anderson and McPhail for a four-way taxonomy. Approach 2 is "**Individual policy optimization re-expressed in rate book form**: Individually fitted prices are modeled as target variables within a standard predictive model (e.g., a GLM). A traditional rate book structure is thereby obtained." Approach 3 is "Direct rate book optimization", described as "very similar" ([Spedicato et al. 2018, pp. 71–72](https://www.casact.org/sites/default/files/2021-07/Machine-Learning-Methods-Spedicato-Dutang-Petrini.pdf)). Their own experiment carries out only stage 1, a ±10% grid search per prospect, with a gain of about 74k–89k on roughly 600k of premium. It never does the rate-book step. The original Anderson/McPhail deck could not be retrieved ([CAS RPM 2013 handout](https://casact.org/sites/default/files/presentation/rpm_2013_handouts_paper_1504_handout_888_0.pdf)), so its implementation details are unknown.

Bai, Hashorva, Ratovomirija & Tamraz state the method in its most mathematical form. Problem T1a optimises individual premiums under retention constraints using a Lagrangian ("Let L(·,λ) = f(·) + λg(·)…"). Problem T1b is to "Determine f* from P*_1,…,P*_N", which "can be easily derived … by running a non-linear regression analysis" ([Bai et al., SAJ 2018 / arXiv 1605.05814](https://arxiv.org/pdf/1605.05814)). They note that an exact tariff reproducing the individual optima "is in general not guaranteed". That is precisely why the fitting loss matters, and they do not propose one.

**Verdict on the concept: prior art.** Stage 1 (Lagrangian individual optimisation) and stage 2 (fit the tariff to the optima) both appear in the user's proposal and in Bai et al. Any write-up should cite these three sources and claim nothing about novelty of the concept.

## The ML literature names this the "naive" approach and gives the reason

The most important paper for positioning is Biggs, Sun & Ettl (ICML 2021). In their words, the naive adaptation is to "first train a black-box teacher model that predicts demand … and use this model to determine the best price … Next, one can then approximate these prices by training an interpretable student model, e.g., **regress on the prices with a decision tree**." They argue this has "pitfalls" and replace it with a student tree that directly maximises teacher-predicted revenue ([Biggs et al. 2021](https://arxiv.org/pdf/2007.01903); [PMLR](https://proceedings.mlr.press/v139/biggs21a.html)). Their regret bound splits the gap to the personalised optimum into teacher estimation error plus student approximation error. Bertsimas & Stellato make the same point more bluntly about learning optimal solutions: "A regression task would naturally carry a generalization error leading to suboptimal or even infeasible solutions" ([Voice of Optimization](https://arxiv.org/pdf/1812.09991)). Optimal policy trees ([Amram, Dunn & Zhuo](https://arxiv.org/pdf/2012.02279)) and Smart Predict-then-Optimize ([Elmachtoub & Grigas](https://arxiv.org/abs/1710.08005)) share the principle that a model should be trained on decision value, not on squared error against an intermediate target.

This critique strengthens the proposal rather than killing it. Biggs et al.'s student is a tree with one price per leaf, with no portfolio constraints and no multiplicative tariff. Their pitfall example (appendix 2, not retrieved) is most likely a flat-revenue region where optimal prices are noisy but cheap to deviate from. **[Derived]** Curvature weighting removes exactly that failure, because a policy with a flat objective gets near-zero weight. The proposal can therefore answer the naive-approach critique directly, as Part B shows.

The closest weighting idea elsewhere is the "locally optimized decision loss" of Shah et al. (NeurIPS 2022). They *learn* convex local surrogates, including a weighted-MSE family, around each training example ([Shah et al.](https://arxiv.org/abs/2203.16067)). In insurance the per-policy objective is a known, smooth function of price, so the right weighted-MSE weights can be computed analytically or from the response grid instead of being learned.

## Vendors sell "ratebook optimisation" without saying how it is solved

The three large vendors all offer both an individual mode and a ratebook mode, gated by local regulation. WTW Radar Optimiser "supports individual and ratebook optimisation" and is offered "in markets where regulation allows" ([WTW](https://www.wtwco.com/en-my/solutions/products/radar-optimiser)). Radar 4.4 shipped a "substantial speed improvement" for ratebook optimisation ([GlobeNewswire 2019](https://www.globenewswire.com/news-release/2019/05/14/1823787/0/en/Radar-4-4-New-version-of-Willis-Towers-Watson-s-pricing-software-delivers-enhanced-governance-and-security-controls.html)). Akur8 Optim "supports both individual and ratebook insurance pricing optimization" and can "export optimal rates … as a ratebook structure" ([Akur8 FAQ](https://www.akur8.com/resources/faq)). Earnix marketed a Rating Factor Optimization module that "**directly optimizes the rating factors** … providing [Allstate] with new factors that can be uploaded into [its] existing table structure". That wording is a brochure quotation inside a court complaint ([Stevenson v. Allstate, N.D. Cal. 2016](https://www.govinfo.gov/content/pkg/USCOURTS-cand-4_15-cv-04788/pdf/USCOURTS-cand-4_15-cv-04788-0.pdf)). None of the three publicly documents whether its ratebook mode uses direct optimisation over factors, a fit-to-individual step, or something else. Burning Cost describes the commercial solvers as "opaque" ([Burning Cost blog](https://burning-cost.github.io/2026/02/21/constrained-rate-optimisation-efficient-frontier/)).

The nearest current product is **Earnix "Model to Rating Structure Distillation"** (blog 25 June 2026; launched 10 July 2026). It "automatically generates candidate rating structures" from an ML model with monotonicity, offsets, weights and interaction limits, using AGLM, EBMs, CatBoost residual learners and LASSO pruning ([Earnix blog](https://earnix.com/blog/model-to-rating-structure-distillation-insurance-pricing/); [FinTech Global](https://fintech.global/2026/07/10/earnix-bridges-the-gap-between-ml-accuracy-and-regulation/)). Nothing published says its source can be an optimiser output. Technically it could be. Earnix is the vendor best placed to ship "optimise individually, then distil", and that is the main competitive risk to any novelty claim built on the *pipeline* rather than on the *method*.

Practitioner training material describes the trade-off only qualitatively. An IFoA deck from October 2025 calls rating-structure optimisation "more transparent and explainable … Less mathematically optimal. **Optimisation routine is complex**", and individual optimisation "more mathematically optimal. Optimisation routine is simple" ([IFoA VLE deck](https://vle.actuaries.org.uk/pluginfile.php/167877/mod_resource/content/2/Demand%20and%20Price%20Optimisation%20for%20Insurance%20Pricing.pdf)). That asymmetry (a simple individual solve against a hard restricted solve) is exactly what a Newton-from-individual scheme exploits. **No source quantified the gap**: there is no "ratebook captures X% of individual uplift" figure from any vendor, CAS/GIRO deck or blog.

## Open source covers both ends but not the chain between them

The only open-source rating-factor optimiser found is Burning Cost's `rate-optimiser` (MIT, v0.2.0). It "finds multiplicative factor adjustments that meet loss ratio and volume targets" with SLSQP, with one scalar per *factor* (e.g. `{"f_age_band": 1.04}`) rather than one per level, and it exposes shadow prices ([PyPI rate-optimiser](https://pypi.org/project/rate-optimiser/)). Its sibling `insurance-optimise` works per policy ([PyPI](https://pypi.org/project/insurance-optimise/)). Risk-model distillation into GLM tables exists as research and blog material: maidrr ([Henckaerts et al.](https://arxiv.org/abs/2007.06894)), and Burning Cost's GBM-to-GLM test, which got a surrogate Gini of 0.3087 against 0.3241 for the GBM and warned that rounding factor tables compounds error ([Burning Cost](https://burning-cost.github.io/2026/03/24/does-gbm-glm-distillation-work-insurance-pricing/)). **No open-source project chains Lagrangian individual optimisation into a fitted, deployable rating-factor overlay**, as far as these searches found. The GitHub search was not exhaustive.

## What is genuinely new, and how confident to be about it

The table separates what is established from what appears new. "Not found" means not found after the searches recorded in the research notes. It is not a proof of absence, and the unretrieved 2013 Anderson/McPhail deck is the largest gap.

| Element | Status | Basis |
|---|---|---|
| Individual optimisation, then fit tariff to optima | **Prior art** | Guven & McPhail 2013; Spedicato et al. 2018; Bai et al. 2018 |
| Lagrangian individual stage | **Prior art** | Bai et al. 2018; Earnix patent application US2008/0091624 ([snippet only](https://www.freepatentsonline.com/y2008/0091624.html)) |
| Interpretable student for personalised pricing | **Prior art, critiqued** | Biggs et al. 2021 |
| ML-to-rating-table distillation tooling | **Commercial (risk/ML models)** | Earnix 2026; maidrr; Burning Cost |
| Fit on log multiplier weighted by Lagrangian curvature $h_i$ | **Not found in insurance**; the analogue is LODL weighted-MSE | Derived (Part B) |
| IRLS/Newton loop that converges to the restricted (rating-factor) optimum | **Not found for tariffs**; standard Newton theory ([Green 1984](https://people.maths.bris.ac.uk/~mapjg/papers/IRLS.pdf)) | Derived |
| Closed-form uplift-capture diagnostic (h-weighted uncentred $R^2$) | **Not found** | Derived |
| Tobit-style one-sided loss for capped or ENBP-bound optima | **Not found** | Derived |
| GBM with custom $(g,h)$ objective as a decision-focused tariff learner | **Not found for tariffs** | Derived |
| Published benchmark of capture and runtime against SLSQP | **Not found** | To be produced |

The defensible novelty claim is therefore *methodological and empirical*, not conceptual. It is "a principled, convergent and measured way to do the step the 2013–2018 literature skipped".

## Regulation treats the distilled factor as price optimisation wherever the test is mechanism

The user's premise is that a distilled factor is "explainable to stakeholders as not applying to customers individually". That is literally true of the deployed artefact. It does not change the factor's regulatory character. The NAIC white paper's taxonomy, citing Towers Watson, lists "Ratebook Optimization – using mathematical algorithms informed by cost and demand models to adjust factors in an existing structure" and "**Hybrid Optimization – create a new rate factor based on the demand model that overlays the cost-based rate algorithm**" ([NAIC CASTF white paper, paras 19–22](https://casact.org/sites/default/files/2021-03/6U_NAIC_Price.pdf)). The repository's own example overlay, `risk.demand_multiplier` multiplied onto a cost-based premium (`.examples/03_optimization_individual.ipynb`, cells 12–14), is a textbook "hybrid" factor. Insurers argued in 2015 that criticism was "aimed at individual price optimization—not the ratebook form". The NAIC's core recommendation nonetheless lists "Price elasticity of demand" and "Propensity to shop" as "at a minimum" unfairly discriminatory, *without* a level qualifier. Only "Retention adjustment at an individual level" carries one (para 48).

State actions reach factors and groups explicitly. California's 2015 notice: "**any insurer that has a factor or factors based on price optimization in its rating plan shall remove the factor or factors** in its next filing" ([CA DOI](http://www.insurance.ca.gov/0250-insurers/0300-insurers/0200-bulletins/bulletin-notices-commiss-opinion/upload/PriceOptimization.pdf)). New York defines the practice as setting "rates or factors" on "an individual's or class of individuals'" willingness to pay ([Insurance Journal](https://www.insurancejournal.com/news/east/2015/03/20/361413.htm)). Washington treats "premiums, rates or rating factors unrelated to cost and risk" as unfairly discriminatory ([WA TAA 2015-01](http://www.insurance.wa.gov/about-oic/newsroom/news/2015/documents/TAA-PO-July2015.pdf)). Roughly 18 states plus DC acted in 2014–2016. **In these jurisdictions the provenance of the factor (a demand-defined training target) decides the question, not its form.** Fitting a GLM to demand-optimal multipliers would very likely be read as using elasticity in rating. Ontario's "reasonably predictive of risk" standard for auto classification points the same way ([FSRA guidance](https://www.fsrao.ca/industry/auto-insurance/regulatory-framework/guidance-auto-insurance/automobile-insurance-rating-and-underwriting-guidance), snippet only).

Outcome-based regimes ask a different question. The FCA's PS21/5 caps home and motor renewal prices at the equivalent new-business price (ENBP) through the same channel, from 1 January 2022 ([FCA PS21/5](https://www.fca.org.uk/publication/policy/ps21-5.pdf)). The Consumer Duty requires each priced group to receive fair value ([FCA price and value](https://www.fca.org.uk/publications/good-and-poor-practice/price-value-outcome-good-poor-practice-update)). EIOPA defines "differential pricing practices" by outcome (similar risk and cost, different premium) and covers them "regardless of whether they are based on AI systems or other practices". It deems renewal increases based on "low propensity to shop" or "low-price elasticity" non-compliant ([EIOPA 2023](https://www.dirittobancario.it/wp-content/uploads/2023/03/EIOPA-Supervisory-Statement-on-differential-pricing-practices.pdf)). Ireland bans renewal pricing above ENBP for motor and home ([CBI](https://centralbank.ie/news/article/central-bank-implements-new-insurance-regulations-15-Mar-2022)). In these regimes a demand-derived factor is *permissible in principle* for new business. It must not reintroduce tenure- or inertia-driven renewal loadings.

This bears directly on the repository's examples. The example demand overlay includes **`customer_tenure_band`**. The notebook 02 rating-factor optimum loads the 10+ tenure band by **1.0963** (`.examples/02_optimization_rating_factor.ipynb`, cells 22–24), and notebook 03's mean individual multipliers rise with tenure (0–5: 1.0113; 6–10: 1.0222). A distilled overlay built on that design would encode precisely the tenure-linked loading that the FCA, EIOPA and CBI frameworks target. The design must let users exclude or freeze such factors.

Distillation still brings real governance gains. A finite filed tariff mechanically satisfies the NAIC's "same risk profile … same premium" test (para 46). It makes ENBP computable per customer, and it makes EIOPA's expected "thresholds / guardrails" and "appropriate explanations" (para 3.13) easy to evidence. It also supports ASIC's 2026 push on premium explanations ([ASIC REP 838](https://download.asic.gov.au/media/ntqd1uth/rep838-published-11-august-2026.pdf)). **The honest stakeholder framing is "a demand-informed adjustment to filed rating factors, chosen to approximate what per-customer optimisation would recommend", not "an adjustment that is not price optimisation".** No regulator or actuarial body was found to address surrogate models fitted to optimiser outputs specifically, so the analysis above is inference from the "factor", "group" and "class" language. It is not legal advice.

---

# Part B: Design document

## B1. Goals, non-goals and the ceiling the method can reach

**Goal.** Add a rating-factor optimiser to `open-rating-engine` that (i) starts from the existing Lagrangian individual optimum, (ii) projects it onto the existing multiplicative rating-table structure with a decision-aware loss, (iii) optionally refines that projection to the exact rating-factor optimum on the same response grid, (iv) recalibrates to the portfolio constraint, and (v) deploys through the existing `to_layer` path as a `RatingTablesLayer`. That layer is Rust-exportable by `scoring_plan.export_plan` (`scorer/README.md`). It must report how much individual uplift it captures, where it loses value, and why.

**The ceiling.** **[Derived]** The rating-factor optimum on a given structure is an upper bound for *every* rating-factor method, distillation included. The individual optimum exceeds it by a structural gap that only a richer structure (new factors, bands or interactions) can reduce. The proposal's value is therefore threefold:

1. **Speed and reliability.** It reaches the restricted optimum with a few weighted least-squares solves, instead of a finite-difference SLSQP or Nelder-Mead search.
2. **Diagnosis.** It decomposes individual uplift into "capturable by this tariff" and "only individually targetable".
3. **Discovery.** It proposes structure changes that would capture more (the GBM path).

Claims that the method "beats" the rating-factor optimiser are meaningful only where the existing solver fails to converge to that optimum. The benchmark must test this rather than assume it.

**Non-goals.** No change to how the individual optimiser solves (grid argmax plus λ bisection). No automatic creation of new rating variables in the deployed pipeline in the first release. No multi-constraint optimisation beyond what existing optimisers support (one constraint), though the maths generalises. No regulatory sign-off logic: the class provides controls and evidence, not compliance. No code changes until this design is approved.

## B2. The maths: curvature-weighted projection, Newton refinement and constraint handling

All derivations in this section are **[Derived]**: checked algebraically in the research notes, not taken from a source and not yet validated numerically. Supporting sourced results are cited where used.

**Notation, mapped to the repo.** Policy (row) $i=1..N$ has sample weight $w_i$. The grid is $a_1<\dots<a_K$ (`adjustment_factors`), with log-grid $u_k=\log a_k$. The objective and constraint arrays are $O_{ik}$ and $C_{ik}$ (`objective_array`, `constraint_array`). The repo's individual solver maximises $O_{ik}-\lambda C_{ik}$ per row and bisects $\lambda$ so that the weighted mean constraint hits the target (`individual_price_optimizer.py:132-195`). Define the per-row Lagrangian as a function of log-multiplier, $\ell_i(u;\lambda)=w_i\,[O_i(u)-\lambda C_i(u)]$, with $O_i(u)$ a smooth interpolant of row $i$ across the grid. The rating-factor class is $\eta_i = x_i^\top\beta + o_i$. Here $x_i$ is the one-hot indicator of row $i$'s category in each table (already encoded by `row_category_indices` in `_decision_space.py:108-194`), $\beta$ holds the log table values, and $o_i$ is the log of any fixed default contributions (rows whose index is −1 for some table). The deployed effective multiplier is $e^{\eta_i}$, which is exactly `_effective_multiplier`.

**Second-order loss and the right weights.** Let $u_i^*$ be the individual optimum at the solved $\lambda$, define the gradient $g_i(u)=\ell_i'(u)$ and curvature $h_i(u)=-\ell_i''(u)$, and suppose the optimum is interior, so $g_i(u_i^*)=0$. A Taylor expansion of the restricted Lagrangian $\Phi(\beta)=\sum_i \ell_i(\eta_i)$ gives

$$\Phi(\text{individual})-\Phi(\beta)\;\approx\;\tfrac12\sum_i h_i(u_i^*)\,\big(x_i^\top\beta+o_i-u_i^*\big)^2 .$$

Maximising the Lagrangian over the tariff class is therefore, locally, **weighted least squares of $\log m_i^*$ on the rating-factor design, with offset $o_i$ and weights $h_i=h_i(u_i^*)$**. This is the user's step 2 with the loss made precise. Four consequences follow.

1. **Weights must come from the Lagrangian, not from profit alone.** When the constraint binds, profit has a first-order term at $u^*$.
2. **Sample weights are already inside $h_i$, because $\ell_i$ includes $w_i$.** Curvature weighting nests exposure weighting.
3. **Under logit demand the weight has an intuitive closed form.** With logit demand in log price, the first-order condition is the Lerner rule, and the weight becomes $h_i=a\,q_iP_i(\beta_i-1)$: expected premium times (price sensitivity − 1), scaled by a constant $a$ that depends on the constraint type. Expected-written-premium weighting is therefore correct only when sensitivity is homogeneous. Exposure weighting has no justification from the objective. Policies that almost never convert get almost no weight, which is correct, because their $u^*$ is noise.
4. **The log scale is right.** The tariff is additive in log space, and the weights are invariant to the base price level.

The repo's demand model is an ONNX-exported H2O GBM (`.examples/models/motor_demand_onnx/`), not a logit, so in practice $h_i$ must be estimated from the grid (B3).

**Value-loss and capture diagnostics.** With the base at $u=0$ and the quadratic approximation valid over $[0,u^*]$, the individual uplift is about $\tfrac12\sum h_i u_i^{*2}$. The share captured by a fit $\hat\eta$ is then

$$\text{capture}\;\approx\;1-\frac{\sum_i h_i(\hat\eta_i-u_i^*)^2}{\sum_i h_i\,u_i^{*2}},$$

the **h-weighted uncentred $R^2$**. It is cheap, and it quantifies the "benefit lost" that Guven & McPhail described but never measured. It is reliable only for small moves (such as ±10% caps) and must be checked against exact rescoring. For a saturated cell model, the h-weighted within-cell variance of $u^*$ is the irreducible loss of the structure, which is the "price of the rating structure" made explicit.

**Newton/IRLS refinement converges to the true rating-factor optimum.** The one-shot fit is evaluated at the infeasible ideal point. Refinement re-evaluates gradient and curvature at the *deployable* prices. Let $\eta^{(k)}=X\beta^{(k)}+o$. Then $\nabla\Phi=X^\top g$ and $\nabla^2\Phi=-X^\top HX$ with $H=\mathrm{diag}(h_i(\eta_i^{(k)}))$. The Newton step is

$$\beta^{(k+1)}=\arg\min_\beta \sum_i h_i\big(z_i - x_i^\top\beta - o_i\big)^2,\qquad z_i=\eta_i^{(k)}+\frac{g_i(\eta_i^{(k)})}{h_i(\eta_i^{(k)})}.$$

This is weighted least squares on a working response, exactly the form of Green's general IRLS, which "ha[s] the form of normal equations for a weighted least squares regression". With exact second derivatives it is Newton–Raphson, "a quadratic method, so that convergence will be rapid near the solution, but may not be obtained at all far from this point" ([Green 1984 §1.2–1.3](https://people.maths.bris.ac.uk/~mapjg/papers/IRLS.pdf)). **The user's distillation step is iteration 0 of this scheme**: at $\eta=u^*$ every $g_i=0$, so $z=u^*$. Iterating removes the quadratic-approximation bias and lands on a stationary point of the restricted Lagrangian, the same KKT point SLSQP targets. It uses the known Hessian $X^\top HX$ instead of a BFGS estimate. The cost per iteration is one sparse WLS solve of size $p$ (decision parameters), plus $O(N)$ interpolation.

Away from the optimum, $h_i$ can be zero or negative: logit profit is not concave in log price globally, and policies held flat by caps have $h\approx0$. The safeguards are a floor $h_i\leftarrow\max(h_i,\varepsilon)$ (a Levenberg–Marquardt / Fisher-scoring-like step), or the frozen curvature $h_i(u_i^*)$ (quasi-Newton), plus step-halving on the exact $\Phi$, as Green recommends. Correlated factors make $X^\top HX$ ill-conditioned, and a small ridge (credibility shrinkage) fixes that.

**Constraint recalibration: four options ranked by quality.** The $\lambda$ solved for unrestricted prices is generally *not* the restricted problem's multiplier: the tariff cannot target high-leverage policies individually, so a different shadow price is needed. Its sign is problem-specific. Options:

| Option | Mechanism | Reaches restricted optimum? | Cost |
|---|---|---|---|
| **Nested λ bisection** (recommended default) | Outer bisection on λ; inner IRLS to convergence, warm-started | Yes, if the inner solve is global. Achieved constraint is monotone in λ (the optimality inequalities give $(\lambda_1-\lambda_2)(V_1-V_2)$ of fixed sign). By Everett each inner solution is exactly optimal at the level it attains ([Everett 1963](https://pubsonline.informs.org/doi/10.1287/opre.11.3.399)) | ~20–40 outer × few inner WLS |
| **Joint SQP (bordered KKT)** | Newton on $(\beta,\lambda)$: $\begin{bmatrix}-X^\top HX & X^\top J\\ J^\top X&0\end{bmatrix}\begin{bmatrix}d\beta\\d\lambda\end{bmatrix}=\begin{bmatrix}-X^\top g\\V^*-V(\beta)\end{bmatrix}$, with $J_i=\partial C_i/\partial\eta_i$ | Yes, quadratically near the solution; extends to several constraints | One bordered solve per step |
| **Global level offset** | 1-D root-find on a scalar applied to the level, keeping relativities | No. Optimal only if the constraint gradient lies along the level direction | Trivial; fallback only |
| **Re-distil at new λ** | Recompute λ, re-solve individuals, refit | No. Converges to the h-projection of $u^*(\lambda)$, never uses $g$ at deployed prices | Moderate; not recommended |

Direct SLSQP or `trust-constr`, warm-started from the distilled fit, reaches the same KKT point when started in the same basin. `trust-constr` can take the exact Hessian. This becomes the "polish" option and a benchmark rung.

**Caps, ENBP and grid corners as censored targets.** If a policy's individual optimum sits at a *business* cap $b_i$ (KKT: $g_i(b_i)\ge0$) and caps are enforced at deployment by clipping, its local loss is $\tfrac12 h_i(\min(\eta_i,b_i)-b_i)^2+g_i\,(b_i-\min(\eta_i,b_i))$. That is zero once the tariff overshoots the cap and positive below it, a one-sided, Tobit-like loss. A two-sided fit to $u^*=b_i$ pulls relativities toward the middle in cells with many capped policies. In IRLS this is simple: policies beyond a binding cap get $g=h=0$ at that iteration. This matches the existing rating-factor objective, because `np.interp` clamps beyond the grid ends so the response is flat there (`rating_factor_price_optimizer.py:17-23`). If instead the corner is only a *search-grid* artefact, the optimum lies outside the grid and the target is uninformative. Then either widen the grid, or use the one-step latent target $b_i+g_i(b_i)/h_i(b_i)$ when $h_i(b_i)>0$. The ENBP ceiling in the multi-period individual optimiser (`-inf` masking, `multi_period_individual_price_optimizer.py:477-508`) is a business cap and should be treated as censoring.

**Model class: GLM is exact; GBM is for discovery.** A Gaussian WLS on $\log m$ with one-hot (or spline) rating factors is not an approximation to "a GLM on $m$". It *is* the deployable multiplicative structure, and h-weighting makes it the second-order-correct fit. A log-link Gamma GLM on $m$ would impose variance-function weights and should be avoided unless its weights are overridden with $h$. Penalties drop into each IRLS step as penalised WLS, a proximal Newton step. Because the data term is approximately profit lost, **the penalty strength is denominated in currency**: "merge two adjacent bands if doing so costs less than £X of expected profit" becomes an explicit rule. The penalties map as follows:

- ridge corresponds to credibility shrinkage;
- fused lasso corresponds to automatic banding, as in SMuRF ([Devriendt et al.](https://arxiv.org/abs/1810.03136)) and Akur8's derivative lasso ([CAS RPM 2023](https://www.casact.org/sites/default/files/2023-04/M-2_Penalized_Regression_Between_Credibility_and_GBMs.pdf));
- second differences correspond to smooth curves;
- isotonic constraints correspond to monotonicity.

A GBM given a custom objective returning $g_i$ and $h_i$ makes each boosting round a functional Newton step on the true restricted Lagrangian. XGBoost's second-order objective has exactly this form ([Chen & Guestrin 2016](https://arxiv.org/abs/1603.02754)). It is the tree analogue of the IRLS loop and optimises profit directly, with no distillation target.

A GBM given only the existing table keys adds nothing: on one-hot categoricals with depth-1 trees it collapses to the GLM. Its value comes from being fed *raw* features (for example continuous driver age rather than the six `pd.cut` bands) to discover better bands or interactions. Discovery then needs a conversion to tables: depth-1 trees or an EBM, band the shape functions ([Nori et al.](https://arxiv.org/abs/1909.09223)) or use maidrr-style PDP segmentation ([Henckaerts et al.](https://arxiv.org/abs/2007.06894)), then **refit the banded GLM with the decision objective**. Never fit an MSE to GBM predictions, which adds a second, uncontrolled approximation gap. The converted tables must always be the thing evaluated.

**Non-convexity and noise.** With one coupling constraint and separable per-policy problems, the Shapley–Folkman bound limits the λ-bisection duality gap by roughly two policies' worth of non-convexity, which is negligible at scale ([Kerdreux, Colin & d'Aspremont](https://arxiv.org/abs/1712.08559)). This applies to the individual stage only. The restricted $\Phi(\beta)$ is not separable, so local optima are possible, and the design uses multiple starts: the distilled fit, the current rating book, and all-ones. Elasticity noise makes $u^*$ explode as $|\varepsilon|\to1$, where $h\to0$, so curvature weighting down-weights exactly the noisiest targets. Profit reported under the same demand model used to optimise is optimistic, the optimiser's curse ([Smith & Winkler 2006](https://pubsonline.informs.org/doi/10.1287/mnsc.1050.0451)). Evaluation must use perturbed or independent demand (B5).

## B3. Grounding in the codebase: five facts that shape the build

**First: λ is computed but thrown away.** `PriceOptimizerIndividual.optimize` keeps `lam` and `best_indices` as locals and returns only `optimal_multipliers`, `output_dataframe` and `summary` (`individual_price_optimizer.py:147-195`). The distiller needs both. The proposed fix is additive and backward-compatible: add `"lagrangian_lambda"` and `"optimal_indices"` to the result dict and to `self.output`. Because the grid is discrete, the constraint is a step function of λ (the tests use `tol=0.02` for this reason, `tests/test_multi_period_individual.py:167-214`). Any λ inside the final bracket gives the same argmax, so the design should record the bracket and use its midpoint. Two related constraints: the solver raises `ValueError` on non-convergence with no closest-solution fallback, and notebook 03 needed `lagrangian_lambda=(-1e5, 1e5)`. The distiller should either expose those kwargs or catch and widen.

**Second: curvature must be estimated from the (N, K) grid, and the existing rating-factor objective is piecewise linear.** The grid is in multiplier space, often uniform (step 0.005 in notebook 02; 0.01 in notebook 03), so it is non-uniform in $u$. The estimators are:

- **Three-point estimator (simplest).** Fit a parabola through $(u_{k^*-1},u_{k^*},u_{k^*+1})$ of $\ell_i$ with unequal spacing.
- **Regret-fit estimator (more robust).** Least-squares fit of $\ell_i(u_{k^*})-\ell_i(u_k)\approx\tfrac12h_i(u_k-u_{k^*})^2$ over a window. This uses the regret curve, which the codebase notes identify as the natural deviation cost.
- **IRLS evaluation at non-grid $\eta$.** Each row needs a smooth per-row interpolant in $u$ (local quadratic or monotone cubic) supplying $g$ and $h$.

**[Derived]** The existing `PriceOptimizerRatingFactor` linearly interpolates each row (`rating_factor_price_optimizer.py:17-23,184-195`). Its objective is therefore piecewise linear in every parameter, with zero curvature between grid points and kinks at every grid point. That is a plausible, untested reason SLSQP behaves poorly there, since SLSQP assumes smoothness. The design keeps the smooth surrogate *only* for computing steps. Step acceptance, the final objective and all reported numbers use the inherited linear-interpolated `_objective_fn` and `_constraint_value`, so comparisons with the existing optimiser stay like-for-like.

**Third: flat policies are common and must get near-zero weight.** In notebook 03, renewal cap/cup rules hold **81.6%** of the 0–5 tenure band (52,785 vehicles) and **62.0%** of the 6–10 band at the same offered premium across the whole grid (cells 23–24, 30). For such rows `argmax` ties resolve to the *lowest index*, so without the L2 penalty their "optimal multiplier" is the grid floor: an arbitrary target. An unweighted regression would drag tenure relativities toward it. Curvature (or regret) weights are ≈0 for these rows, which fixes it. The class should also flag rows with `isclose(row.max(), row.min())` and report their share.

**Fourth: the decision space has no free intercept, and level allocation interacts with bounds.** Each table's one-hot columns sum to one for matched rows. With $F$ tables the design has $F-1$ redundant level directions, and there is no separate base level (`_decision_space.py`). The overall level from the fit must be placed somewhere. The options are:

- **`"spread"` (default).** Split the log level equally across tables.
- **A named table.** Put the whole level into one table.
- **Identification by h-weighted zero-mean.** Constrain the log relativities of every table but one.

Because bounds apply per parameter (default `(0.8, 1.2)` per table row, `_decision_space.py:260-279`), allocation is not cosmetic. A +15% level shift put into one table can hit its upper bound while spreading it would not. Bounds become box constraints on $\beta$ in log space, $\log lo\le\beta_j\le\log hi$, and each WLS step becomes a bounded least-squares problem solved by `scipy.optimize.lsq_linear` on $\sqrt{h}$-scaled sparse rows. Rows whose category falls back to a table default keep that factor fixed as an offset $o_i$. They still inform the other tables and still count in the constraint, so they should not be dropped.

**Fifth: deployment, warm starts and dependencies are mostly in place.** `from_pipeline` parses a pure-product `RatingTablesLayer` into the decision space, and `to_rating_tables` / `to_layer` rebuild it (`_decision_space.py:281-419`). Notebook 02 deploys with `remove_parameter` / `add_parameter` and rescores with `predict` (cell 30). Only one small change is needed for the benchmark's warm-start rung: `PriceOptimizerRatingFactor.optimize` hard-codes `x0=self.input.initial_flat` (`rating_factor_price_optimizer.py:197-256`), whereas the multi-period version already accepts `x0` (`multi_period_rating_factor_price_optimizer.py:607-760`). Adding an optional `x0` is additive. Dependencies are `numpy, pandas<3, mlflow, tqdm, scipy, numba`, and no model is fitted anywhere in the repo (`pyproject.toml:5-69`), so the GLM path must be numpy/scipy only: sparse one-hot, `lsq_linear`, an optional ridge via an augmented system. LightGBM or XGBoost would be a new lazy-imported optional extra (`gbm = [...]`), following the `h2o` / `onnx` pattern.

## B4. Proposed API and module layout

**Class placement.** Introduce `PriceOptimizerRatingFactorDistilled(PriceOptimizerRatingFactor)` in a new module `src/open_rating_engine/optimization/distilled_rating_factor_price_optimizer.py`, with `__all__ = ["PriceOptimizerRatingFactorDistilled"]`.

Subclassing `PriceOptimizerRatingFactor`, rather than only `_RatingFactorDecisionSpace` as the codebase notes first suggested, gives four things for free:

- the constructor and validation, including `default_multipliers` and `regularizer`;
- `from_pipeline`;
- `to_rating_tables` / `to_layer`;
- **the identical `_objective_fn` and `_constraint_value`**, which makes the benchmark like-for-like by construction.

It also gives `super().optimize(..., x0=...)` as the SLSQP polish step. Internally the class builds a `PriceOptimizerIndividual` from the same arrays, following the delegation precedent in `PriceOptimizerIndividualMultiPeriod._make_inner` (`multi_period_individual_price_optimizer.py:545-565`).

The alternative, a `method="distill-newton"` flag on the existing class, was rejected for three reasons. The result payload differs (inner individual result, λ path, iteration log). The kwargs differ. And the characterisation tests lock the existing class's 15 `self.input` attributes (`tests/test_rating_factor_optimizer.py`, `_INPUT_ATTRS`), so the subclass must store its extras on `self.parameters` and `self.output`, never on `self.input`.

**Public surface (signatures for design review, not implementation):**

```text
PriceOptimizerRatingFactorDistilled(
    adjustment_factors, objective_array, constraint_array,
    rating_factors, initial_multipliers,
    sample_weights=None, reporting_arrays=None,
    regularizer=None, default_multipliers=None)          # identical to parent

PriceOptimizerRatingFactorDistilled.from_pipeline(...)    # inherited, unchanged

.optimize(target_constraint, *,
    bounds=(0.8, 1.2),
    weighting="curvature",      # "none" | "sample" | "curvature" | "regret"
    curvature_estimator="three_point",   # | "regret_fit"
    curvature_floor=1e-12,
    refine="newton",            # "none" (one-shot) | "newton" | "slsqp_polish" | "newton+slsqp"
    recalibration="lambda",     # "lambda" (nested bisection) | "sqp" | "level" | "none"
    level_allocation="spread",  # | "<table name>"
    censoring="auto",           # "auto" | "business_cap" | "grid_artifact" | "off"
    frozen_factors=(),          # tables held at initial values (e.g. tenure)
    ridge=0.0,                  # currency-denominated shrinkage on log relativities
    max_refine_iter=25, refine_tol=1e-8, max_step_halvings=10,
    individual_kwargs=None,     # tol, max_iter, lagrangian_lambda for the inner solve
    save_to_log=True)
  -> {"optimal_multipliers", "output_dataframe", "summary", "result",   # parent keys
      "individual": <inner result incl. lagrangian_lambda>,
      "lagrangian_lambda": float,                       # restricted λ
      "iterations": DataFrame(iter, lambda, Phi, constraint, step, kkt_residual),
      "diagnostics": DataFrame}                         # see below

.distill(target_constraint=None, **kwargs)   # one-shot only (refine="none", recalibration="none"); for ladders
.calculate_efficient_frontier(target_constraint_range, **optimize_kwargs)
     # warm-starts each target from its neighbour; checks slope ≈ −λ
.diagnostics()  # last run: uplift capture (approx and exact), h-weighted R²,
                # share flat/censored rows, per-table loss contribution,
                # constraint gap, KKT residual ‖Xᵀg − λXᵀJ‖, runtime
```

The `summary` row keeps the parent columns (`method`, `constraint_gap`, `result_success`, `result_message`, `result_nit`) and adds `capture_vs_individual`, `capture_approx`, `restricted_lambda`, `individual_lambda`, `n_refine_iter` and `share_flat_rows`, so the existing `optimization_scoring_history` and frontier code keep working. The class should also write a provenance string into the deployed layer's `description` (via `to_layer`) recording that the overlay is demand-derived, plus the λ, weighting and data snapshot. That gives auditors a lineage marker inside the pipeline itself.

**Module layout and touched files.**

| File | Change | Type |
|---|---|---|
| `opt/distilled_rating_factor_price_optimizer.py` | New public class | New |
| `opt/_curvature.py` | Per-row $g,h$ in log space from (N,K) grids; smooth per-row interpolant; flat and censored row flags | New, private |
| `opt/_weighted_projection.py` | Sparse one-hot design from `row_category_indices`, offsets, level allocation, bounded/ridge WLS (`lsq_linear`), bordered KKT solve | New, private |
| `opt/individual_price_optimizer.py` | Return and store `lagrangian_lambda`, `optimal_indices`, final bracket | Additive |
| `opt/rating_factor_price_optimizer.py` | Optional `x0=None` in `optimize` | Additive |
| `opt/__init__.py` | Lazy `attach` entry and `TYPE_CHECKING` import | Additive |
| `tests/test_public_api.py` | Register module | Additive |
| `tests/test_individual_price_optimizer.py` | First direct tests of `PriceOptimizerIndividual` (currently tested only indirectly; `tests/test_optimization.py` refers to `test_individual_*` files that do not exist) | New |
| `tests/test_distilled_rating_factor_optimizer.py` | See B6 | New |
| `README.md` | Row in the optimiser table | Additive |
| `.examples/05_optimization_rating_factor_distilled.ipynb` | Benchmark and walkthrough | New |
| `docs/design/distilled_rating_factor_optimizer.md` | This design, numbered § for docstring references (the `docs/` folder cited by existing docstrings is not committed) | New |
| `pyproject.toml` | Version 3.2.0; later `gbm = ["lightgbm"]` extra (phase 5 only) | Additive |

No Rust (`scorer/`) changes are needed. The output is an ordinary `RatingTablesLayer`. A `GlmScoring` layer with `as_factor` terms is a second, also Rust-exportable route, but it changes the layer type and is not the default.

**Multi-period.** Phase 6 would offer `PriceOptimizerRatingFactorDistilled.warm_start_multi_period(...)`. It distils the per-policy lifetime optima from `PriceOptimizerIndividualMultiPeriod` (which already produces per-policy lifetime `(N, K)` arrays via `_build_lifetime_arrays`) and passes the result as `x0` to `PriceOptimizerRatingFactorMultiPeriod.optimize`, whose `x0` hook exists for exactly this purpose. Whether the lifetime arrays are exact enough to run the full IRLS loop for a time-constant overlay, rather than only providing a warm start, is an open question. The multi-period rating-factor module abandons precomputation because renewal conversion depends on year-on-year price change. Treat the distilled result as a warm start until forward simulation validates it.

## B5. Benchmark plan: one book, one grid, one ladder

The notebooks' headline numbers cannot be compared directly. Notebook 02 reports **+1.57%** expected profit for the rating-factor optimiser on the **origination** book (3,691 policies, 32,253 risks). Notebook 03 reports **+3.31%** for the individual optimiser on the aged **renewal** book (9,999 policies, 86,889 risks) (`.examples/02…ipynb` cells 22–34; `.examples/03…ipynb` cells 26–42). Every method in the benchmark must therefore use the **same book, the same `simulate_adjustment_grid` output, the same target constraint and the same scoring functions**. The primary book is origination with notebook 02's grid (0.80–1.25, step 0.005, 91 points) and its 9-row `risk.demand_multiplier` layer (age × tenure). The secondary book is renewal with notebook 03's grid, which stresses flat and capped rows. A synthetic suite adds the cases that need ground truth, below.

**Ladder (all at matched constraint):**

| Rung | Method | Role |
|---|---|---|
| 0 | Baseline (all 1.0) | Zero point |
| 1 | Uniform level change hitting the target | Naive floor |
| 2 | `PriceOptimizerRatingFactor` SLSQP (cold) | Incumbent |
| 3 | `PriceOptimizerRatingFactor` Nelder-Mead + penalty | Incumbent (notebook 02 setting) |
| 4 | Distil, unweighted (`weighting="none"`) | The literature's "naive" method |
| 5 | Distil, sample-weighted | Common practice |
| 6 | Distil, curvature-weighted, one-shot | Proposal step 2 |
| 7 | Rung 6 + level recalibration | Cheap constraint fix |
| 8 | Rung 6 + Newton/IRLS + nested λ | Proposed default |
| 9 | Rung 6 as `x0` for SLSQP polish | Warm-start variant |
| 10 | `PriceOptimizerIndividual` | Upper bound (structural ceiling) |

**Metrics.**

- **Uplift capture** with two denominators. Against individual: $(\Pi_m-\Pi_0)/(\Pi_{ind}-\Pi_0)$. Against the best restricted optimum found. The pair separates the "cost of the structure" from the "cost of the heuristic".
- **Approximate capture against exact capture**, to validate the h-weighted $R^2$ identity.
- **Constraint error** before and after recalibration. A method that misses the target is compared with the frontier point at its *achieved* value.
- **Frontier gap**: vertical distance from each method's (constraint, profit) point to the restricted frontier, with the individual frontier overlaid. Check that the frontier slope matches −λ.
- **Rescoring parity**: the interpolated estimate against `pipeline.predict` after `to_layer` deployment.
- **Robustness**: holdout policies; bootstrap of policies; and perturbed demand, for example scaling each row's response curve or re-scoring with an alternative demand model. Report the optimism (in-model minus out-of-model profit).
- **Stability**: per-relativity bootstrap standard deviation.
- **Dislocation**: the distribution of $\log(P_{new}/P_{old})$ by segment and the share capped.
- **Fairness and regulation**: expected-loss-ratio dispersion by tenure and channel, and a renewal ENBP check.
- **Runtime**: wall-clock, objective evaluations (SLSQP), IRLS/λ iterations, KKT residual at termination.

**Synthetic ground-truth suite.** Build logit-demand books where $h_i=a\,q_iP_i(\beta_i-1)$ is known in closed form, in three cases:

- **Well-specified.** Individual optima are exactly a product of table relativities. Every rung from 6 onward must recover them, and capture must be ~100%.
- **Misspecified.** Optima depend on an unrated variable. This tests that the irreducible loss equals the h-weighted within-cell variance.
- **Heterogeneous sensitivity.** Tests whether curvature weighting beats premium weighting.

Then scale $N$ (10³ → 10⁶) and decision parameters $p$ (9 → ~500 via finer bands and more tables). The working hypothesis is that SLSQP's cost grows with $p$ through finite-difference gradients and a dense quasi-Newton matrix, while IRLS cost is dominated by sparse $O(Np)$ solves. The research notes do not record whether `PriceOptimizerRatingFactor` passes an analytic `jac` to SciPy. Confirm this before attributing the slowness.

**Hypotheses to test, stated before the results:**

1. Curvature-weighted one-shot capture exceeds unweighted capture, most of all on the renewal book's flat rows.
2. Rung 8 matches rung 2's objective to within interpolation tolerance when SLSQP converges, and exceeds it when SLSQP stalls.
3. Rung 8 converges in fewer than ~10 Newton steps per λ, with a runtime advantage that grows with $p$.
4. The approximate capture identity tracks exact capture within a few points under ±10% caps.
5. The ceiling gap (rung 10 minus rung 8) on the 9-row layer is large. That would be the quantitative case for the GBM discovery phase.

## B6. Governance and regulatory controls built into the class

The controls follow the NAIC, EIOPA and FCA expectations summarised in Part A. They are evidence-generating features, not compliance guarantees.

**Excluded or frozen factors.** `frozen_factors` holds named tables (for example `customer_tenure_band`) at their initial values. Those tables then enter as offsets, so the demand overlay cannot express tenure, renewal-status or inertia effects. This should be the default in the notebook 05 example, with a markdown cell explaining why: EIOPA para 3.8, FCA ENBP and the Irish price-walking ban.

**Corridors.** Per-table bounds can be set to the cost-indicated corridor rather than a symmetric ±20%. NAIC para 42 lists "between the current and actuarial indicated factors" as a regulatory option.

**Currency-unit penalties.** Banding and shrinkage choices are recorded as "this simplification costs £X of expected profit". That is an auditable rationale of the kind EIOPA's explainability expectation calls for.

**Lineage.** Each run's λ (individual and restricted), weighting, censoring mode, grid and frozen factors are stored on `self.output` and summarised in the deployed layer's `description`. This supports ASOP 56-style model documentation and the NAIC option requiring disclosure "of which rating factor or factors are affected by price optimization, the size of the impact".

**Outcome reports.** A `diagnostics()` table gives per-table contribution to uplift, dislocation quantiles, expected-loss-ratio dispersion by segment, and a decomposition of each relativity into a cost-indicated part and a demand-driven part.

**Jurisdiction warning.** The class docstring and README row should state plainly that the deployed factors are demand-derived. In jurisdictions that prohibit factors based on price optimisation (the 2014–2016 state actions in Part A, and likely Ontario auto), the method should not be used to set filed rates.

**Distillation fidelity.** Fidelity (capture against individual) is reported as a *diagnostic*. It is never a target to maximise for its own sake. The regulatory notes recommend this, because maximal fidelity to a per-policy demand optimum is exactly what a regulator would call laundering.

## B7. Phased implementation plan with tests

| Phase | Scope | Tests (all offline, deterministic, `tiny`-style fixtures) |
|---|---|---|
| **0. Prerequisites** | Return `lagrangian_lambda`, `optimal_indices`, bracket from `PriceOptimizerIndividual`; optional `x0` in `PriceOptimizerRatingFactor.optimize`; first direct `PriceOptimizerIndividual` tests | Existing suite unchanged (backward compatibility); new keys present; λ reproduces `best_indices`; `x0=None` equals current behaviour bit-for-bit |
| **1. One-shot distillation** | `_curvature.py` (three-point and regret-fit $h$, flat flags); `_weighted_projection.py` (sparse design, offsets for defaults, level allocation, bounded WLS); `distill()`; level recalibration; `to_layer` round trip | **Exact recovery**: optima constructed as a product of relativities are recovered to machine tolerance under every weighting. **Flat rows** get zero weight and do not move relativities. **Defaults**: a row-'D'-style default contributes only an offset. **Bounds** respected. **Level allocation** `"spread"` vs named table gives an identical effective multiplier when bounds do not bind. Round trip via the `_StubPipeline` fixture |
| **2. Newton refinement and λ** | IRLS loop with floor, step-halving and frozen-Hessian fallback; nested λ bisection; censoring; iteration log; KKT residual | **Agreement**: on small smooth synthetic problems, rung 8 matches a tightly converged `trust-constr`/SLSQP solution to tolerance. **Monotonicity** of the constraint in λ. **Censoring**: one-sided loss leaves capped cells' relativities unbiased versus a two-sided fit. **Step-halving** never decreases $\Phi$ |
| **3. Frontier and SQP option** | `calculate_efficient_frontier` with warm starts; bordered-KKT `recalibration="sqp"`; slope check | Frontier non-dominated; finite-difference slope ≈ −λ; SQP equals nested bisection |
| **4. Penalties and governance** | Ridge (currency units); `frozen_factors`; corridor bounds; diagnostics table; lineage in `description`; optional fused-lasso banding (proximal step) | Ridge → 0 recovers phase-2 solution; frozen tables are bit-identical to input; diagnostics sum to the total uplift |
| **5. GBM discovery (optional extra)** | `gbm` extra; custom $(g,h)$ objective; depth-1 / interaction-constrained boosting on raw features; banding proposal; decision-objective GLM refit on proposed bands; **report only** (no automatic pipeline edits) | Lazy import guarded; on synthetic data with a hidden interaction, the proposal recovers it; the refit is evaluated on tables, not on GBM predictions |
| **6. Multi-period warm start** | Distil lifetime optima from `PriceOptimizerIndividualMultiPeriod` into `x0` for `PriceOptimizerRatingFactorMultiPeriod` | With `n_periods=1, r=0` reduces to the single-period result (mirrors the existing keystone test); warm start never worsens the final objective |
| **7. Release** | Notebook 05 benchmark; README row; `docs/design/…md`; version 3.2.0, version in the commit subject | CI matrix 3.10–3.12 green; `tests/test_public_api.py` updated |

Phases 0–2 deliver the core claim and the benchmark. Phases 3–4 make it production-grade. Phases 5–6 are research extensions.

## B8. Risks and open questions

**Methodological risks.**

- **Large moves.** The quadratic approximation fails for large moves. Newton refinement fixes the *solution* but not the *capture identity*, so exact rescoring is the arbiter.
- **Local optima.** Non-concave $\Phi(\beta)$ can trap Newton in a local optimum. Mitigate with multiple starts and step-halving.
- **Grid and interpolation effects.** Discrete-grid λ brackets and the piecewise-linear interpolation of the existing objective can make the restricted optimum ill-defined at the grid resolution. If grid spacing dominates, the benchmark may show "ties" that are really interpolation artefacts.
- **Weighting is the method's distinguishing component.** If the codebase's GBM demand model gives near-homogeneous sensitivity, curvature and premium weighting will barely differ, and the visible gain will come from the Newton loop, not the weights.
- **Optimiser's curse.** This affects every rung equally, but the ceiling (individual) is most exposed to it, which can overstate the structural gap.

**Product and regulatory risks.**

- **Laundering perception.** The method can be presented as "not price optimisation" when it is. The design counters this with the lineage marker, frozen-factor defaults and explicit docstrings.
- **Earnix competition.** Earnix could combine its ratebook optimiser and its 2026 distiller and market the pipeline. Any public write-up should rest novelty on the weighting, the convergence, the measured capture and open availability.

**Open questions for the owner.**

1. Is the user's experience that SLSQP "falls short" a shortfall against the *restricted* optimum (a solver problem, which this design fixes) or against the *individual* optimum (structural, fixable only with more structure)? The benchmark answers this, and it decides whether phase 5 is needed.
2. Should the default refinement be nested λ bisection (simple, robust) or bordered SQP (faster, multi-constraint-ready)?
3. Should `frozen_factors` default to any table whose name matches tenure or renewal patterns, or must the user always opt in?
4. Is a `GlmScoring` deployment route wanted in addition to `RatingTablesLayer`?
5. Biggs et al.'s appendix 2 pitfall example was not retrieved. Confirm that curvature weighting addresses it before citing it as an answer.
6. The 2013 Anderson/McPhail RPM deck was not retrieved. It may contain a weighting scheme, and a targeted search should precede any external novelty claim.
7. Do the multi-period lifetime arrays support full IRLS for time-constant overlays, or only warm starts?

**Claim status.**

| Claim | Status |
|---|---|
| Two-stage concept exists (2013–2018) | Sourced |
| Vendors offer ratebook modes; solvers undisclosed | Sourced (some via snippets) |
| Earnix 2026 distillation targets ML models, not optimiser outputs | Sourced (absence of statement) |
| No open-source two-stage implementation | Sourced (search-limited) |
| Curvature-weighted WLS is second-order optimal | Derived, not validated |
| IRLS converges to restricted KKT point | Derived from standard Newton/IRLS theory (Green 1984 sourced) |
| Logit closed form $h=a\,qP(\beta-1)$ | Derived |
| Capture ≈ h-weighted uncentred $R^2$ | Derived, not validated |
| Piecewise-linear objective hampers SLSQP | Derived hypothesis, untested |
| US ban-state definitions reach factors | Sourced (CA, NY, WA text); application to distillation is inference |
| Repo facts (λ discarded, no intercept, flat rows, deps) | Sourced from repo inspection |

## Conclusion

The idea's history changes what is worth building. The concept has been public since 2013, and the ML literature has already labelled its plain form naive, so the value lies entirely in the step everyone skipped. The key insight is that a correctly weighted distillation *is* the first Newton step of direct rating-factor optimisation. Iterated, it becomes an exact, fast solver for the restricted problem, and its residuals measure how much of the individual uplift the tariff can never reach. That turns a heuristic into both a solver and a diagnostic. It also changes the business question from "how do we approximate individual pricing?" to "which additional rating structure is worth its cost in profit, complexity and regulatory exposure?". The currency-denominated penalty and the GBM discovery phase answer that question directly.

The regulatory finding argues for building this as transparent infrastructure, not as a compliance workaround. Where regulators test mechanism, the demand provenance survives distillation. Where they test outcomes, the method's real advantage is that it makes ENBP checks, guardrails, frozen tenure factors and impact disclosure cheap to produce. An open-source, benchmarked implementation that reports its own capture and lineage would be a genuine contribution. Phases 0–2, plus a same-book benchmark, are enough to show whether the derived maths holds.
