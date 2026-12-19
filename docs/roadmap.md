# TFM Toolkit benchmark roadmap

**Start here → [01 · Reproduce the ADBench baseline](#01-adbench-baseline).**
Work down the checklist. Check an item when its evidence is linked beside it.
If a target is missed, record the result and the next experiment. Keep the
target open until it passes or a documented decision retires it.

| Order | Deliverable | Target at a glance |
| --- | --- | --- |
| [00](#00-engineering-foundation) | Engineering foundation | Installed wheel, offline CI and Studio preview |
| [01](#01-adbench-baseline) | Reproducible ADBench baseline | Isolation Forest AUROC ≈ 0.722 |
| [02](#02-anomaly-detection) | Anomaly detection | AUROC ≥ 0.780 and AP ≥ 0.390 |
| [03](#03-anomaly-explanation) | Anomaly explanation | Hit@3 ≥ 85% |
| [04](#04-conditional-distributions) | Conditional distributions | Relative CRPS ≤ 0.98 |
| [05](#05-imputation) | Imputation | NRMSE ≤ 0.630 and accuracy ≥ 65% at 30% missing |
| [06](#06-treatment-effects) | Treatment effects | Test √PEHE ≤ 0.55 on IHDP and ≤ 0.40 on ACIC |
| [07](#07-conditional-independence) | Conditional independence | Type I error ≤ 6% and power ≥ 85% |
| [08](#08-causal-discovery) | Causal discovery | Skeleton F1 ≥ 0.85 |
| [09](#09-synthetic-data) | Synthetic data | Downstream performance retention ≥ 95% |
| [10](#10-root-cause-analysis) | Root cause analysis | Root cause Hit@3 ≥ 80% |
| [11](#11-existing-workflows) | Existing workflows, in parallel | Quality, fidelity, stability and cost |

## How to close a milestone

Targets are proposals. Published reference scores belong to the named protocols.
Use development data to check feasibility, then freeze the protocol, thresholds
and independent test set before the final run. Record any revisions and reasons.

- Use the official Causilo backend first. Keep algorithms independent of the
  backend where possible. Use TabSil and TabPFN Extensions as external comparisons.
- Follow [Tool evaluation](benchmarking.md) and [Licensing](licensing.md).
  Record the dataset revision, split IDs, seeds, model checkpoint, hardware,
  dependencies, command and commit. Match data and compute budgets across methods.
- Include a classical baseline, a relevant TFM baseline and a same-Causilo
  control where available. Report failures, latency, peak memory and model calls.
- Average seeds within each dataset. Report per-dataset scores, the macro mean
  and paired 95% bootstrap intervals over datasets. For simulations, resample
  independent graphs or realizations. Claim superiority only when supported.
- Link a runnable benchmark, a public example and the measured report. Use
  [benchmarks](../benchmarks/) for runners and [evaluations](../evaluations/)
  for reports. Keep raw data and large outputs outside Git.

## 00 Engineering foundation

- [x] **00a** Document [architecture and package boundaries](architecture.md).
- [x] **00b** Define [public API and result conventions](development.md#public-api-and-results).
- [x] **00c** Document the path from [experiments](../experiments/) to
  reproducible benchmarks, reviewed reports and the installed library.
- [x] **00d** Lock the [development tools](../pyproject.toml) and check lint,
  format, types, wheel installation, tests and examples in [CI](../.github/workflows/contract.yml).
- [x] **00e** Record [benchmark runs](benchmarking.md#record-a-run) and
  [test failures and overwrite protection](../tests/integration/test_benchmark_record.py).
- [x] **00f** Configure the [Studio manifest](../nums.yaml) and verify
  the [one-GPU preview](benchmarking.md#nums-studio). GPU execution is pending.
- [x] **00g** Review the existing [prediction workflow](prediction-analysis.md)
  and [compatibility paths](../tests/integration/test_compatibility.py).
  On revision 92c6f8a, the installed wheel passed 40 tests, four offline
  examples and the synthetic benchmark on both Python 3.10 and 3.13.
  Model-level validation remains tracked in [11](#11-existing-workflows).

## 01 ADBench baseline

- [ ] **01a** Pin the [12 datasets and split recipe](https://github.com/aiden-jeon/tabsil/blob/0e9c3f2/training/src/tabsil_train/benchmarks/unsupervised/adbench.py).
  Record checksums, licenses and source families. Reserve disjoint families for validation.
- [ ] **01b** Build the offline split and metric checks. Use seeds 1–3, at most
  10,000 rows, stratified 70/30 splits and training-only MinMax scaling.
  Keep contamination in training. Hide labels from the detector.
- [ ] **01c** Run Isolation Forest across all 36 splits. Compare each split
  with the [reference CSV](https://github.com/aiden-jeon/tabsil/blob/0e9c3f2/training/src/tabsil_train/benchmarks/unsupervised/adbench_reference/anomaly.csv).
  Investigate macro deviations above 0.005 from AUROC 0.722 or AP 0.358.
- [ ] **01d** Publish the reproduction report and freeze the comparison
  against ECOD, Isolation Forest, TabPFN Extensions and TabSil.

## 02 Anomaly detection

- [ ] **02a** Implement a conditional score using class probabilities and
  regression quantiles. Exclude each scored training row from its own context.
- [ ] **02b** Check Causilo embedding access. Compare embedding kNN, conditional
  scores and a hybrid under matched budgets. Record unsupported variants.
- [ ] **02c** Freeze one variant. Measure macro AUROC and average precision
  on the 12 tables. Minimum 0.730 / 0.360, target 0.780 / 0.390, stretch
  0.820 / 0.430. [TabSil reports 0.769 / 0.376](https://github.com/aiden-jeon/tabsil/blob/0e9c3f2/docs/task-results.md#outlier-detection-adbench).
- [ ] **02d** Validate on the untouched source families from 01a. Report paired
  differences against Isolation Forest, Precision@K at a fixed review budget,
  and threshold calibration on a separate calibration set.

## 03 Anomaly explanation

- [ ] **03a** Inject single-cell corruptions in 20-column tables. Record the
  changed cell, severity and original value. Add dependency violations and
  multi-cell corruptions as separate difficulty groups.
- [ ] **03b** Rank suspicious cells and show expected values, relevant context
  rows and score changes in an interactive example.
- [ ] **03c** On all single-cell cases, target Hit@1 ≥ 70%, Hit@3 ≥ 85% and
  mean reciprocal rank ≥ 0.78. Report performance on detected rows separately.

## 04 Conditional distributions

- [ ] **04a** Generalize 02a into column conditioning with explicit backend
  capabilities for probabilities, quantiles, density and sampling.
- [ ] **04b** Compare on [ScoringBench](https://arxiv.org/abs/2603.08206) and
  synthetic multimodal distributions. Select the reference on validation data
  from TabPFN, NGBoost and quantile forests. Freeze the quantile grid.
- [ ] **04c** Target model/reference CRPS and pinball loss ≤ 0.98, zero quantile
  crossings and 88–92% coverage for 90% intervals. Compare widths at matched
  coverage. Check categorical log loss separately.

## 05 Imputation

- [ ] **05a** Reproduce [OpenML-10](https://github.com/aiden-jeon/tabsil/blob/0e9c3f2/docs/task-results.md#imputation-openml-mcar)
  with identical masks across methods. Compare MissForest, MICE and TabSil.
- [ ] **05b** Implement mixed-type imputation and test that observed cells
  remain unchanged. Score masked cells only.
- [ ] **05c** Across three seeds at MCAR 10% / 30% / 50%, target numeric NRMSE
  ≤ 0.530 / 0.630 / 0.730 and categorical accuracy ≥ 67% / 65% / 61%.
- [ ] **05d** Report MAR, MNAR and block missingness separately, including
  downstream prediction loss relative to complete data.

## 06 Treatment effects

- [ ] **06a** Implement S/T/X/DR learners with overlap diagnostics and
  cross-fitting for DR. Document the identification assumptions.
- [ ] **06b** Match the [IHDP and ACIC splits](https://github.com/aiden-jeon/tabsil/blob/0e9c3f2/docs/task-results.md#treatment-effects-ihdp-acic-2016).
  Compare fixed learners and a validation-selected policy against EconML and TabSil.
- [ ] **06c** For IHDP (100 realizations) and ACIC 2016 (10 simulations),
  target test √PEHE ≤ 0.55 / 0.40 and absolute ATE error ≤ 0.11 / 0.05.
  Assess interval coverage on additional independent simulations.

## 07 Conditional independence

- [ ] **07a** Freeze null and alternative generators, effect sizes, noise and
  conditioning dimensions. Include nonlinear and heavy-tailed cases.
- [ ] **07b** Compare a cross-fitted conditional test with Fisher-Z, KCI and
  CRT. Check conditional sampling accuracy and leakage.
- [ ] **07c** At nominal α = 0.05, run ≥ 1,000 independent trials per primary
  condition. Target Type I error ≤ 6% under each null and power ≥ 85% for
  the prespecified moderate alternative at n = 1,000 and ≤ 5 conditioning
  variables. Report binomial intervals. Restrict 08 to validated regimes.

## 08 Causal discovery

- [ ] **08a** Integrate the validated test from 07 into PC. Compare PC with
  standard tests and GES on identical graphs. Use oracle independence as a control.
- [ ] **08b** Freeze 100 Erdős–Rényi DAGs with 20 variables, 30 expected edges,
  2,000 rows, nonlinear additive noise and no hidden confounding.
- [ ] **08c** Evaluate against the true CPDAG. Target skeleton F1 ≥ 0.85,
  identifiable orientation F1 ≥ 0.75 and SHD / true edge count ≤ 0.30.
- [ ] **08d** Stress-test scale-free graphs and [causalAssembly](https://github.com/boschresearch/causalAssembly).
  Evaluate hidden confounding separately using FCI and PAG metrics.

## 09 Synthetic data

- [ ] **09a** Validate conditional sampling from 04 and compare column
  orders against Gaussian copula, CTGAN and TabPFN Extensions.
- [ ] **09b** Freeze downstream models and task-specific utility metrics.
  Train on synthetic data and test on real holdouts. Target ≥ 95% of
  real-trained utility and ≥ 99% domain constraint compliance.
- [ ] **09c** Evaluate distribution fidelity, distinguishability and copying.
  Target mean numeric KS ≤ 0.10 and categorical total variation ≤ 0.05.
  Report membership inference results with the attack model and assumptions.

## 10 Root cause analysis

- [ ] **10a** Join 02, 03 and 08 on unseen structural causal models with
  a known injected fault, observable root and downstream symptoms.
- [ ] **10b** Compare anomaly-only ranking, the discovered graph and an
  oracle graph. Count missed detections as misses in the end-to-end score.
- [ ] **10c** Target root Hit@1 ≥ 65%, Hit@3 ≥ 80% and MRR ≥ 0.75.
  Evaluate repairs using simulator interventions with a fixed action budget.
  Target ≥ 80% recovery into a predefined normal range.

## 11 Existing workflows

- [ ] **11a · Context selection** Extend the [offline comparison](../benchmarks/context_engineering/per_query_context_selection/)
  to a frozen TabArena subset. At 90% fewer rows, target loss ≤ full-context
  loss, ≥ 5% lower loss than matched random selection and ≥ 2× end-to-end speedup.
- [ ] **11b · Attribution** Compare with exact enumeration under identical
  masking and reference rows. Target Spearman ≥ 0.95 for features and ≥ 0.90
  for context rows. Check additivity residual ≤ 1e-5 on normalized fixtures.
- [ ] **11c · Replay** Verify every evaluated response and removal against
  direct inference within declared numerical tolerance. Require zero new
  model calls for cached dashboard rendering.
- [ ] **11d · Counterfactuals** Use exhaustive finite grids as ground truth.
  Require all returned edits to satisfy constraints and the fixed-context
  target. Find a solution on ≥ 95% of feasible cases under a fixed budget.
  Re-select context and measure target retention separately (goal ≥ 90%).
- [ ] **11e · Reliability** On held-out OpenML tasks, vary row budgets,
  context seeds and single-row removals. Compare error across stability
  groups and measure 90% interval coverage error (goal ≤ 2 percentage points).
  Record interval width and subgroup failures.

## Decision log

Add one row per reviewed result. Keep failed runs and revised targets visible.

| Date | Item | Commit and report | Observed vs target | Decision and next step |
| --- | --- | --- | --- | --- |
