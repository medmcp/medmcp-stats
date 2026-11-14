# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Statistics in one place: Table 1, regression, Cox survival and imputation moved
  here from medmcp-cohort (history imported), and work on any table with `where`
  filters instead of the cohort `.h5ad`. medmcp-cohort keeps selecting and
  assembling the data; its `export_cohort` writes the CSV these tools read, and an
  `.h5ad` path is answered with that hint.
  - `table_one` (was cohort's `summarize_cohort`): tableone with mean (SD), or
    median [Q1,Q3] and Kruskal-Wallis for `nonnormal` columns, n (%), missing
    counts, and by group a p-value with the test named per row. Identifier
    columns are left out; missing values are counted, not shown as a level.
  - `regress`: OLS, logistic, ordinal and linear mixed-effects models
    (statsmodels). Logistic takes `positive` (the value coded 1); the mixed model
    takes `subject` (was `groups`). Terms keep the column names
    (`Sex[T.M]`), and reference levels, dropped rows and statsmodels convergence
    warnings are reported. The CSV feeds `forest_plot` and `adjust_pvalues`.
  - `survival_analysis` fits a Cox proportional-hazards model on the same rows as
    the Kaplan-Meier curve when given `covariates` or `cox=True` (was cohort's
    `survival(model="cox")`): hazard ratios with 95% CI, lifelines'
    proportional-hazards test per term, a note under ten events per coefficient,
    and a CSV for `forest_plot`.
  - `impute`: mean, median, most-frequent or k-nearest-neighbour imputation
    (scikit-learn) into a copy of the table, with the count filled per column.
  - New dependency: tableone (MIT).
- `describe_table` gives the missing percentage and the skewness (scipy) per
  column; it replaces cohort's `qc_report` as the data-quality report of a table.
- `diagnostic_performance`: accuracy of a test, reader or model against a
  reference standard. Confusion matrix and sensitivity, specificity, PPV, NPV and
  accuracy with Wilson 95% CIs (scikit-learn, statsmodels); ROC curve and AUC
  with a BCa bootstrap CI (scipy, seed reported, patients resampled when an id
  column is given); calibration curve, Brier score and decision curve (scikit-learn,
  dcurves) for predicted probabilities. A score without a pre-specified threshold
  gets the AUC only; no threshold is chosen on the evaluated data, and DeLong is
  not offered (no maintained Python implementation). New dependencies:
  scikit-learn (BSD-3-Clause) and dcurves (Apache-2.0).
- `power_analysis`: sample size for a target power, or the power of a planned
  sample size, for a two-sample or paired t-test, a one-way ANOVA, two proportions
  (statsmodels `TTestIndPower`, `TTestPower`, `FTestAnovaPower`, `NormalIndPower`
  with `proportion_effectsize`) and a correlation (pingouin `power_corr`); the
  solved n is rounded up and the power reached with it reported, with a sentence
  for the protocol and an optional power curve. Every result warns against
  "observed" post-hoc power.
- `adjust_pvalues`: correct one family of p-values (Benjamini-Hochberg default,
  Benjamini-Yekutieli, Holm, Bonferroni) with statsmodels `multipletests`, from a
  results-table column or a list; reports how many tests survive and writes the
  table with `p_adjusted` and `significant`. P-values given only as bounds
  (`<0.001`) are refused rather than dropped, since dropping them shrinks the family.
- `forest_plot`: draw estimates with their confidence intervals from a results
  table (the cohort stack's regression CSV, a lifelines Cox summary), with the null
  line at 0 or at 1 on a log axis; flags an estimate that lies outside its interval
  (log coefficient next to exponentiated limits). No statistic is computed.
- `survival_analysis`: Kaplan-Meier from a table, with median survival and its 95% CI
  per group, the log-rank test and the curve with numbers at risk (PNG, SVG, PDF),
  all from lifelines. The event column may be text (`event_values`), and censored
  rows may take their follow-up time from another column (`censor_duration`).
- `survival_analysis` warns when censored rows have no time in the duration column (they would be
  left out, biasing the median down) and names the column that probably holds it (`censor_duration`).
- Tables are read the way clinical exports usually are: the header row is found
  (title or group-label rows above it are skipped, a units row under it joins the
  column names), decimal commas in `;` files are numbers, `na`, `-`, `N/A`, `?`
  and similar cells are missing (`None` stays a category), an empty unnamed
  column from a trailing `;` is dropped, and a column with values but no name is
  kept as `column_<n>`. Every analysis result lists what was done in
  `table_notes`.
- First release of the stats stack: statistical tests and publication-quality
  figures over any CSV, TSV or Excel table in the workspace.
  - `describe_table`, `check_assumptions`, `compare_groups` (t-test, Welch,
    Mann-Whitney, paired t, Wilcoxon, one-way / Welch / repeated-measures ANOVA,
    Kruskal-Wallis, Friedman, with Tukey, Games-Howell, Dunn or corrected pairwise
    post-hoc tests and effect sizes), `correlate` (Pearson, Spearman, Kendall,
    partial) and `contingency_test` (chi-square, Fisher, Cramér's V, odds ratio).
  - `make_figure` with 14 plot kinds, journal column widths, the Okabe-Ito palette,
    PNG + editable SVG + PDF with embedded fonts, significance brackets, and a draft
    figure legend; `restyle_figure` re-draws a figure from its saved recipe as a new
    version.
  - Row filters (`where`) are parsed, never evaluated as code.
  - The image installs Liberation fonts, metrically compatible with Arial and Times.
  - Skill `statistical-analysis`.
- Licensed GPL-3.0-or-later, because the tests build on pingouin (GPL-3.0).
