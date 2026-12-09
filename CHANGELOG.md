# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-09

### Added

- `cox_time_varying` fits a Cox model with time-varying covariates (lifelines `CoxTimeVaryingFitter`) from a start/stop table, or from one row per subject plus a table of treatment periods. Before, a treatment started during follow-up could only enter as a fixed yes/no.
- `regress`, `survival_analysis` and `cox_time_varying` take `reference` (the reference level per category, e.g. `{"diagnosis": "HC"}`). Before, the first level in sort order was always the reference.
- `regress`, `survival_analysis` and `cox_time_varying` give variance inflation factors with `vif=True` (statsmodels). Before, collinearity was not reported.
- `regress` and `survival_analysis` write the rows the model used with `analysis_table=True`. Before, which rows entered a model was only a count.
- The Cox table has the standard error of each coefficient (`se`). Before, only the coefficient and its CI.

### Fixed

- `cox_time_varying` notes when no subject's exposure changes during follow-up, so the model equals a fixed covariate. Before, it looked like an independent sensitivity analysis.
- `survival_analysis` and `cox_time_varying` leave the hazard ratio and CI empty, with a note, for a term whose interval runs from 0 or to infinity (separation). Before, they returned estimates like 6e16, and the agent's turn failed on the number.

## [0.2.0] - 2026-12-09

### Changed

- MedMCP's file convention (`_outputs.py`, copied from medmcp-template, convention 1). `output_dir` is optional in every tool: left empty, tables and figures go to `<workspace>/results/medmcp/stats/`; a folder the user names is used as is, and a `filename` the user names is the file's name (an extension of a format this stack writes, `.csv`, `.png` …, is taken off rather than doubled; other dots are kept). Before, `output_dir` was required and the model chose a folder each time. `power_analysis` still draws its curve only when given `output_dir`.
- Every written table and figure gets a `.json` sidecar (BIDS-derivative keys: `Sources`, `GeneratedBy` with tool and version, `Parameters`, `Created`); the formats of one figure share one. Every writing tool returns them as `sidecar_paths`; `power_analysis` also returns its curve's `files`.
- `output_dir` moved behind the required arguments (keyword calls are unchanged; `adjust_pvalues` no longer takes it first).
- Names of results made from one table lead with that table's name:

  | Tool | Before | Now |
  |---|---|---|
  | `describe_table` | `describe_<table>[_by_<group>].csv` | `<table>_describe[_by_<group>].csv` |
  | `forest_plot` | `forest_<table>.{png,svg,pdf}` | `<table>_forest.{png,svg,pdf}` |
  | every tool | in the `output_dir` the model chose | `results/medmcp/stats/` unless the user names a folder |

  All other default names are unchanged (`table1`, `regression_<outcome>`, `km_<duration>`, `<table>_imputed`, `<table>_<method>` …).

### Fixed

- Output names: a source whose name ends in `_` or `-` (dcm2niix's `3000534_.nii.gz`) no longer gives a doubled separator (`3000534__desc-…`); `_outputs.py` from medmcp-template.
- `contingency_test`, `agreement` and `intraclass_correlation` return a `report_sentence` like the other tests. Before, only a caption or no sentence at all.
- `frequencies` and `intraclass_correlation` write next to the table like every other tool. Before, only these two refused that folder.
- A column that is not in the table points to medmcp-cohort `transform_table` for values that must be computed or joined first. Before, the assistant wrote a script for them.
- `where`: an `in` list may be written with brackets (`group in [A, B]`). Before, it matched no row.
- `compare_groups`: a grouping column called `Group` reads "between groups", not "between Group groups".
- Image: matplotlib's font cache is usable by the host user the core runs the stack as. Before, every start warned and rebuilt it in /tmp.


## [0.1.1] - 2026-11-29

### Fixed

- Releases: the signing step installs cosign from a pinned version, as the core does. Before, v0.1.0 built both images but stopped before publishing `:0.1.0`, `:0.1` and `:latest`.

## [0.1.0] - 2026-11-29

### Added

- Releases: pushing `vX.Y.Z` checks the tag against `pyproject.toml` and CHANGELOG, publishes `:X.Y.Z`, `:X.Y` and `:latest` (signed, with a GitHub Release); the image and the MCP handshake report the stack's version. Before, only `:main` existed and the server reported the mcp library's version.
- Every tool declares its effect (read-only, writes new files, destructive) for MedMCP's approval card.
- Legacy Excel 97-2003 `.xls` tables are read (pandas with xlrd) by every
  tool, with the same sheet rules as `.xlsx`: the first sheet is read and the
  others are named, `sheet=` picks another, and a cover sheet first is refused
  with the sheet names. An Excel-named file is read by what its bytes hold: an
  HTML page or a CSV saved as `.xls` (common exports) is read as its table, an
  `.xlsx` renamed `.xls` (or the reverse) is read as what it is, with a note.
  An encrypted, damaged, truncated or Excel 2003 XML file is refused with a
  specific message and the step that makes it readable, not a parser error.
- Tool annotations for a stack-agnostic core: every tool declares
  `readOnlyHint`, `destructiveHint`, `idempotentHint` and `openWorldHint`
  explicitly (reasons in `server.py`). `check_assumptions` and `correlate`
  write nothing and are read-only; every other tool writes its own results
  into `output_dir`. No tool is destructive: none deletes anything or writes
  into the table it reads, and the core asks before overwriting an existing
  output path. No tool needs the
  user's verbatim reply, so the image label declares no `requires_user_reply`.
  `tests/test_tool_annotations.py` pins every value as an MCP client lists it.
- `where` in every tool takes text operators: `startswith`, `endswith`,
  `contains`, `matches` (regular expression; `regex` is the same), each with
  `not` and case-insensitive with an `i` prefix (`istartswith`), plus
  `<column> is missing` / `is not missing`. Column names holding ` in ` or `=`
  work unquoted. An unknown operator or column is refused with the valid
  operators, or the closest column names, listed. Rehearsal D3 split a table with
  `grep` because no prefix operator existed.
- `describe_table(group_by=...)`: per group n, missingness and the same
  summaries (pandas); empty group cells form a `(missing)` group. `groups=` defines
  groups by filter conditions (label → condition), for groups encoded in an id.
- Questions instead of guesses: results carry `questions` for the user when a
  filter keeps under a quarter of the rows, when `group_by` names an identifier
  (the id prefixes are offered as groups, grouping is not applied), or when
  `groups` overlap, match nothing or leave many rows out. A column name matching
  several columns is refused with the candidates as a question; a misspelt one
  with the closest names. `table_notes` say how many rows each filter kept.

- `frequencies`: value counts of one or more categorical columns (pandas
  `value_counts`): n, % of all rows and % of non-missing, most frequent first,
  empty cells as a `(missing)` row, 'Unknown' / 'Not Reported' labels kept as
  categories and named; `top` N with the rest pooled and ties at the cut noted;
  `groupby` and `where`. Refuses identifier columns, and the table's own folder as
  `output_dir`. Rehearsal D13 counted the five most common tumour types with bash.
- `intraclass_correlation`: ICC from a wide (raters as columns) or long table, all
  six forms with 95% CIs from `pingouin.intraclass_corr`, the rater-bias test
  (`pingouin.rm_anova`), and the form recommended for the `design` with the reason
  (random raters ICC(A,1) = ICC(2,1), fixed raters ICC(C,1) = ICC(3,1),
  intra-rater / test-retest ICC(A,1), different raters ICC(1,1); mean-of-k on
  request); Koo & Li (2016) bands as labels for the estimate and the CI. Checked
  against pingouin's documented wine example.
- `agreement`: inter-/intra-reader and method agreement from a table with the
  raters as columns (or long: value, rater, subject); subjects missing a rating
  are left out and counted. Two raters on a categorical scale: Cohen's kappa
  (scikit-learn `cohen_kappa_score`; for ordinal grades the pre-specified linear
  or quadratic weighting first, the others alongside) with the asymptotic 95% CI
  and the z-test of kappa = 0 from statsmodels `cohens_kappa` on the same
  crosstab (the two libraries' kappas are checked to agree). Three or more raters:
  Fleiss' kappa (statsmodels `fleiss_kappa`, `aggregate_raters`) with a BCa
  bootstrap CI over subjects (scipy, seed reported). Percent agreement as a count
  with a Wilson CI; Landis & Koch (1977) bands only as a labelled convention.
  Two continuous methods: Bland-Altman bias and 95% limits of agreement with their
  95% CIs, read from `pingouin.plot_blandaltman`, which also draws the figure;
  optional percentage differences and a Shapiro-Wilk check of the differences.
  Not offered: the ICC (pending the licence decision on `pingouin.intraclass_corr`),
  Lin's concordance correlation coefficient, Krippendorff's alpha, Gwet's AC1,
  weighted multi-rater kappa and the within-subject CV (no maintained library in
  this stack provides them).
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

### Changed

- Column names also match ignoring spaces, underscores and punctuation when
  exactly one column does (`disease subtype` finds `Disease_Subtype`).
- `describe_table` calls a column without any value `empty (no values)`, not
  categorical.

- The skill carries the stats routing the MedMCP core prompt dropped
  (medmcp#179): `describe_table` straight on the file (no `cat` or Python
  first; `;` exports, decimal commas, title rows, `table_notes`),
  `survival_analysis` with `event_values` / `censor_duration` and its own
  Kaplan-Meier curve, `adjust_pvalues` for typed p-values, and look for a tool
  (`search_tool_functions`) or say none covers it.

- `compare_groups` returns the mean difference (first group minus second, with
  its direction) that the t-test CI belongs to, and puts it in the results
  sentence. Its display rules and the skill ask for the size of a two-group
  difference, its CI and effect size in plain words, not only the p-value; a
  significant but negligible difference (about one year of age, d ≈ 0.1) is called
  negligible; groups that differ in composition (sex-specific tumours) are flagged
  as possibly confounded. Rehearsal D13 reported the sex age difference only as
  Table 1's p-value.
- `table_one` notes categorical columns with 'Unknown' / 'Not Reported' labels:
  kept as a category (and part of the test), not missing, with the `where` filter
  that leaves them out. The skill asks to say how they were treated.
- Skill: plans name a tool for every count and test, never a bash or python step.
- `agreement` points to `intraclass_correlation` for an ICC.

- Skill and `adjust_pvalues` docstring: numbers typed in the chat (p-values to correct, proportions for a sample size) go to the tools, never worked out in the answer; results never go into a dataset folder. Rehearsal C11 adjusted ten p-values by hand; C9 wrote its output next to the dataset's table.

### Fixed

- `restyle_figure` keeps every earlier version (`_v2`, `_v3`, …) instead of overwriting the last one.
- No tool writes a result over one of its own inputs. Every write checks its
  final path (including a given `filename`) against the input table, figure
  recipe and the recipe's table, through links too, and refuses with the
  alternative (another `filename`, or an `output_dir` outside the data). Before,
  `filename` equal to the table's name with `output_dir` its folder overwrote
  the table in most tools. `tests/test_no_input_overwrite.py` checks each tool.
- `compare_groups` with Kruskal-Wallis no longer reports epsilon squared: it was computed by hand, and no library used here provides it. The result says no effect size is available.
- New test: every tool's output schema allows null for fields that default to None (the bug that broke the cohort stack's index tools over MCP).

- Tables from 40 open clinical datasets and 23 damaged variants (tables-batch1)
  exposed reading and analysis errors; each has a regression test:
  - Windows-1252 and UTF-16 exports, `.csv.gz`, UCI `.data` files, Stata
    `.dta`, SPSS `.sav` (value labels applied) and SAS `.xpt` / `.sas7bdat`
    are read; archives, legacy `.xls` and binary files are refused with what to
    do instead of a decoding error.
  - The delimiter is found past title lines; a `;` file named `.tsv` is read
    as such; a truncated file, duplicated rows and the other sheets of a
    workbook are named in `table_notes`; a cover sheet before the data is
    refused with the sheet names.
  - Files without a header no longer lose their first patient to the column
    names; summary and footnote rows after the data ('Mean', 'Source: ...') are
    left out instead of counted as patients.
  - Number columns with 'Not Available' / 'Unknown' cells, the same unit in
    every cell (`74 y`), or thousands separators (`1.175,0`) are numeric;
    `-` next to `+` (HPV status) is a result, not a missing cell; zero-padded
    codes keep their zeros; mixed decimal separators are not guessed.
  - `<5` / `>90` next to numbers: `compare_groups` and `regress` refuse
    instead of dropping those patients, `describe_table` lists them instead of
    a mean.
  - `survival_analysis` counted no events when the event column was stored as
    floats (`2.0` vs `event_values=["2"]`) and named groups `1.0`.
  - Numeric identifiers (`Pat-Nr`, `patient_nbr`, R's `rownames`) are not
    summarised as measurements; Table 1 leaves out columns without values
    instead of failing in scipy.

- `make_figure` Bland-Altman: the bias and 95% limits of agreement now come from
  `pingouin.plot_blandaltman` (the same helper as `agreement`) and the SD of the
  differences from `scipy.stats.tstd`, instead of being computed by hand as
  mean ± 1.96·SD. The numbers are unchanged; the result fields and figure style
  stay as they were.
