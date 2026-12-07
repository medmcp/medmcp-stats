# medmcp-stats

An [MCP](https://modelcontextprotocol.io) stack for **statistical analysis and
publication-quality figures** in the [medmcp](https://github.com/medmcp) ecosystem.
A clinician points the agent at a table already in the workspace (CSV, TSV,
Excel, or a Stata / SPSS / SAS file) and asks for a Table 1, a comparison, a model or a figure; a local LLM
picks the tools, and every call is gated behind an explicit user approval.

Every statistic, table and figure computed from a table lives here: descriptive
tables and Table 1, group tests, correlations, regression, survival, imputation,
diagnostic accuracy, power and figures. Selecting and assembling the data — which
series, which patients, merging imaging biomarkers onto the clinical table — is
[medmcp-cohort](https://github.com/medmcp/medmcp-cohort)'s job; its
`export_cohort` writes the CSV these tools read.

> [!WARNING]
> MedMCP and its ecosystem are research software under active development and are **not licensed for clinical use**.

---

## Design

- **Any table, no conversion step.** Tools read the spreadsheet directly. Rows can
  be filtered per call (`where=["sex == F", "age >= 40", "participant_id
  startswith sub-tbi"]`); filters are parsed, never evaluated as code. Operators
  in every tool: `== != < <= > >=`, `in` / `not in`, `startswith`, `endswith`,
  `contains`, `matches` (regex), each with `not` and an `i` prefix for any case
  (`istartswith`), and `<column> is missing` / `is not missing`. An unknown
  column or operator is refused with the valid ones listed.
- **Ask, don't guess.** When a tool is unsure (a column name matching several
  columns or none, a filter that keeps under a quarter of the rows, grouping by an
  identifier, rows in two groups) it returns concrete `questions` for the user (or,
  when it cannot continue, an error that carries them) instead of choosing.
- **The user chooses the test; the tool informs.** `method="auto"` picks a test
  from normality (Shapiro-Wilk) and equal-variance (Levene) checks and says why.
  An explicit method always runs, with a non-binding advisory when the checks argue
  against it. Every result names its test, effect size and multiple-comparison
  correction.
- **Figures ready for a journal.** Sized to real column widths (single 89 mm,
  1.5-column 120 mm, double 183 mm), 7-9 pt sans-serif text, thin lines, no top
  and right spines, and the colour-blind-safe Okabe-Ito palette. Every figure is
  written as a 300 dpi PNG (for the viewer) plus SVG with editable text and PDF with
  embedded TrueType fonts (TIFF on request).
- **Restyle without re-analysis.** Each figure is saved with its recipe
  (`<name>.plot.json`); `restyle_figure` changes colours, labels, group order,
  size, font or significance marks and writes `_v2`, `_v3` … beside the original.
- **Results in one place, each with its provenance.** Tables and figures go to
  `<workspace>/results/medmcp/stats/` (MedMCP's file convention, see
  [NAMING.md in medmcp-template](https://github.com/medmcp/medmcp-template/blob/main/NAMING.md)),
  never into the data folder. A folder (`output_dir`) or name (`filename`) the
  user asks for is used as given. Every table and figure gets a `.json` sidecar
  beside it (the table it was made from, the tool, its settings, the stack
  version), and every tool returns the paths it wrote.
- **Draft text for the manuscript.** Figures return a draft legend (what the marks
  show, the test, the correction, n per group); tests return a results sentence
  with the statistic, p-value, effect size and group summaries.
- **Aggregates only.** Results carry group summaries, never row-level values.
  Identifier-like columns are counted, not listed.
- **Every number from an established library.** scipy, statsmodels, pingouin,
  scikit-posthocs, lifelines, scikit-learn, tableone and dcurves compute the
  statistics; this stack picks the function, passes the data and labels the
  output. Where no maintained library provides a quantity (DeLong), the tool
  says so instead of computing it.

## Tool inventory

| Tool name | Description | Inputs | Outputs |
|---|---|---|---|
| `describe_table` | Column overview and data-quality report: type, missing values (n, %), numeric summary with skewness, or level counts; per group with `group_by` (a column) or `groups` (label → filter conditions, e.g. groups encoded in an id prefix). | table, optional filters, `group_by` / `groups` | per-column (per-group) summary + CSV |
| `frequencies` | Value counts of one or more categorical columns (pandas `value_counts`): n, % of all rows and % of non-missing, most frequent first; empty cells as their own `(missing)` row; 'Unknown' / 'Not Reported' labels kept as categories and named in a note; optional `top` N (the rest pooled into one row, ties at the cut noted), `groupby` and `where`. Refuses identifier columns. | table, columns, optional `groupby`, `top`, filters | count table + CSV |
| `table_one` | Table 1 of patient characteristics (tableone): mean (SD), or median [Q1,Q3] for `nonnormal` columns, n (%), missing counts; by group with a p-value and the test per row. Identifier columns are left out. | table, optional `groupby`, columns, `nonnormal` | Table 1 as Markdown + CSV |
| `check_assumptions` | Shapiro-Wilk per group (or paired differences), Levene, and the test they point to. | table, outcome, group / paired columns | normality table, recommendation |
| `compare_groups` | t-test, Welch, Mann-Whitney, paired t, Wilcoxon; one-way, Welch and repeated-measures ANOVA, Kruskal-Wallis, Friedman; post-hoc Tukey, Games-Howell, Dunn or corrected pairwise tests. | table, outcome, group (long or wide layout), method | statistic, p, effect size, mean difference with its 95% CI and direction (t-tests), group table, post-hoc, results sentence + CSV |
| `correlate` | Pearson, Spearman or Kendall with 95 % CI; partial correlation with covariates. | table, two columns, covariates | r, CI, p, sentence |
| `contingency_test` | Chi-square or Fisher's exact test; Cramér's V; odds ratio for 2x2. | table, two categorical columns | counts, expected counts, p, effect sizes + CSV |
| `regress` | Multivariable regression (statsmodels): OLS, logistic, ordinal (proportional odds, e.g. EDSS), linear mixed-effects with a random intercept per `subject`. Text predictors against their first level or the one in `reference`; optional variance inflation factors (`vif`) and the rows used (`analysis_table`). | table, outcome, predictors, model, `reference` | coefficients with 95% CI and p, fit statistics, reference levels + CSV for `forest_plot`, VIFs, analysis table |
| `make_figure` | Box, violin, strip, swarm, bar, point, scatter, line, histogram, KDE, ECDF, Q-Q, correlation heatmap, Bland-Altman; optional significance brackets, regression line, correlation label. | table, kind, columns, statistics and style options | PNG + SVG + PDF, recipe, caption, bracket statistics |
| `restyle_figure` | Re-draw a figure with new colours, labels, order, size, font, error bars or marks. | recipe path, changes | new version of the figure |
| `survival_analysis` | Kaplan-Meier median survival (95% CI) per group, log-rank test, and the curve with numbers at risk; with `covariates` or `cox=True` a Cox proportional-hazards model with hazard ratios and the proportional-hazards test per term (lifelines). Events may be text (`event_values=["Deceased"]`); censored rows may keep their time in another column (`censor_duration`). Reference levels by `reference`, variance inflation factors by `vif` (statsmodels), the rows used by `analysis_table`. | table, duration, event, groups, covariates, `reference` | `km_*.{png,svg,pdf}`, `km_*_summary.csv`, `km_*_cox.csv`, `km_*_vif.csv`, `km_*_analysis_table.csv` |
| `cox_time_varying` | Cox model with time-varying covariates (lifelines `CoxTimeVaryingFitter`, R's `coxph(Surv(start, stop, event) ~ ...)`), e.g. a treatment started during follow-up. From a start/stop table, or from one row per subject plus a table of exposure periods (built with lifelines `to_long_format` and `add_covariate_to_timeline`; overlapping periods merged). Hazard ratios with 95% CI, optional VIFs; no proportional-hazards test (lifelines has none for this model). | start/stop table, or per-subject table + periods table; subject, event, covariates | `cox_time_varying.csv` (for `forest_plot`), `cox_time_varying_intervals.csv`, `cox_time_varying_vif.csv` |
| `impute` | Fill missing numeric values (scikit-learn: mean, median, most frequent, k-nearest neighbours) in a copy of the table, with the count filled per column. | table, method, columns | `<table>_imputed.csv` |
| `adjust_pvalues` | Benjamini-Hochberg or Benjamini-Yekutieli FDR, Holm or Bonferroni correction of one family of p-values (statsmodels `multipletests`); how many survive. Bounds such as `<0.001` are refused, not dropped. | results table + p column, or a list of p-values; method | adjusted p per test, counts + CSV |
| `forest_plot` | Forest plot drawn from the estimates and CIs already in a results table (regression CSV, Cox summary); null line at 0, or at 1 on a log axis for ratios. Computes nothing. | results table, estimate / CI / label columns (found by usual names) | `<table>_forest.{png,svg,pdf}`, caption |
| `power_analysis` | Sample size for a target power, or power for a planned n: two-sample t, paired t, one-way ANOVA, two proportions (statsmodels), correlation (pingouin). Refuses to serve as "observed power" for a finished study. | design, standardised effect size given directly (Cohen's d, d_z, f, r) or two proportions, power or n, alpha | n per group and total, reached power, protocol sentence, optional power curve |
| `diagnostic_performance` | Accuracy against a reference standard: confusion matrix, sensitivity, specificity, PPV, NPV, accuracy with Wilson CIs (scikit-learn, statsmodels); ROC + AUC with a seeded BCa bootstrap CI (patient-level with an id column; scipy); calibration curve + Brier score and decision curve (scikit-learn, dcurves) for predicted probabilities. Thresholds must be pre-specified; no DeLong. | table, reference column, binary prediction or score (+ threshold), id column | metrics + CIs, AUC + CI, `*_roc`, `*_calibration`, `*_decision_curve` figures, CSVs |
| `agreement` | Inter-/intra-reader or method agreement. Categorical: Cohen's kappa for two raters (unweighted; ordinal grades also linear and quadratic, the pre-specified weighting first; scikit-learn) with asymptotic 95% CI and p (statsmodels), Fleiss' kappa for three or more (statsmodels, BCa bootstrap CI via scipy), percent agreement as a count with Wilson CI; Landis & Koch bands labelled as a convention. Continuous: Bland-Altman bias and 95% limits of agreement with their CIs and the plot (pingouin). No Lin's CCC or Krippendorff's alpha (the ICC is `intraclass_correlation`). | table (raters as columns, or long: value + rater + subject), scale, order, weighting | kappa + CI, percent agreement, crosstab, bias + limits + CIs, `*_bland_altman.{png,svg,pdf}`, CSVs |
| `intraclass_correlation` | ICC of two or more raters (or sessions) on a continuous scale: all six forms with 95% CIs from `pingouin.intraclass_corr` (McGraw & Wong names with the Shrout & Fleiss equivalents), the rater-bias test (`pingouin.rm_anova`), and the form recommended for the `design` (random raters ICC(A,1) = ICC(2,1), fixed raters ICC(C,1) = ICC(3,1), intra-rater / test-retest ICC(A,1), different raters per subject ICC(1,1); mean-of-k on request) with the reason; Koo & Li (2016) bands as labels for the estimate and the CI. | table (raters as columns, or long: value + rater + subject), design, definition, `mean_of_raters` | recommended ICC + CI, all forms, rater bias, CSV |

### Typical workflow

```text
describe_table      clinical.xlsx ───────────▶ columns, types, missingness
table_one           by sex ──────────────────▶ Table 1 with p-values
check_assumptions   EDSS by subtype ─────────▶ normality → Kruskal-Wallis recommended
compare_groups      EDSS by subtype ─────────▶ H(2), p, ε², Dunn post-hoc, sentence
make_figure         box, significance=stars ─▶ box_EDSS_by_subtype.{png,svg,pdf}
restyle_figure      colours, y label, order ─▶ box_EDSS_by_subtype_v2.{png,svg,pdf}
regress             EDSS ~ volume + age, ordinal ▶ coefficients + CSV
forest_plot         regression CSV ──────────▶ regression_EDSS_forest.{png,svg,pdf}
```

### Bundled tools

This stack bundles no third-party tools or model weights. Its image installs these
Python libraries from PyPI, each under its own licence:

| Library | Used by | License |
|---|---|---|
| [pandas](https://pandas.pydata.org) | all tools (tables), frequencies (value counts) | BSD-3-Clause |
| [SciPy](https://scipy.org) | tests, normality checks | BSD-3-Clause |
| [pingouin](https://pingouin-stats.org) | t-tests, ANOVAs, post-hoc tests, effect sizes, correlations, Bland-Altman limits of agreement, intraclass correlation | GPL-3.0 |
| [scikit-posthocs](https://github.com/maximtrp/scikit-posthocs) | Dunn's test | MIT |
| [statsmodels](https://www.statsmodels.org) | regression (OLS, logistic, ordinal, mixed), variance inflation factors, multiple-comparison correction, odds ratios, power, Wilson intervals, Cohen's kappa CI, Fleiss' kappa | BSD-3-Clause |
| [scikit-learn](https://scikit-learn.org) | confusion matrix, ROC/AUC, calibration, Brier score, imputation, Cohen's kappa | BSD-3-Clause |
| [lifelines](https://lifelines.readthedocs.io) | Kaplan-Meier, log-rank, Cox proportional hazards, Cox with time-varying covariates | MIT |
| [tableone](https://github.com/tompollard/tableone) | Table 1 | MIT |
| [dcurves](https://github.com/ddsjoberg/dcurves) | decision curve analysis | Apache-2.0 |
| [matplotlib](https://matplotlib.org) | figures | PSF-based (matplotlib licence) |
| [seaborn](https://seaborn.pydata.org) | figures | BSD-3-Clause |
| [openpyxl](https://openpyxl.readthedocs.io) | reading `.xlsx` tables | MIT |
| [xlrd](https://github.com/python-excel/xlrd) | reading legacy Excel 97-2003 `.xls` tables | BSD-3-Clause |
| [lxml](https://lxml.de) | reading HTML tables saved with an `.xls` name (web-system exports) | BSD-3-Clause |
| [pyreadstat](https://github.com/Roche/pyreadstat) | reading SPSS `.sav` and SAS `.xpt` / `.sas7bdat` files | Apache-2.0 |
| [Liberation fonts](https://github.com/liberationfonts/liberation-fonts) | figure text (metric-compatible with Arial and Times New Roman) | SIL OFL 1.1 |

### Citation

Results rest on standard methods and libraries. When a paper reports them, cite the
libraries used, for example:

- **pingouin** — Vallat R. Pingouin: statistics in Python. *Journal of Open Source Software* 3(31):1026 (2018). [doi:10.21105/joss.01026](https://doi.org/10.21105/joss.01026)
- **SciPy** — Virtanen P, et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods* 17:261-272 (2020). [doi:10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2)
- **lifelines** — Davidson-Pilon C. lifelines: survival analysis in Python. *Journal of Open Source Software* 4(40):1317 (2019). [doi:10.21105/joss.01317](https://doi.org/10.21105/joss.01317)
- **tableone** — Pollard TJ, Johnson AEW, Raffa JD, Mark RG. tableone: an open source Python package for producing summary statistics for research papers. *JAMIA Open* 1(1):26-31 (2018). [doi:10.1093/jamiaopen/ooy012](https://doi.org/10.1093/jamiaopen/ooy012)
- **statsmodels** — Seabold S, Perktold J. Statsmodels: econometric and statistical modeling with Python. *Proceedings of the 9th Python in Science Conference* (2010).
- **scikit-learn** — Pedregosa F, et al. Scikit-learn: machine learning in Python. *Journal of Machine Learning Research* 12:2825-2830 (2011).
- **Decision curve analysis** — Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. *Medical Decision Making* 26:565-574 (2006). [doi:10.1177/0272989X06295361](https://doi.org/10.1177/0272989X06295361)
- **seaborn** — Waskom ML. seaborn: statistical data visualization. *Journal of Open Source Software* 6(60):3021 (2021). [doi:10.21105/joss.03021](https://doi.org/10.21105/joss.03021)
- **Okabe-Ito palette** — Okabe M, Ito K. Color Universal Design (CUD): how to make figures and presentations that are friendly to colorblind people (2008). [jfly.uni-koeln.de/color](https://jfly.uni-koeln.de/color/)

Full third-party attribution belongs in [`NOTICE`](NOTICE).

### Hardware requirements

CPU only, no GPU and no weights. A figure or test takes well under a second on
tables of a few thousand rows.

---

## Skill inventory

| Skill | What it is for |
|---|---|
| `statistical-analysis` | From a table to a reported result and a journal-ready figure: inspect, Table 1, check assumptions, test, model (regression, survival), plot, restyle. |

Skills live in `src/<package>/skills/<task-name>/SKILL.md`: the workflow steps and
the gotchas for a task, not a description of the tools. The `name:` field must
match the directory name.

---

## Development

### Develop in the dev container (recommended)

This repo ships a dev container (`.devcontainer/`) with the full toolchain
(Python 3.12 + uv, `just`, git, Docker CLI). It derives from the shared
`medmcp-base` image, so build that once from the core repo first (`just docker-base`
in a `medmcp` checkout). Then open the repo with the **Dev Container** action in
PyCharm (2024.2+) or **Reopen in Container** in VS Code — `uv sync` runs on first
start. See the core repo's [CONTRIBUTING](https://github.com/medmcp/medmcp/blob/main/CONTRIBUTING.md)
for IDE specifics.

### Local install (alternative)

```bash
just setup     # install uv, sync dev environment, register pre-commit hooks
just check     # lint + format-check + typecheck + tests
just fix       # auto-fix lint and format
```

For local agent use, install the stack into its own uv tool environment:

```bash
uv tool install --editable .
```

The package registers itself via the `[medmcp.stacks]` entry point. The local
agent autodiscovers it on the next session — no manual config needed.

### Container image (deployment)

```bash
just docker-build           # build the stack image (FROM medmcp-base)
```

It is a stdio MCP server. The medmcp **core** launches it on demand via a
`stacks.d/<your-package>.toml` manifest (`docker run -i …`; GPU stacks add
`--device nvidia.com/gpu=all`, CDI), so deployment nodes need no host Python
install. Build both architectures — the core refuses to install a foreign-arch
image rather than failing later with "exec format error". Pin any GPU/CUDA build
in `pyproject.toml` against the fleet driver floor (CUDA 12.8 / driver R570).

### Staying in sync with the template

Files shared with [medmcp-template](https://github.com/medmcp/medmcp-template) are
listed in `scripts/shared-files.txt`. The **Template drift** workflow reports when
one of them diverges; `./scripts/sync-from-template.sh` pulls them back. A change
that belongs in every stack goes in the template, not here.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Short version: fork, `just setup`, `just check`, open a PR against `main`.

### Contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<!-- ALL-CONTRIBUTORS-LIST:END -->

This project follows the [all-contributors](https://allcontributors.org) specification — contributions of any kind are welcome!

## License

[GPL-3.0-or-later](LICENSE). Unlike most MedMCP stacks (Apache-2.0), this one is
GPL because its tests build on [pingouin](https://pingouin-stats.org) (GPL-3.0).
The stack runs as its own process and talks to the MedMCP core only over MCP, so
the licence covers this stack, not the core or other stacks. Anyone who receives
the image is entitled to its source. Third-party tools, model weights, and
templates bundled by this stack retain their own licenses and are attributed in
[`NOTICE`](NOTICE).
