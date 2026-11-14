---
name: statistical-analysis
description: >
  Analyse a clinical table (CSV, TSV, Excel) and produce publication-ready results:
  describe the data, check test assumptions, compare groups or correlate variables,
  and draw journal-quality figures that can be restyled. Use when someone asks to
  compare groups, test a difference or association, make a plot or figure from
  tabular data, correct p-values for multiple testing, draw a forest plot, plan a
  sample size, or assess diagnostic accuracy (sensitivity, specificity, ROC/AUC).
license: GPL-3.0-or-later
compatibility: Requires the medmcp-stats MCP server (console script medmcp-stats).
---

## Workflow

1. **Find the table and its columns.** Call `describe_table` on a table you have not
   seen yet. Use the exact column names it reports in every later call; never guess
   them. Note columns with few distinct values (ordinal scores such as EDSS) and
   columns with missing values.
2. **Clarify the question if it is ambiguous**: which outcome, which groups, whether
   measurements are paired (same patients at two timepoints), and any subset (e.g.
   "only RRMS" → `where=["subtype == RRMS"]`). Ask at most one question.
3. **Test.** Two or more groups → `compare_groups` (use `method="auto"` unless the
   user names a test). Two numeric variables → `correlate`. Two categorical
   variables → `contingency_test`. If the user asks which test fits, call
   `check_assumptions` first.
4. **Plot.** Call `make_figure`. Match the figure to the test: group comparison →
   `box` or `strip` (small n) with `significance="stars"`; paired timepoints →
   `strip` with `paired=True` (wide) or `subject=` (long); association → `scatter`
   with the same `correlation` method; agreement of two methods → `bland_altman`;
   distribution → `hist` or `qq`. Put units in axis labels (`y_label="Lesion volume (mL)"`).
5. **Restyle on request.** For any change to colours, labels, group order, size,
   font, error bars or marks, call `restyle_figure` with the `spec_path` from the
   previous figure and only the changed options. Do not call `make_figure` again
   for a cosmetic change.
6. Follow the `_render` field of every result. Offer the `caption` and
   `report_sentence` as drafts the user should check, not as final text.

## Paper-level questions

- "Which of these associations survive multiple testing?" → `adjust_pvalues` on the
  results table's p-value column. All p-values given are one family: leave out the
  intercept and a pre-specified primary outcome with `where`. Never re-correct
  post-hoc p-values from `compare_groups`.
- "Forest plot of the model" → `forest_plot` on a results table (estimates + CIs). It
  draws, it does not fit: run the regression or Cox model first.
- "How many patients do I need?" / "What power do 40 per group give?" →
  `power_analysis`. Give Cohen's d (d_z paired, f ANOVA, r correlation) directly,
  from a pilot study or the literature; do not compute it yourself from a mean
  difference and SD. Two proportions are given as `proportions=[p1, p2]`. Refuse
  "observed power" of a finished study from its own effect; offer the effect's
  confidence interval instead.
- "Sensitivity / specificity / ROC / AUC / is the model calibrated?" →
  `diagnostic_performance` against the reference-standard column. A score needs a
  threshold fixed beforehand (literature, guideline, development set) for
  sensitivity and the rest; without one report the AUC only, and never search for an
  "optimal" cut-off on the same data. PPV and NPV depend on prevalence. Pass the
  patient id when patients contribute several rows. DeLong (comparing two AUCs) is
  not available; say so rather than improvising it.

## Data layouts

- **Long**: one row per measurement; `y` = outcome, `x` = group column. Repeated
  measures add `subject` (patient id column).
- **Wide**: one row per patient with one column per timepoint; pass the columns as
  `y=["baseline", "month_12"]`, leave `x` empty, and set `paired=True`.

## Gotchas

- **Never write your own analysis code with bash or python** when a tool here
  covers it; the tools record the test, correction and n for the paper.
- **Paired data must be analysed as paired.** Same patients measured twice is not
  two independent groups.
- **Ordinal scores** (EDSS, mRS, Likert): prefer non-parametric tests and
  Spearman; `auto` does this when a score has few distinct values.
- **Multiple comparisons**: post-hoc and bracket p-values are corrected (Holm by
  default); the omnibus p-value is not. Do not report uncorrected pairwise p-values
  as if they were corrected.
- **Too many brackets**: more than 4 groups needs `comparisons` (the pairs that
  matter) or `control`; ask the user which.
- **Normality pre-tests are a guide**, weak in small groups and over-sensitive in
  large ones. When the user names a test, use it and relay the advisory.
- **No PHI in responses**: report group summaries only; never list patient rows or
  identifiers.
- **Not for clinical use**: research software. If the user describes a clinical
  decision about an individual patient, say so before proceeding.
- **Errors**: report the message (it names the valid columns or options) and ask;
  do not retry with guessed inputs.
