---
name: statistical-analysis
description: >
  Every statistic, table and figure, from a clinical table (CSV, TSV, Excel,
  Stata / SPSS / SAS) or from numbers typed in the chat (p-values a reviewer
  wants corrected, proportions or an effect size for a sample size):
  describe the data and its missingness, frequencies (value counts, top N),
  Table 1, compare groups, correlate,
  regression (linear, logistic, ordinal, mixed), survival (Kaplan-Meier, Cox,
  time-varying Cox), collinearity (VIF),
  imputation, multiple-testing correction, forest plots, sample size, diagnostic
  accuracy (sensitivity, specificity, ROC/AUC), inter-reader agreement (kappa,
  Bland-Altman, ICC), and journal-quality figures that
  can be restyled. Use for any test, model, table or figure, and never work out
  a statistic in the answer yourself; selecting and assembling the data is
  medmcp-cohort's job.
license: GPL-3.0-or-later
compatibility: Requires the medmcp-stats MCP server (console script medmcp-stats).
---

## Which stack

- **Selecting and assembling data** — what is in an imaging folder, which series,
  which patients (inclusion/exclusion), merging lesion volumes onto the clinical
  table, copying a sub-cohort — is medmcp-cohort (`index_dataset`,
  `select_series`, `ingest_table`, `merge_biomarkers`, `define_cohort`,
  `export_cohort`, ...).
- **Any test, model, table or figure** is here, and only here: Table 1,
  regression, survival, imputation, comparisons, correlations, figures.
- The hand-off is a table: cohort's `export_cohort` (without `scans_dir`) writes
  `clinical.csv`; pass its `clinical_path` as `table_path`. A clinical table the
  user already has needs no cohort step at all. These tools do not read `.h5ad`.

## Workflow

**Never compute a statistic, p-value adjustment, sample size or CI in the answer.**
Even when the numbers are in the user's message (e.g. ten p-values to correct),
call the tool (`adjust_pvalues(p_values=[...], labels=[...])`,
`power_analysis(...)`) and report its result. A table worked out by hand in the
reply is not acceptable, however simple the arithmetic.

**Look for the tool before anything else.** The MedMCP core no longer says which
tool fits which question; this skill does. If a question is not listed here, look
for a tool (`search_tool_functions`). If no tool covers it, say so instead of
calculating or writing a script.

**Plans name a tool for every count and test.** Counting categories ("the five
most common tumour types", "patients per site") is `frequencies`; a test is
`compare_groups`, `contingency_test` and the rest. A plan never contains a bash or
python step (`sort | uniq -c`, `awk`, pandas one-liners) for something a tool here
does.

**Where results go:** leave `output_dir` and `filename` empty unless the user
named a folder or a file name. Every table and figure then goes to
`<workspace>/results/medmcp/stats/` (e.g. `table1_by_sex.csv`,
`regression_EDSS.csv`, `clinical_imputed.csv`, `box_EDSS_by_subtype.png`), each
with a `.json` sidecar saying which table and settings made it. A folder or name
the user asked for is used as given. Never pass a dataset folder (next to the
table, inside `imagesTr/`, a BIDS tree): those stay as they were downloaded. Pass
on the paths a tool returns (`csv_path`, `coefficients_path`, `spec_path`,
`imputed_path`, …); never guess a file name.

1. **Find the table and its columns.** Call `describe_table` on a table you have not
   seen yet, straight on the file: do not `cat` it or parse it with Python first. It
   reads `;`-separated exports, decimal commas, title or group-label rows above the
   header, files without a header, `na`/`-`/'Not Available' cells, Windows-1252 and
   UTF-16 exports and Stata/SPSS/SAS files, and says how it read the table
   (`table_notes`): tell the user when a note says the file looks truncated, rows
   are duplicated, summary rows were left out, or a workbook has other sheets.
   When a tool refuses a column with values like `<5` or `>90`, ask the user how
   to treat them; never clean the file yourself. Use the exact column names it
   reports in every later call; never guess them. Note columns with few distinct values (ordinal scores such as EDSS),
   skewed columns, and columns with missing values. `describe_table` is also the
   data-quality / missingness report. Per group: `group_by="sex"`, or, when the
   groups are only in an id (`sub-tbi01`, `sub-control01`), `groups={"TBI":
   "participant_id startswith sub-tbi", "control": "participant_id startswith
   sub-control"}`. Never split a table with bash or Python: `where` takes
   `startswith`, `endswith`, `contains`, `matches` (regex), `in`, comparisons,
   `is missing`, `not ...` and `i`-prefixed any-case forms in every tool. When a
   result has `questions`, ask the user them before interpreting it.
2. **Clarify the question if it is ambiguous**: which outcome, which groups, whether
   measurements are paired (same patients at two timepoints), and any subset (e.g.
   "only RRMS" → `where=["subtype == RRMS"]`). Ask at most one question.
3. **Test or model.**
   - "How many per category" / "most common" / value counts → `frequencies`
     (`top=5` for the five most frequent, `groupby` for counts within groups).
   - "Table 1" / baseline characteristics → `table_one` (`groupby` for a column per
     group; skewed or ordinal variables in `nonnormal`). Say how 'Not Reported' /
     'Unknown' categories were treated: `table_one` and `frequencies` keep them as a
     category of their own (shown and, by group, part of the test), not as missing;
     relay the note, and offer to leave them out with `where` if the user prefers.
   - Two or more groups → `compare_groups` (use `method="auto"` unless the user
     names a test). "Do men and women differ in age?" is a `compare_groups` call
     even when Table 1 already shows a p-value: report the size of the difference
     (mean difference with its 95% CI in the variable's unit, or the medians), the
     effect size by name (Cohen's d, rank-biserial r) and what the magnitude means,
     not just p. With large samples a tiny difference is significant: call a
     difference of about one year of age (d ≈ 0.1) negligible, and leave clinical
     relevance to the user. When the groups differ in composition (sex-specific
     tumours such as breast, ovarian or prostate cancer; different sites or disease
     mixes), say the comparison may be confounded and offer `regress` to adjust. Two numeric variables → `correlate`. Two categorical
     variables → `contingency_test`. If the user asks which test fits, call
     `check_assumptions` first.
   - Adjusting for confounders → `regress`: `ols` for a continuous outcome,
     `logistic` for a yes/no outcome, `ordinal` for EDSS/mRS-type scores,
     `mixedlm` with `subject` for repeated measures. The model is the user's
     choice; propose, do not decide.
   - Time to an event (death, progression) with censoring, including median
     survival → `survival_analysis`, straight on the table: Kaplan-Meier and
     log-rank by `groups`; hazard ratios ("adjusted for age") with `covariates`,
     or `cox=True` for the group alone. Give the values of the event column that
     mean the event happened (`event_values`, e.g. `["Deceased"]`) and, if
     censored rows keep their follow-up time in another column, `censor_duration`.
     It draws the Kaplan-Meier curve; never substitute another plot for it. Never
     use `regress` on a survival time when some patients are censored.
   - A covariate that changes during follow-up (a therapy started after baseline,
     "high-efficacy therapy as a time-varying covariate") → `cox_time_varying`:
     a start/stop table as it is, or the per-subject table with `duration` plus
     the treatment-period table (`periods_path`, `period_start`, `period_stop`).
     Never code such a treatment as a fixed yes/no in `survival_analysis`
     (immortal time bias); offer that only as the comparison the user asks for.
   - Reference level of a category ("against healthy controls", "RRMS as
     reference") → `reference={"diagnosis": "HC"}` in `regress`,
     `survival_analysis` or `cox_time_varying`; never rename values to change the
     order. Collinearity of covariates → `vif=True` (variance inflation factors);
     5 or 10 are conventions, not tests. The rows a model used, for a supplement →
     `analysis_table=True`.
   - A variable that must be computed first (log lesion volume, yearly percent
     change, years between two dates) → medmcp-cohort `transform_table`
     (`derive`), then the model on its CSV; these tools do not transform columns.
   - Missing values → `impute` only when the user agrees; then pass its
     `imputed_path` as `table_path` and say the analysis used imputed values.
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

- "Which of these associations survive multiple testing?" / Benjamini-Hochberg,
  Holm, Bonferroni → `adjust_pvalues` on the results table's p-value column, or
  `adjust_pvalues(p_values=[...])` for p-values typed in the chat. All p-values given are one family: leave out the
  intercept and a pre-specified primary outcome with `where`. Never re-correct
  post-hoc p-values from `compare_groups`.
- "Forest plot of the model" → `forest_plot` on a results table (estimates + CIs). It
  draws, it does not fit: run `regress` (its `coefficients_path`) or
  `survival_analysis` with covariates (its `cox_path`) first.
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
- "How well do the readers agree?" / "inter-observer (or intra-observer) agreement" /
  "does the automatic volume agree with the manual one?" → `agreement`. Choose
  `scale`: `nominal` (unordered labels), `ordinal` (grades such as Pfirrmann or
  Fazekas: weighted kappa, quadratic unless the protocol says linear; text grades
  need `order`, lowest first) or `continuous` (volumes, diameters: Bland-Altman,
  two methods only). Two raters get Cohen's kappa, three or more Fleiss' kappa.
  Intra-rater repeatability is the same call with the two sessions as raters. Always
  give the statistic with its weighting and CI; a Landis & Koch band only next to
  the number and named as a convention. Whether Bland-Altman limits are acceptable
  is the user's clinical call. Lin's CCC and Krippendorff's alpha are not
  available; say so rather than improvising them.
- "ICC" / "inter-rater reliability of the volumes" / "test-retest reliability" /
  three or more raters on a continuous scale → `intraclass_correlation` (wide
  `raters=[...]` or long `value`, `rater_column`, `subject`). Set `design` from the
  study, asking if unclear: `random_raters` (raters stand for other raters;
  ICC(A,1) = ICC(2,1)), `fixed_raters` (only these raters; ICC(C,1) = ICC(3,1)),
  `repeated_sessions` (intra-rater or test-retest; ICC(A,1)), `different_raters`
  (each subject rated by others; ICC(1,1)); `mean_of_raters=True` when the mean of
  the raters is what will be used. Lead with the recommended form named with model,
  definition and unit, and its CI; never pick the form after seeing the values. Koo &
  Li (2016) bands only next to the number, for the CI as well as the estimate.

## Data layouts

- **Long**: one row per measurement; `y` = outcome, `x` = group column. Repeated
  measures add `subject` (patient id column).
- **Wide**: one row per patient with one column per timepoint; pass the columns as
  `y=["baseline", "month_12"]`, leave `x` empty, and set `paired=True`.

## Gotchas

- **Never write your own analysis code with bash or python** when a tool here
  covers it, counting included (`frequencies`); the tools record the test,
  correction and n for the paper.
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
