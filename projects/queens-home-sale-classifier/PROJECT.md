---
type: project
id: queens-home-sale-classifier
title: Queens Home Sale Classifier
decision_documents:
  - CONTEXT.md
  - GLOSSARY.md
---

# Queens Home Sale Classifier

## Intent

For AIDI-1100 Assignments 3–5, build a Python binary classifier that accepts a
Queens property address and proposed sale date and predicts whether its sale
price will be above the median of recent comparable sales in its ZIP code.
Assignment 5 specifies a FastAPI endpoint. The student owns the decisions and
must be able to explain the final work.

The scope is the assignment's supported Queens track, not the capstone option.
The [assignment instructions](https://github.com/bipin-a/aidi-1100-2026/blob/main/Assignments/Assignment3.md)
define the eligibility and label requirements; the
[project glossary](GLOSSARY.md) records their domain meaning.

## Product behavior

- **User and decision:** a Queens home seller or real-estate agent uses the
  result to position a listing relative to recent eligible sales in its ZIP.
  The class frames expectations; it is not a dollar valuation.
- **Response:** the classification is above median or at/below median. The A5
  API also returns the class-1 probability because Assignment 5 requires it;
  the class remains the primary result.
- **Example request:** `247-10 143 AVENUE, Queens, NY 11422`,
  proposed sale date `2025-03-15`. This address, borough, and ZIP were read
  from the supplied PLUTO file.
- **Example response:** `{"classification":"above_median"}`. This is an
  illustrative paper example, not a model prediction.
- **Address lookup:** normalize the Queens address and ZIP and look up the
  local PLUTO `address` and `zipcode` fields. Use the record only when exactly
  one BBL matches; return a clear not-found or ambiguous-address error
  otherwise. Do not select an arbitrary match.
- **Training row:** one eligible target sale event joined to PLUTO features
  available for that sale date and its date-specific label.
- **Repeated lot sales:** retain each eligible sale as a separate
  date-specific row. Repeated rows for one lot may be correlated; assess that
  when choosing validation in A3.

## Technical choices

- **Workspace:** solo assignment; the template's solo setup was applied after
  the student confirmed it.
- **Language and source boundary:** Python, under [`app/`](../../app/README.md).
- **Serving target:** FastAPI for A5, as required by the assignment.
- **Assignment data:** use the named NYC Department of Finance
  [2024 Queens sales workbook](https://home4.nyc.gov/assets/finance/downloads/pdf/rolling_sales/annualized-sales/2024/2024_queens.xlsx),
  [2025 Queens sales workbook](https://home4.nyc.gov/assets/finance/downloads/pdf/rolling_sales/annualized-sales/2025/2025_queens.xlsx),
  and NYC Department of City Planning
  [PLUTO 24v2 archive](https://s-media.nyc.gov/agencies/dcp/assets/files/zip/data-tools/bytes/pluto/nyc_pluto_24v2_csv.zip).
  They are public, read-only inputs and require no credentials. The assignment
  fixes these versions; do not silently replace them with newer releases.
  Local copies are present at the repository root; preserve the originals.
- **Data verification:** the local workbooks and PLUTO archive match their
  linked downloads byte-for-byte by SHA-256; the expanded PLUTO CSV matches
  the archive member. The sales workbooks contain the required columns
  (headers on row 7); PLUTO contains the join, ZIP, and candidate feature
  columns. With the assignment eligibility and comparison rules, 15,559
  2024–2025 eligible sales matched to a five-digit PLUTO ZIP. Of 7,908 eligible
  2025 targets, 7,894 had at least 20 prior-year comparisons: 3,664 class 0
  and 4,230 class 1. The positive share is 53.59%; it is 54.13% for January–June
  and 53.09% for July–December. The included
  dictionary included in the
  [PLUTO 24v2 archive](https://www.nyc.gov/assets/planning/download/zip/data-maps/open-data/nyc_pluto_24v2_csv.zip)
  defines `lotarea` as total tax-lot area in square feet, `yearbuilt=0` or null
  as unknown, and building class `A8` as Bungalow Colony/Land Coop Owned. The
  example address resolves to one PLUTO BBL; 1,915 normalized address+ZIP keys
  are duplicated, motivating the strict one-match rule.
- **A3 boundary:** research and decisions only; no model code or training.
- **A4 model comparison:** compare `LogisticRegression` with
  `RandomForestClassifier`; require both to beat
  `DummyClassifier(strategy="most_frequent")`. Logistic regression gives a
  coefficient-based comparison, the forest can capture nonlinear patterns,
  and the feature-ignoring benchmark tests whether the features add signal.
- **Class balance:** retain the observed distribution without resampling or
  class weights. Labeled 2025 targets are 53.59% class 1, with 54.13% and
  53.09% in the January–June and July–December splits.
- **Preprocessing:** one-hot encode categorical features for both models and
  scale numeric features for `LogisticRegression`, not
  `RandomForestClassifier`. Apply `log1p` to `lotarea` and `bldgarea` for
  their skew. Retain all rows; treat unknown `yearbuilt` as missing and
  median-impute numeric missing values with indicators inside each training
  fold. Keep recorded zeros.
- **Outliers:** preserve eligible comparison sales and their recorded prices
  unless a specific source error is confirmed; do not impose an arbitrary
  upper cutoff. Use `log1p` for selected area features rather than removing
  records by a size threshold. In the matched sale rows, 122 lot areas exceed
  100,000 sq ft (108 exceed 1 million), across three BBLs.
  The dictionary identifies their `A8` class as Bungalow Colony/Land Coop
  Owned, consistent with large shared tax lots; preserve them rather than
  treating size alone as an error. There are 47 zero `yearbuilt` values (35
  among labeled targets); treat them as unknown for building age. Eligible
  workbook sale prices reach $14 million, with 18 above $5 million.
- **Part 4 prediction-time features:** after the unique address+ZIP lookup
  resolves a BBL, use the matching PLUTO record:
  - `zipcode`: ZIP code from PLUTO.
  - `bldgclass`: building class from PLUTO.
  - `lotarea`: tax-lot area from PLUTO; use `log1p`.
  - `bldgarea`: total building floor area from PLUTO; use `log1p`.
  - `numfloors`: floor count from PLUTO.
  - Building age: proposed sale year minus PLUTO `yearbuilt`; treat 0/null as
    unknown and impute inside each training fold.
  Exclude sales-workbook `SALE PRICE`: it is the target and cannot be known
  from an address and proposed date. Keep BBL as a join key, not a predictor.
- **Feature selection:** initially omit `landuse` (overlaps with building
  class), `builtfar` (correlates with `lotarea`), and `unitsres` (overlaps with
  building scale and is extreme on shared lots). Check numeric
  correlations/VIF and use permutation importance on development folds for
  pruning; skip PCA initially because it hides feature meaning. Start with six
  source-level features and add more only if they consistently improve
  time-fold results.
- **Validation:** use January–June 2025 for development and keep July–December
  for one final evaluation. Within development, use three expanding-window
  folds by whole month, without shuffling or stratification. Compare class
  share and PSI for the final selected features; do not use the holdout for
  tuning. Also report how many evaluation events share a BBL with an earlier
  training event; 181 of 4,144 current holdout events (4.37%) do. Keep BBL as
  a join key, not a predictor.
- **Tuning:** use a compact `GridSearchCV` over a small set of meaningful
  parameters with the three accepted monthly development folds. Tune only on
  January–June, using the accepted primary metric; keep July–December untouched.
- **Primary metric:** balanced accuracy on `predict(X)` at the models' standard
  decision threshold. This measures the class-only output while weighting
  above-median and at/below-median recall equally; the majority-class dummy
  scores 0.5.
- **Drift and explainability:** compare selected-feature PSI and predicted-class
  share with the January–June development baseline. Once true outcomes are
  available, monitor balanced accuracy. Use permutation importance across
  development folds for a model-agnostic global explanation; do not claim
  per-property explanations.
- Python dependencies, package layout, and test commands are deferred until
  the accepted A4 implementation requires them.
- **Review and delivery:** the student owns decisions and publication
  authorization. Durable project decisions live in this brief; chat records
  human authority. The course repository is `Yoshir1212/aidi_1100`; use the
  assignment branch for publication rather than the workspace-template
  `origin`. A branch push does not authorize a pull request, merge, or release.

## Acceptance and proof

- **A3:** the harness has a clear route for A3–A5; a fresh session can find the
  A3 route from repository files; required source columns and label counts are
  checked before they are reported; the student completes and reviews all
  required A3 decisions. A3 contains no model implementation or training.
- **A4:** the accepted training-data rules are implemented and tested; the
  selected models are compared with the selected benchmark using the accepted
  time split and primary metric; commands, results, and omissions are recorded.
- **A5:** the endpoint accepts the accepted request shape and produces the
  accepted response; it resolves an address to exactly one PLUTO BBL or
  returns a clear lookup error; all prediction features can be built from
  address and date; focused validation evidence is recorded.

No walk-test result, data statistic, model result, or student approval is
assumed until observed and reviewed.

## Open questions

- Before a pull request or merge, verify the course repository's live branch
  protection and required checks.

## Links

- [Assignment 3 instructions](https://github.com/bipin-a/aidi-1100-2026/blob/main/Assignments/Assignment3.md)
- [Student-facing A3 answer](../../A3.md)
- [Public course repository, `Assign_3` branch](https://github.com/Yoshir1212/aidi_1100/tree/Assign_3)
- [Public course repository, `Assign_5` branch](https://github.com/Yoshir1212/aidi_1100/tree/Assign_5)
- [Assignment route](CONTEXT.md)
- [Domain glossary](GLOSSARY.md)
- [Harness entry](../../AGENTS.md)
