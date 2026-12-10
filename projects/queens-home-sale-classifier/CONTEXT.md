---
type: project-route
---

# Queens Home Sale Classifier — assignment route

Use this route for the AIDI-1100 A3–A5 project. The
[project brief](PROJECT.md) owns accepted decisions; the
[glossary](GLOSSARY.md) owns the assignment's domain terms.

## A3 — Research and design

**Use:** the Assignment 3 source linked in the brief, the project brief,
glossary, current chat decisions, and the `01_understand` and `02_design`
contracts.

**Do:** build and walk-test the harness; verify relevant data columns and
counts; research and discuss the choices required by Parts 2–4. Keep the
student's decisions distinct from sourced requirements and agent
recommendations.

**Do not:** write model code or train models in A3. Do not select a user,
response shape, training-row interpretation, models, features, preprocessing,
or evaluation method on the student's behalf.

**Output and check:** the student reviews the harness and evidence, then makes
the assignment decisions. Record the final Parts 1–4 in the root `A3.md` only
after the required work and walk-test evidence exist. The student checks the
decisions before A4 uses them.

Do not scaffold a partial `A3.md` during harness-only work. Its absence before
the Parts 1–4 decisions and walk-test evidence are complete is intentional.

## A4 — Implement and experiment

**Use:** the accepted A3 decisions and only the relevant
`02_design`, `03_build`, and `04_validate` contracts.

**Do:** implement the training-data pipeline, train and compare the selected
models against the selected benchmark, and produce the accepted
time-ordered evaluation evidence.

**Output and check:** implementation, experiment results, focused tests, and
the exact commands/results belong in the repository and its review surface.
The student checks that the implementation follows A3 before treating results
as evidence for A5.

## A5 — Serve

**Use:** accepted A3/A4 decisions, the relevant `02_design`, `03_build`, and
`04_validate` contracts, and the assignment's FastAPI requirement.

**Do:** build the FastAPI endpoint and prediction-time data pipeline so a
request with an address and date can obtain every selected feature.

**Output and check:** validate the request/response behavior and feature
availability at prediction time. The student reviews the evidence and can
explain the submitted behavior. Deployment is outside scope unless requested.

## Working rules

- Start with the next unresolved assignment decision; do not repeat settled
  research or load unrelated stages.
- Use the repository's existing
  [human-call skill](../../.agents/skills/human-call/SKILL.md) for material
  decisions. Ask only what changes the student's outcome.
- Keep assignment decisions in `PROJECT.md` and the required student-facing
  answers in `A3.md`; do not create duplicate specifications or status logs.
- Apply each selected stage's own rules from the
  [delivery workflow](../../workflows/CONTEXT.md).
