# aidi_1100: Queens Home Sale Classifier

This workspace supports AIDI-1100 Assignments 3–5: a Python classifier that
uses a Queens address and proposed sale date to predict whether a sale will be
above the median of recent comparable sales in its ZIP code.

## Assignment route

- **A3 — research and design:** build and walk-test the harness, verify data
  facts, and make the project decisions. No model code or training.
- **A4 — implement and experiment:** build the training-data pipeline and
  compare the selected models with the selected benchmark.
- **A5 — serve:** expose the selected model through FastAPI and build features
  from address and date.

The [Assignment 3 brief](https://github.com/bipin-a/aidi-1100-2026/blob/main/Assignments/Assignment3.md)
is the authority for assignment requirements. The
[project route](projects/queens-home-sale-classifier/CONTEXT.md) maps each
assignment to this workspace's stages; the
[project brief](projects/queens-home-sale-classifier/PROJECT.md) owns decisions.
The submitted assignment notes are [A3.md](A3.md), [A4.md](A4.md), and
[A5.md](A5.md).

## Working expectations

The audience is the instructor and classmates; the quality bar is a
demonstration/take-home, not production. Prefer focused checks, minimal
abstraction, and concise jot notes with required evidence. The student owns
decisions, reviews the agent's work, and must be able to explain the submitted
choices and results. Do not invent personal decisions or evidence.

The [Ketchup skill](.agents/skills/ketchup/SKILL.md) provides a read-only
catch-up when requested with `/ketchup`.

## Inputs and code

The assignment names the 2024 and 2025 Queens sales workbooks and PLUTO 24v2.
The raw datasets are not committed; download the required source files using
the links in the [project brief](projects/queens-home-sale-classifier/PROJECT.md)
and keep them at the repository root before running the pipelines. Do not
commit generated data.

Application code belongs under [`app/`](app/README.md). A3 is documentation and
research only. Select the needed Python packages, executable proof commands,
and data-pipeline layout with the accepted A4 implementation choices; do not
install everything up front.

## Workspace checks

The workspace checks use Node.js built-ins and need no package installation:

```sh
npm --prefix tools/icm run check
npm --prefix tools/icm test
```

Python checks will be recorded when the first Python implementation is
authorized and its environment is selected.

## License

This workspace retains the template's [MIT license](LICENSE).
