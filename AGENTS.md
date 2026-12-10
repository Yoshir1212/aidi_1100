# Assignment workspace

This repository supports one student's AIDI-1100 Assignment 3–5 project: a
Queens home-sale classifier built from an address and proposed sale date.
The student owns project decisions, reviews the agent's work, and must be able
to explain the submitted choices.

## Route

1. Read [workspace context](CONTEXT.md), then the
   [Queens classifier project route](projects/queens-home-sale-classifier/CONTEXT.md)
   and its [brief](projects/queens-home-sale-classifier/PROJECT.md).
   The reusable setup guidance is in [setup/questionnaire.md](setup/questionnaire.md);
   consult it for the current setup scope and completion state.
2. Use the [Assignment 3 instructions](https://github.com/bipin-a/aidi-1100-2026/blob/main/Assignments/Assignment3.md)
   as the assignment authority and the project's
   [glossary](projects/queens-home-sale-classifier/GLOSSARY.md) for accepted
   terms.
3. Follow the stage route in [workflows](workflows/CONTEXT.md). Load the
   selected stage contract and only the rules it names.

## Assignment boundaries

- **A3:** research and decisions, build the harness, and verify data facts.
  Do not write model code or train models.
- **A4:** implement the accepted training-data pipeline and compare the models
  and benchmark selected in A3.
- **A5:** serve the accepted model through FastAPI and build its features from
  address and date.
- Keep A3 model, feature, and evaluation choices open until the student reviews
  the evidence and decides. Never invent personal decisions, walk-test results,
  or recording evidence.
- Preserve the provided datasets. Do not commit generated data, credentials, or
  incomplete assignment answers.

## Shared working expectations

- Audience: instructor and classmates; demonstration/take-home quality, not
  production.
- Prefer focused checks tied to acceptance, minimal abstraction, and concise
  jot notes with required evidence.
- Apply [decision work](_shared/engineering/decision-work.md),
  [repository voice](_shared/voice.md), and the reviewed
  [engineering principles](_shared/principles/engineering-principles.md).
- Use the existing [human-call skill](.agents/skills/human-call/SKILL.md) when
  a material decision needs the student's input. Do not ask for routine,
  reversible implementation choices.
- Use the read-only [Ketchup skill](.agents/skills/ketchup/SKILL.md) for
  `/ketchup` catch-up requests.
- For bounded work, use the
  [direct-repository profile](_shared/engineering/profiles/direct-repository.md#direct-repository).
  For staged work, use the selected workflow stage's rules instead.
